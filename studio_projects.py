"""Transactional project revisions, evidence and events. No executor runs under a DB lock."""

import hashlib
import json
import time
from threading import Condition
from uuid import uuid4

from studio_store import encode


def fingerprint(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class ProjectConflict(ValueError):
    pass


class EditProjects:
    def __init__(self, store):
        self.store = store
        self._changed = Condition()
        self._generation = 0

    def event_generation(self):
        with self._changed:
            return self._generation

    def wait_for_events(self, generation, timeout):
        with self._changed:
            return self._changed.wait_for(lambda: self._generation != generation, timeout)

    def _query(self, conn, sql, *args):
        return self.store.execute(conn, sql, args)

    def _row(self, conn, project_id, lock=False):
        if lock and self.store.backend == "sqlite":
            conn.execute("BEGIN IMMEDIATE")
        suffix = " FOR UPDATE" if lock and self.store.backend == "postgresql" else ""
        row = self._query(conn, "SELECT payload FROM studio_edit_projects WHERE id=?" + suffix, project_id).fetchone()
        if not row:
            raise KeyError("剪辑项目不存在")
        return json.loads(row[0])

    def get(self, project_id):
        with self.store.connection() as conn:
            return self._row(conn, project_id)

    def for_media(self, media_id, draft=None, signature=None):
        with self.store.connection() as conn:
            if draft is not None:
                project = {"id": uuid4().hex, "media_id": media_id, "source_signature": signature,
                           "revision": 1, "event_seq": 0, "draft": draft, "run": None, "deliveries": {}}
                made = self._query(conn, """INSERT INTO studio_edit_projects (id,media_id,revision,event_seq,payload)
                    VALUES (?,?,1,0,?) ON CONFLICT (media_id) DO NOTHING""", project["id"], media_id, encode(project))
                if made.rowcount:
                    self._revision(conn, project)
                    self._event(conn, project, "project.created", "剪辑项目已创建")
                    self._write(conn, project)
                    return project
            row = self._query(conn, "SELECT payload FROM studio_edit_projects WHERE media_id=?", media_id).fetchone()
            return json.loads(row[0]) if row else None

    def _write(self, conn, project):
        self._query(conn, "UPDATE studio_edit_projects SET revision=?,event_seq=?,payload=? WHERE id=?",
                    project["revision"], project["event_seq"], encode(project), project["id"])

    def _revision(self, conn, project):
        self._query(conn, "INSERT INTO studio_edit_revisions (project_id,revision,payload) VALUES (?,?,?)",
                    project["id"], project["revision"], encode(project["draft"]))

    def _event(self, conn, project, kind, message, shot_id=None, data=None):
        project["event_seq"] += 1
        run = project["run"] or {}
        event = {"seq": project["event_seq"], "at": time.time(), "type": kind, "message": message,
                 "project_id": project["id"], "revision": project["revision"], "shot_id": shot_id,
                 "run_id": run.get("id"), "attempt_id": run.get("attempt_id"), "payload": data or {}}
        self._query(conn, "INSERT INTO studio_edit_events (project_id,seq,payload) VALUES (?,?,?)",
                    project["id"], event["seq"], encode(event))

    def change(self, project_id, update, *, expected=None, request_id=None, request_hash=None, catalog_asset=None):
        """Apply a pure edit and append its event in the same transaction."""
        with self.store.connection() as conn:
            project = self._row(conn, project_id, lock=True)
            if request_id:
                previous = self._query(conn, "SELECT fingerprint FROM studio_edit_requests WHERE project_id=? AND request_id=?",
                                       project_id, request_id).fetchone()
                if previous:
                    if previous[0] != request_hash:
                        raise ProjectConflict("请求编号已用于不同操作")
                    return project
            if expected is not None and project["revision"] != expected:
                raise ProjectConflict("时间线已更新，请查看最新版本后再操作")
            before = encode(project["draft"])
            event = update(project)
            if event is None:
                return project
            if encode(project["draft"]) != before:
                project["revision"] += 1
                self._revision(conn, project)
            self._event(conn, project, *event)
            self._write(conn, project)
            if catalog_asset is not None and event[0] in {"delivery.ready", "catalog.changed"}:
                self.store.write_media(conn, catalog_asset)
            if request_id:
                self._query(conn, "INSERT INTO studio_edit_requests VALUES (?,?,?)", project_id, request_id, request_hash)
        # Wake subscribers only after the transaction commits. The log stays
        # authoritative if a caller misses a notification or another process writes.
        with self._changed:
            self._generation += 1
            self._changed.notify_all()
        return project

    def event_batch(self, project_id, after, limit=100):
        with self.store.connection() as conn:
            project = self._row(conn, project_id)
            rows = self._query(conn, """SELECT payload FROM studio_edit_events WHERE project_id=? AND seq>? AND seq<=?
                ORDER BY seq LIMIT ?""", project_id, after, project["event_seq"], limit + 1).fetchall()
        items = [json.loads(row[0]) for row in rows[:limit]]
        return project, {"events": items, "next_cursor": items[-1]["seq"] if items else after, "has_more": len(rows) > limit}

    def events(self, project_id, after, limit=100):
        _, page = self.event_batch(project_id, after, limit)
        return page

    def revision(self, project_id, revision):
        with self.store.connection() as conn:
            row = self._query(conn, "SELECT payload FROM studio_edit_revisions WHERE project_id=? AND revision=?",
                              project_id, revision).fetchone()
        if not row:
            raise KeyError("剪辑版本不存在")
        return json.loads(row[0])

    def evidence(self, project_id, key, value=None):
        with self.store.connection() as conn:
            if value is not None:
                self._query(conn, """INSERT INTO studio_edit_evidence VALUES (?,?,?)
                    ON CONFLICT (project_id,fingerprint) DO NOTHING""", project_id, key, encode(value))
            row = self._query(conn, "SELECT payload FROM studio_edit_evidence WHERE project_id=? AND fingerprint=?",
                              project_id, key).fetchone()
        return json.loads(row[0]) if row else None

    def recover(self):
        with self.store.connection() as conn:
            ids = [row[0] for row in conn.execute("SELECT id FROM studio_edit_projects").fetchall()]
        for project_id in ids:
            def interrupt(project):
                run = project["run"]
                if run and run["status"] in ("running", "pausing", "cancelling", "rendering"):
                    run.update(status="interrupted", message="服务重启；请手动继续")
                    return ("run.interrupted", run["message"], None, None)
            self.change(project_id, interrupt)
