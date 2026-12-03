"""Project-local clip identities and the objects affected by committed edits."""

import json
from uuid import NAMESPACE_URL, uuid5

from studio_store import encode


def archive_id(project_id, kind, object_id):
    return uuid5(NAMESPACE_URL, f"cutliner:{project_id}:{kind}:{object_id}").hex


def clip_records(project):
    from mini_agent.video.collab_edit import current_check
    from mini_agent.video.edit_timeline import timeline_clips

    draft, media_id = project["draft"], project["media_id"]
    records = {}
    placements = timeline_clips(draft, media_id)
    linked = {clip["shot_id"]: clip for clip in placements if clip.get("shot_id")}

    def record(kind, item, source, placement, review, **fields):
        key = archive_id(project["id"], kind, item["id"])
        records[key] = {"id": key, "kind": kind, "object_id": item["id"], "name": item["title"],
                        "source": source, "placement": placement, "review": review, **fields}

    def placement_of(clip):
        return {"track": clip["track"] + 1, "at": clip["at"]} if clip else None

    for index, shot in enumerate(draft["shots"], 1):
        pick, check = shot.get("pick"), current_check(project, shot)
        clip = linked.get(shot["id"])
        source = {"media_id": media_id}
        if pick:
            source.update({key: pick.get(key) for key in ("start", "end", "run_id", "candidate_id")})
        record("shot", shot, source, placement_of(clip), {"status": check.get("status", "pending")},
               order=index, target=shot["target"], locked=shot["locked"], route=shot["route"],
               visual_query_en=shot.get("visual_query_en"), required=shot["required"], target_seconds=shot.get("target_seconds"),
               clip_id=clip["id"] if clip else None)
    for clip in placements:
        if clip.get("shot_id"):
            continue
        check = project.get("sequence_reviews", {}).get(clip["id"], {})
        if check.get("range") != [clip["start"], clip["end"]]:
            check = {}
        record("clip", clip, {k: clip.get(k) for k in ("media_id", "start", "end", "run_id", "candidate_id")}, placement_of(clip),
               {"status": check.get("verdict", "pending"), "target": check.get("target")}, clip_id=clip["id"])
    return records


def seed_legacy_archives(store, conn):
    """Recover instance IDs from saved revisions. Historic event records stay intact."""
    for project_id, payload in conn.execute("SELECT id,payload FROM studio_edit_projects ORDER BY id"):
        project = json.loads(payload)
        present = clip_records(project)
        versions = store.execute(conn, """SELECT revision,payload FROM studio_edit_revisions
            WHERE project_id=? ORDER BY revision""", (project_id,))
        known = {}
        for revision, draft in versions:
            snapshot = {**project, "draft": json.loads(draft), "checks": {}, "sequence_reviews": {}}
            for key, item in clip_records(snapshot).items():
                first = known.get(key, {}).get("first_revision", revision)
                known[key] = {**item, "first_revision": first}
        for key in known.keys() | present.keys():
            row = {**(present.get(key) or known[key]), "first_revision": known.get(key, {}).get("first_revision", project["revision"]),
                   "archived": key not in present, "parent_id": None}
            store.execute(conn, "INSERT INTO studio_clip_archives VALUES (?,?,?)", (project_id, key, encode(row)))


def manual_tools(old, new):
    if old is None:
        if new["kind"] == "shot":
            return {"add_shot"}
        return {"insert_candidate_clip" if new["source"].get("candidate_id") else "insert_media_clip"}
    if new is None:
        return {"remove_shot" if old["kind"] == "shot" else "remove_video_clip"}
    shot = new["kind"] == "shot"
    operations = set()
    if new["name"] != old["name"] or any(new.get(k) != old.get(k) for k in (
            "target", "visual_query_en", "required", "route", "target_seconds")):
        operations.add("update_shot" if shot else "rename_video_clip")
    if new["source"] != old["source"]:
        start, previous = new["source"].get("start"), old["source"].get("start")
        if shot and start is None:
            operations.add("clear_pick")
        elif shot and any(new["source"].get(k) != old["source"].get(k) for k in ("run_id", "candidate_id")):
            operations.add("assign_candidate")
        elif not shot and new["source"]["media_id"] != old["source"]["media_id"]:
            operations.add("replace_clip_source")
        else:
            operations.add(("select_range" if previous is None else "trim_shot") if shot else "trim_video_clip")
    if new.get("order") != old.get("order"):
        operations.add("move_shot")
    if new["placement"] is not None and old["placement"] is not None and new["placement"] != old["placement"]:
        operations.add("move_video_clip")
    if new.get("locked") != old.get("locked"):
        operations.add("lock_shot" if new["locked"] else "unlock_shot")
    return operations


class ClipArchive:
    def __init__(self, repo):
        self.repo = repo

    def _save(self, conn, project_id, item):
        self.repo._query(conn, """INSERT INTO studio_clip_archives (project_id,id,payload) VALUES (?,?,?)
            ON CONFLICT (project_id,id) DO UPDATE SET payload=excluded.payload""", project_id, item["id"], encode(item))

    def _load(self, conn, project_id):
        return {key: json.loads(payload) for key, payload in self.repo._query(conn,
            "SELECT id,payload FROM studio_clip_archives WHERE project_id=?", project_id).fetchall()}

    def record(self, conn, project, event, before, actor, turn_id):
        after = clip_records(project)
        project_id = project["id"]
        saved = self._load(conn, project_id)
        parents = {}
        for split in event["payload"].get("splits", []):
            parent = next((i for i, item in before.items() if item.get("clip_id") == split["parent"]), None)
            if parent:
                parents[archive_id(project_id, "clip", split["child"])] = parent
        changed = []
        operations = set()
        for key in sorted(before.keys() | after.keys()):
            old, new = before.get(key), after.get(key)
            if old == new and key in saved:
                continue
            previous = saved.get(key, {})
            item = {**(new or old), "archived": new is None,
                    "parent_id": parents.get(key, previous.get("parent_id")),
                    "first_revision": previous.get("first_revision", event["before_revision"] if old else event["revision"])}
            self._save(conn, project_id, item)
            if old == new:
                continue
            if event["type"] == "user.set_draft" and not parents:
                operations.update(manual_tools(old, new))
            change = {"archive_id": key, "before": old, "after": new,
                      "action": ("restore" if previous.get("archived") else "create") if old is None
                      else "archive" if new is None else "update", "parent_id": item["parent_id"]}
            self.repo._query(conn, "INSERT INTO studio_clip_changes VALUES (?,?,?,?)",
                             project_id, event["seq"], key, encode(change))
            changed.append(key)
        data = event["payload"]
        if operations:
            data["tools"] = sorted(operations)
        explicit = set(data.get("target_ids", []))
        if event["shot_id"]:
            explicit.add(event["shot_id"])
        for split in data.get("splits", []):
            explicit.update((split["parent"], split["child"]))
        referenced = [key for key, item in after.items() if item["object_id"] in explicit]
        if changed or referenced:
            event["archive_ids"] = sorted(set(changed + referenced))
        if changed or event["before_revision"] != event["revision"] or event["type"] in {"brief.changed", "catalog.changed", "delivery.ready", "workspace.view",
                                        "sequence.reviewed", "task.updated", "candidates.ready", "user.verify_manual",
                                        "shot.ready", "shot.needs_input"}:
            event.update(actor=actor, turn_id=turn_id, task_id=project.get("active_task_id"))
        if changed:
            targets = [key for key in changed if (after.get(key) or before[key])["object_id"] in explicit] or changed
            # A new commit replaces the previous referent even when it removed the target.
            project["last_clip_commit"] = {"seq": event["seq"], "task_id": project.get("active_task_id"),
                                           "targets": {key: after.get(key) for key in targets}}

    def search(self, project_id, *, query="", archive=None, task=None, revision=None, operation=None,
               before=None, offset=0, limit=8):
        if not 1 <= limit <= 30 or offset < 0:
            raise ValueError("档案分页参数无效")
        with self.repo.store.connection() as conn:
            project = self.repo._row(conn, project_id)
            items = {i: {**row, "archived": False, "parent_id": None} for i, row in clip_records(project).items()}
            items.update(self._load(conn, project_id))
            if archive and archive not in items:
                raise KeyError("当前项目没有该片段档案")
            if archive or task or revision is not None or operation or before is not None:
                return self._events(conn, project, items, query, archive, task, revision, operation, before, limit)
        q = query.casefold().strip()
        matches = [row for row in items.values() if q in " ".join(
            [row["name"], row.get("target") or "", row["object_id"], row["id"]]).casefold()]
        matches.sort(key=lambda row: (row["archived"], row["name"], row["id"]))
        return {"archives": [self._brief(row) for row in matches[offset:offset + limit]],
                "next_offset": offset + limit if len(matches) > offset + limit else None}

    @staticmethod
    def _brief(row):
        return {key: row.get(key) for key in ("id", "name", "kind", "object_id", "archived", "parent_id")}

    def _events(self, conn, project, items, query, archive, task, revision, operation, before, limit):
        project_id = project["id"]
        candidates, cursor = [], before or project["event_seq"] + 1
        while len(candidates) <= limit:
            rows = self.repo._query(conn, """SELECT seq,payload FROM studio_edit_events
                WHERE project_id=? AND seq<? ORDER BY seq DESC LIMIT 100""", project_id, cursor).fetchall()
            if not rows:
                break
            for seq, payload in rows:
                event = json.loads(payload)
                if "actor" not in event or (task and task != event.get("task_id")):
                    continue
                if archive and archive not in event.get("archive_ids", []):
                    continue
                if revision is not None and revision != event["revision"]:
                    continue
                if operation and operation not in [event["type"], *event["payload"].get("tools", [])]:
                    continue
                if query and query.casefold() not in " ".join([event["message"], *[
                        items[key]["name"] for key in event.get("archive_ids", []) if key in items]]).casefold():
                    continue
                row = {key: event.get(key) for key in ("seq", "type", "actor", "task_id", "before_revision", "revision",
                                                       "archive_ids", "message")}
                row["tools"] = event["payload"].get("tools", [])
                for key in ("review_outcome", "review_range", "retrieval_id"):
                    if value := event["payload"].get(key):
                        row[key] = value
                turn = self.repo.sessions._by_request(conn, project_id, event["turn_id"]) if event.get("turn_id") else None
                row["message_id"] = f"{turn['seq']}:user" if turn else None
                candidates.append(row)
                if len(candidates) > limit:
                    break
            cursor = rows[-1][0]
        return {"archive": self._brief(items[archive]) if archive else None,
                "events": candidates[:limit], "next_before": candidates[limit - 1]["seq"] if len(candidates) > limit else None}

    def difference(self, project_id, seq, archive=None, offset=0):
        with self.repo.store.connection() as conn:
            self.repo._row(conn, project_id)
            sql = "SELECT payload FROM studio_clip_changes WHERE project_id=? AND event_seq=?"
            params = [project_id, seq]
            if archive:
                sql += " AND archive_id=?"
                params.append(archive)
            rows = self.repo._query(conn, sql + " ORDER BY archive_id LIMIT 5 OFFSET ?", *params, offset).fetchall()
        return {"event_seq": seq, "changes": [json.loads(row[0]) for row in rows[:4]],
                "next_offset": offset + 4 if len(rows) > 4 else None}
