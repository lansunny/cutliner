"""Offline smoke check for the real MAF shot workflow and its persistent event cursor."""

from contextlib import closing
import json
import math
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
import time

from check_studio_catalog import call, spawn, stop
from check_storyboard import fixture
from studio_store import SCHEMA, SCHEMA_VERSION


def completed(port, job_id):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        _, job = call(port, f"/api/jobs/{job_id}")
        if job["status"] not in {"running", "cancelling"}:
            assert job["status"] == "complete", job.get("error", job["status"])
            return job["result"]
        time.sleep(.05)
    raise TimeoutError(job_id)


def start(port, endpoint, token, body):
    status, result = call(port, endpoint, body, token)
    assert status == 202
    return result["job_id"]


def main():
    with TemporaryDirectory(prefix="cutliner-agent-events-") as directory:
        root = Path(directory)
        database = root / "cutliner.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            for statement in SCHEMA:
                if "studio_agent_events" not in statement and "studio_edit_" not in statement:
                    db.execute(statement)
            db.execute("INSERT INTO studio_schema VALUES (1)")
            prior = {"id": "legacy-job", "kind": "retrieval", "status": "complete", "started": 1}
            db.execute("INSERT INTO studio_jobs VALUES ('legacy-job','complete',1,?)", (json.dumps(prior),))
        fixture(root)
        (root / "storyboard-fixture.srt").write_text(
            "1\n00:00:00,800 --> 00:00:01,800\nPlease keep the blue envelope.\n", encoding="utf-8")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        server = spawn(port, root, "", "sqlite")
        try:
            _, boot = call(port, "/api/bootstrap")
            assert boot["features"]["agent_workflow"]
            assert call(port, "/api/jobs/legacy-job")[1]["status"] == "complete"
            token = boot["token"]
            search = start(port, "/api/retrieve", token, {"media_id": boot["media"][0]["id"], "route": "dialogue",
                                                          "query": "keep the blue envelope"})
            run = completed(port, search)["run"]
            clip = run["candidates"][0]
            endpoint = "/api/agent/refine-shot"
            request = {"run_id": run["id"], "candidate_id": clip["candidate_id"], "shot_id": "shot-02",
                       "base_revision": "draft-v7"}
            assert call(port, endpoint, {**request, "strategy": "visual_review"}, token)[0] == 400
            assert call(port, endpoint, {**request, "start": True, "end": 3}, token)[0] == 400
            job = start(port, endpoint, token, request)
            proposal = completed(port, job)
            assert proposal["outcome"] == "proposed" and proposal["applied"] is False
            assert math.isclose(proposal["proposed"]["start"], .62) and math.isclose(proposal["proposed"]["end"], 2.02)
            events_path = f"/api/jobs/{job}/events"
            assert call(port, events_path)[0] == 403
            assert call(port, events_path + "?after=-1", token=token)[0] == 400
            _, first = call(port, events_path + "?limit=2", token=token)
            assert first["has_more"] and first["next_cursor"] == 2
            _, remaining = call(port, events_path + "?after=2", token=token)
            assert not remaining["has_more"] and remaining["status"] == "complete"
            events = first["events"] + remaining["events"]
            assert [item["seq"] for item in events] == list(range(1, 9))
            assert [item["type"] for item in events] == ["run.started", "step.started", "evidence.recorded", "step.completed",
                                                        "step.started", "step.completed", "proposal.evaluated", "run.finished"]
            assert all(item["shot_id"] == "shot-02" and item["base_revision"] == "draft-v7" for item in events)
            assert events[2]["payload"]["excerpts"] == ["Please keep the blue envelope."]
            truncated = start(port, endpoint, token, {**request, "start": 1., "end": 2.15})
            refusal = completed(port, truncated)
            assert refusal["outcome"] == "needs_evidence" and refusal["proposed"] is None
            assert not (Path(run["path"]) / "edits.json").exists()
            assert call(port, f"/api/runs/{run['id']}")[1]["candidates"][0]["start_seconds"] == clip["start_seconds"]
        finally:
            stop(server)

        server = spawn(port, root, "", "sqlite")
        try:
            _, boot = call(port, "/api/bootstrap")
            assert call(port, events_path, token=boot["token"])[1]["events"] == events
            assert call(port, f"/api/jobs/{job}")[1]["result"]["base_revision"] == "draft-v7"
            with closing(sqlite3.connect(database)) as db:
                assert list(db.execute("SELECT version FROM studio_schema ORDER BY version")) == [(1,), (SCHEMA_VERSION,)]
        finally:
            stop(server)
    print("Agent checks passed: evidence, proposal-only, event cursor, migration and restart replay; no cloud calls.")


if __name__ == "__main__":
    main()
