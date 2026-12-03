"""Read-only AG-UI projection of Cutliner's committed project log."""

import re

from studio_store import encode

PROJECT_EVENT = "cutliner.project.event"
PAGE_SIZE = 120
HEARTBEAT_SECONDS = 8

_START = {"run.started", "export.confirmed"}
_FINISH = {
    "tools.finished", "run.awaiting_confirmation", "run.needs_input", "run.paused",
    "run.cancelled", "delivery.ready", "delivery.stale",
}
_ERROR = {"run.failed", "run.interrupted"}
_VISIBLE_PAYLOAD = {"tools", "retrieval_id", "edit_batches", "stages", "rejected", "view", "step"}
_STATE_FIELDS = ("id", "status", "message", "requires_cloud", "mode")
_BINDING_STATES = {"unresolved", "project", "bound", "ambiguous"}
_ARCHIVE_ID = re.compile(r"[a-f0-9]{32}")


def _archive_ids(items):
    return [item for item in items if isinstance(item, str) and _ARCHIVE_ID.fullmatch(item)] if isinstance(items, list) else []


def _frame(event, seq=None):
    event_id = f"id: {seq}\n" if seq is not None else ""
    return f"{event_id}data: {encode(event)}\n\n".encode("utf-8")


def _project_event(event):
    kind = event["type"]
    timestamp = int(event["at"] * 1000)
    run_id = event.get("attempt_id") or event.get("run_id")
    if run_id:
        scope = {"threadId": event["project_id"], "runId": run_id, "timestamp": timestamp}
        if kind in _START:
            yield _frame({"type": "RUN_STARTED", **scope})
        elif kind in _FINISH:
            result = {"status": kind, "message": event["message"], "revision": event["revision"]}
            finished = {"type": "RUN_FINISHED", **scope, "result": result}
            if kind == "run.cancelled":
                finished["outcome"] = {"type": "cancelled"}
            yield _frame(finished)
        elif kind in _ERROR:
            yield _frame({"type": "RUN_ERROR", "timestamp": timestamp, "code": kind,
                          "message": event["message"], "metadata": {"threadId": scope["threadId"], "runId": run_id}})

    # Do not forward conflict proposals, prompts, model reasoning or raw tool arguments.
    public = {key: event[key] for key in ("seq", "type", "message", "project_id", "revision", "shot_id", "run_id")}
    public["payload"] = {k: v for k, v in event["payload"].items() if k in _VISIBLE_PAYLOAD}
    if kind == "target.resolved" and event["payload"].get("state") in _BINDING_STATES:
        public["payload"].update(state=event["payload"]["state"], targets=_archive_ids(event["payload"].get("targets")))
    if archives := _archive_ids(event.get("archive_ids")):
        public["archive_ids"] = archives
    yield _frame({"type": "CUSTOM", "timestamp": timestamp, "name": PROJECT_EVENT, "value": public}, event["seq"])


def project_stream(repo, project_id, generation, batch, public_project):
    sent_state = None
    while True:
        project, page = batch
        for event in page["events"]:
            yield from _project_event(event)
        cursor = page["next_cursor"]
        if not page["has_more"]:
            state = public_project(project)
            delivery = state["delivery"]
            version = (state["event_seq"], delivery["media"]["id"] if delivery else None)
            if version != sent_state:
                if state["run"]:
                    state["run"] = {key: state["run"][key] for key in _STATE_FIELDS if key in state["run"]}
                yield _frame({"type": "STATE_SNAPSHOT", "snapshot": state})
                sent_state = version
            if not repo.wait_for_events(generation, HEARTBEAT_SECONDS):
                yield b": cutliner heartbeat\n\n"
        generation = repo.event_generation()
        batch = repo.event_batch(project_id, cursor, PAGE_SIZE)
