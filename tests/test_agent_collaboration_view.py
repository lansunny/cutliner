import json

from studio_agui import _project_event


def test_stream_binding_projects_only_safe_archive_navigation():
    archive = "b" * 32
    event = {
        "seq": 5, "project_id": "isolated", "revision": 3, "type": "target.resolved",
        "message": "已核对本轮剪辑对象", "at": 1, "shot_id": None, "run_id": "run",
        "payload": {"state": "bound", "targets": [archive, "bad path"], "sources": ["not for the stream"],
                    "values": {"title": "not for the stream"}},
    }
    sent = json.loads(list(_project_event(event))[-1].decode().split("data: ")[1])["value"]
    assert sent["payload"] == {"state": "bound", "targets": [archive]}

    event.update(type="tools.applied", archive_ids=[archive], payload={"tools": ["update_shot"], "draft": {}})
    sent = json.loads(list(_project_event(event))[-1].decode().split("data: ")[1])["value"]
    assert sent["archive_ids"] == [archive]
    assert sent["payload"] == {"tools": ["update_shot"]}
