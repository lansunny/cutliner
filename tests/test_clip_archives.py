from copy import deepcopy

import pytest

from mini_agent.video.collab_edit import Draft, Shot
from studio_clip_archive import archive_id
from studio_edit_basis import collect_values, resolve_targets
from studio_editing import ProjectEditing
from studio_projects import EditProjects, ProjectConflict
from studio_sessions import request_capabilities
from studio_store import StudioStore
from studio_wiki import WikiSummary


@pytest.fixture
def editor(tmp_path):
    store = StudioStore(tmp_path / "project.sqlite")
    store.initialize()
    repo = EditProjects(store)
    return ProjectEditing(repo, lambda key: {"id": key, "role": "source", "duration": 20}, {})


def make_project(editor, name=None):
    draft = Draft(shots=[Shot(id="a", title="红镜"), Shot(id="b", title="蓝镜")]).model_dump(mode="json")
    return editor.repo.for_media("media", draft, {}, name=name, create_key=name)


def save(editor, project, draft=None, **fields):
    fields.setdefault("op", "set_draft")
    if draft is not None:
        fields["draft"] = draft
    editor.command(project["id"], {"expected_revision": project["revision"], "request_id": f"manual-{project['event_seq']}", **fields})
    return editor.repo.get(project["id"])


def placement(key, start, end, *, at=0, track=0):
    return {"id": key, "media_id": "media", "title": "同素材", "track": track, "at": at, "start": start, "end": end}


def test_instances_and_manual_split_undo_use_the_same_ids(editor):
    project = make_project(editor)
    repo, pid = editor.repo, project["id"]
    shot_archive = archive_id(pid, "shot", "a")
    assert repo.archives.search(pid, archive=shot_archive)["archive"]["kind"] == "shot"
    draft = deepcopy(project["draft"])
    draft["shots"][0]["pick"] = {"start": 1, "end": 3}
    draft["sequence"] = {"tracks": 2, "clips": [
        {"id": "a", "shot_id": "a", "track": 0, "at": 0},
        placement("x", 1, 3, at=2), placement("y", 1, 3, at=4, track=1),
    ]}
    picked = save(editor, project, draft)
    items = repo.archives.search(pid)["archives"]
    assert len(items) == 4
    assert [i["object_id"] for i in items if i["id"] == shot_archive] == ["a"]
    x, y = [archive_id(pid, "clip", key) for key in ("x", "y")]
    event = repo.archives.search(pid, archive=shot_archive)["events"][0]
    changes = repo.archives.difference(pid, event["seq"], shot_archive)["changes"]
    assert changes[0]["before"]["source"] == {"media_id": "media"}
    assert changes[0]["after"]["placement"]["track"] == 1
    assert event["actor"] == "manual"
    assert repo.archives.difference(pid, event["seq"], x)["changes"][0]["after"]["source"] == (
        repo.archives.difference(pid, event["seq"], y)["changes"][0]["after"]["source"])
    assert x != y
    replacement = deepcopy(picked["draft"])
    replacement["sequence"]["clips"][2].update(media_id="replacement-source", title="替换素材", track=0)
    picked = save(editor, picked, replacement)
    assert repo.archives.search(pid, archive=y)["archive"]["id"] == y
    swap = repo.archives.search(pid, operation="replace_clip_source")["events"][0]
    assert repo.archives.difference(pid, swap["seq"], y)["changes"][0]["after"]["source"]["media_id"] == "replacement-source"

    draft = deepcopy(picked["draft"])
    draft["sequence"]["clips"][1]["end"] = 2
    draft["sequence"]["clips"].append(placement("tail", 2, 3, at=3))
    split = save(editor, picked, draft, split={"parent": "x", "child": "tail"})
    tail = archive_id(pid, "clip", "tail")
    assert repo.archives.search(pid, archive=tail)["archive"]["parent_id"] == x
    assert repo.archives.search(pid, operation="split_video_clip")["events"][0]["seq"] == split["event_seq"]
    undo = save(editor, split, op="restore_revision", revision=picked["revision"])
    assert repo.archives.search(pid, archive=tail)["archive"]["archived"]
    restored = save(editor, undo, op="restore_revision", revision=split["revision"])
    page = repo.archives.search(pid, archive=tail)
    assert page["archive"]["id"] == tail and page["archive"]["parent_id"] == x and not page["archive"]["archived"]
    assert repo.archives.difference(pid, restored["event_seq"], tail)["changes"][0]["action"] == "restore"
    with pytest.raises(ProjectConflict):
        save(editor, split, draft)
    other = make_project(editor, "other")
    with pytest.raises(KeyError):
        repo.archives.search(other["id"], archive=tail)
    assert not repo.archives.difference(other["id"], restored["event_seq"], tail)["changes"]


def test_schema_upgrade_recovers_archived_ids_from_revisions(editor):
    project = make_project(editor)
    repo, pid = editor.repo, project["id"]
    draft = deepcopy(project["draft"])
    draft["shots"].pop(0)
    updated = save(editor, project, draft)
    with repo.store.connection() as conn:
        conn.execute("DELETE FROM studio_clip_changes")
        conn.execute("DELETE FROM studio_clip_archives")
        conn.execute("DELETE FROM studio_schema WHERE version=6")
        conn.execute("INSERT INTO studio_schema VALUES (5)")
    repo.store.initialize()
    archive = repo.archives.search(pid, archive=archive_id(pid, "shot", "a"))
    assert archive["archive"]["archived"]
    assert repo.get(pid)["revision"] == updated["revision"]


def test_binding_duplicate_current_selection_and_explicit_batch(editor):
    project = make_project(editor)

    def bind(text, selected=None):
        return resolve_targets(project, text, None, {"selected_clip_ids": selected or []}, request_capabilities(text))

    assert [row["object_id"] for row in bind("给红镜和蓝镜改名为片头").targets] == ["a", "b"]
    project["draft"]["shots"][1]["title"] = "红镜"
    assert bind("给红镜改名为片头").state == "ambiguous"
    assert [row["object_id"] for row in bind("给分镜 a 和分镜 b 改名为片头").targets] == ["a", "b"]
    assert bind("检索拍水的镜头").state == "project"
    assert bind("把当前这段改名为片头").state == "ambiguous"
    basis = bind("给分镜 a 裁剪到 0.35–0.95 秒")
    assert collect_values(basis, "给分镜 a 裁剪到 0.35–0.95 秒", {"message_id": "12:user"},
                          request_capabilities("裁剪到 0.35–0.95 秒"))
    assert basis.values["range"] == ["0.35", "0.95"]


def test_wiki_once_with_consent_failure_keeps_previous_page(editor):
    repo, project = editor.repo, make_project(editor)
    pid = project["id"]
    key = archive_id(pid, "shot", "a")

    def finish(turn_id, authorized=True):
        def begin(p):
            p["run"] = {"id": turn_id, "turn_id": turn_id, "turn_hash": turn_id, "status": "running",
                        "prompt": "项目原话", "requires_cloud": authorized}
            return ("run.started", "开始", None, None)
        repo.change(pid, begin)
        repo.change(pid, lambda _: ("target.resolved", "核验", None, None),
                    conversation={"binding": {"state": "bound", "targets": [key]}})
        def done(p):
            p["run"]["status"] = "needs_input"
            return ("tools.finished", "未修改", None, None)
        repo.change(pid, done, conversation={"wiki_eligible": True})

    calls = []
    def success(document):
        calls.append(document)
        return WikiSummary(summary="项目摘要", decisions=["保留原声"], pending=["复核蓝镜"], clips={key: "红镜摘要"})

    finish("authorized")
    assert repo.wiki.refresh(pid, "authorized", success)
    assert not repo.wiki.refresh(pid, "authorized", success)
    old = repo.wiki.read(pid)["index"]
    assert repo.wiki.read(pid, key)["index"]["summary"] == "红镜摘要"
    assert len(calls) == 1
    finish("failed")
    def failure(document):
        calls.append(document)
        raise TimeoutError
    assert not repo.wiki.refresh(pid, "failed", failure)
    assert not repo.wiki.refresh(pid, "failed", success)
    finish("unauthorized", False)
    assert not repo.wiki.refresh(pid, "unauthorized", success)
    assert len(calls) == 2 and repo.wiki.read(pid)["index"] == old
    with pytest.raises(KeyError):
        repo.wiki.read(make_project(editor, "other")["id"], key)
