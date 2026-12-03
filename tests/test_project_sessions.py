import json
import os
from threading import Lock
from types import SimpleNamespace
from uuid import uuid4

import pytest

from studio_agent_state import TOOL_WINDOW_BYTES, ToolWindow, payload_bytes, task_command
from studio_projects import EditProjects, ProjectConflict
from studio_sessions import CONTEXT_BYTES, bounded_context, request_capabilities
from studio_store import SCHEMA, SESSION_SCHEMA, StudioStore, encode, migrate_project_identity


def draft(prompt=""):
    return {"prompt": prompt, "shots": [], "max_seconds": None}


def legacy_fixture(store):
    with store.connection() as conn:
        for sql in SCHEMA:
            conn.execute(sql)
        conn.execute("INSERT INTO studio_schema VALUES (3)")
        old = {"id": "old", "media_id": "media", "revision": 5, "event_seq": 1, "draft": draft("原目标"),
               "run": None, "deliveries": {"5": {"marker": "保留成片"}}, "source_signature": {}}
        store.execute(conn, "INSERT INTO studio_edit_projects VALUES (?,?,?,?,?)",
                      ("old", "media", 5, 1, encode(old)))
        store.execute(conn, "INSERT INTO studio_edit_revisions VALUES (?,?,?)", ("old", 5, encode(old["draft"])))
        store.execute(conn, "INSERT INTO studio_edit_events VALUES (?,?,?)", ("old", 1, encode({"seq": 1})))


def test_v3_migration_keeps_identity(tmp_path):
    store = StudioStore(tmp_path / "v3.sqlite")
    assert_legacy_migration(store)


def assert_legacy_migration(store):
    legacy_fixture(store)
    store.initialize()
    store.initialize()
    repo = EditProjects(store)
    assert repo.for_media("media")["id"] == "old"
    assert repo.revision("old", 5)["prompt"] == "原目标"
    assert repo.events("old", 0)["events"] == [{"seq": 1}]
    assert repo.get("old")["deliveries"]["5"]["marker"] == "保留成片"
    new = repo.for_media("media", draft(), {}, name="另一个项目", goal="对白合集", create_key="create")
    assert new["id"] != "old"
    assert repo.for_media("media", draft(), {}, name="另一个项目", goal="对白合集", create_key="create")["id"] == new["id"]
    assert [row["id"] for row in repo.list_for_media("media")] == ["old", new["id"]]


def test_postgres_v3_migration(tmp_path):
    dsn = os.getenv("CUTLINER_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("requires a PostgreSQL test connection")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    schema = "cutliner_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            store = StudioStore(tmp_path / "unused.sqlite", make_conninfo(dsn, options=f"-csearch_path={schema}"))
            assert_legacy_migration(store)
            repo = EditProjects(store)
            project_id = "old"
            def start(project):
                project["run"] = {"id": "run", "turn_id": "turn", "turn_hash": "hash", "status": "running", "prompt": "查询"}
                return ("run.started", "开始", None, None)
            project = repo.change(project_id, start, conversation={"instruction": "  查询\n"})
            repo.sessions.configure_task(project_id, "run", (5, {}, project["context_revision"]), task_command("新任务：对白"), "")
            def finish(project):
                project["run"]["status"] = "complete"
                return ("tools.finished", "完成", None, None)
            repo.change(project_id, finish, conversation={"model_reply": "  可检索中文原文\n"})
            restored = EditProjects(store)
            assert restored.sessions.task(project_id).goal == "对白"
            match = restored.sessions.search_chat(project_id, ["中文", "原文"], role="assistant")["hits"][0]
            assert restored.sessions.read_message(project_id, match["message_id"])["text"] == "  可检索中文原文\n"
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_full_chat_isolation_search_and_forgotten_legacy(tmp_path):
    store = StudioStore(tmp_path / "sessions.sqlite")
    store.initialize()
    repo = EditProjects(store)
    a = repo.for_media("media", draft(), {})["id"]
    b = repo.for_media("media", draft(), {}, name="B", create_key="b")["id"]
    instruction = "  这个项目以后对白保留原声\n请留存这句原话。  "
    answer = "\n" + "这是很长的回复。"*200 + "\n唯一关键词：花园白花。  "
    def start(p):
        p["run"] = {"id": "run", "turn_id": "turn", "turn_hash": "hash", "status": "running", "prompt": instruction}
        return ("run.started", "开始", None, None)
    repo.change(a, start, conversation={"instruction": instruction})
    repo.change(a, lambda p: ("tools.applied", "已移动", None, {"action": {"clip_id": "clip"}}))
    def finish(p):
        p["run"].update(status="complete")
        return ("tools.finished", "完成剪辑", None, None)
    repo.change(a, finish, conversation={"model_reply": answer})
    repo = EditProjects(store)
    turn = repo.sessions.history(a)["turns"][0]
    assert (turn["instruction"], turn["model_reply"], turn["receipt"]) == (instruction, answer, "完成剪辑")
    assert repo.sessions.history(b)["turns"] == []
    assert repo.sessions.context(a, "对白", None)["last_action"] == {"clip_id": "clip"}
    assert repo.sessions.context(b, "对白", None) == {"recent": [], "last_action": None}
    assert repo.sessions.memory(a) == []
    assert not repo.sessions.search_chat(b, ["花园", "白花"])["hits"]
    hit = repo.sessions.search_chat(a, ["花园", "白花"], role="assistant")["hits"][0]
    assert hit["role"] == "assistant" and "花园白花" in hit["excerpt"]
    first = repo.sessions.read_message(a, hit["message_id"])
    second = repo.sessions.read_message(a, hit["message_id"], first["next_offset"])
    assert first["text"] + second["text"] == answer
    with pytest.raises(KeyError):
        repo.sessions.read_message(b, hit["message_id"])
    def seed_legacy(conn, project):
        repo.sessions._save_memory(conn, project, {"label": "对白", "value": "对白保留原声"}, turn["seq"])
        return ("memory.changed", "保留旧数据", None, None)
    repo.change(a, None, transaction=seed_legacy)
    item = repo.sessions.memory(a)[0]
    repo.sessions.manage_memory(a, {"op": "forget", "id": item["id"]})
    assert "保留原声" not in encode(repo.sessions.context(a, "对白", None))
    assert not repo.sessions.search_chat(a, ["花园白花"])["hits"]
    assert repo.sessions.history(a)["turns"][0]["instruction"] == instruction


def test_v4_upgrade_does_not_recreate_project_table(tmp_path):
    store = StudioStore(tmp_path / "v4.sqlite")
    legacy_fixture(store)
    with store.connection() as conn:
        migrate_project_identity(conn, "sqlite")
        for sql in SESSION_SCHEMA:
            conn.execute(sql)
        conn.execute("INSERT INTO studio_schema VALUES (4)")
        conn.execute("INSERT INTO studio_chat_turns VALUES ('old',2,'legacy',?)",
                     (encode({"id": "legacy", "seq": 2, "instruction": "旧用户原话", "reply": "旧回执"}),))
    store.initialize()
    repo = EditProjects(store)
    turn = repo.sessions.history("old")["turns"][0]
    assert turn["receipt"] == "旧回执" and not turn.get("model_reply")
    assert not repo.sessions.search_chat("old", ["旧回执"], role="assistant")["hits"]
    assert repo.sessions.search_chat("old", ["旧用户原话"], role="user")["hits"]


def test_task_state_replacement_receipts_and_restart(tmp_path):
    store = StudioStore(tmp_path / "tasks.sqlite")
    store.initialize()
    repo = EditProjects(store)
    project_id = repo.for_media("media", draft("项目目标"), {})["id"]
    def start(p):
        p.update(run={"id": "run", "status": "running"}, last_query_run="old-run", session_last_action={"clip_id": "old"})
        return ("run.started", "开始", None, None)
    repo.change(project_id, start)
    def edit(text, repo=repo):
        p = repo.get(project_id)
        return repo.sessions.configure_task(project_id, "run", (p["revision"], p.get("checks", {}), p["context_revision"]),
                                            task_command(text), text)[1]
    original = edit("新任务：园中聚餐")
    assert original.goal == "园中聚餐"
    assert repo.get(project_id)["last_query_run"] is None
    edit("任务约束：对白=保留原声")
    limited = edit("放宽到45秒，其他不变")
    assert limited.id == original.id and limited.constraints.model_dump() == {
        "max_seconds": 45, "notes": {"对白": "保留原声"}}
    repo.change(project_id, lambda p: ("tools.applied", "移动成功", None, {"action": {"clip_id": "x"}}))
    restored = EditProjects(store).sessions.task(project_id)
    assert restored.last_action == {"clip_id": "x"} and restored.receipts[-1]["type"] == "tools.applied"
    replaced = edit("目标改成：花园谈话")
    assert replaced.id == original.id and replaced.last_action is None and not replaced.receipts
    assert replaced.constraints.max_seconds == 45
    assert repo.get(project_id)["goal"] == "项目目标"
    fresh = edit("新任务：对白合集")
    assert fresh.id != original.id and fresh.constraints.max_seconds is None
    with pytest.raises(ProjectConflict):
        repo.sessions.configure_task(project_id, "run", (1, {}, 0), task_command("目标改为过期"), "")


def test_task_runtime_limit_rejects_timeline_commit(tmp_path):
    store = StudioStore(tmp_path / "task_limit.sqlite")
    store.initialize()
    repo = EditProjects(store)
    project_id = repo.for_media("media", draft(), {})["id"]
    def start(p):
        p["run"] = {"id": "run", "status": "running"}
        return ("run.started", "开始", None, None)
    repo.change(project_id, start)
    repo.sessions.configure_task(project_id, "run", (1, {}, 0), task_command("时长上限设为1秒"), "")
    def edit(p):
        p["draft"]["sequence"] = {"tracks": 1, "clips": [
            {"id": "x", "media_id": "media", "title": "素材", "track": 0, "at": 0, "start": 0, "end": 2}]}
        return ("tools.applied", "插入片段", None, None)
    with pytest.raises(ValueError, match="1 秒总时长上限"):
        repo.change(project_id, edit)
    assert repo.get(project_id)["draft"].get("sequence") is None


def test_tool_window_prunes_underlying_results_and_pairs():
    window = ToolWindow()
    def emit(name, key, revision, data, rejected=False):
        turn = {"role": "assistant", "tool_calls": [
            {"id": key, "function": {"name": name, "arguments": encode({"id": key})}}]}
        window.append(turn, [key], [data], revision, rejected=rejected)
    emit("read_timeline", "stale", 1, {"draft": "旧内容"})
    emit("move", "failed", 1, {"error": "失败"}, rejected=True)
    emit("write", "active", 2, {"message": "成功", "huge": "数据"*15000})
    assert [g.messages[0]["tool_calls"][0]["id"] for g in window.exchanges] == ["active"]
    assert "huge" not in encode(window.messages())
    for i in range(7):
        emit("read", str(i), 2, {"data": "文"*600})
    assert len(window.exchanges) <= 4 and payload_bytes(window.messages()) <= TOOL_WINDOW_BYTES
    assert all(g.messages[0]["tool_calls"][0]["id"] == g.messages[1]["tool_call_id"] for g in window.exchanges)
    window = ToolWindow()
    window.append({"role": "assistant", "tool_calls": [
        {"id": "timeline", "function": {"name": "read_timeline", "arguments": "{}"}},
        {"id": "chat", "function": {"name": "read_project_message", "arguments": "{}"}}]},
        ["timeline", "chat"], [{"draft": "过期草稿"}, {"text": "对话原文"}], 1)
    emit("write", "apply", 2, {"ok": True})
    assert "过期草稿" not in encode(window.messages()) and "对话原文" in encode(window.messages())
    assert json.loads(window.messages()[1]["content"])["invalidated"]


def test_budget_preserves_current_and_tool_pairs():
    user = {"instruction": "把刚才那段尾部剪掉半秒", "initial": {"shots": [{"target": "日"*380} for _ in range(48)]},
            "project_brief": {"goal": "保留原声"}, "session": {"recent": ["里"*1200]*6, "memory": ["原声"]}}
    history = [{"role": "system", "content": "System"}, {"role": "user", "content": encode(user)},
               {"role": "assistant", "tool_calls": [{"id": "tool"}]},
               {"role": "tool", "tool_call_id": "tool", "content": encode({"revision": 5, "huge": "数"*16000})}]
    result = bounded_context(history, [])
    assert len(encode({"messages": result, "tools": []}).encode("utf-8")) <= CONTEXT_BYTES
    assert json.loads(result[1]["content"])["instruction"] == user["instruction"]
    assert json.loads(result[1]["content"])["project_brief"]["goal"] == "保留原声"
    assert result[-2]["tool_calls"][0]["id"] == result[-1]["tool_call_id"]
    assert json.loads(result[-1]["content"])["receipt"]["revision"] == 5


def test_restrictive_instruction_overrides_edit_verbs():
    assert request_capabilities("搜索之前的白花答复") == set()
    assert request_capabilities("只找片，不要选片或裁剪，也不要导出") == {"search_shot", "search_project"}
    assert request_capabilities("关于这个项目，怎么删除视频？") == set()
    assert request_capabilities("帮我解释一下怎么移动镜头") == set()
    assert request_capabilities("帮我找「这句话里说删除片段」") == {"search_shot", "search_project"}
    assert request_capabilities("这个项目以后导出前必须保留对白") == set()
    assert request_capabilities("把刚才那段尾部剪掉半秒") == {
        "trim_clip_relative", "trim_video_clip", "trim_shot", "select_range"}


def test_candidate_history_does_not_mix_goals(tmp_path):
    from studio_tool_gateway import EditingToolGateway

    store = StudioStore(tmp_path / "candidates.sqlite")
    store.initialize()
    repo = EditProjects(store)
    a = repo.for_media("media", draft(), {})["id"]
    b = repo.for_media("media", draft(), {}, name="另一个项目", create_key="b")["id"]
    runs = {label: {"id": label, "media_id": "media", "project_id": owner, "request": label, "candidates": []}
            for label, owner in (("legacy", None), ("project-A", a), ("project-B", b))}
    media = {"id": "media", "role": "source"}
    def history(project_id):
        gateway = EditingToolGateway(editing=SimpleNamespace(repo=repo, runs=runs), project_id=project_id,
            workflow_id="run", source_media=media, metadata=None, search=None, directory=tmp_path,
            notify=lambda _: None, cloud=False, instruction="", media_index={"media": media}, lock=Lock(),
            describe_media=None, media_preferences=None)
        return {item["run_id"] for item in gateway.history(SimpleNamespace(media_id=None))["runs"]}
    assert history(a) == {"legacy", "project-A"}
    assert history(b) == {"project-B"}


def test_interrupted_turn_is_persisted_without_replay(tmp_path):
    store = StudioStore(tmp_path / "interrupted.sqlite")
    store.initialize()
    repo = EditProjects(store)
    project_id = repo.for_media("media", draft(), {})["id"]
    def start(project):
        project["run"] = {"id": "run", "turn_id": "turn", "turn_hash": "hash", "status": "running", "prompt": "移动片段"}
        return ("run.started", "开始", None, None)
    repo.change(project_id, start)
    EditProjects(store).recover()
    restored = EditProjects(store)
    assert restored.get(project_id)["revision"] == 1
    assert [turn["status"] for turn in restored.sessions.history(project_id)["turns"]] == ["interrupted"]
