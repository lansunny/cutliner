"""Offline HTTP acceptance for Microsoft's full edit graph, intervention and delivery."""

import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from check_storyboard import fixture, output_order
from check_studio_catalog import call, stop

SWAP_AND_RENAME = "调换第一个镜头和第二个镜头，并把第一个镜头改名为蓝色镜头"
WAIT_AND_RENAME = "等待后把第一个镜头改名为过期标题"


def fixture_server():
    import studio_server as server
    from mini_agent.video import collab_edit, edit_tools
    from mini_agent.video.schemas import VideoTaskSpec
    from mini_agent.video.storyboard import StoryboardPlan
    from studio_wiki import ProjectWiki, WikiSummary

    async def plan(_):
        return StoryboardPlan.model_validate({"shots": [
            {"title": "蓝色", "target": "blue frames", "visual_query_en": "blue frames"},
            {"title": "对白", "target": "keep the blue envelope", "visual_query_en": "the dialogue"},
        ]})

    actual_retrieve = server.retrieve_task
    actual_render = server.render_confirmed
    async def retrieve(meta, task, route, options, on_progress):
        if route == "visual":
            run = next(r for r in server.RUNS.values() if r["id"].endswith("_fixture"))
            return {"run": {**run, "candidates": [run["candidates"][1]]}}
        return await actual_retrieve(meta, task, route, {}, on_progress)

    async def parse(shot, meta, cloud, feedback=False):
        if shot["title"] == "对白":
            return VideoTaskSpec(query=shot["target"], audio_condition_type="spoken_content"), "dialogue"
        return VideoTaskSpec(query=shot["target"], visual_query_en="blue frames"), "visual"

    async def inspect(task, candidate, meta, directory, cloud, notify, *, refine=True):
        if task.audio_condition_type == "none":
            probe = server.DATA / "visual-stage"
            probe.touch()
            for _ in range(160):
                if (server.DATA / "release-stage").exists():
                    break
                await asyncio.sleep(.05)
        flag = server.DATA / "review-outcome"
        outcome = flag.read_text(encoding="utf-8").strip() if flag.exists() else "pass"
        if outcome == "blocked":
            return collab_edit.ShotInspection("blocked", "视觉服务本次没有返回可用证据")
        if outcome.startswith("shifted_"):
            candidate = candidate.model_copy(update={"start_seconds": candidate.start_seconds + .1})
            outcome = outcome.removeprefix("shifted_")
        return collab_edit.ShotInspection(outcome, "本地测试桩验证", candidate)

    async def render(source, picks, output, emit, audio_required):
        if (server.DATA / "hold-render").exists():
            (server.DATA / "render-stage").touch()
            for _ in range(160):
                if (server.DATA / "release-render").exists():
                    break
                await asyncio.sleep(.05)
        return await actual_render(source, picks, output, emit, audio_required)

    async def tools(messages, specs):
        envelope = json.loads(messages[1]["content"])
        instruction = envelope["instruction"]
        prior_calls = sum(message["role"] == "tool" for message in messages)
        allowed = {spec["function"]["name"] for spec in specs}
        first, second = ([s["id"] for s in envelope["initial"]["shots"]] + [None, None])[:2]
        if instruction == "生成初剪" and prior_calls < 2:
            assert ("fill_timeline" in allowed) == bool(prior_calls), allowed
            calls = [("plan_timeline", {"prompt": "先蓝色镜头，再对白"})] if not prior_calls else [("fill_timeline", {})]
        elif instruction == "越过计划补齐":
            assert "fill_timeline" not in allowed
            calls = [("fill_timeline", {})]
        elif instruction == "精调空镜头" and not prior_calls:
            assert "refine_shot" not in allowed
            calls = [("refine_shot", {"shot_id": first})]
        elif instruction == "导出后继续写入":
            if prior_calls:
                (server.DATA / "approval-back-edge").touch()
            calls = [("remove_shot", {"shot_id": first})] if prior_calls else [("prepare_export", {})]
        elif instruction == "导出与写入混合" and not prior_calls:
            calls = [("remove_shot", {"shot_id": first}), ("prepare_export", {})]
        elif instruction == "用完模型轮次":
            calls = [("read_timeline", {})]
        elif instruction == "重复检索当前镜头":
            calls = [("search_shot", {"shot_id": envelope["focused_shot_id"]})]
        elif instruction in {"仅复核当前镜头", "重新精调当前镜头"}:
            if prior_calls:
                return SimpleNamespace(content=None, tool_calls=[])
            name = "review_shot" if instruction == "仅复核当前镜头" else "refine_shot"
            calls = [(name, {"shot_id": envelope["focused_shot_id"]})]
        elif instruction == "查询项目和候选":
            if prior_calls:
                media, history, candidates = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
                assert media["total"] and media["media"][0]["id"]
                assert any(run["run_id"] == candidates["run_id"] for run in history["runs"])
                assert candidates["candidates"] and all(row["start"] < row["end"] for row in candidates["candidates"])
                return SimpleNamespace(content=None, tool_calls=[])
            calls = [("list_media", {}), ("list_media_runs", {}),
                     ("list_candidates", {"shot_id": envelope["focused_shot_id"]})]
        elif instruction == "新增轨道，把选中片段移动到新轨并裁剪，然后预览；把对应素材改名并移出素材库":
            existing = envelope["workspace"]["selected_clip_ids"][0]
            clip = next(c for c in envelope["initial"]["sequence"]["clips"] if c["id"] == existing)
            if prior_calls == 0:
                calls = [("add_video_track", {}), ("move_video_clip", {"clip_id": existing, "track": 3, "at": .48}),
                         ("trim_video_clip", {"clip_id": existing, "start": .24, "end": 1.04})]
            elif prior_calls == 3:
                calls = [("set_workspace_view", {"monitor": "sequence", "clip_ids": [existing], "position": .2,
                          "panel": "candidates", "muted": False, "timeline_zoom": 1.5})]
            elif prior_calls == 4:
                calls = [("update_media", {"media_id": clip["media_id"], "name": "测试上轨新名称", "hidden": True})]
            else:
                return SimpleNamespace(content=None, tool_calls=[])
        elif instruction == "拒绝半批错误轨道操作" and not prior_calls:
            calls = [("add_video_track", {}), ("move_video_clip", {"clip_id": "unknown", "track": 2})]
        elif instruction == "不能猜路径" and not prior_calls:
            calls = [("import_media_path", {"path": str(server.DATA / "overlay.mp4")})]
        elif instruction == "预览第一个检索候选" and not prior_calls:
            run = next(r for r in server.RUNS.values() if r["id"].endswith("_fixture"))
            calls = [("set_workspace_view", {"candidate_run_id": run["id"], "candidate_id": run["candidates"][0]["candidate_id"]})]
        elif instruction == "只找片：蓝色画面，不要选片或修改时间线" and prior_calls < 2:
            assert "search_project" in allowed and "remove_video_clip" not in allowed
            calls = [("remove_video_clip", {"clip_id": "forbidden"})] if not prior_calls else [
                ("search_project", {"query": "蓝色画面"})]
        elif instruction.startswith("把第一个片段移动") and not prior_calls:
            direct = envelope["initial"]["sequence"]["clips"][0]["id"]
            if instruction.endswith("后等待"):
                (server.DATA / "session-tool-stage").touch()
                for _ in range(120):
                    if (server.DATA / "release-session-tool").exists():
                        break
                    await asyncio.sleep(.05)
            calls = [("move_video_clip", {"clip_id": direct, "at": .32})]
        elif instruction == "把刚才那段尾部剪掉0.1秒" and not prior_calls:
            anchor = envelope["resolved_reference"]
            assert anchor and not envelope["workspace"]["selected_clip_ids"]
            calls = [("trim_clip_relative", {"clip_id": anchor["clip_id"], "edge": "end", "delta_seconds": -.1})]
        elif instruction == "把刚才那段尾部剪掉0.1秒":
            return SimpleNamespace(content="  已处理该片段。\n", tool_calls=[])
        elif instruction.startswith(("复核选中片段", "精调选中片段")) and not prior_calls:
            name = "review_sequence_clip" if instruction.startswith("复核") else "refine_sequence_clip"
            calls = [(name, {"clip_id": envelope["workspace"]["selected_clip_ids"][0], "target": "蓝色画面"})]
        elif instruction == "这个项目的目标是什么？":
            return SimpleNamespace(content=envelope["project_brief"]["goal"], tool_calls=[])
        elif instruction == "查阅归档哨兵":
            return SimpleNamespace(content="\n" + "很长的备忘录。"*210 + "\n花园白花原文。  ", tool_calls=[])
        elif instruction == "搜索之前的白花答复":
            if not prior_calls:
                calls = [("search_project_chat", {"keywords": ["花园", "白花"], "role": "assistant"})]
            elif prior_calls == 1:
                hit = json.loads(messages[-1]["content"])["hits"][0]
                assert "花园白花原文" in hit["excerpt"]
                calls = [("read_project_message", {"message_id": hit["message_id"], "offset": hit["offset"]})]
            else:
                assert json.loads(messages[-1]["content"])["text"].endswith("花园白花原文。  ")
                return SimpleNamespace(content="已从数据库读回原文。", tool_calls=[])
        elif instruction == "当前任务目标是什么？":
            return SimpleNamespace(content=envelope["task_state"]["goal"], tool_calls=[])
        elif prior_calls:
            return SimpleNamespace(content=None, tool_calls=[])
        elif instruction == SWAP_AND_RENAME:
            calls = [("reorder_shots", {"shot_ids": [second, first]}),
                     ("update_shot", {"shot_id": first, "changes": {"title": "蓝色镜头"}})]
        elif instruction == "错误批次":
            calls = [("update_shot", {"shot_id": first, "changes": {"title": "不会写入"}}),
                     ("trim_shot", {"shot_id": first, "start": "1.0", "end": 2})]
        elif instruction == "试图移动锁定镜头":
            calls = [("move_shot", {"shot_id": second, "before_id": first})]
        elif instruction == "检索当前镜头":
            calls = [("search_shot", {"shot_id": envelope["focused_shot_id"]})]
        elif instruction == WAIT_AND_RENAME:
            (server.DATA / "tool-stage").touch()
            for _ in range(120):
                if (server.DATA / "release-tool").exists():
                    break
                await asyncio.sleep(.05)
            calls = [("update_shot", {"shot_id": first, "changes": {"title": "过期标题"}})]
        elif instruction == "提出导出":
            calls = [("prepare_export", {})]
        elif instruction in ("重新规划全部", "确认重建：重新规划全部"):
            assert ("plan_timeline" in allowed) == instruction.startswith("确认重建")
            calls = [("plan_timeline", {"prompt": "先蓝色镜头，再对白"})]
        else:
            calls = [("export_project", {})]
        return SimpleNamespace(content=None, tool_calls=[
            SimpleNamespace(id=f"t{i}", type="function", function=SimpleNamespace(name=name, arguments=json.dumps(params)))
            for i, (name, params) in enumerate(calls)])

    collab_edit.plan_storyboard = plan
    collab_edit.parse_shot = parse
    collab_edit.inspect_pick = inspect
    server.retrieve_task = retrieve
    server.render_confirmed = render
    edit_tools.ask_for_tools = tools
    def wiki_fixture(self, project_id, turn_id, *, authorized):
        if authorized and turn_id:
            self.refresh(project_id, turn_id, lambda doc: WikiSummary(
                summary="合成 Wiki 摘要", decisions=[], pending=[], clips={key: title for key, title in doc["clips"].items()}))
    ProjectWiki.schedule = wiki_fixture
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    server.main()


def until(fn, timeout=16):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := fn():
            return result
        time.sleep(.08)
    raise AssertionError("等待任务超时")


def exercise(root, dsn="", engine="sqlite", browser=False):
    fixture(root)
    (root / "storyboard-fixture.srt").write_text(
        "1\n00:00:00,350 --> 00:00:00,900\nPlease keep the blue envelope.\n", encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = {**os.environ, "CUTLINER_DATABASE_URL": dsn or " ", "PYTHONIOENCODING": "utf-8"}
    def start_server():
        log = root / "server.log"
        with log.open("ab") as stream:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve", "--port", str(port),
                                      "--data-dir", str(root)], env=env, stdout=stream, stderr=stream)
        try:
            def healthy():
                if child.poll() is not None:
                    raise AssertionError(log.read_text(encoding="utf-8", errors="replace"))
                try:
                    return call(port, "/api/health", timeout=1)[1]["database"] == engine
                except OSError:
                    return False
            until(healthy)
        except BaseException:
            stop(child)
            raise
        return child

    child = start_server()
    try:
        _, data = call(port, "/api/bootstrap")
        token, media = data["token"], data["media"][0]["id"]
        def fetch(path):
            status, value = call(port, path, token=token)
            assert status == 200, (status, path)
            return value
        def submit(path, body, expected):
            status, value = call(port, path, body, token)
            assert status == expected, (status, path, (root / "server.log").read_text(encoding="utf-8", errors="replace"))
            return value

        old = submit("/api/auto-edit", {"media_id": media, "query": "先蓝色镜头，再对白", "allow_cloud": True}, 202)
        project_path = "/api/edit-projects/" + old["project"]["id"]
        def snap():
            return fetch(project_path)
        def job_finished(key):
            state = fetch(f"/api/jobs/{key}")
            if state["status"] in ("running", "cancelling"):
                return None
            assert state["status"] == "complete", state
            return state
        until(lambda: (root / "visual-stage").exists())
        early = snap()
        first, second = early["draft"]["shots"]
        first["locked"] = True
        first["pick"] = {"run_id": None, "candidate_id": None, "start": 2.4, "end": 3.4}
        command = {"op": "set_draft", "draft": early["draft"],
                   "expected_revision": early["revision"], "request_id": "user-change"}
        changed = submit(project_path + "/commands", command, 200)
        replay = submit(project_path + "/commands", command, 200)
        assert replay["revision"] == changed["revision"]
        submit(project_path + "/commands", {**command, "expected_revision": changed["revision"]}, 409)
        events = fetch(project_path + f"/events?after={early['event_seq']}")["events"]
        assert [event["type"] for event in events].count("user.set_draft") == 1
        submit(project_path + "/commands", {"op": "set_draft", "draft": early["draft"],
               "expected_revision": early["revision"], "request_id": "stale-tab"}, 409)
        submit(project_path + "/commands", {"op": "verify_manual", "shot_id": first["id"], "confirmed": True,
               "expected_revision": changed["revision"], "request_id": "manual-review"}, 200)
        (root / "release-stage").touch()
        until(lambda: job_finished(old["job_id"]))
        draft = snap()
        assert not draft["issues"] and draft["run"]["status"] == "awaiting_confirmation", draft
        assert draft["draft"]["shots"][0]["pick"]["start"] == 2.4
        assert draft["checks"] == {first["id"]: "manual", second["id"]: "agent"}, draft["checks"]
        assert draft["delivery"] is None and not (root / "project_outputs").exists()
        submit(project_path + "/confirm-export", {"expected_revision": draft["revision"]}, 400)
        submit(project_path + "/confirm-export", {"expected_revision": early["revision"], "confirmed": True}, 409)
        approval = {"expected_revision": draft["revision"], "confirmed": True}
        job = submit(project_path + "/confirm-export", approval, 202)
        duplicate = submit(project_path + "/confirm-export", approval, 202)
        assert "job_id" not in duplicate
        until(lambda: job_finished(job["job_id"]))
        delivered = snap()
        assert delivered["delivery"]["review_status"] == "manual_included", delivered
        output_order(Path(delivered["delivery"]["media"]["path"]))
        all_events = fetch(project_path + "/events")["events"]
        assert "proposal.conflict" in [e["type"] for e in all_events]
        assert [e["seq"] for e in all_events] == list(range(1, len(all_events) + 1))
        assert fetch(project_path + "/events?after=2&limit=1")["events"] == all_events[2:3]
        assert "job_id" not in submit(project_path + "/confirm-export", approval, 202)
    finally:
        stop(child)

    child = start_server()
    try:
        _, data = call(port, "/api/bootstrap")
        token = data["token"]
        assert fetch(project_path + "/events")["events"] == all_events
        assert snap()["delivery"] == delivered["delivery"]
        if browser:
            from playwright.sync_api import expect, sync_playwright
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(channel="msedge", headless=True, args=["--enable-unsafe-swiftshader"])
                page = chrome.new_page(viewport={"width": 1051, "height": 761}, reduced_motion="reduce")
                commands = []
                page.on("request", lambda req: commands.append(req.post_data_json) if req.method == "POST" and req.url.endswith("/commands") else None)
                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                expect(page.locator(".storyboard-node")).to_have_count(2)
                ruler = page.get_by_role("region", name="片段时间条")
                entry = ruler.get_by_role("slider", name="入点", exact=True)
                exit_point = ruler.get_by_role("slider", name="出点", exact=True)
                expect(entry).to_be_disabled()
                expect(ruler.locator("input")).to_have_count(0)
                expect(page.get_by_role("textbox", name="剪辑指令")).to_have_count(1)
                expect(page.get_by_role("button", name="手动精调", exact=True)).to_have_count(0)
                expect(page.locator(".storyboard-footer").get_by_role("link", name="下载")).to_be_visible()
                ruler.get_by_role("button", name="解锁当前镜头").click()
                until(lambda: not snap()["draft"]["shots"][0]["locked"])
                original_pick = snap()["draft"]["shots"][0]["pick"]
                bar = ruler.locator(".cut-ruler")
                box = bar.bounding_box()
                assert box and box["width"] > 160
                num_commands = len(commands)
                page.mouse.click(box["x"] + box["width"] * .25, box["y"] + 13)
                expect(page.locator(".viewer-tabs").get_by_role("button", name="原片")).to_have_attribute("aria-pressed", "true")
                expect(page.locator(".cut-ruler-playhead")).to_be_visible()
                assert len(commands) == num_commands

                def drag(handle, distance, before):
                    grip = handle.bounding_box()
                    box = bar.bounding_box()
                    assert grip and box
                    x, y = grip["x"] + grip["width"] / 2, grip["y"] + grip["height"] / 2
                    num_before = len(commands)
                    page.mouse.move(x, y)
                    page.mouse.down()
                    page.mouse.move(x + box["width"] * distance, y, steps=8)
                    assert len(commands) == num_before and snap()["draft"]["shots"][0]["pick"] == before
                    pending_boundary = float(handle.get_attribute("aria-valuenow"))
                    page.mouse.up()
                    return pending_boundary

                start = drag(entry, .055, original_pick)
                assert start > original_pick["start"]
                modified = until(lambda: (value if abs(value["start"] - start) < 1e-6 else None)
                                 if (value := snap()["draft"]["shots"][0]["pick"]) else None)
                end = drag(exit_point, -.055, modified)
                assert end < original_pick["end"]
                until(lambda: abs(snap()["draft"]["shots"][0]["pick"]["end"] - end) < 1e-6)
                page.wait_for_function("end => Math.abs(document.querySelector('.preview-stage video')?.currentTime - end) < .08", arg=end)
                assert len(commands) == num_commands + 2
                expect(page.locator(".storyboard-footer").get_by_role("link", name="下载")).to_have_count(0)
                expect(page.get_by_role("button", name="确认导出", exact=True)).to_be_disabled()
                page.reload(wait_until="domcontentloaded")
                expect(entry).to_have_attribute("aria-valuetext", f"00:00:{start:06.3f}")
                expect(exit_point).to_have_attribute("aria-valuetext", f"00:00:{end:06.3f}")
                expect(page.get_by_role("region", name="剪辑流程")).to_be_visible()
                video_area = page.get_by_role("region", name="视频预览").bounding_box()
                board_area = page.get_by_role("region", name="剪辑流程").bounding_box()
                sequence_area = page.get_by_role("region", name="成片时间线").bounding_box()
                candidate_area = page.locator(".candidate-dock").bounding_box()
                chat_area = page.get_by_role("region", name="剪辑对话").bounding_box()
                assert all((video_area, board_area, sequence_area, candidate_area, chat_area))
                assert board_area["x"] + board_area["width"] <= video_area["x"]
                assert video_area["y"] + video_area["height"] <= sequence_area["y"]
                assert video_area["x"] + video_area["width"] <= candidate_area["x"]
                assert candidate_area["y"] + candidate_area["height"] <= chat_area["y"]
                disclosure = page.get_by_role("button", name="候选片段", exact=False).filter(has=page.locator("small"))
                disclosure.click()
                expect(page.locator("#drawer-candidates")).to_be_hidden()
                expect(page.get_by_role("textbox", name="剪辑指令")).to_be_visible()
                disclosure.click()
                expect(page.locator("#drawer-candidates")).to_be_visible()
                page.get_by_role("button", name="时间线片段：对白").click()
                expect(page.locator('[data-video-track="1"]').get_by_role("button", name="时间线片段：对白")).to_have_count(1)
                scope = page.get_by_role("button", name="限定当前选择")
                expect(scope).to_have_text("对白")
                expect(scope).to_have_attribute("aria-pressed", "true")
                def observe_scope(route):
                    route.fulfill(status=400, json={"error": "评测：仅核对本次请求的选择范围"})
                def accept_scope_dialog(dialog):
                    dialog.accept()
                pattern = "**/api/edit-projects/*/runs"
                page.route(pattern, observe_scope)
                page.on("dialog", accept_scope_dialog)
                def scope_request():
                    page.get_by_label("剪辑指令").fill("查看时间线")
                    with page.expect_request(lambda request: request.url.endswith("/runs") and request.method == "POST") as sent:
                        page.get_by_role("button", name="发送", exact=True).click()
                    return sent.value.post_data_json
                targeted = scope_request()
                assert targeted["focused_clips"] and targeted["shot_id"] == targeted["focused_clips"][0]
                scope.click()
                expect(scope).to_have_text("整条序列")
                expect(scope).to_have_attribute("aria-pressed", "false")
                unscoped = scope_request()
                assert not unscoped["focused_clips"] and unscoped.get("shot_id") is None
                page.unroute(pattern, observe_scope)
                page.remove_listener("dialog", accept_scope_dialog)
                page.get_by_label("剪辑指令").fill("")
                page.get_by_role("button", name="原片精调").click()
                expect(ruler.get_by_role("slider", name="原片全长定位")).to_be_enabled()
                expect(ruler.locator(".cut-ruler-filmstrip img")).to_have_count(5)
                page.get_by_role("button", name="自动整理流程图").click()
                canvas = page.locator(".storyboard-canvas")
                tile = canvas.locator(".storyboard-node").first
                tile_x = tile.evaluate("node => parseFloat(node.style.left)")
                vbox, nbox = canvas.bounding_box(), tile.bounding_box()
                x, y = nbox["x"] + nbox["width"] / 2, nbox["y"] + nbox["height"] / 2
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(vbox["x"] + vbox["width"] - 22, y + 40, steps=12)
                page.wait_for_function("document.querySelector('.storyboard-canvas').scrollLeft > 25")
                page.mouse.up()
                assert tile.evaluate("node => parseFloat(node.style.left)") > tile_x + 75
                page.get_by_role("button", name="自动整理流程图").click()
                expect(tile).to_be_visible()
                for width in (1440, 880, 800, 630, 390, 320):
                    page.set_viewport_size({"width": width, "height": 800})
                    assert page.evaluate("document.documentElement.scrollWidth") <= width, width
                expect(ruler).to_be_visible()
                expect(page.get_by_role("textbox", name="剪辑指令")).to_be_visible()
                chrome.close()
            after_browser = snap()
            after_browser["draft"]["shots"][0]["locked"] = True
            submit(project_path + "/commands", {"op": "set_draft", "draft": after_browser["draft"],
                   "expected_revision": after_browser["revision"], "request_id": "relock-after-browser"}, 200)

        # A confirmed file may finish late, but only the exact approved revision can be delivered.
        current = snap()
        revised = current["draft"]
        revised["shots"][0]["pick"]["start"] = 2.55
        newer = submit(project_path + "/commands", {"op": "set_draft", "draft": revised, "request_id": "revise-again",
                       "expected_revision": current["revision"]}, 200)
        submit(project_path + "/commands", {"op": "verify_manual", "shot_id": first["id"], "confirmed": True,
               "expected_revision": newer["revision"], "request_id": "review-again"}, 200)
        (root / "hold-render").touch()
        late = submit(project_path + "/confirm-export", {"expected_revision": newer["revision"], "confirmed": True,
                      "request_id": "export-late"}, 202)
        until(lambda: (root / "render-stage").exists())
        changed = snap()
        changed["draft"]["shots"][0]["pick"]["end"] = 3.35
        submit(project_path + "/commands", {"op": "set_draft", "draft": changed["draft"],
               "expected_revision": changed["revision"], "request_id": "edit-during-render"}, 200)
        (root / "release-render").touch()
        until(lambda: job_finished(late["job_id"]))
        assert snap()["delivery"] is None and snap()["checks"][first["id"]] == "pending"
        assert any(e["type"] == "delivery.stale" for e in fetch(project_path + "/events")["events"])

        def block_visual():
            (root / "visual-stage").unlink(missing_ok=True)
            (root / "release-stage").unlink(missing_ok=True)
            return submit(project_path + "/runs", {"mode": "review", "shot_id": first["id"],
                          "expected_revision": snap()["revision"], "allow_cloud": True}, 202)
        waiting = block_visual()
        until(lambda: (root / "visual-stage").exists())
        control = {"run_id": waiting["project"]["run"]["id"], "expected_revision": snap()["revision"]}
        submit(project_path + "/control", {**control, "action": "pause"}, 200)
        (root / "release-stage").touch()
        until(lambda: job_finished(waiting["job_id"]))
        assert snap()["run"]["status"] == "paused"
        submit(project_path + "/control", {**control, "action": "resume"}, 400)
        resumed = submit(project_path + "/control", {**control, "action": "resume", "allow_cloud": True}, 200)
        until(lambda: job_finished(resumed["job_id"]))
        assert snap()["checks"][first["id"]] == "agent"

        cancelling = block_visual()
        until(lambda: (root / "visual-stage").exists())
        submit(project_path + "/control", {"run_id": cancelling["project"]["run"]["id"], "action": "cancel"}, 200)
        until(lambda: snap()["run"]["status"] == "cancelled")
        until(lambda: fetch(f"/api/jobs/{cancelling['job_id']}")["status"] == "cancelled")

        tools = fetch("/api/agent/edit-tools")["tools"]
        assert "reorder_shots" in {tool["function"]["name"] for tool in tools}
        assert all(tool["function"]["parameters"]["additionalProperties"] is False
                   and tool["function"]["name"] != "export_project" for tool in tools)
        def instruction(text, focus=None, wait=True):
            job = submit(project_path + "/runs", {"mode": "tools", "query": text, "shot_id": focus,
                         "expected_revision": snap()["revision"], "allow_cloud": True}, 202)
            if wait:
                until(lambda: job_finished(job["job_id"]))
            return job
        def graph_steps(after):
            events = fetch(project_path + f"/events?after={after}&limit=100")["events"]
            return [event["payload"]["step"] for event in events if event["type"] == "step.started"]
        frozen = snap()
        instruction("试图移动锁定镜头")
        assert snap()["draft"] == frozen["draft"]
        opened = snap()
        opened["draft"]["shots"][0]["locked"] = False
        submit(project_path + "/commands", {"op": "set_draft", "draft": opened["draft"],
               "expected_revision": opened["revision"], "request_id": "unlock-for-tools"}, 200)
        instruction(SWAP_AND_RENAME)
        swapped = snap()
        assert [s["id"] for s in swapped["draft"]["shots"]] == [second["id"], first["id"]]
        assert swapped["draft"]["shots"][1]["title"] == "蓝色镜头"
        wiki = fetch(project_path + "/wiki")
        assert wiki["index"]["summary"] == "合成 Wiki 摘要"
        archive = next(item for item in wiki["archives"] if item["object_id"] == first["id"])
        page = fetch(project_path + f"/archives?archive={archive['id']}&operation=update_shot")
        commit = page["events"][0]
        assert commit["actor"] == "agent" and commit["revision"] == swapped["revision"]
        assert fetch(project_path + f"/message?id={commit['message_id']}")["text"] == SWAP_AND_RENAME
        assert fetch(project_path + f"/archive-diff?seq={commit['seq']}&archive={archive['id']}")["changes"][0]["after"]["name"] == "蓝色镜头"
        instruction("错误批次")
        assert snap()["draft"] == swapped["draft"] and snap()["revision"] == swapped["revision"]
        assert "commit_edits" not in graph_steps(swapped["event_seq"])
        instruction("检索当前镜头", second["id"])
        assert snap()["work"][second["id"]]["retrieval_id"]
        before_read = snap()
        instruction("查询项目和候选", second["id"])
        assert snap()["draft"] == before_read["draft"] and snap()["revision"] == before_read["revision"]
        before_repeat = snap()
        instruction("重复检索当前镜头", second["id"])
        assert graph_steps(before_repeat["event_seq"]).count("search_shot") == 1
        pending = instruction(WAIT_AND_RENAME, wait=False)
        until(lambda: (root / "tool-stage").exists())
        manual = snap()
        manual["draft"]["shots"][0]["title"] = "人工保留标题"
        submit(project_path + "/commands", {"op": "set_draft", "draft": manual["draft"],
               "expected_revision": manual["revision"], "request_id": "change-during-tools"}, 200)
        (root / "release-tool").touch()
        until(lambda: job_finished(pending["job_id"]))
        assert snap()["draft"]["shots"][0]["title"] == "人工保留标题"
        assert "commit_edits" not in graph_steps(manual["event_seq"])
        (root / "tool-stage").unlink()
        (root / "release-tool").unlink()
        pending = instruction(WAIT_AND_RENAME, wait=False)
        until(lambda: (root / "tool-stage").exists())
        before_review = snap()
        reviewed = submit(project_path + "/commands", {"op": "verify_manual", "shot_id": second["id"],
                          "confirmed": True, "expected_revision": before_review["revision"],
                          "request_id": "review-during-tools"}, 200)
        assert reviewed["revision"] == before_review["revision"]
        (root / "release-tool").touch()
        until(lambda: job_finished(pending["job_id"]))
        assert "commit_edits" not in graph_steps(reviewed["event_seq"])
        assert snap()["draft"]["shots"][0]["title"] == "人工保留标题"
        output_count = len(list((root / "project_outputs").rglob("*.mp4")))
        instruction("提出导出")
        instruction("绕过导出")
        before_approval = snap()
        instruction("导出与写入混合")
        mixed = snap()
        assert mixed["revision"] == before_approval["revision"]
        assert not {"check_export_approval", "commit_edits"} & set(graph_steps(before_approval["event_seq"]))
        instruction("导出后继续写入")
        assert graph_steps(mixed["event_seq"]) == [
            "check_project", "propose_tools", "validate_tools", "check_export_approval"]
        assert not (root / "approval-back-edge").exists() and snap()["revision"] == mixed["revision"]
        assert len(list((root / "project_outputs").rglob("*.mp4"))) == output_count
        if browser:
            from playwright.sync_api import expect, sync_playwright
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(channel="msedge", headless=True, args=["--enable-unsafe-swiftshader"])
                page = chrome.new_page(viewport={"width": 1360, "height": 850}, reduced_motion="reduce")
                page.on("dialog", lambda dialog: dialog.accept())
                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                expect(page.locator(".storyboard-node").first).to_have_attribute("data-shot", second["id"])
                page.get_by_label("剪辑指令").fill(SWAP_AND_RENAME)
                page.get_by_role("button", name="发送", exact=True).click()
                expect(page.locator(".storyboard-node").first).to_have_attribute("data-shot", first["id"])
                conversation = page.get_by_role("log", name="当前项目对话")
                expect(conversation.get_by_text(SWAP_AND_RENAME, exact=True).last).to_be_visible()
                expect(conversation.locator(".chat-turn .chat-agent").last).to_be_visible()
                completed = conversation.locator(".chat-turn").filter(has_text=SWAP_AND_RENAME).last
                expect(completed.get_by_text("已提交", exact=True)).to_be_visible()
                completed.get_by_role("button", name="片段档案", exact=False).click()
                expect(page.get_by_role("dialog", name="项目 Wiki")).to_be_visible()
                expect(page.get_by_role("button", name="蓝色镜头 分镜").first).to_be_visible()
                page.get_by_role("button", name="关闭项目窗口").click()
                page.get_by_role("button", name="切换剪辑项目").click()
                page.get_by_role("button", name="项目 Wiki", exact=True).click()
                expect(page.get_by_text("合成 Wiki 摘要", exact=True)).to_be_visible()
                page.get_by_role("button", name="蓝色镜头 分镜").first.click()
                expect(page.get_by_role("button", name="查看摘要来源")).to_be_visible()
                page.get_by_role("button", name="查看摘要来源").click()
                expect(page.get_by_role("region", name="指令原文").get_by_text(SWAP_AND_RENAME, exact=True)).to_be_visible()
                page.get_by_role("button", name="关闭项目窗口").click()
                page.get_by_role("button", name="切换剪辑项目").click()
                page.get_by_role("button", name="已保存偏好").click()
                page.get_by_role("button", name="新增偏好").click()
                page.get_by_label("名称", exact=True).fill("测试音频偏好")
                page.get_by_label("偏好内容", exact=True).fill("保留原声")
                page.get_by_role("button", name="保存偏好").click()
                page.get_by_role("button", name="测试音频偏好 保留原声").click()
                page.get_by_label("偏好内容", exact=True).fill("保留对白")
                page.get_by_role("button", name="保存更正").click()
                page.get_by_role("button", name="测试音频偏好 保留对白").click()
                page.get_by_role("button", name="遗忘").click()
                expect(page.get_by_role("button", name="测试音频偏好 保留对白")).to_have_count(0)
                chrome.close()
                until(lambda: snap()["run"]["status"] not in {"running", "pausing"})
        original = snap()
        instruction("重新规划全部")
        assert snap()["revision"] == original["revision"]
        assert "create_plan" not in graph_steps(original["event_seq"])
        instruction("确认重建：重新规划全部")
        assert snap()["revision"] > original["revision"] and not any(s["pick"] for s in snap()["draft"]["shots"])
        before_refine = snap()
        instruction("精调空镜头")
        assert "refine_shot" not in graph_steps(before_refine["event_seq"])
        assert snap()["revision"] == before_refine["revision"]
        empty = {**snap()["draft"], "shots": []}
        submit(project_path + "/commands", {"op": "set_draft", "draft": empty, "expected_revision": snap()["revision"],
               "request_id": "clear-for-initial-cut"}, 200)
        empty_project = snap()
        instruction("越过计划补齐")
        assert "fill_plan" not in graph_steps(empty_project["event_seq"])
        assert snap()["revision"] == empty_project["revision"]
        assert "请先生成分镜计划" in snap()["run"]["message"]
        before_budget = snap()
        instruction("用完模型轮次")
        assert graph_steps(before_budget["event_seq"]).count("propose_tools") == 3
        assert "停止重复操作" in snap()["run"]["message"] and snap()["revision"] == before_budget["revision"]
        (root / "release-stage").touch()
        before_auto = snap()
        auto = submit(project_path + "/runs", {"mode": "tools", "query": "生成初剪", "auto_route": True,
                      "expected_revision": snap()["revision"], "allow_cloud": True}, 202)
        until(lambda: job_finished(auto["job_id"]))
        assert len(snap()["draft"]["shots"]) == 2 and all(s["pick"] for s in snap()["draft"]["shots"]), snap()
        assert snap()["run"]["status"] == "awaiting_confirmation" and not snap()["delivery"]
        steps = graph_steps(before_auto["event_seq"])
        assert steps.index("create_plan") < steps.index("fill_plan") < steps.index("process_shot")
        assert [step for step in steps if step in {"select_shot", "process_shot", "draft_check"}] == [
            "select_shot", "process_shot", "select_shot", "process_shot", "select_shot", "draft_check"]
        ready = snap()
        instruction("导出后继续写入")
        assert snap()["run"]["status"] == "awaiting_confirmation" and snap()["revision"] == ready["revision"]
        assert not (root / "approval-back-edge").exists() and not snap()["delivery"]
        assert len(list((root / "project_outputs").rglob("*.mp4"))) == output_count

        # A new verdict is tied to the exact inspected interval. An earlier Agent pass
        # cannot authorize export after a definitive rejection of those same bounds.
        shot = ready["draft"]["shots"][0]
        key = shot["id"]
        outcome_file = root / "review-outcome"

        def recheck(outcome, command="仅复核当前镜头"):
            outcome_file.write_text(outcome, encoding="utf-8")
            instruction(command, key)
            result = snap()
            assert result["revision"] == ready["revision"] and result["draft"] == ready["draft"]
            return result

        blocked = recheck("blocked")
        assert blocked["checks"][key] == "agent" and blocked["work"][key]["review_outcome"] == "blocked"
        shifted = recheck("shifted_pass")
        assert shifted["checks"][key] == "agent" and shifted["work"][key]["review_outcome"] == "uncertain"
        alternate = recheck("shifted_reject", "重新精调当前镜头")
        assert alternate["checks"][key] == "agent" and alternate["work"][key]["review_outcome"] == "reject"
        assert alternate["work"][key]["review_range"]["start"] > shot["pick"]["start"]
        assert "保留现有切点与核对状态" in alternate["work"][key]["message"]

        approval = {"expected_revision": ready["revision"], "confirmed": True}
        rendered = submit(project_path + "/confirm-export", approval, 202)
        until(lambda: job_finished(rendered["job_id"]))
        previous_output = Path(snap()["delivery"]["media"]["path"])
        assert previous_output.is_file()

        rejected = recheck("reject")
        assert rejected["checks"][key] == "pending" and rejected["work"][key]["review_outcome"] == "reject"
        assert rejected["run"]["status"] == "needs_input" and not rejected["delivery"]
        assert previous_output.is_file()
        submit(project_path + "/confirm-export", approval, 400)

        submit(project_path + "/commands", {"op": "verify_manual", "shot_id": key, "confirmed": True,
                      "expected_revision": ready["revision"], "request_id": "confirm-after-review"}, 200)
        disagreement = recheck("reject")
        assert disagreement["checks"][key] == "manual"
        assert "保留原人工核对" in disagreement["work"][key]["message"]
        assert recheck("pass")["checks"][key] == "manual"
        outcome_file.unlink()

        # Assemble two sources on separate tracks. The upper picture and its audio
        # must be visible only during its placement, not appended as a third shot.
        import cv2
        import imageio_ffmpeg
        from mini_agent.video.audio_integrity import decode_audio
        overlay_path = root / "overlay.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
                        "-f", "lavfi", "-i", "color=green:s=160x160:r=30:d=1.2",
                        "-f", "lavfi", "-i", "sine=f=700:r=48000:d=1.2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(overlay_path)], check=True)
        overlay_asset = submit("/api/import/path", {"path": str(overlay_path)}, 200)["media"]
        base = {"id": "base", "at": 0, "track": 0, "media_id": media, "title": "底轨红色", "start": 0, "end": 1.92}
        manual_sequence = {**snap()["draft"], "shots": [], "sequence": {"tracks": 1, "clips": [base]}}
        submit(project_path + "/commands", {"op": "set_draft", "draft": manual_sequence, "expected_revision": snap()["revision"],
               "request_id": "manual-timeline"}, 200)
        if browser:
            from playwright.sync_api import expect, sync_playwright
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(channel="msedge", headless=True)
                page = chrome.new_page(viewport={"width": 1051, "height": 761}, reduced_motion="reduce")
                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                base_button = page.get_by_role("button", name="时间线片段：底轨红色")
                expect(base_button).to_be_visible()
                page.get_by_role("button", name="新增视频轨").click()
                upper = page.locator('[data-video-track="1"]')
                lower = page.locator('[data-video-track="0"]')
                expect(upper).to_be_visible()
                scale = base_button.bounding_box()["width"] / base["end"]
                page.locator(".asset-row > .asset").filter(has_text="overlay").drag_to(upper,
                    target_position={"x": round(.6 * scale), "y": 17})
                upper_item = upper.locator(".video-sequence-clip")
                expect(upper_item).to_have_count(1)
                overlay_id = upper_item.get_attribute("data-sequence-clip")

                def placed_overlay():
                    return next((item for item in snap()["draft"]["sequence"]["clips"] if item["id"] == overlay_id), None)

                original = until(placed_overlay)
                assert original["track"] == 1 and .32 < original["at"] < .88, original
                overlay_button = upper_item.locator(".video-clip-body")
                overlay_box, lower_box = overlay_button.bounding_box(), lower.bounding_box()
                cx = overlay_box["x"] + overlay_box["width"] / 2
                page.mouse.move(cx, overlay_box["y"] + 15)
                page.mouse.down()
                page.mouse.move(cx, lower_box["y"] + 17, steps=8)
                page.mouse.up()
                expect(lower.locator(f'[data-sequence-clip="{overlay_id}"]')).to_be_visible()
                until(lambda: placed_overlay()["track"] == 0)
                moved = lower.locator(f'[data-sequence-clip="{overlay_id}"]').locator(".video-clip-body").bounding_box()
                upper_box = upper.bounding_box()
                cx = moved["x"] + moved["width"] / 2
                page.mouse.move(cx, moved["y"] + 15)
                page.mouse.down()
                page.mouse.move(cx, upper_box["y"] + 17, steps=8)
                page.mouse.up()
                expect(upper_item).to_have_count(1)
                until(lambda: placed_overlay()["track"] == 1)
                edge = upper_item.get_by_role("button", name="裁剪 overlay.mp4 入点", exact=True)
                expect(edge).to_be_visible()
                bounds = edge.bounding_box()
                x, y = bounds["x"] + 3, bounds["y"] + 12
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(x + round(.20 * scale), y, steps=6)
                page.mouse.up()
                until(lambda: placed_overlay()["start"] > .08)
                page.reload(wait_until="domcontentloaded")
                expect(upper_item).to_have_count(1)
                page.get_by_role("button", name="多选片段").click()
                base_button.click(position={"x": 12, "y": 12})
                upper_item.locator(".video-clip-body").click(position={"x": 12, "y": 12})
                expect(page.locator(".video-timeline-heading small")).to_contain_text("已选 2 段")
                page.get_by_role("button", name="播放序列", exact=True).click()
                progress = page.get_by_role("slider", name="序列播放进度")
                expect(progress).to_be_visible()
                assert float(progress.get_attribute("max")) > 2.5
                expect(page.locator(".viewer-file")).to_have_text("overlay.mp4", timeout=7000)
                page.wait_for_function("document.querySelector('input[aria-label=序列播放进度]').valueAsNumber > 1.9")
                chrome.close()
        else:
            manual_sequence["sequence"] = {"tracks": 2, "clips": [base, {"id": "overlay", "at": .52, "track": 1,
                "media_id": overlay_asset["id"], "title": "上轨绿色", "start": .24, "end": 1.04}]}
            submit(project_path + "/commands", {"op": "set_draft", "draft": manual_sequence, "expected_revision": snap()["revision"],
                   "request_id": "place-overlay"}, 200)
        manual = snap()
        upper_clip = next(item for item in manual["draft"]["sequence"]["clips"] if item["track"] == 1)
        assert not manual["issues"], manual["issues"]
        exported = submit(project_path + "/confirm-export", {"expected_revision": manual["revision"], "confirmed": True}, 202)
        until(lambda: job_finished(exported["job_id"]))
        output = Path(snap()["delivery"]["media"]["path"])
        playback = cv2.VideoCapture(str(output))
        middle = upper_clip["at"] + (upper_clip["end"] - upper_clip["start"]) / 2
        try:
            for seconds, channel in ((.12, 2), (middle, 1)):
                playback.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
                ok, sample = playback.read()
                assert ok and sample.mean(axis=(0, 1)).argmax() == channel, seconds
        finally:
            playback.release()
        samples = decode_audio(output, middle - .10, .18)
        assert samples is not None and len(samples) > 2000
        frequency = ((samples[:-1] > 0) != (samples[1:] > 0)).sum() * 16000 / (2 * len(samples))
        assert 675 < frequency < 725, frequency

        before_tools = snap()["revision"]
        instruction("拒绝半批错误轨道操作")
        assert snap()["revision"] == before_tools and snap()["draft"]["sequence"]["tracks"] == 2
        instruction("不能猜路径")
        assert snap()["revision"] == before_tools
        if browser:
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(channel="msedge", headless=True)
                page = chrome.new_page(viewport={"width": 1051, "height": 761}, reduced_motion="reduce")
                page.on("dialog", lambda dialog: dialog.accept())
                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                target = page.locator(f'[data-sequence-clip="{upper_clip["id"]}"] .video-clip-body')
                expect(target).to_be_visible()
                target.click()
                page.get_by_label("剪辑指令").fill("新增轨道，把选中片段移动到新轨并裁剪，然后预览；把对应素材改名并移出素材库")
                page.get_by_role("button", name="发送", exact=True).click()
                expect(page.locator('[data-video-track="2"]').locator(f'[data-sequence-clip="{upper_clip["id"]}"]')).to_be_visible()
                expect(page.get_by_role("slider", name="序列播放进度")).to_have_value("0.2")
                expect(page.get_by_role("button", name="静音", exact=True)).to_be_visible()
                expect(page.get_by_role("tab", name="已移除")).to_be_visible()
                expect(page.locator('.viewer-file')).to_have_text("overlay.mp4")
                page.get_by_role("tab", name="已移除").click()
                page.locator(".asset").filter(has_text="测试上轨新名称").click(button="right")
                page.get_by_role("menuitem", name="恢复到素材库").click()
                page.get_by_role("tab", name="素材库").click()
                expect(page.locator(".asset").filter(has_text="测试上轨新名称")).to_be_visible()
                page.get_by_label("剪辑指令").fill("预览第一个检索候选")
                page.get_by_role("button", name="发送", exact=True).click()
                expect(page.locator("#candidate-list .candidate").first).to_have_attribute("aria-pressed", "true")
                expect(page.get_by_role("button", name="原片", exact=True)).to_have_attribute("aria-pressed", "true")
                chrome.close()
        else:
            edited = submit(project_path + "/runs", {"mode": "tools",
                            "query": "新增轨道，把选中片段移动到新轨并裁剪，然后预览；把对应素材改名并移出素材库", "allow_cloud": True,
                            "focused_clips": [upper_clip["id"]], "sequence_playhead": .5, "expected_revision": before_tools}, 202)
            until(lambda: job_finished(edited["job_id"]))
            assert any(item["id"] == overlay_asset["id"] for item in fetch("/api/bootstrap")["hidden_media"])
        committed = snap()
        assert committed["revision"] == before_tools + 1 and committed["draft"]["sequence"]["tracks"] == 3
        assert overlay_path.is_file() and call(port, overlay_asset["url"], headers={"Range": "bytes=0-127"})[0] == 206
        events = fetch(project_path + "/events?after=" + str(manual["event_seq"]))["events"]
        view = next(event for event in events if event["type"] == "workspace.view")
        assert view["revision"] == committed["revision"] and view["payload"]["view"]["clip_ids"] == [upper_clip["id"]]
        assert any(event["type"] == "catalog.changed" for event in events)

        # Same original, different goals, independent chat and writes. Existing
        # fixtures mock language/vision but keep transactions and rendering real.
        primary_id = committed["id"]
        other = submit("/api/edit-projects", {"create": True, "media_id": committed["media_id"],
                       "name": "对白合集", "goal": "提取对白", "request_id": "create-other"}, 200)
        other_path = "/api/edit-projects/" + other["id"]
        assert primary_id != other["id"] and other["revision"] == 1 and not other["draft"]["shots"]
        assert fetch(other_path + "/session")["turns"] == []
        assert fetch(f"/api/edit-projects?media_id={committed['media_id']}")["projects"][1]["id"] == other["id"]

        def send_at(path, query, request_id, selected=(), wait=True):
            body = {"mode": "tools", "query": query, "request_id": request_id, "allow_cloud": True,
                    "expected_revision": fetch(path)["revision"], "focused_clips": list(selected)}
            job = submit(path + "/runs", body, 202)
            if wait:
                until(lambda: job_finished(job["job_id"]))
            return job, body

        pending, _ = send_at(project_path, "把第一个片段移动后等待", "handoff", wait=False)
        until(lambda: (root / "session-tool-stage").exists())
        assert fetch(other_path + "/session")["turns"] == []
        (root / "release-session-tool").touch()
        until(lambda: job_finished(pending["job_id"]))
        assert fetch(other_path)["revision"] == 1
        anchor = fetch(project_path + "/session")["turns"][-1]["last_action"]["clip_id"]
        first = next(c for c in snap()["draft"]["sequence"]["clips"] if c["id"] == anchor)
        _, follow = send_at(project_path, "把刚才那段尾部剪掉0.1秒", "follow-up")
        cut = next(c for c in snap()["draft"]["sequence"]["clips"] if c["id"] == anchor)
        assert abs(cut["end"] - first["end"] + .1) < 1e-6
        submit(project_path + "/runs", follow, 202)
        assert snap()["draft"]["sequence"]["clips"] == fetch(project_path)["draft"]["sequence"]["clips"]
        assert len([t for t in fetch(project_path+"/session")["turns"] if t["id"] == "follow-up"]) == 1
        follow_turn = next(t for t in fetch(project_path+"/session")["turns"] if t["id"] == "follow-up")
        assert follow_turn["model_reply"] == "  已处理该片段。\n" and follow_turn["receipt"]

        (root / "review-outcome").write_text("pass", encoding="utf-8")
        before = snap()["revision"]
        send_at(project_path, "复核选中片段：有蓝色画面", "seq-review", [anchor])
        assert snap()["revision"] == before
        assert "本地测试桩验证" in fetch(project_path+"/session")["turns"][-1]["receipt"]
        (root / "review-outcome").write_text("shifted_pass", encoding="utf-8")
        send_at(project_path, "精调选中片段：有蓝色画面", "seq-refine", [anchor])
        assert snap()["revision"] == before + 1
        now = snap()
        now["draft"]["sequence"]["clips"] = [c for c in now["draft"]["sequence"]["clips"] if c["id"] != anchor]
        submit(project_path + "/commands", {"op": "set_draft", "draft": now["draft"], "expected_revision": now["revision"],
               "request_id": "human-delete-anchor"}, 200)
        rev = snap()["revision"]
        send_at(project_path, "把刚才那段尾部剪掉0.1秒", "stale-anchor")
        assert snap()["revision"] == rev
        assert "没能唯一确认" in fetch(project_path+"/session")["turns"][-1]["reply"]

        send_at(other_path, "只找片：蓝色画面，不要选片或修改时间线", "only-search")
        found = fetch(other_path)
        assert found["last_query_run"] and found["draft"] == other["draft"] and found["revision"] == 1
        raw = "  查阅归档哨兵\n"
        send_at(other_path, raw, "archive-raw")
        archived = fetch(other_path + "/session")["turns"][-1]
        assert archived["instruction"] == raw and archived["receipt"] is None
        assert archived["model_reply"] == "\n" + "很长的备忘录。"*210 + "\n花园白花原文。  "
        send_at(other_path, "搜索之前的白花答复", "read-raw")
        assert fetch(other_path + "/session")["turns"][-1]["model_reply"] == "已从数据库读回原文。"
        assert fetch(other_path + "/memory")["items"] == []
        assert fetch(project_path + "/memory")["items"] == []
        send_at(other_path, "这个项目的目标是什么？", "ask-brief")
        assert fetch(other_path + "/session")["turns"][-1]["reply"] == "提取对白"
        initial = fetch(other_path + "/task")["task"]
        send_at(other_path, "任务约束：对白=保留原声", "task-rule")
        send_at(other_path, "放宽到45秒，其他不变", "task-limit")
        send_at(other_path, "目标改成：花园谈话", "task-goal")
        task = fetch(other_path + "/task")["task"]
        assert task["id"] == initial["id"] and task["goal"] == "花园谈话"
        assert task["constraints"] == {"max_seconds": 45, "notes": {"对白": "保留原声"}}
        assert fetch(other_path)["last_query_run"] is None
        send_at(other_path, "当前任务目标是什么？", "read-task")
        assert fetch(other_path + "/task")["task"] == task
        assert fetch(other_path + "/session")["turns"][-1]["model_reply"] == "花园谈话"
        send_at(other_path, "新任务：对白合集", "new-task")
        next_task = fetch(other_path + "/task")["task"]
        assert next_task["id"] != task["id"] and next_task["constraints"]["max_seconds"] is None
        send_at(other_path, "新建项目：聚餐混剪", "new-suggestion")
        assert fetch(other_path + "/session")["turns"][-1]["suggestion"]
        assert len(fetch(f"/api/edit-projects?media_id={committed['media_id']}")["projects"]) == 2
        blocked_request = {"mode": "tools", "query": "  查看旧版本时长\n", "request_id": "stale-chat",
                           "expected_revision": 99999, "allow_cloud": True}
        submit(other_path + "/runs", blocked_request, 409)
        submit(other_path + "/runs", blocked_request, 409)
        rejected = [t for t in fetch(other_path + "/session")["turns"] if t["id"] == "stale-chat"]
        assert len(rejected) == 1 and rejected[0]["status"] == "rejected" and rejected[0]["instruction"] == blocked_request["query"]

        if browser:
            with sync_playwright() as pw:
                chrome = pw.chromium.launch(channel="msedge", headless=True, args=["--enable-unsafe-swiftshader"])
                page = chrome.new_page(viewport={"width": 1360, "height": 850}, reduced_motion="reduce")
                page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
                page.get_by_role("button", name="切换剪辑项目").click()
                page.get_by_role("button", name="对白合集 提取对白").click()
                conversation = page.get_by_role("log", name="当前项目对话")
                expect(conversation.get_by_text("提取对白", exact=True)).to_be_visible()
                expect(conversation.get_by_text("把第一个片段移动后等待", exact=True)).to_have_count(0)
                page.reload(wait_until="domcontentloaded")
                expect(conversation.get_by_text("查阅归档哨兵", exact=True)).to_be_visible()
                expect(conversation.get_by_text("已从数据库读回原文。", exact=True)).to_be_visible()
                chrome.close()
        no_replay = fetch(project_path)
        stop(child)
        child = start_server()
        token = call(port, "/api/bootstrap")[1]["token"]
        assert fetch(other_path + "/task")["task"]["id"] == next_task["id"]
        assert any(t["model_reply"] == archived["model_reply"] for t in fetch(other_path + "/session")["turns"])
        assert fetch(project_path)["revision"] == no_replay["revision"]
        assert fetch(project_path)["draft"] == no_replay["draft"]
        send_at(other_path, "当前任务目标是什么？", "read-after-restart")
        assert fetch(other_path + "/session")["turns"][-1]["model_reply"] == "对白合集"
    finally:
        stop(child)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        fixture_server()
    else:
        from mini_agent.video.edit_tools import ToolError, parse_args
        for name, raw in (
            ("trim_shot", '{"shot_id":"s","start":NaN,"end":1}'),
            ("trim_shot", '{"shot_id":"s","start":0,"start":1,"end":2}'),
            ("move_shot", '{"shot_id":"s","before_id":null,"unrecognized":true}'),
            ("reorder_shots", '{"shot_ids":["s",2]}'),
            ("export_project", '{}'),
        ):
            try:
                parse_args(name, raw)
            except ToolError:
                continue
            raise AssertionError(f"Invalid tool arguments accepted: {name}")
        with TemporaryDirectory(prefix="cutliner-project-check-") as name:
            exercise(Path(name), os.environ.get("CUTLINER_TEST_DATABASE_URL", ""),
                     "postgresql" if os.environ.get("CUTLINER_TEST_DATABASE_URL") else "sqlite", browser="--browser" in sys.argv)
        print("Collaborative edit passed: MAF, race, typed editing tools, explicit delivery, MP4 order/audio and events.")
