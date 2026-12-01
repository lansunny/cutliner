"""Isolated storyboard API/FFmpeg check; --browser adds real workbench interactions."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import time
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg

from check_studio_catalog import call, spawn, stop
from mini_agent.video.reader import VideoReader
from mini_agent.video.studio_history import save_json, source_signature


def fixture(folder):
    movie = folder / "storyboard-fixture.mp4"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
        "-f", "lavfi", "-i", "color=red:s=320x180:r=25:d=2",
        "-f", "lavfi", "-i", "color=blue:s=320x180:r=25:d=2",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=4",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[out]",
        "-map", "[out]", "-map", "2:a:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(movie),
    ], check=True)
    run = folder / "runs" / "neural_video_storyboard_fixture"
    run.mkdir(parents=True)
    save_json(run / "metadata.json", VideoReader().read_metadata(movie).model_dump(mode="json"))
    save_json(run / "task.json", {"request": "按颜色查找片段", "task": {
        "query": "按颜色查找片段", "visual_query_en": "colored video frames",
    }})
    save_json(run / "retrieval.json", {"source_signature": source_signature(movie)})
    rows = []
    for n, (start, end) in enumerate(((.2, 1.2), (2.3, 3.3)), 1):
        rows.append({"candidate_id": f"neural_{n:04}", "start_seconds": start, "end_seconds": end,
                     "evidence_source": "qd_detr", "relevance_score": .8, "review_priority": n,
                     "model_evidence": [{"modality": "visual", "model_name": "fixture", "label": "color",
                                         "score": .8, "start_seconds": start, "end_seconds": end}]})
    save_json(run / "candidates.json", rows)
    return run.name, rows


def output_order(file):
    image = cv2.VideoCapture(str(file))
    try:
        assert image.isOpened()
        colors = []
        for seconds in (.3, 1.3):
            image.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, frame = image.read()
            assert ok
            colors.append(frame.mean(axis=(0, 1)).argmax())
        assert colors == [0, 2], colors   # OpenCV uses BGR; blue precedes red.
    finally:
        image.release()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(file),
                    "-map", "0:a:0", "-t", "0.25", "-f", "null", os.devnull], check=True)


def browser_check(port, screenshot=None):
    from playwright.sync_api import expect, sync_playwright

    def center(locator):
        box = locator.bounding_box()
        assert box is not None
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    _, boot = call(port, "/api/bootstrap")
    media_id = boot["media"][0]["id"]
    draft_key = f"cutliner:storyboard:v1:{media_id}"
    def legacy_bootstrap(route):
        response = route.fetch()
        payload = response.json()
        payload["features"]["collaborative_edit"] = False
        route.fulfill(response=response, json=payload)
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(channel="msedge", headless=True, args=["--enable-unsafe-swiftshader"])
        page = chromium.new_page(viewport={"width": 1360, "height": 850}, reduced_motion="reduce")
        page.route("**/api/bootstrap", legacy_bootstrap)
        page.on("dialog", lambda dialog: dialog.accept())
        page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
        page.get_by_role("button", name="分镜编排", exact=True).click()
        graph = page.locator(".storyboard-graph")
        candidate = page.locator(".candidate-row > .candidate")
        expect(candidate).to_have_count(2)
        fold = page.locator(".candidate-fold")
        fold.click()
        expect(fold).to_have_attribute("aria-expanded", "false")
        expect(candidate).to_have_count(0)
        fold.click()
        expect(candidate).to_have_count(2)
        add = page.get_by_role("button", name="将候选 2 加入分镜")
        pane = page.locator("#task-panel").bounding_box()
        button = add.bounding_box()
        assert pane and button and button["x"] + button["width"] <= pane["x"] + pane["width"]

        # Dropping on an empty flow inserts a new shot; a plus button is the non-drag alternative.
        candidate.nth(0).drag_to(graph.locator(".storyboard-empty"))
        expect(graph.locator(".storyboard-node")).to_have_count(1)
        add.click()
        expect(graph.locator(".storyboard-node")).to_have_count(2)
        before = page.locator(".storyboard-track-clip").nth(1)
        expect(before).to_contain_text("00:01.00–00:02.00")
        nodes = graph.locator(".storyboard-node")
        red = nodes.nth(0).get_attribute("data-shot")
        blue = nodes.nth(1).get_attribute("data-shot")
        red_node = graph.locator(f'[data-shot="{red}"]')
        blue_node = graph.locator(f'[data-shot="{blue}"]')
        start_wire = graph.locator('[data-from="@start"]')

        def draft():
            return page.evaluate("key => JSON.parse(localStorage.getItem(key))", draft_key)

        # Moving a box moves its cable, but not the timeline or export revision.
        before_move = draft()
        page.locator(".storyboard-canvas").scroll_into_view_if_needed()
        x, y = center(red_node.locator(".storyboard-node-select"))
        _, blue_y = center(blue_node.locator(".storyboard-node-select"))
        old_path = start_wire.get_attribute("d")
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 22, blue_y, steps=8)
        expect(start_wire).not_to_have_attribute("d", old_path)
        page.mouse.up()
        after_move = draft()
        point = after_move["positions"][red]
        assert point != before_move["positions"][red]
        assert point["y"] == after_move["positions"][blue]["y"]
        assert ' H ' in graph.locator(f'[data-from="{red}"][data-to="{blue}"]').get_attribute("d")
        assert after_move["shots"] == before_move["shots"]
        assert after_move["revision"] == before_move["revision"]

        # Plug the start output into blue's input, bringing blue ahead of red.
        blue_input = graph.locator(f'[data-board-input="{blue}"]')
        blue_input.scroll_into_view_if_needed()
        start_output = graph.locator('[data-board-output="@start"]')
        page.mouse.move(*center(start_output))
        page.mouse.down()
        page.mouse.move(*center(blue_input), steps=8)
        expect(blue_input).to_have_attribute("data-connectable", "true")
        page.mouse.up()
        expect(start_wire).to_have_attribute("data-to", blue)
        expect(nodes.first).to_have_attribute("data-shot", blue)
        assert draft()["revision"] != before_move["revision"]
        expect(page.get_by_role("spinbutton", name="分镜原片入点")).to_have_value("2.3")
        page.get_by_role("button", name="镜头", exact=True).click()
        expect(page.get_by_role("button", name="导出编排")).to_be_disabled()
        page.get_by_role("checkbox", name="必选").uncheck()
        expect(page.get_by_role("button", name="导出编排")).to_be_enabled()
        with page.expect_response(lambda response: response.url.endswith("/api/storyboard/export")) as export:
            page.get_by_role("button", name="导出编排").click()
        assert export.value.status == 202
        job = export.value.json()["job_id"]
        expect(page.get_by_role("button", name="编排成片")).to_have_attribute("aria-pressed", "true", timeout=20000)
        _, done = call(port, f"/api/jobs/{job}")
        assert done["status"] == "complete" and done["result"]["reviewed"] is False
        output_order(Path(done["result"]["media"]["path"]))

        page.reload(wait_until="domcontentloaded")
        expect(page.get_by_role("button", name="分镜编排", exact=True)).to_have_attribute("aria-pressed", "true")
        expect(nodes).to_have_count(3)
        expect(start_wire).to_have_attribute("data-to", blue)
        assert red_node.evaluate("node => ({ x: node.offsetLeft, y: node.offsetTop })") == point
        if screenshot:
            page.screenshot(path=screenshot)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        # Exercise the async plan handoff without calling a paid provider.
        planner = chromium.new_page(viewport={"width": 1360, "height": 850}, reduced_motion="reduce")
        planner.route("**/api/bootstrap", legacy_bootstrap)
        plan = {"id": "fixture-plan", "kind": "storyboard_plan", "status": "running", "stage": "正在拆分",
                "media_id": media_id, "request": "先蓝后红", "started": time.time()}
        def submit_plan(route):
            assert route.request.post_data_json == {"media_id": media_id, "query": "先蓝后红", "allow_cloud": True}
            route.fulfill(status=202, json={"job": plan})
        planner.route("**/api/storyboard/plan", submit_plan)
        planner.route("**/api/jobs/fixture-plan", lambda route: route.fulfill(json={**plan, "status": "complete", "result": {
            "storyboard": {"shots": [{"title": title, "target": title, "visual_query_en": query,
                                     "required": True, "target_seconds": None}
                                    for title, query in (("蓝色视频", "blue frames"), ("红色视频", "red frames"))]},
        }}))
        planner.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
        planner.get_by_role("button", name="分镜编排", exact=True).click()
        planner.get_by_label("分镜需求").fill("先蓝后红")
        expect(planner.get_by_role("button", name="生成分镜")).to_be_disabled()
        planner.get_by_role("checkbox", name="授权云端解析文本").check()
        planner.get_by_role("button", name="生成分镜").click()
        expect(planner.get_by_role("button", name="选中分镜 2：红色视频")).to_be_visible()
        expect(planner.get_by_role("button", name="导出编排")).to_be_disabled()
        planner.locator(".candidate-row > .candidate").nth(1).drag_to(planner.locator(".storyboard-node").first)
        expect(planner.get_by_role("spinbutton", name="分镜原片入点")).to_have_value("2.3")
        expect(planner.locator(".storyboard-node")).to_have_count(2)
        chromium.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="cutliner-storyboard-check-") as folder:
        folder = Path(folder)
        run, rows = fixture(folder)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = spawn(port, folder, "", "sqlite")
        try:
            _, bootstrap = call(port, "/api/bootstrap")
            token = bootstrap["token"]
            media = bootstrap["media"][0]["id"]
            assert call(port, "/api/storyboard/plan", {"media_id": media, "query": "测试分镜"}, token)[0] == 400
            assert call(port, "/api/storyboard/export", {
                "media_id": media, "revision": "test", "confirm_export": True,
                "shots": [{"title": "必选", "required": True, "pick": None}],
            }, token)[0] == 400
            if args.browser:
                browser_check(port, args.screenshot)
            else:
                shots = [{"title": f"镜头 {i}", "required": True, "pick": {
                    "run_id": run, "candidate_id": row["candidate_id"],
                    "start": row["start_seconds"], "end": row["end_seconds"],
                }} for i, row in enumerate(reversed(rows))]
                status, launched = call(port, "/api/storyboard/export", {"media_id": media, "revision": "test",
                                        "shots": shots, "confirm_export": True}, token)
                assert status == 202, status
                for _ in range(100):
                    _, job = call(port, f"/api/jobs/{launched['job_id']}")
                    if job["status"] not in ("running", "cancelling"):
                        break
                    time.sleep(.2)
                assert job["status"] == "complete", job.get("error")
                output_order(Path(job["result"]["media"]["path"]))
        finally:
            stop(server)
    print("Storyboard checks passed (source ordering, audio, authorization, required shots).")


if __name__ == "__main__":
    main()
