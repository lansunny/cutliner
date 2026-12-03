"""Offline checks for context menus, preview recovery, and thumbnail cache pressure."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys
import threading
import time
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from check_storyboard import fixture
from check_studio_catalog import call, spawn, stop
from studio_thumbnails import ThumbnailCache


def thumbnail_check(root):
    pending, peak = 0, 0
    calls = []
    lock = threading.Lock()

    def decode(path, seconds):
        nonlocal pending, peak
        with lock:
            pending += 1
            peak = max(peak, pending)
            calls.append(seconds)
        time.sleep(.025)
        with lock:
            pending -= 1
        return str(seconds).encode()

    cache = ThumbnailCache(max_decoders=2, decode=decode)
    with ThreadPoolExecutor(max_workers=12) as pool:
        media = {"id": "fixture", "duration": 12, "path": "unused"}
        requests = [pool.submit(cache.get, root / "mock-thumbnails", media, at)
                    for at in [1.] * 8 + [2., 3., 4., 5.]]
        assert len({request.result() for request in requests}) == 5
    assert sorted(calls) == [1., 2., 3., 4., 5.] and 1 <= peak <= 2, (calls, peak)
    print(f"Thumbnail cache: 12 requests, {len(calls)} decodes, peak {peak} simultaneous.")


def browser_check(root):
    from playwright.sync_api import expect, sync_playwright

    run_id, candidates = fixture(root)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    server = spawn(port, root, "", "sqlite")
    try:
        init = call(port, "/api/bootstrap")[1]
        token, media = init["token"], init["media"][0]
        project = call(port, "/api/edit-projects", {"media_id": media["id"]}, token)[1]
        path = "/api/edit-projects/" + project["id"]
        locked = {"id": "locked", "title": "已锁定镜头", "locked": True,
                  "pick": {"run_id": run_id, "candidate_id": candidates[0]["candidate_id"], "start": .2, "end": 1.2}}
        clip = {"id": "editable", "track": 0, "at": 0., "media_id": media["id"], "title": "可编辑片段", "start": 1.2, "end": 3.5}
        draft = {**project["draft"], "shots": [locked], "sequence": {"tracks": 2, "clips": [
            clip, {"id": locked["id"], "track": 1, "at": 2.5, "shot_id": locked["id"]},
        ]}}
        status, value = call(port, path + "/commands", {"op": "set_draft", "draft": draft, "request_id": "ux-fixture",
                            "expected_revision": project["revision"]}, token)
        assert status == 200, (status, value)
        url = f"http://127.0.0.1:{port}"
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 890}, reduced_motion="reduce")
            page.goto(url + "/#workspace", wait_until="domcontentloaded")
            candidate = page.locator("#candidate-list .candidate").first
            expect(candidate).to_be_visible()
            candidate.press("Shift+F10")
            menu = page.get_by_role("menu", name="候选片段操作")
            expect(menu.get_by_role("menuitem", name="加入分镜")).to_be_visible()
            menu.get_by_role("menuitem", name="查看候选").click()
            expect(candidate).to_have_attribute("aria-pressed", "true")

            preview_pattern = "**/api/preview/**"
            page.route(preview_pattern, lambda route: route.fulfill(status=503, content_type="text/plain", body="offline"))
            page.get_by_role("button", name="选段预览", exact=True).click()
            preview = page.locator("dialog[open]")
            expect(preview.get_by_role("alert")).to_contain_text("预览")
            page.unroute(preview_pattern)
            preview.get_by_role("button", name="重试预览").click()
            page.wait_for_function("document.querySelector('dialog[open] video')?.readyState >= 2")
            preview.get_by_role("button", name="关闭窗口").click()

            locked_button = page.get_by_role("button", name="时间线片段：已锁定镜头")
            locked_button.click(button="right")
            menu = page.get_by_role("menu", name="时间线片段操作")
            delete_locked = menu.get_by_role("menuitem", name="从序列移除", exact=False)
            expect(delete_locked).to_have_attribute("aria-disabled", "true")
            expect(delete_locked).to_contain_text("请先解锁镜头")
            page.keyboard.press("Escape")
            expect(menu).to_have_count(0)
            expect(locked_button).to_be_focused()

            tile = page.locator('[data-sequence-clip="editable"]')
            poster = tile.locator("img")
            original_src = poster.get_attribute("src")
            grip = tile.get_by_role("button", name="裁剪 可编辑片段 入点")
            box = grip.bounding_box()
            assert box
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 14, y, steps=8)
            expect(tile).to_have_class("video-sequence-clip selected moving")
            expect(poster).to_have_attribute("src", original_src)
            page.mouse.up()
            expect(poster).not_to_have_attribute("src", original_src)

            tile.get_by_role("button", name="时间线片段：可编辑片段").click(button="right")
            page.get_by_role("menu", name="时间线片段操作").get_by_role("menuitem", name="从序列移除").click()
            expect(tile).to_have_count(0)
            expect(locked_button).to_be_visible()

            # A server error page is reported without leaking a JSON parser exception.
            page.route("**/api/import/path", lambda route: route.fulfill(status=503, content_type="text/html", body="<h1>Unavailable</h1>"))
            page.get_by_role("button", name="导入素材", exact=True).first.click()
            page.get_by_label("文件路径").fill("missing.mp4")
            page.locator("dialog[open]").get_by_role("button", name="导入", exact=True).click()
            expect(page.locator(".error-toast")).to_contain_text("本地服务暂时不可用")

            disaster = browser.new_page(viewport={"width": 1280, "height": 890}, reduced_motion="reduce")

            def invalid_catalog(route):
                response = route.fetch()
                payload = response.json()
                payload["media"][0]["fps"] = None
                route.fulfill(response=response, json=payload)

            disaster.route("**/api/bootstrap", invalid_catalog, times=1)
            disaster.goto(url + "/#workspace", wait_until="domcontentloaded")
            expect(disaster.get_by_role("alert")).to_contain_text("工作台加载中断")
            disaster.get_by_role("button", name="重新加载工作台").click()
            expect(disaster.locator(".studio")).to_be_visible()
            disaster.get_by_role("button", name="展开素材面板").click()
            expect(disaster.locator(".asset-list .asset").first).to_be_visible()
            browser.close()
        print("Browser checks passed: context menus, locked clips, stable drag thumbnails, error notices, preview retry and crash recovery.")
    finally:
        stop(server)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true")
    with TemporaryDirectory(prefix="cutliner-workbench-ux-") as folder:
        root = Path(folder)
        thumbnail_check(root)
        if parser.parse_args().browser:
            browser_check(root)
