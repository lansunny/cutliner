r"""Loopback-only cutliner UI/API bridge. No keys are ever sent to the browser.

Start: D:\CONDA\envs\vlm_agent\python.exe studio_server.py
Build frontend first with `npm run build` in frontend/.
"""
import argparse
import asyncio
import hashlib
import json
import math
import mimetypes
import os
import re
import secrets
import sqlite3
import subprocess
import threading
import time
from types import SimpleNamespace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

import cv2
import imageio_ffmpeg
import numpy as np

from mini_agent.config import PROJECT_ROOT, Settings
from mini_agent.video.audio_integrity import verify_export_audio
from mini_agent.video.audio_visual_events import EVENT_NAMES
from mini_agent.video.clip_exporter import VideoClipExporter
from mini_agent.video.clip_validator import ClipSelectionValidator
from mini_agent.video.collab_edit import (JOB as COLLAB_JOB, LIVE as PROJECT_LIVE, RESUMABLE, Draft, Pick,
    assembly_issues, current_delivery, event_update, execute_edit, plan_draft, proof_scope, public_project,
    render_confirmed, shot_in)
from mini_agent.video.dialogue import DialogueIndex, choose_dialogue, dialogue_hints, get_transcript, remembered_line
from mini_agent.video.edit_workflow import (
    REFINE_JOB, WORKFLOW_NAME, RefineShotRequest, ShotWork, framework_available, run_refinement,
)
from mini_agent.video.edit_tools import ToolError, apply_tools, confirms_rebuild, execute_tools, has_edit_content, schema_catalog
from mini_agent.video.edit_timeline import render_video_timeline, timeline_clips, timeline_length
from mini_agent.video.frame_extractor import _display_frame
from mini_agent.video.local_search import deliver_first_match
from mini_agent.video.media_identity import file_version_status, media_id
from mini_agent.video.job_control import checkpoint, run_sync
from mini_agent.video.neural_retriever import NeuralVideoRetriever, route_task
from mini_agent.video.reader import VideoReader
from mini_agent.video.schemas import ClipCandidate, ClipChoice, ClipSelection, VideoTaskSpec
from mini_agent.video.studio_history import (
    begin_operation, finish_operation, load_history, read_json, save_edit, save_json,
    scoped_candidate, source_signature,
)
from mini_agent.video.storyboard import StoryboardAssembly, plan_storyboard, render_storyboard
from mini_agent.video.task_planner import VideoTaskPlanner
from studio_agui import PAGE_SIZE as AGUI_PAGE_SIZE, project_stream
from studio_jobs import ACTIVE, RETRYABLE, StudioJobs
from studio_projects import EditProjects, ProjectConflict, fingerprint
from studio_store import StudioStore

ROOT = PROJECT_ROOT
DATA = ROOT / "studio_data"
DIST = ROOT / "frontend/dist"
RUNS_DIR = None
STORE = None
PROJECTS = None
TOKEN = secrets.token_urlsafe(32)
INSTANCE_ID = uuid4().hex
MEDIA, RUNS, JOBS = {}, {}, {}
LOCK = threading.RLock()
BUSY = threading.Lock()
PREVIEW_LOCK = threading.Lock()
STREAM_SLOTS = threading.BoundedSemaphore(16)
ALLOWED_ORIGINS = {"http://127.0.0.1:7861", "http://localhost:7861", "http://127.0.0.1:5173", "http://localhost:5173"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


def describe_media(path, label=None, category=None, *, role="source"):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("请选择存在的 MP4 / MOV / MKV / WebM 视频文件")
    key = media_id(path)
    meta = VideoReader().read_metadata(path)
    return {"id": key, "name": label or path.name, "filename": path.name,
            "category": category, "path": str(path), "duration": meta.duration_seconds,
            "role": role, "favorite": False, "updated_at": time.time(),
            "width": meta.width, "height": meta.height, "fps": meta.fps,
            "size": path.stat().st_size, "url": f"/api/media/{key}",
            "poster": f"/api/thumb/{key}?t={min(2, meta.duration_seconds / 3):.2f}"}


def register_media(path, label=None, category=None, *, role="source", reveal=False):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("请选择存在的 MP4 / MOV / MKV / WebM 视频文件")
    key = media_id(path)
    with LOCK:
        if key in MEDIA:
            item = MEDIA[key]
            if role == "source" and (item.get("role") == "artifact" or reveal and item.get("library_hidden")):
                item = {**item, "role": "source", "library_hidden": False, "updated_at": time.time()}
                if STORE:
                    STORE.save_media(item)
                MEDIA[key] = item
            return item
    item = describe_media(path, label, category, role=role)
    if item["id"] != key:
        raise ValueError("文件版本在导入期间已改变，请重新导入")
    with LOCK:
        if key in MEDIA:
            return MEDIA[key]
        if STORE:
            STORE.save_media(item)
        MEDIA[key] = item
    return item


def registered_media(key):
    item = MEDIA[key]
    if media_id(item["path"]) != key:
        raise ValueError("文件版本已改变，请刷新素材后再操作")
    return item


def media_preferences(media, body):
    if media.get("role") != "source" or not body or not set(body) <= {"name", "favorite", "hidden"}:
        raise ValueError("只能设置素材名称、收藏或可见性")
    name = body.get("name", media["name"])
    favorite = body.get("favorite", media.get("favorite", False))
    hidden = body.get("hidden", media.get("library_hidden", False))
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 160 or not isinstance(favorite, bool) or not isinstance(hidden, bool):
        raise ValueError("素材名称、收藏或可见性设置无效")
    return {**media, "name": name.strip(), "favorite": favorite, "library_hidden": hidden, "updated_at": time.time()}


def update_media(key, body):
    with LOCK:
        item = media_preferences(MEDIA[key], body)
        if STORE:
            STORE.save_media(item)
        MEDIA[key] = item
        return item


def storage_error(error):
    return isinstance(error, sqlite3.Error) or type(error).__module__.split(".", 1)[0] == "psycopg"


def compatible_preview(media, start, end):
    if not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end <= media["duration"]:
        raise ValueError("预览范围无效")
    if end - start > 30.0001:
        raise ValueError("一次最多预览 30 秒")
    folder = DATA / "previews"
    identity = hashlib.sha256(f"v1|{media['id']}|{start:.6f}|{end:.6f}".encode()).hexdigest()[:24]
    target = folder / f"{identity}.mp4"
    if target.is_file():
        return target
    with PREVIEW_LOCK:
        if target.is_file():
            return target
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f".{identity}.{uuid4().hex}.mp4"
        # Fit display aspect ratio even for anamorphic input; pad neither the
        # original nor the preview to a fixed aspect ratio.
        scale = ("scale=w='if(gte(dar,1),min(854,trunc(iw/2)*2),max(2,trunc(min(854,ih)*dar/2)*2))'"
                 ":h='if(gte(dar,1),max(2,trunc(min(854,iw)/dar/2)*2),min(854,trunc(ih/2)*2))',setsar=1")
        try:
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-ss", f"{start:.6f}",
                       "-threads", "2", "-i", media["path"], "-t", f"{end-start:.6f}", "-map", "0:v:0", "-map", "0:a:0?",
                       "-vf", scale, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
                       "-threads", "2", "-c:a", "aac", "-movflags", "+faststart", str(temporary)]
            result = subprocess.run(command, capture_output=True, timeout=45,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode or not temporary.is_file() or not temporary.stat().st_size:
                raise ValueError("无法生成选段预览")
            if media_id(media["path"]) != media["id"]:
                raise ValueError("素材版本已改变，请重新导入")
            temporary.replace(target)
        except subprocess.TimeoutExpired as error:
            raise ValueError("生成预览超时，请缩短选段") from error
        finally:
            temporary.unlink(missing_ok=True)
    return target


def load_run(folder):
    meta, task = read_json(folder / "metadata.json"), read_json(folder / "task.json", {})
    if not meta or not Path(meta["file_path"]).is_file():
        return None
    media = register_media(meta["file_path"])
    raw = read_json(folder / "candidates.json", [])
    metadata = VideoReader().read_metadata(meta["file_path"])
    candidates, delivery, review_status, events, updated, artifacts = load_history(folder, raw, metadata)
    edits = read_json(folder / "edits.json", {})
    active = max(edits, key=lambda key: edits[key]["updated_at"], default=None)
    state = read_json(folder / "retrieval_state.json", {})
    transcript = read_json(folder / "retrieval.json", {}).get("transcript") if state.get("route") == "dialogue" else None
    if review_status == "not_reviewed" and state.get("status") in {"cancelled", "interrupted", "failed"}:
        review_status = "operation_failed" if state["status"] == "failed" else state["status"]
    item = {"id": folder.name, "media_id": media["id"], "request": task.get("request", ""),
            "task": task.get("task", task), "candidates": candidates,
            "route": state.get("route", "visual"), "review_status": review_status,
            "created": datetime.fromtimestamp((folder / "metadata.json").stat().st_mtime).strftime("%m.%d %H:%M"),
            "updated_at": updated, "active_candidate_id": active,
            "path": str(folder), "events": events,
            "delivery": None, "deliveries": [], "latest_artifact_id": artifacts[0]["id"] if artifacts else None}
    if transcript:
        item["transcript"] = {name: transcript[name] for name in ("origin", "language", "cue_count", "cache_hit")}
    for artifact in artifacts:
        public = {**{k: v for k, v in artifact.items() if k != "file_path"},
                  "media": register_media(artifact["file_path"], role="artifact") if artifact["available"] else None}
        item["deliveries"].append(public)
        if delivery is not None and artifact["id"] == delivery["id"]:
            item["delivery"] = public
    with LOCK:
        if STORE:
            STORE.save_run(item)
        RUNS[item["id"]] = item
    return item


def seed_library():
    indexed = []
    if STORE:
        for item in STORE.media():
            try:
                if media_id(item["path"]) == item["id"]:
                    MEDIA[item["id"]] = item
            except (OSError, ValueError, KeyError):
                continue
        indexed = STORE.run_paths()
    folders = set(indexed) | set((RUNS_DIR or ROOT / "runs").glob("neural_video_*"))
    for folder in sorted(folders, reverse=True):
        try:
            load_run(folder)
        except (OSError, ValueError, KeyError):
            continue
    for path in (DATA / "imports").glob("*") if (DATA / "imports").exists() else []:
        try:
            register_media(path)
        except (OSError, ValueError):
            continue


def update_job(key, **values):
    JOB_MANAGER.update(key, **values)


def job_event(key, event):
    """Stream bounded, factual action summaries; no model reasoning or credentials."""
    with LOCK:
        job = JOBS[key]
        events = list(job.get("events", []))
        safe = {k: v for k, v in event.items() if k in {
            "stage_id", "kind", "message", "tool", "candidate_id", "candidate_index", "candidate_total", "verdict"}}
        safe.update(seq=job.get("event_seq", 0) + 1, at=time.time())
        events.append(safe)
        job.update(events=events[-120:], event_seq=safe["seq"], stage_id=safe.get("stage_id", job.get("stage_id")))
        if safe.get("message"):
            job["stage"] = safe["message"]
        if safe.get("candidate_id"):
            job["candidate_progress"] = {"id": safe["candidate_id"], "current": safe.get("candidate_index"), "total": safe.get("candidate_total")}
        folder = job.get("run_path")
        if folder:
            save_json(Path(folder) / "agent_events.json", job["events"])
        JOB_MANAGER.update(key)


def workflow_event(key, event_type, step, message, payload=None):
    """Store fact-only domain events; the existing job display gets a small projection."""
    with LOCK:
        job = JOBS[key]
        scope = job["scope"]
        at = time.time()
        event = {"schema_version": 1, "job_id": key, "seq": job.get("agent_event_seq", 0) + 1,
                 "type": event_type, "step": step, "at": at, "workflow": WORKFLOW_NAME,
                 "run_id": job["run_id"], "media_id": scope["media_id"], "shot_id": scope["shot_id"],
                 "candidate_id": scope["candidate_id"],
                 "base_revision": scope["base_revision"], "message": message, "payload": payload or {}}
        seq = job.get("event_seq", 0) + 1
        stage_id = "done" if step == "done" else "review"
        display = {"seq": seq, "at": at, "stage_id": stage_id, "kind": "action", "message": message}
        JOB_MANAGER.update(key, agent_event=event, agent_event_seq=event["seq"],
                           events=[*job.get("events", []), display][-120:], event_seq=seq,
                           stage_id=stage_id, stage=message)


def terminal_job(record):
    folder = Path(record["run_path"]) if record.get("run_path") else None
    status = record["status"]
    if record.get("kind") == COLLAB_JOB:
        scope = record["scope"]
        def finish(project, state):
            if state.get("job_id") not in (None, record["id"]) or state["status"] not in PROJECT_LIVE:
                return None
            final = "failed" if status == "complete" else status
            message = record.get("error") or record["stage"]
            state.update(status=final, message=message)
            return ("run." + final, message, None, None)
        try:
            event_update(PROJECTS, scope["project_id"], scope["workflow_id"], finish)
        except ProjectConflict:
            pass
        return
    if record.get("kind") == REFINE_JOB:
        payload = {"status": status}
        if status == "complete":
            payload["outcome"] = record["result"]["outcome"]
        workflow_event(record["id"], "run.finished", "done", record["stage"], payload)
        restore_job(record)
        return
    if folder and status != "complete":
        finish_operation(folder, status=status)
        for name in ("retrieval_state.json", "local_search.json"):
            state = read_json(folder / name)
            if state and state.get("status") == "running":
                save_json(folder / name, {**state, "status": status})
        messages = {"cancelled": "已停止；已发送的 API 请求可能仍计费", "interrupted": "服务重启，任务中断，未自动重跑",
                    "failed": "本次任务未完成，已有文件和记录已保留"}
        job_event(record["id"], {"kind": "attention", "message": messages.get(status, "任务未完成")})
    restore_job(record)


def restore_job(record):
    """Rebind references after restart without replaying actions or duplicating logs."""
    signature = record.get("source_signature")
    if signature:
        try:
            if source_signature(signature["path"]) != signature:
                record["source_unavailable"] = True
                return
            register_media(signature["path"])
            record.pop("source_unavailable", None)
        except (OSError, ValueError):
            record["source_unavailable"] = True
            return
    result = record.get("result", {})
    output = result.get("media")
    if output:
        try:
            restored = register_media(output["path"], role="artifact")
            if restored["id"] != output["id"]:
                raise ValueError("输出已改变")
            result["media"] = restored
        except (OSError, ValueError):
            record["output_unavailable"] = True
            result.pop("media", None)
            result["reviewed"] = False
            result["message"] = "历史成片已改变或不可用，任务记录已保留"
    folder = Path(record["run_path"]) if record.get("run_path") else None
    source = record.get("root_run_path") or (str(folder) if folder and (folder / "metadata.json").is_file() else None)
    if source:
        run = load_run(Path(source))
        if run:
            record["run"] = run
            if record.get("result") is not None:
                record["result"]["run"] = run
                output = record["result"].get("media")
                artifact = next((item for item in run.get("deliveries", []) if output and item.get("media", {}) and item["media"]["id"] == output["id"]), None)
                if artifact is not None:
                    record["result"]["reviewed"] = artifact["reviewed"]


JOB_MANAGER = StudioJobs(DATA / "jobs", JOBS, LOCK, BUSY, on_terminal=terminal_job, on_restore=restore_job)


def spawn_job(kind, body, *, retry_of=None, frozen_ranges=None):
    if kind == "auto_edit":
        project = load_project_for_media(body["media_id"])
        return launch_project(project["id"], {**body, "expected_revision": project["revision"], "mode": "full"})
    fields = {"retrieval": {"media_id", "query", "route", "visual_query_en", "events", "cloud_planning"},
              "review": {"run_id", "candidate_id", "start", "end"},
              "export": {"run_id", "candidate_id", "start", "end"},
              "storyboard_plan": {"media_id", "query"},
              "storyboard_export": {"media_id", "revision", "shots"}}
    if kind not in fields:
        raise ValueError("不支持的任务类型")
    request = {name: body[name] for name in fields[kind] if name in body}
    requires_cloud = kind in {"review", "storyboard_plan"} or bool(request.get("cloud_planning"))
    if requires_cloud and body.get("allow_cloud") is not True:
        raise ValueError("请明确授权本次云端解析或画面复核")
    if kind in {"retrieval", "storyboard_plan"}:
        media = MEDIA[request["media_id"]]
        if not 0 < len(str(request.get("query", "")).strip()) <= 2000:
            raise ValueError("请填写 1–2000 字的剪辑需求")
        scope = {"media_name": media["name"], "query": str(request["query"]).strip()}
    elif kind == "storyboard_export":
        media = registered_media(request["media_id"])
        assembly = StoryboardAssembly.model_validate({name: request[name] for name in ("revision", "shots")})
        request = {"media_id": media["id"], **assembly.model_dump(mode="json")}
        scope = {"media_name": media["name"], "query": "导出分镜编排"}
    else:
        run = RUNS[request["run_id"]]
        media = MEDIA[run["media_id"]]
        metadata = VideoReader().read_metadata(media["path"])
        candidates = operation_candidates(run, {**request, "_frozen_ranges": frozen_ranges}, metadata)
        if kind == "export" and not request.get("candidate_id"):
            raise ValueError("请选择要导出的片段")
        scope = {"media_name": media["name"], "query": run["request"],
                 "ranges": [{"candidate_id": c.candidate_id, "start": c.start_seconds, "end": c.end_seconds} for c in candidates]}
    actual = {**request, "allow_cloud": body.get("allow_cloud") is True}
    if kind in {"review", "export"}:
        actual["_frozen_ranges"] = scope["ranges"]

    signature = source_signature(media["path"])

    async def operation(key):
        if kind == "export":
            return await run_sync(export_trim, key, actual)
        if kind == "storyboard_plan":
            job_event(key, {"stage_id": "planning", "message": "正在把需求拆成可编辑分镜"})
            plan = await plan_storyboard(actual["query"])
            return {"storyboard": plan.model_dump(mode="json"), "message": "分镜计划已生成，请为镜头选片"}
        if kind == "storyboard_export":
            return await run_sync(export_storyboard, key, actual, signature)
        return await {"retrieval": retrieve, "review": review}[kind](key, actual)

    return JOB_MANAGER.submit(kind, operation, request, source_signature=signature,
                              scope=scope, requires_cloud=requires_cloud, retry_of=retry_of)


def retry_job(key, body):
    with LOCK:
        record = dict(JOBS[key])
    if record.get("status") not in RETRYABLE or not record.get("input"):
        raise ValueError("该任务当前不能重试")
    if record["kind"] == COLLAB_JOB:
        raise ValueError("请在当前分镜项目中继续；旧导出不能直接重试")
    if record["kind"] in {"review", "export", "storyboard_export"} and body.get("confirm_export") is not True:
        raise ValueError("请重新明确确认导出")
    signature = record.get("source_signature")
    if not signature or source_signature(signature["path"]) != signature:
        raise ValueError("原素材已改变或不可用，请重新导入与检索")
    register_media(signature["path"])
    request = {**record["input"], "allow_cloud": body.get("allow_cloud") is True}
    if record["kind"] == REFINE_JOB:
        return submit_refine_shot(request, retry_of=key)
    if record.get("root_run_path"):
        load_run(Path(record["root_run_path"]))
    return spawn_job(record["kind"], request, retry_of=key, frozen_ranges=record.get("scope", {}).get("ranges"))


def submit_refine_shot(body, *, retry_of=None):
    request = RefineShotRequest.model_validate(body)
    if STORE is None or not framework_available():
        raise ValueError("单镜头编排需要项目数据库和 requirements-agent.txt 中的依赖")
    with LOCK:
        run = RUNS.get(request.run_id)
        if run is None:
            raise ValueError("请先选择有效的检索结果")
        media = registered_media(run["media_id"])
    metadata = VideoReader().read_metadata(media["path"])
    signature = source_signature(metadata.file_path)
    if read_json(Path(run["path"]) / "retrieval.json", {}).get("source_signature") != signature:
        raise ValueError("当前检索没有可核对的素材版本，请重新检索后再精调")
    task = VideoTaskSpec.model_validate(run["task"])
    cloud = request.strategy == "visual_review"
    if cloud and (not request.allow_cloud or task.audio_condition_type != "none" or task.audio_event_classes):
        raise ValueError("云端精调仅支持纯视觉候选，且需要明确授权")
    params = request.model_dump(mode="json", exclude_none=True)
    candidate = operation_candidates(run, params, metadata)[0]
    if candidate.duration_seconds < .099999 or (cloud and candidate.duration_seconds > 120):
        raise ValueError("精调范围至少 0.1 秒；云端视觉精调最多 120 秒")
    request = request.model_copy(update={"start": candidate.start_seconds, "end": candidate.end_seconds})
    work = ShotWork(metadata, candidate, task, signature)
    scope = {"media_name": media["name"], "media_id": media["id"], "query": task.query,
             "shot_id": request.shot_id, "base_revision": request.base_revision, "candidate_id": request.candidate_id,
             "range": {"start": request.start, "end": request.end}}

    async def operation(key):
        update_job(key, media_id=media["id"], request=task.query)
        return await run_refinement(work, request, DATA / "agent_work" / key / "source_review",
                                    lambda *values: workflow_event(key, *values))

    return JOB_MANAGER.submit(REFINE_JOB, operation, request.model_dump(mode="json", exclude={"allow_cloud"}),
                              source_signature=signature, scope=scope, requires_cloud=cloud, retry_of=retry_of)


async def retrieve(key, body):
    media = MEDIA[body["media_id"]]
    meta = await run_sync(VideoReader().read_metadata, media["path"])
    request = str(body.get("query", "")).strip()
    if not request or len(request) > 2000:
        raise ValueError("请填写 1–2000 字的检索需求")
    dialogue = body.get("route") == "dialogue"
    if dialogue:
        task = VideoTaskSpec(query=request, audio_condition_type="spoken_content")
        route = "dialogue"
    elif body.get("cloud_planning"):
        job_event(key, {"stage_id": "planning", "message": "解析剪辑目标与声画条件，选择检索路径"})
        planner = VideoTaskPlanner(Settings.from_env())
        try:
            task = await planner.parse_task(request, meta)
        finally:
            await planner.close()
    else:
        route = body.get("route", "visual")
        task = VideoTaskSpec(query=request, visual_query_en=body.get("visual_query_en") or None,
                             audio_condition_type="none" if route == "visual" else "event_activity",
                             audio_event_classes=body.get("events", []) if route != "visual" else [],
                             requires_extra_visual_grounding=route == "hybrid")
    if not dialogue:
        if task.audio_condition_type == "spoken_content":
            if task.requires_extra_visual_grounding:
                raise ValueError("暂不支持用同一次检索同时定位具体台词和画面条件")
            route = "dialogue"
        else:
            route, _ = route_task(task)
    return await retrieve_task(meta, task, route, body, lambda event: job_event(key, event),
                               lambda folder: update_job(key, run_path=str(folder), root_run_path=str(folder),
                                                         media_id=media["id"], request=request),
                               lambda run: update_job(key, run=run))


async def retrieve_task(meta, task, route, options, on_progress, on_folder=lambda folder: None, on_run=lambda run: None):
    folder = (RUNS_DIR or ROOT / "runs") / f"neural_video_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    save_json(folder / "metadata.json", meta.model_dump(mode="json"))
    save_json(folder / "task.json", {"request": task.query, "task": task.model_dump(mode="json")})
    save_json(folder / "retrieval_state.json", {"status": "running", "route": route})
    on_folder(folder)
    if route == "dialogue":
        candidates, report = await retrieve_dialogue(options, task, meta, on_progress)
    else:
        on_progress({"stage_id": "retrieval", "message": {"visual": "调用本地视觉定位器，检索画面候选", "audio_visual": "调用本地声画网络，定位有声事件", "hybrid": "联合视觉定位与声画网络，检索候选"}[route]})
        candidates, report = await NeuralVideoRetriever(top_k=12).retrieve(
            task, meta, on_progress=on_progress)
    save_json(folder / "candidates.json", [c.model_dump(mode="json") for c in candidates])
    save_json(folder / "retrieval.json", report)
    save_json(folder / "retrieval_state.json", {"status": "complete", "route": route, "candidate_count": len(candidates)})
    run = load_run(folder)
    on_run(run)
    stage_id = "refinement" if report.get("details", {}).get("boundary_refinement", {}).get("status") == "ok" else "retrieval"
    on_progress({"stage_id": stage_id, "message": f"已取得 {len(candidates)} 个候选片段", "kind": "result"})
    return {"run": run, "candidate_count": len(candidates), "message": f"已找到 {len(candidates)} 个候选片段，可预览或进一步审核"}


async def retrieve_dialogue(body, task, meta, on_progress):
    def progress(message):
        on_progress({"stage_id": "retrieval", "message": message})

    progress("读取字幕或本地转录缓存")
    signature = source_signature(meta.file_path)
    cues, transcript = await run_sync(get_transcript, meta.file_path, meta.duration_seconds, DATA / "transcripts", progress)
    started = time.perf_counter()
    index = await run_sync(DialogueIndex, cues)
    queries = [remembered_line(task.query)]
    candidates = await run_sync(index.rank, queries, meta.duration_seconds, transcript["engine"])
    if cues and body.get("cloud_planning") and body.get("allow_cloud") is True and (not candidates or candidates[0].relevance_score < .94):
        on_progress({"stage_id": "planning", "message": "按字幕语言改写模糊台词", "tool": "dialogue_query"})
        queries.extend(await dialogue_hints(task.query, transcript["language"]))
        candidates = await run_sync(index.rank, queries, meta.duration_seconds, transcript["engine"])
    if source_signature(meta.file_path) != signature:
        raise ValueError("源视频在对白检索期间已改变，请重新导入")
    return candidates, {"route": "dialogue", "source_signature": signature, "transcript": transcript,
                        "query_variants": len(queries), "query_seconds": time.perf_counter() - started}


def operation_candidates(run, body, metadata):
    selected = body.get("candidate_id")
    if ("start" in body or "end" in body) and not selected:
        raise ValueError("调整范围时需要指定候选片段")
    if ("start" in body or "end" in body) and (body.get("start") is None or body.get("end") is None):
        raise ValueError("请填写有效的入点和出点")
    frozen = body.get("_frozen_ranges")
    ranges = {r["candidate_id"]: r for r in frozen} if frozen is not None else None
    candidates = [scoped_candidate(c, metadata,
                    ranges[c["candidate_id"]]["start"] if ranges is not None else body.get("start"),
                    ranges[c["candidate_id"]]["end"] if ranges is not None else body.get("end"))
                  for c in run["candidates"] if (not selected or c["candidate_id"] == selected)
                  and (ranges is None or c["candidate_id"] in ranges)]
    if not candidates:
        raise ValueError("找不到待处理的候选片段")
    signature = read_json(Path(run["path"]) / "retrieval.json", {}).get("source_signature")
    if signature and signature != source_signature(metadata.file_path):
        raise ValueError("源视频已改变，请重新检索后再剪辑")
    return candidates


async def review(key, body, *, persist_in_run=False):
    if body.get("allow_cloud") is not True:
        raise ValueError("Agent 复核会调用已配置的模型 API，需要先明确勾选授权")
    run = RUNS[body["run_id"]]
    source = Path(run["path"])
    meta = VideoReader().read_metadata(MEDIA[run["media_id"]]["path"])
    task = VideoTaskSpec.model_validate(run["task"])
    candidates = operation_candidates(run, body, meta)
    if body.get("candidate_id") and "start" in body:
        save_edit(source, candidates[0])
    folder = source if persist_in_run else begin_operation(source, "review", key, candidates, meta.file_path)
    update_job(key, run_path=str(folder), root_run_path=str(source), run=load_run(source), run_id=run["id"],
               media_id=run["media_id"], request=task.query)
    expected_source = source_signature(meta.file_path)
    try:
        if run.get("route") == "dialogue":
            result = await deliver_dialogue(key, task, meta, candidates, folder)
        else:
            result = await deliver_first_match(task, meta, candidates, folder, use_legacy_action_verifier=False,
                                               allow_boundary_repair=persist_in_run,
                                               on_progress=lambda event: job_event(key, event))
        if source_signature(meta.file_path) != expected_source:
            raise ValueError("源视频在复核过程中发生变化，请重新检索")
        finish_operation(folder)
    except BaseException:
        finish_operation(folder, status="cancelled" if JOBS[key].get("status") == "cancelling" else "failed")
        raise
    state = read_json(folder / "local_search.json", {})
    if result and result.valid and state.get("status") == "satisfied":
        clip = register_media(result.clips[0].file_path, role="artifact")
        delivered = result.clips[0]
        return {"media": clip, "reviewed": True, "outcome": "delivered", "candidate_id": delivered.candidate_id,
                "start": delivered.source_start_seconds, "end": delivered.source_end_seconds,
                "run": load_run(source),
                "message": "已核对白并确认导出音轨与原片对应" if run.get("route") == "dialogue" else "Agent 已交付一段通过双重复核的成片",
                "path": str(folder)}
    status = state.get("status", "no_match")
    message = "复核受阻，等待人工确认" if status == "review_blocked" else "候选未通过全部检查，未交付成片"
    job_event(key, {"stage_id": "done", "kind": "attention" if status != "no_match" else "no_match", "message": message})
    return {"reviewed": False, "outcome": "needs_attention" if status != "no_match" else "no_match",
            "run": load_run(source), "message": message, "path": str(folder)}


async def deliver_dialogue(key, task, meta, candidates, folder):
    """Validate meaning from timed text; verify the exported audio retains the selected source range."""
    checkpoint()
    eligible = [candidate for candidate in candidates if candidate.model_evidence and all(
        candidate.start_seconds <= item.start_seconds + .001 and candidate.end_seconds >= item.end_seconds - .001
        for item in candidate.model_evidence)]
    state = {"status": "running", "attempts": [], "scope": "transcript_and_audio_correspondence"}
    save_json(folder / "local_search.json", state)
    job_event(key, {"stage_id": "source_review", "message": "Agent 核对候选对白", "tool": "dialogue_review"})
    candidate, reason = await choose_dialogue(task.query, eligible) if eligible else (None, "剪辑范围没有完整保留匹配台词")
    if candidate is None:
        save_json(folder / "local_search.json", {**state, "status": "no_match", "reason": reason})
        return None
    choice = ClipSelection(choices=[ClipChoice(candidate_id=candidate.candidate_id, reason=reason)], summary="对白文本核对")
    checked = ClipSelectionValidator().validate(task, meta, [candidate], choice)
    if not checked.valid:
        raise ValueError("对白片段不满足导出条件：" + "；".join(checked.errors))
    job_event(key, {"stage_id": "export", "message": "按对白时间戳裁剪", "candidate_id": candidate.candidate_id})
    export = await run_sync(VideoClipExporter().export, task, meta, checked, folder / "clips")
    if not export.valid or not export.clips:
        raise ValueError("对白成片导出校验未通过：" + "；".join(export.errors))
    clip = export.clips[0]
    job_event(key, {"stage_id": "output_review", "message": "核对成片音轨与原片选段是否对应"})
    audio = await run_sync(verify_export_audio, meta.file_path, clip.source_start_seconds, clip.expected_duration_seconds, clip.file_path)
    verified = audio["verified"] and file_version_status(clip.file_path, clip.file_signature) == "current"
    exports = export.model_dump(mode="json")
    if not verified:
        exports["valid"] = False
    attempt = {"candidate_id": candidate.candidate_id, "effective_start_seconds": candidate.start_seconds,
               "effective_end_seconds": candidate.end_seconds, "local_review": {"verdict": "pass", "reason": reason},
               "output_review": {"verdict": "pass" if verified else "uncertain", "audio_integrity": audio}, "exports": exports}
    save_json(folder / "exports.json", exports)
    save_json(folder / "local_search.json", {**state, "status": "satisfied" if verified else "review_blocked", "attempts": [attempt]})
    if verified:
        job_event(key, {"stage_id": "done", "kind": "result", "message": "对白成片已交付"})
    return export if verified else None


def export_trim(key, body):
    checkpoint()
    run = RUNS[body["run_id"]]
    meta = VideoReader().read_metadata(MEDIA[run["media_id"]]["path"])
    if not body.get("candidate_id"):
        raise ValueError("请选择要导出的片段")
    clip = operation_candidates(run, body, meta)[0]
    task = VideoTaskSpec.model_validate(run["task"])
    selection = ClipSelection(choices=[ClipChoice(candidate_id=clip.candidate_id, reason="用户在时间线中手动确认裁剪范围；未进行语义复核")], summary="手动导出")
    checked = ClipSelectionValidator().validate(task, meta, [clip], selection)
    if not checked.valid:
        raise ValueError("当前范围不能导出：" + "；".join(checked.errors))
    source = Path(run["path"])
    save_edit(source, clip)
    folder = begin_operation(source, "export", key, [clip], meta.file_path)
    update_job(key, stage="正在导出当前范围", stage_id="export", run_path=str(folder), root_run_path=str(source),
               run_id=run["id"], media_id=run["media_id"], request=task.query)
    job_event(key, {"stage_id": "export", "message": "按当前入点和出点导出；不进行内容复核"})
    expected_source = source_signature(meta.file_path)
    try:
        report = VideoClipExporter().export(task, meta, checked, folder / "clips")
        checkpoint()
        save_json(folder / "exports.json", report.model_dump(mode="json"))
        if not report.valid or not report.clips:
            raise ValueError("导出校验未通过：" + "；".join(report.errors))
        if any(file_version_status(clip.file_path, clip.file_signature) != "current" for clip in report.clips):
            raise ValueError("导出文件版本已改变，不能标记为本次导出")
        if source_signature(meta.file_path) != expected_source:
            raise ValueError("源视频在导出过程中发生变化，请重新检索")
        finish_operation(folder)
    except BaseException:
        finish_operation(folder, status="cancelled" if JOBS[key].get("status") == "cancelling" else "failed")
        raise
    job_event(key, {"stage_id": "done", "kind": "result", "message": "手动导出完成，未经内容复核"})
    return {"media": register_media(report.clips[0].file_path, role="artifact"), "reviewed": False, "candidate_id": clip.candidate_id,
            "start": report.clips[0].source_start_seconds, "end": report.clips[0].source_end_seconds,
            "run": load_run(source),
            "message": "已按当前范围导出，未经内容审核"}


def export_storyboard(key, body, expected_source):
    media = registered_media(body["media_id"])
    source = Path(media["path"])
    if source_signature(source) != expected_source:
        raise ValueError("源视频已改变，请重新检索")
    metadata = VideoReader().read_metadata(source)
    assembly = StoryboardAssembly.model_validate({name: body[name] for name in ("revision", "shots")})
    selections = []
    for shot in assembly.shots:
        pick = shot.pick
        if pick is None:
            continue
        run = RUNS.get(pick.run_id)
        if run is None or run["media_id"] != media["id"]:
            raise ValueError("分镜只能使用来自当前素材的检索候选")
        operation_candidates(run, pick.model_dump(), metadata)
        selections.append(pick)

    folder = DATA / "storyboards" / key
    output = folder / "cutliner_storyboard.mp4"
    render_storyboard(source, selections, output, on_segment=lambda i, n:
        job_event(key, {"stage_id": "export", "message": f"正在拼接分镜 {i}/{n}"}))
    checkpoint()
    if source_signature(source) != expected_source:
        raise ValueError("源视频在拼接过程中发生变化，不能交付")
    save_json(folder / "storyboard.json", {"source": expected_source, **assembly.model_dump(mode="json")})
    return {"media": register_media(output, role="artifact"), "storyboard_revision": assembly.revision,
            "reviewed": False, "message": "分镜成片已导出，未做整片语义复核"}


def load_project_for_media(media_id, draft=None):
    media = registered_media(media_id)
    if media.get("role") != "source":
        raise ValueError("请选择原片素材")
    existing = PROJECTS.for_media(media_id)
    if existing:
        return existing
    initial = Draft.model_validate(draft if draft is not None else {}).model_dump(mode="json")
    for shot in initial["shots"]:
        if shot["pick"]:
            # A deleted legacy candidate should not prevent opening the rest of the draft.
            try:
                validate_project_pick(shot["pick"], media)
            except (ValueError, KeyError, OSError):
                shot["pick"] = None
    return PROJECTS.for_media(media_id, initial, source_signature(media["path"]))


def validate_project_pick(raw, media):
    pick = Pick.model_validate(raw)
    if pick.end > media["duration"] + 1e-6:
        raise ValueError("选段必须位于原片内")
    if pick.run_id:
        run = RUNS[pick.run_id]
        if run["media_id"] != media["id"] or not any(x["candidate_id"] == pick.candidate_id for x in run["candidates"]):
            raise ValueError("候选不属于当前素材")
        recorded = read_json(Path(run["path"]) / "retrieval.json", {}).get("source_signature")
        if recorded != source_signature(media["path"]):
            raise ValueError("候选依据的素材版本已失效")
    return pick


def project_candidate(pick, meta):
    if pick.run_id:
        run = RUNS[pick.run_id]
        return operation_candidates(run, pick.model_dump(exclude_none=True), meta)[0], VideoTaskSpec.model_validate(run["task"])
    return ClipCandidate(candidate_id="manual", start_seconds=pick.start, end_seconds=pick.end,
                         relevance_score=0., evidence_source="manual_range",
                         boundary_note="人工选段，尚无模型证据"), VideoTaskSpec(query="手动选段")


def revision_of(body):
    revision = body.get("expected_revision")
    if type(revision) is not int or revision < 1:
        raise ValueError("请提供当前剪辑版本")
    return revision


def project_command(project_id, body):
    project = PROJECTS.get(project_id)
    media = registered_media(project["media_id"])
    expected = revision_of(body)
    request_id = body.get("request_id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}", request_id):
        raise ValueError("请提供有效的操作编号")
    op = body.get("op")
    if not isinstance(op, str):
        raise ValueError("请提供剪辑操作")
    shot_id = None
    draft = None
    if op in {"set_draft", "restore_revision"}:
        raw = body.get("draft") if op == "set_draft" else PROJECTS.revision(project_id, revision_of({"expected_revision": body.get("revision")}))
        draft = Draft.model_validate(raw).model_dump(mode="json")
        for shot in draft["shots"]:
            if shot["pick"]:
                validate_project_pick(shot["pick"], media)
        if draft.get("sequence"):
            timeline_sources(timeline_clips(draft, media["id"]))
    elif op == "verify_manual":
        shot_id = body.get("shot_id")
        shot = shot_in(project, shot_id)
        if not shot or not shot["pick"] or body.get("confirmed") is not True:
            raise ValueError("请先选片并明确标记为人工核对")
        validate_project_pick(shot["pick"], media)
    else:
        raise ValueError("不支持的剪辑操作")

    def edit(current):
        if draft is not None:
            current["draft"] = draft
            keep = {s["id"] for s in draft["shots"]}
            current["checks"] = {k: v for k, v in current.get("checks", {}).items() if k in keep}
            message = "时间线已更新"
        else:
            shot = shot_in(current, shot_id)
            current.setdefault("checks", {})[shot_id] = {"status": "manual", "key": proof_scope(current, shot),
                                                         "request_id": request_id}
            message = "当前选段已由人工核对"
        run = current["run"]
        if run and run["status"] in {"awaiting_confirmation", "needs_input", "delivered"}:
            issues = assembly_issues(current)
            run.update(status="needs_input" if issues else "awaiting_confirmation",
                       message=issues[0] if issues else "初剪就绪，等待确认导出")
        return ("user." + op, message, shot_id, None)
    return public_project(PROJECTS.change(project_id, edit, expected=expected, request_id=request_id,
                                          request_hash=fingerprint(body)))


def timeline_sources(clips):
    assets = {}
    for clip in clips:
        key = clip["media_id"]
        if key not in assets:
            if key not in MEDIA:
                raise ValueError("时间线包含无法访问的素材")
            asset = registered_media(key)
            if asset.get("role") != "source":
                raise ValueError("时间线只能使用素材库中的视频")
            assets[key] = asset
        if clip["end"] > assets[key]["duration"] + 1e-6:
            raise ValueError("时间线片段超过素材时长")
    return assets


def editing_tool_gateway(project_id, workflow_id, media, metadata, search, directory, notify, cloud, instruction=""):
    def source_ok():
        checkpoint()
        if source_signature(metadata.file_path) != source_signature_for_job:
            raise ProjectConflict("原片已改变，请重新导入")
    source_signature_for_job = PROJECTS.get(project_id)["source_signature"]

    def get_run(run_id):
        run = RUNS.get(run_id)
        if (not run or run["media_id"] != media["id"] or
                read_json(Path(run["path"]) / "retrieval.json", {}).get("source_signature") != source_signature_for_job):
            raise ToolError("候选检索不属于当前素材或已失效")
        return run

    def candidate_list(project, shot_id, run_id):
        source_ok()
        shot = shot_in(project, shot_id)
        if not shot:
            raise ToolError("工具引用的镜头不存在")
        work = public_project(project)["work"].get(shot_id, {})
        run_id = run_id or work.get("retrieval_id") or (shot["pick"] or {}).get("run_id")
        if not run_id:
            with LOCK:
                run_id = next((r["id"] for r in sorted(RUNS.values(), key=lambda r: -r["updated_at"])
                               if r["media_id"] == media["id"]), None)
        if not run_id:
            return {"run_id": None, "candidates": [], "message": "还没有候选，可先检索该镜头"}
        run = get_run(run_id)
        return {"run_id": run_id, "query": run["request"], "candidates": [
            {"candidate_id": row["candidate_id"], "start": row["start_seconds"], "end": row["end_seconds"],
             "evidence": [ev["label"][:120] for ev in row.get("model_evidence", [])[:3]]}
            for row in run["candidates"][:12]]}

    def candidate(_, shot_id, run_id, candidate_id):
        run = get_run(run_id)
        found = next((row for row in run["candidates"] if row["candidate_id"] == candidate_id), None)
        if found is None:
            raise ToolError("检索结果里没有这个候选")
        return {"run_id": run_id, "candidate_id": candidate_id, "title": run.get("request", "候选片段") or "候选片段",
                "start": found["start_seconds"], "end": found["end_seconds"]}

    def live(snapshot, active, current):
        source_ok()
        if active["status"] != "running" or current.get("checks") != snapshot.get("checks"):
            raise ProjectConflict("任务已暂停，或用户已变更复核")

    def resolve_media(key):
        return registered_media(key)

    def write(snapshot, commands):
        source_ok()
        revised = apply_tools(snapshot["draft"], commands, candidate, lambda pick: validate_project_pick(pick, media),
                              lambda revision: PROJECTS.revision(project_id, revision), media_id=media["id"], resolve_media=resolve_media)
        if revised.get("sequence"):
            timeline_sources(timeline_clips(revised, media["id"]))
        def commit(p, active):
            live(snapshot, active, p)
            p["draft"] = revised
            ids = {x["id"] for x in revised["shots"]}
            p["checks"] = {key: value for key, value in p.get("checks", {}).items() if key in ids}
            return ("tools.applied", "Agent 剪辑工具已提交", None, {"tools": [name for name, _ in commands]})
        return event_update(PROJECTS, project_id, workflow_id, commit, expected=snapshot["revision"])

    def public_asset(item):
        return {k: item[k] for k in ("id", "name", "duration", "favorite")} | {"hidden": bool(item.get("library_hidden"))}

    def list_media(args):
        query = args.query.strip().casefold()
        with LOCK:
            rows = [public_asset(item) for item in MEDIA.values() if item.get("role") == "source"
                    and (args.include_hidden or not item.get("library_hidden"))
                    and (query in item["name"].casefold() or query in item["filename"].casefold())]
        return {"media": rows[:60], "total": len(rows)}

    def list_media_runs(args):
        key = args.media_id or media["id"]
        with LOCK:
            if key not in MEDIA or MEDIA[key].get("role") != "source":
                raise ToolError("素材不存在")
            rows = [run for run in RUNS.values() if run["media_id"] == key]
            rows.sort(key=lambda run: run.get("updated_at", 0), reverse=True)
            return {"runs": [{"run_id": run["id"], "query": run["request"], "candidate_count": len(run["candidates"])}
                             for run in rows[:30]]}

    async def catalog(snapshot, name, args):
        imported = None
        if name == "import_media_path":
            path = Path(args.path)
            match = re.search(re.escape(args.path) + r"(?=$|[\s\"'`，。；、,;）)\]])", instruction)
            if not path.is_absolute() or not match or ".." in path.parts:
                raise ToolError("请在本次指令中直接给出要导入的视频绝对路径")
            imported = await run_sync(describe_media, path)
        with LOCK:
            if imported:
                previous = MEDIA.get(imported["id"], imported)
                item = {**previous, "role": "source", "library_hidden": False, "updated_at": time.time()}
                if media_id(item["path"]) != item["id"]:
                    raise ToolError("文件导入期间发生变化")
                message = "已将指定视频加入素材库"
            else:
                changes = args.model_dump(exclude_none=True, exclude={"media_id"})
                item = media_preferences(MEDIA[args.media_id], changes)
                message = "已从素材库移除，原文件和序列引用仍保留" if changes.get("hidden") is True else (
                    "已恢复到素材库" if changes.get("hidden") is False else "素材信息已更新")
            def commit(p, active):
                live(snapshot, active, p)
                return ("catalog.changed", message, None, {"tools": [name]})
            latest = event_update(PROJECTS, project_id, workflow_id, commit, expected=snapshot["revision"], catalog_asset=item)
            MEDIA[item["id"]] = item
        return {"ok": True, "media": public_asset(item), "message": message}, latest

    def view(snapshot, name, args):
        command = args.model_dump(exclude_none=True)
        clips = {c["id"]: c for c in timeline_clips(snapshot["draft"], media["id"])}
        terminal = False
        if name == "layout_storyboard":
            ids = [node["shot_id"] for node in command["nodes"]]
            if len(ids) != len(set(ids)) or not all(shot_in(snapshot, key) for key in ids):
                raise ToolError("画布位置只能引用互不重复的现有镜头")
            command = {"board_nodes": command["nodes"]}
        else:
            if not command:
                raise ToolError("未指定需要更新的视图")
            if args.open_media_id:
                if len(command) != 1 or resolve_media(args.open_media_id).get("role") != "source":
                    raise ToolError("切换素材必须单独执行，而且只能打开素材库中的视频")
                terminal = args.open_media_id != media["id"]
            if args.history_run_id:
                if len(command) != 1:
                    raise ToolError("打开历史检索必须单独执行")
                get_run(args.history_run_id)
            if args.candidate_id or args.candidate_run_id:
                if not args.candidate_id or not args.candidate_run_id or set(command) - {"candidate_id", "candidate_run_id", "shot_id"}:
                    raise ToolError("预览候选须同时提供检索与候选编号，不和其他视图操作混合")
                candidate(snapshot, args.shot_id, args.candidate_run_id, args.candidate_id)
            if args.shot_id and not shot_in(snapshot, args.shot_id):
                raise ToolError("选中的镜头不存在")
            selected = args.clip_ids or []
            if len(selected) != len(set(selected)) or any(key not in clips for key in selected):
                raise ToolError("选中的序列片段不存在或重复")
            if args.monitor == "fine_tune" and len(selected) != 1:
                raise ToolError("原片精调必须指定一个序列片段")
            delivery = current_delivery(snapshot)
            if args.monitor == "delivery" and not delivery:
                raise ToolError("当前版本还没有成片，请先由用户确认导出")
            if args.monitor == "sequence" and not clips:
                raise ToolError("当前序列还没有能播放的片段")
            if args.position is not None or args.playing is not None:
                command.setdefault("monitor", "sequence" if selected else "source")
                frame = command["monitor"]
                limit = (sum(clips[key]["end"] - clips[key]["start"] for key in selected) if selected else timeline_length(clips.values())) if frame == "sequence" else (
                    delivery["media"]["duration"] if frame == "delivery" else resolve_media(clips[selected[0]]["media_id"])["duration"] if frame == "fine_tune" else media["duration"])
                if args.position is not None and args.position > limit + 1e-6:
                    raise ToolError("播放位置超出了对应素材的范围")
        message = "已同步工作台视图"
        def commit(p, active):
            live(snapshot, active, p)
            return ("workspace.view", message, None, {"tools": [name], "view": command})
        latest = event_update(PROJECTS, project_id, workflow_id, commit, expected=snapshot["revision"])
        return {"ok": True, "message": message, "terminal": terminal}, latest

    async def stage(snapshot, mode, shot_id):
        source_ok()
        current = PROJECTS.get(project_id)
        if current["revision"] != snapshot["revision"] or current.get("checks") != snapshot.get("checks"):
            raise ProjectConflict("时间线已变化")
        shot = shot_in(current, shot_id)
        if mode == "full" and not current["draft"]["shots"]:
            raise ToolError("请先生成分镜计划")
        if mode != "full" and (not shot or (shot["locked"] and mode != "review")):
            raise ToolError("镜头不可用或已锁定")
        if mode in {"refine", "review"} and not shot["pick"]:
            raise ToolError("请先为该镜头选片")
        result = await execute_edit(PROJECTS, project_id, workflow_id, metadata, cloud, search, project_candidate,
                                    directory / uuid4().hex, notify, scoped_mode=mode, scoped_shot=shot_id,
                                    scoped_baseline=(snapshot["revision"], snapshot.get("checks")))
        latest = PROJECTS.get(project_id)
        if result.get("conflict") or (latest["revision"], latest.get("checks")) != (result["revision"], result["checks"]):
            raise ProjectConflict("时间线已变化，停止后续操作")
        result.pop("checks")
        if mode == "full":
            return result, latest
        return {**result, "revision": latest["revision"], "shot": shot_in(latest, shot_id)}, latest

    async def plan(snapshot, prompt):
        source_ok()
        if any(s["locked"] for s in snapshot["draft"]["shots"]):
            raise ToolError("计划中存在锁定镜头，不能重建")
        if has_edit_content(snapshot["draft"]) and not confirms_rebuild(instruction):
            raise ToolError("重建会替换现有分镜。若确定，请发送「确认重建：你的剪辑需求」。")
        if not prompt.strip():
            raise ToolError("重新规划需要具体需求")
        notify("正在生成新的分镜计划")
        next_draft = await plan_draft(prompt.strip(), None)
        def commit(p, state):
            source_ok()
            if p.get("checks") != snapshot.get("checks") or state["status"] != "running":
                raise ProjectConflict("用户已修改复核或暂停任务")
            p.update(draft=next_draft, checks={})
            state["shots"] = {}
            return ("plan.ready", "已提交新的分镜计划", None, None)
        latest = event_update(PROJECTS, project_id, workflow_id, commit, expected=snapshot["revision"])
        return {"ok": True, "draft": latest["draft"], "revision": latest["revision"], "message": "分镜计划已生成"}, latest

    def export_issues(snapshot):
        source_ok()
        issues = assembly_issues(snapshot)
        if not issues:
            timeline_sources(timeline_clips(snapshot["draft"], media["id"]))
        return issues

    return SimpleNamespace(write=write, stage=stage, plan=plan, candidates=candidate_list,
                           media=list_media, history=list_media_runs, catalog=catalog, view=view,
                           export_issues=export_issues)


def launch_project(project_id, body, *, continue_run=False, export=False):
    if not framework_available():
        raise ValueError("请先安装 requirements-agent.txt")
    expected = revision_of(body)
    with LOCK:
        project = PROJECTS.get(project_id)
        if expected != project["revision"]:
            raise ProjectConflict("时间线已更新，请确认当前版本")
        media = registered_media(project["media_id"])
        previous = project["run"] or {}
        if export and (current_delivery(project) or
                       previous.get("status") == "rendering" and previous.get("confirmed_revision") == expected):
            return {"project": public_project(project)}
        if previous.get("status") in PROJECT_LIVE or BUSY.locked():
            raise ProjectConflict("已有后台任务运行；仍可手动编辑")
        cloud = body.get("allow_cloud") is True
        mode = previous.get("mode") if continue_run else body.get("mode", "full")
        shot_id = previous.get("shot_id") if continue_run else body.get("shot_id")
        query = body.get("query", "")
        if not isinstance(query, str) or not isinstance(mode, str):
            raise ValueError("剪辑模式或需求无效")
        query = query.strip()
        replace_plan = not continue_run and mode == "full" and bool(query)
        if export:
            if body.get("confirmed") is not True:
                raise ValueError("请先明确确认导出")
            issues = assembly_issues(project)
            if issues:
                raise ValueError(issues[0])
            picks = [validate_project_pick(s["pick"], media) for s in project["draft"]["shots"] if s["pick"]]
            sequence = timeline_clips(project["draft"], media["id"]) if project["draft"].get("sequence") else []
            sequence_assets = timeline_sources(sequence)
            sequence_signatures = {key: source_signature(item["path"]) for key, item in sequence_assets.items()}
        elif continue_run:
            if previous.get("mode") == "tools":
                raise ValueError("已完成的工具操作会保留；请用新指令继续，避免重复应用旧操作")
            if previous.get("status") not in RESUMABLE or previous.get("mode") == "render":
                raise ValueError("当前任务不能继续；失败的成片需要重新确认导出")
            if previous.get("requires_cloud") and not cloud:
                raise ValueError("请重新确认本次云端调用")
        elif mode == "tools":
            if not cloud or not 1 <= len(query) <= 2000 or (shot_id and not shot_in(project, shot_id)):
                raise ValueError("请输入有效的剪辑指令并确认本次模型调用")
            focused = body.get("focused_clips", [])
            playhead = body.get("sequence_playhead", 0)
            clips = timeline_clips(project["draft"], media["id"])
            keys = {clip["id"] for clip in clips}
            if (not isinstance(focused, list) or len(focused) > 48 or not all(isinstance(key, str) and key in keys for key in focused)
                    or len(set(focused)) != len(focused) or type(playhead) not in {int, float}
                    or not 0 <= playhead <= timeline_length(clips) + 1e-6):
                raise ValueError("选择或播放头已变化，请刷新后再操作")
        elif mode not in {"full", "search", "refine", "review"} or (mode != "full" and not shot_in(project, shot_id)):
            raise ValueError("请选择有效的镜头和阶段")
        elif mode in {"search", "refine"} and shot_in(project, shot_id)["locked"]:
            raise ValueError("请先解锁镜头，再交给 Agent")
        elif mode in {"refine", "review"} and not shot_in(project, shot_id)["pick"]:
            raise ValueError("请先为该镜头选片")
        elif replace_plan and has_edit_content(project["draft"]) and not confirms_rebuild(query):
            raise ValueError("重建会替换现有分镜，请明确确认重建")
        elif replace_plan and (not cloud or len(query) > 2000 or any(s["locked"] for s in project["draft"]["shots"])):
            raise ValueError("重新规划需要授权、有效需求且没有锁定镜头")
        elif mode == "full" and not replace_plan and not project["draft"]["shots"]:
            raise ValueError("请先描述剪辑需求或添加镜头")

        workflow_id = previous["id"] if continue_run else uuid4().hex
        signature = project["source_signature"]
        if signature != source_signature(media["path"]):
            raise ValueError("原片已改变，请重新导入")
        if export:
            frozen = fingerprint(project["draft"], signature)
            state = {"id": workflow_id, "mode": "render", "status": "rendering", "message": "已确认，准备渲染",
                     "confirmed_revision": expected, "assembly": frozen, "requires_cloud": False}
        elif continue_run:
            state = {**previous, "status": "running", "job_id": None, "message": "继续处理初剪",
                     "auto_route": previous.get("auto_route") or body.get("auto_route") is True}
        else:
            state = {"id": workflow_id, "mode": mode, "shot_id": shot_id, "status": "running", "message": "准备剪辑任务",
                     "prompt": query, "route": body.get("route"), "auto_route": body.get("auto_route") is True,
                     "plan_pending": replace_plan, "plan_revision": expected,
                     "requires_cloud": cloud, "shots": {} if replace_plan else previous.get("shots", {})}
            if mode == "tools":
                state["workspace_context"] = {"selected_clip_ids": focused, "sequence_playhead": playhead}
        state["attempt_id"] = uuid4().hex

        def begin(p):
            if (p["run"] or {}).get("status") in PROJECT_LIVE:
                raise ProjectConflict("当前项目已有后台任务")
            p["run"] = state
            return ("export.confirmed" if export else "run.started", state["message"], shot_id, None)
        confirm_key = body.get("request_id") if export else None
        if confirm_key is not None and (not isinstance(confirm_key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}", confirm_key)):
            raise ValueError("导出请求编号无效")
        prepared = PROJECTS.change(project_id, begin, expected=expected, request_id=confirm_key,
                                   request_hash=fingerprint("confirm_export", expected))
        if prepared["run"]["id"] != workflow_id:
            return {"project": public_project(prepared)}

        async def operation(key):
            metadata = await run_sync(VideoReader().read_metadata, media["path"])
            if export:
                output = DATA / "project_outputs" / project_id / key / "cutliner.mp4"
                def sources_unchanged():
                    return source_signature(metadata.file_path) == signature and all(
                        source_signature(sequence_assets[media_id]["path"]) == expected_signature
                        for media_id, expected_signature in sequence_signatures.items())
                chosen = [s for s in project["draft"]["shots"] if s["pick"]]
                audio_routes = {"dialogue", "audio_visual", "hybrid"}
                audio_required = [s["route"] in audio_routes
                                  or project.get("checks", {}).get(s["id"], {}).get("requires_audio", False)
                                  or RUNS.get(s["pick"]["run_id"], {}).get("route") in audio_routes for s in chosen]
                def progress(kind, i, message):
                    shot_id = chosen[i]["id"] if not sequence else None
                    event_update(PROJECTS, project_id, workflow_id, lambda p, r: (kind, message, shot_id, None))
                    job_event(key, {"stage_id": "export", "message": message})
                if sequence:
                    await run_sync(render_video_timeline, sequence, sequence_assets, output, (media["width"], media["height"]),
                                   lambda i, n: progress("render.progress", i-1, f"正在渲染时间线 {i}/{n}"))
                else:
                    await render_confirmed(metadata.file_path, picks, output, progress, audio_required)
                checkpoint()
                output_signature = source_signature(output)
                if not sources_unchanged():
                    raise ValueError("原片在渲染期间已改变，未交付")
                artifact = await run_sync(describe_media, output, role="artifact")
                def publish(current, run):
                    if (current["revision"] != expected or fingerprint(current["draft"], signature) != frozen
                            or run["status"] != "rendering"):
                        run.update(status="needs_input", message="时间线已更新，旧成片未交付")
                        return ("delivery.stale", run["message"], None, None)
                    if source_signature(output) != output_signature or not sources_unchanged():
                        raise ValueError("成片或原片已改变，未交付")
                    current["deliveries"][str(expected)] = {"media": artifact, "revision": expected,
                        "review_status": "manual_included" if sequence or any(project.get("checks", {}).get(s["id"], {}).get("status") == "manual"
                                                                  for s in chosen) else "agent"}
                    run.update(status="delivered", message="成片已交付")
                    return ("delivery.ready", run["message"], None, None)
                with LOCK:
                    checkpoint()
                    result = event_update(PROJECTS, project_id, workflow_id, publish, catalog_asset=artifact)
                    if result["run"]["status"] == "delivered":
                        MEDIA[artifact["id"]] = artifact
                return {"message": result["run"]["message"], "project_id": project_id}

            async def search(task, route, allow, notify):
                outcome = await retrieve_task(metadata, task, route, {"allow_cloud": allow, "cloud_planning": allow},
                                              lambda event: notify(event.get("message", "正在检索")))
                return outcome["run"]
            def existing(run_id, meta):
                run = RUNS.get(run_id)
                if run and read_json(Path(run["path"])/"retrieval.json", {}).get("source_signature") == source_signature(meta.file_path):
                    return run
            search.existing = existing
            directory = DATA / "project_work" / key
            def notify(message):
                job_event(key, {"stage_id": "review", "message": message})
            if mode == "tools":
                gateway = editing_tool_gateway(project_id, workflow_id, media, metadata, search, directory, notify, cloud, state["prompt"])
                checked = await execute_tools(PROJECTS, project_id, workflow_id, state["prompt"], state.get("shot_id"),
                                              expected, gateway, notify, state.get("workspace_context"),
                                              expected_checks=prepared.get("checks", {}))
            else:
                checked = await execute_edit(PROJECTS, project_id, workflow_id, metadata, cloud, search, project_candidate,
                                             directory, notify)
            return {**checked, "project_id": project_id}
        try:
            launched = JOB_MANAGER.submit(COLLAB_JOB, operation, {"media_id": media["id"], "query": query},
                                           source_signature=signature, scope={"project_id": project_id, "workflow_id": workflow_id},
                                           requires_cloud=cloud and not export)
        except Exception:
            def fail(_, current):
                current.update(status="failed", message="未能启动后台任务")
                return ("run.failed", current["message"], None, None)
            event_update(PROJECTS, project_id, workflow_id, fail)
            raise
        def attach(_, current):
            current["job_id"] = launched["job_id"]
            return ("run.attached", "工作任务已登记", None, None)
        launched["project"] = public_project(event_update(PROJECTS, project_id, workflow_id, attach))
        return launched


def control_project(project_id, body):
    action = body.get("action")
    with LOCK:
        project = PROJECTS.get(project_id)
        run = project["run"] or {}
        if not run or body.get("run_id") != run["id"]:
            raise ProjectConflict("任务已变化")
        if action == "resume":
            return launch_project(project_id, body, continue_run=True)
        if action not in ("pause", "cancel") or run["status"] not in PROJECT_LIVE or (action == "pause" and run["status"] != "running"):
            raise ValueError("当前任务不能执行该操作")
        def change(_, state):
            state.update(status="pausing" if action == "pause" else "cancelling",
                         message="完成本步骤后暂停" if action == "pause" else "正在停止任务")
            return ("run." + state["status"], state["message"], None, None)
        result = event_update(PROJECTS, project_id, run["id"], change)
        if action == "cancel" and run.get("job_id"):
            JOB_MANAGER.cancel(run["job_id"])
        return {"project": public_project(result)}


class Handler(BaseHTTPRequestHandler):
    server_version = "Cutliner/0.1"

    def log_message(self, fmt, *args):
        if self.path.startswith(("/api/jobs/", "/api/thumb/")):
            return
        print(fmt % args)

    def valid_host(self):
        return self.headers.get("Host", "").split(":")[0] in {"127.0.0.1", "localhost"}

    def send_json(self, data, status=200, *, etag=None):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if etag:
            self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def send_project_stream(self, project_id, after):
        if not STREAM_SLOTS.acquire(blocking=False):
            return self.send_json({"error": "实时连接已满，稍后重试"}, 503)
        try:
            generation = PROJECTS.event_generation()
            batch = PROJECTS.event_batch(project_id, after, AGUI_PAGE_SIZE)
            if after > batch[0]["event_seq"]:
                return self.send_json({"error": "项目事件序号已变化，请重新打开项目"}, 409)
            try:
                self.close_connection = True
                self.connection.settimeout(15)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store, no-transform")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                for frame in project_stream(PROJECTS, project_id, generation, batch, public_project):
                    self.wfile.write(frame)
                    self.wfile.flush()
            except OSError:
                pass  # Client switched projects, disconnected, or stopped reading.
            except Exception as error:
                # The response has already started. Disconnect so clients can
                # resume from the committed cursor rather than sending JSON here.
                self.log_error("Project stream closed: %s", type(error).__name__)
        finally:
            STREAM_SLOTS.release()

    def do_GET(self):
        if not self.valid_host():
            return self.send_json({"error": "Invalid host"}, 403)
        parsed = urlparse(self.path)
        parts = parsed.path.strip("/").split("/")
        try:
            if parsed.path == "/api/health":
                try:
                    if STORE:
                        with STORE.connection() as connection:
                            connection.execute("SELECT 1").fetchone()
                    return self.send_json({"status": "ok", "database": STORE.backend if STORE else "legacy"})
                except Exception:
                    return self.send_json({"status": "unavailable", "error": "数据库暂不可用"}, 503)
            if parsed.path == "/api/bootstrap":
                with LOCK:
                    active = next((j for j in JOBS.values() if j["status"] in ACTIVE), None)
                    latest = max(JOBS.values(), key=lambda j: j.get("started", 0), default=None)
                    job_stamps = tuple((j["id"], j["status"], j.get("event_seq"), j.get("started"), j.get("finished"))
                                       for j in (active, latest) if j)
                    stamp = hash((tuple((k, m.get("updated_at")) for k, m in MEDIA.items() if m.get("role", "source") == "source"),
                                  tuple((k, r.get("updated_at")) for k, r in RUNS.items()), job_stamps))
                    etag = f'"{INSTANCE_ID}-{stamp:x}"'
                    if self.headers.get("If-None-Match") == etag:
                        self.send_response(304)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("ETag", etag)
                        self.end_headers()
                        return
                    runs = sorted(RUNS.values(), key=lambda run: run.get("updated_at", 0), reverse=True)
                    media = sorted((item for item in MEDIA.values() if item.get("role", "source") == "source"),
                                   key=lambda item: (not item.get("favorite", False), -item.get("updated_at", 0), item["name"]))
                    active_job = JOB_MANAGER.public(active["id"]) if active else None
                    latest_job = JOB_MANAGER.public(latest["id"]) if latest else None
                return self.send_json({"token": TOKEN, "media": [m for m in media if not m.get("library_hidden")],
                    "hidden_media": [m for m in media if m.get("library_hidden")], "runs": runs,
                    "instance_id": INSTANCE_ID,
                    "features": {"dialogue": True, "agent_workflow": framework_available(),
                                 "collaborative_edit": framework_available(), "multitrack_edit": framework_available(), "ag_ui": True},
                    "events": [{"value": k, "label": v} for k, v in EVENT_NAMES.items()],
                    "active_job": active_job, "latest_job": latest_job}, etag=etag)
            if len(parts) in (3, 4) and parts[:2] == ["api", "edit-projects"]:
                if self.headers.get("X-Studio-Token") != TOKEN:
                    return self.send_json({"error": "本地请求验证失败，请刷新页面"}, 403)
                if len(parts) == 3:
                    return self.send_json(public_project(PROJECTS.get(parts[2])))
                if parts[3] == "stream":
                    params = parse_qs(parsed.query)
                    after = int(params.get("after", [self.headers.get("Last-Event-ID") or "0"])[0])
                    if not 0 <= after < 2**53:
                        raise ValueError("事件游标超出范围")
                    return self.send_project_stream(parts[2], after)
                if parts[3] == "events":
                    params = parse_qs(parsed.query)
                    after, limit = int(params.get("after", ["0"])[0]), int(params.get("limit", ["100"])[0])
                    if not 0 <= after < 2**63 or not 1 <= limit <= 200:
                        raise ValueError("事件游标或分页大小超出范围")
                    return self.send_json(PROJECTS.events(parts[2], after, limit))
            if parts == ["api", "agent", "edit-tools"]:
                if self.headers.get("X-Studio-Token") != TOKEN:
                    return self.send_json({"error": "本地请求验证失败，请刷新页面"}, 403)
                return self.send_json({"tools": schema_catalog()})
            if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                with LOCK:
                    return self.send_json({**JOB_MANAGER.public(parts[2]), "instance_id": INSTANCE_ID})
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "events":
                if self.headers.get("X-Studio-Token") != TOKEN:
                    return self.send_json({"error": "本地请求验证失败，请刷新页面"}, 403)
                params = parse_qs(parsed.query)
                after = int(params.get("after", ["0"])[0])
                limit = int(params.get("limit", ["100"])[0])
                if not 0 <= after < 2**63 or not 1 <= limit <= 200:
                    raise ValueError("事件游标或分页大小超出范围")
                with LOCK:
                    job = JOBS[parts[2]]
                    if job["kind"] != REFINE_JOB or STORE is None:
                        return self.send_json({"error": "任务没有可读取的工作流事件"}, 404)
                    result = STORE.agent_events(parts[2], after=after, limit=limit)
                    result.update(job_id=parts[2], status=job["status"])
                return self.send_json(result)
            if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                run = load_run(Path(RUNS[parts[2]]["path"]))
                if run is None:
                    return self.send_json({"error": "原素材不可用，请检查本地文件"}, 404)
                return self.send_json(run)
            if len(parts) == 4 and parts[:2] == ["api", "transcripts"] and parts[3] in {"srt", "txt"}:
                run = RUNS[parts[2]]
                key = read_json(Path(run["path"]) / "retrieval.json", {}).get("transcript", {}).get("key", "")
                path = DATA / "transcripts" / key / f"transcript.{parts[3]}"
                if not re.fullmatch(r"[a-f0-9]{64}", key) or not path.is_file():
                    return self.send_json({"error": "字幕文件不可用"}, 404)
                return self.send_file(path)
            if len(parts) == 3 and parts[:2] == ["api", "media"]:
                return self.send_file(Path(registered_media(parts[2])["path"]))
            if len(parts) == 3 and parts[:2] == ["api", "preview"]:
                params = parse_qs(parsed.query)
                start = float(params.get("start", ["nan"])[0])
                end = float(params.get("end", ["nan"])[0])
                return self.send_file(compatible_preview(registered_media(parts[2]), start, end))
            if len(parts) == 3 and parts[:2] == ["api", "thumb"]:
                media = registered_media(parts[2])
                at = float(parse_qs(parsed.query).get("t", ["1"])[0])
                if not math.isfinite(at):
                    raise ValueError("Invalid time")
                at = max(0, min(at, media["duration"] - 0.04))
                folder = DATA / "thumbs"
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"{media['id']}_{at:.2f}.jpg"
                if not target.exists():
                    capture = cv2.VideoCapture(media["path"])
                    try:
                        capture.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
                        ok, frame = capture.read()
                        if not ok:
                            raise ValueError("无法解码缩略图")
                        frame = _display_frame(frame, capture, max_side=640)
                        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
                        if not ok:
                            raise ValueError("无法保存缩略图")
                        temporary = folder / f".{uuid4().hex}.tmp"
                        try:
                            temporary.write_bytes(encoded.tobytes())
                            temporary.replace(target)
                        finally:
                            temporary.unlink(missing_ok=True)
                    finally:
                        capture.release()
                return self.send_file(target)
            if len(parts) == 3 and parts[:2] == ["api", "waveform"]:
                media = registered_media(parts[2])
                folder = DATA / "waveforms"
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / (media["id"] + ".v2.json")
                result = read_json(target)
                if result is None:
                    duration = min(21600., media["duration"])
                    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", media["path"], "-t", str(duration), "-vn", "-ac", "1", "-ar", "1000", "-f", "s16le", "pipe:1"]
                    try:
                        process = subprocess.run(command, capture_output=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    except subprocess.TimeoutExpired as error:
                        raise ValueError("音轨预览超时") from error
                    samples = np.frombuffer(process.stdout, dtype=np.int16).astype(np.float32)
                    peaks = [float(np.sqrt(np.mean(x * x))) if x.size else 0. for x in np.array_split(samples, 220)]
                    maximum = max(peaks) or 1.
                    result = {"values": [round(x / maximum, 4) for x in peaks], "has_audio": bool(samples.size), "duration": duration}
                    save_json(target, result)
                return self.send_json(result)
            if parsed.path.startswith("/api/"):
                return self.send_json({"error": "Not found"}, 404)
            requested = (DIST / parsed.path.lstrip("/")).resolve()
            if not requested.is_relative_to(DIST.resolve()):
                return self.send_json({"error": "Forbidden"}, 403)
            return self.send_file(requested if requested.is_file() else DIST / "index.html")
        except (KeyError, StopIteration):
            self.send_json({"error": "资源不存在，请刷新素材库"}, 404)
        except (ValueError, OSError) as error:
            self.send_json({"error": str(error)[:500]}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            if not storage_error(error):
                raise
            self.send_json({"error": "数据库暂不可用"}, 503)

    def do_POST(self):
        if not self.valid_host() or self.headers.get("X-Studio-Token") != TOKEN or (self.headers.get("Origin") and self.headers["Origin"] not in ALLOWED_ORIGINS):
            return self.send_json({"error": "本地请求验证失败，请刷新页面"}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.path == "/api/import/upload":
                if not 0 < length <= 4 * 1024**3:
                    raise ValueError("文件须小于 4 GB；更大素材请通过本地路径导入")
                encoded_name = self.headers.get("X-Filename-Encoded")
                name = Path(unquote(encoded_name) if encoded_name is not None else self.headers.get("X-Filename", "video.mp4")).name
                suffix = Path(name).suffix.lower()
                if suffix not in VIDEO_SUFFIXES:
                    raise ValueError("不支持的视频格式")
                folder = DATA / "imports"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / (uuid4().hex + suffix)
                remaining = length
                try:
                    with path.open("xb") as stream:
                        while remaining:
                            chunk = self.rfile.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError("上传中断")
                            stream.write(chunk)
                            remaining -= len(chunk)
                    item = register_media(path, name)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
                return self.send_json({"media": item}, 201)
            if not 0 < length <= 32768:
                raise ValueError("请求内容无效")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("请求内容必须为对象")
            parts = urlparse(self.path).path.strip("/").split("/")
            if parts == ["api", "edit-projects"]:
                return self.send_json(public_project(load_project_for_media(body.get("media_id"), body.get("legacy_draft"))))
            if len(parts) == 4 and parts[:2] == ["api", "edit-projects"]:
                project_id, method = parts[2:]
                if method == "commands":
                    return self.send_json(project_command(project_id, body))
                if method == "runs":
                    return self.send_json(launch_project(project_id, body), 202)
                if method == "control":
                    return self.send_json(control_project(project_id, body))
                if method == "confirm-export":
                    return self.send_json(launch_project(project_id, body, export=True), 202)
            if len(parts) == 4 and parts[:2] == ["api", "media"] and parts[3] == "preferences":
                return self.send_json({"media": update_media(parts[2], body)})
            if len(parts) == 4 and parts[:2] == ["api", "jobs"]:
                if parts[3] == "cancel":
                    return self.send_json(JOB_MANAGER.cancel(parts[2]))
                if parts[3] == "retry":
                    return self.send_json(retry_job(parts[2], body), 202)
            if self.path == "/api/import/path":
                return self.send_json({"media": register_media(str(body.get("path", "")).strip().strip('"'), reveal=True)})
            if self.path == "/api/retrieve":
                if body.get("media_id") not in MEDIA:
                    raise ValueError("请先导入素材")
                return self.send_json(spawn_job("retrieval", body), 202)
            if self.path == "/api/auto-edit":
                if body.get("media_id") not in MEDIA:
                    raise ValueError("请先导入素材")
                if body.get("allow_cloud") is not True:
                    raise ValueError("请先授权本次云端解析与复核")
                if not 0 < len(str(body.get("query", "")).strip()) <= 2000:
                    raise ValueError("请填写 1–2000 字的剪辑需求")
                return self.send_json(spawn_job("auto_edit", body), 202)
            if self.path == "/api/agent/refine-shot":
                return self.send_json(submit_refine_shot(body), 202)
            if self.path in {"/api/storyboard/plan", "/api/storyboard/export"}:
                if body.get("media_id") not in MEDIA:
                    raise ValueError("请先导入素材")
                kind = "storyboard_plan" if self.path.endswith("/plan") else "storyboard_export"
                if kind == "storyboard_export" and body.get("confirm_export") is not True:
                    raise ValueError("请先明确确认导出")
                return self.send_json(spawn_job(kind, body), 202)
            if self.path in {"/api/review", "/api/export"}:
                if body.get("run_id") not in RUNS:
                    raise ValueError("请先选择有效的检索结果")
                if body.get("confirm_export") is not True:
                    raise ValueError("请先明确确认导出")
                if self.path == "/api/review" and body.get("allow_cloud") is not True:
                    raise ValueError("请先授权当前范围的云端复核")
                run = RUNS[body["run_id"]]
                meta = VideoReader().read_metadata(MEDIA[run["media_id"]]["path"])
                operation_candidates(run, body, meta)
                if self.path == "/api/export" and not body.get("candidate_id"):
                    raise ValueError("请选择要导出的片段")
                return self.send_json(spawn_job("review" if self.path.endswith("review") else "export", body), 202)
            self.send_json({"error": "Not found"}, 404)
        except ProjectConflict as error:
            self.send_json({"error": str(error)}, 409)
        except (ValueError, OSError, KeyError) as error:
            self.send_json({"error": str(error)[:500]}, 400)
        except Exception as error:
            if not storage_error(error):
                raise
            self.send_json({"error": "数据库暂不可用"}, 503)

    def send_file(self, path):
        if not path.is_file():
            return self.send_json({"error": "请先在 frontend 中执行 npm run build"}, 404)
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        header = self.headers.get("Range", "")
        if header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
            if not match or not any(match.groups()):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            a, b = match.groups()
            if a:
                start, end = int(a), min(int(b), end) if b else end
            else:
                start = max(0, size - int(b))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "private, max-age=3600" if path.suffix in {".jpg", ".mp4"} else "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    data = stream.read(min(256 * 1024, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def main():
    global DATA, RUNS_DIR, STORE, JOB_MANAGER, PROJECTS
    cli = argparse.ArgumentParser(description="Cutliner local web workspace")
    cli.add_argument("--port", type=int, default=7861)
    cli.add_argument("--data-dir", type=Path, default=os.getenv("CUTLINER_DATA_DIR"))
    cli.add_argument("--runs-dir", type=Path, default=os.getenv("CUTLINER_RUNS_DIR"))
    args = cli.parse_args()
    if not 1 <= args.port <= 65535:
        cli.error("port must be between 1 and 65535")
    if args.data_dir:
        DATA = args.data_dir.resolve()
    RUNS_DIR = args.runs_dir.resolve() if args.runs_dir else (DATA / "runs" if args.data_dir else ROOT / "runs")
    DATA.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    STORE = StudioStore(DATA / "cutliner.sqlite3", os.getenv("CUTLINER_DATABASE_URL", ""))
    try:
        STORE.initialize()
    except Exception as error:
        raise SystemExit(f"Could not start {STORE.backend} storage ({type(error).__name__}); check local database configuration.") from None
    PROJECTS = EditProjects(STORE)
    JOB_MANAGER = StudioJobs(DATA / "jobs", JOBS, LOCK, BUSY, on_terminal=terminal_job, on_restore=restore_job, store=STORE)
    ALLOWED_ORIGINS.update((f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    try:
        seed_library()
        JOB_MANAGER.restore()
        PROJECTS.recover()
        print(f"cutliner: http://127.0.0.1:{args.port} · {STORE.backend}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        JOB_MANAGER.close()


if __name__ == "__main__":
    main()
