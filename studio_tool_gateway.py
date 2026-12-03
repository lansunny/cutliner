"""Connect validated Agent tools to project state, media, and the workbench."""

import re
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from mini_agent.video import collab_edit
from mini_agent.video.collab_edit import (
    Draft, assembly_issues, current_delivery, current_shot_work, event_update, execute_edit, plan_draft, shot_in,
)
from mini_agent.video.edit_timeline import timeline_clips, timeline_length
from mini_agent.video.edit_tools import ToolError, apply_tools, confirms_rebuild, has_edit_content, project_version
from mini_agent.video.job_control import checkpoint, run_sync
from mini_agent.video.media_identity import media_id
from mini_agent.video.reader import VideoReader
from mini_agent.video.schemas import ClipCandidate, VideoMetadata
from mini_agent.video.sequence_controls import TrimClip
from mini_agent.video.studio_history import source_signature
from studio_editing import ProjectEditing, replace_draft, retrieval_signature
from studio_projects import ProjectConflict, fingerprint


def _public_asset(item):
    return {k: item[k] for k in ("id", "name", "duration", "favorite")} | {
        "hidden": bool(item.get("library_hidden")),
    }


@dataclass(slots=True, kw_only=True)
class EditingToolGateway:
    editing: ProjectEditing
    project_id: str
    workflow_id: str
    source_media: dict
    metadata: VideoMetadata
    search: Callable
    directory: Path
    notify: Callable[[str], None]
    cloud: bool
    instruction: str
    media_index: dict[str, dict]
    lock: AbstractContextManager
    describe_media: Callable
    media_preferences: Callable
    _source_signature: dict = field(init=False, repr=False)
    _legacy_history: bool = field(init=False, repr=False)

    def __post_init__(self):
        self._source_signature = self.editing.repo.get(self.project_id)["source_signature"]
        default = self.editing.repo.for_media(self.source_media["id"])
        self._legacy_history = bool(default and default["id"] == self.project_id)

    def _visible_run(self, run):
        return run.get("project_id") == self.project_id or (not run.get("project_id") and self._legacy_history)

    def _source_ok(self):
        checkpoint()
        if source_signature(self.metadata.file_path) != self._source_signature:
            raise ProjectConflict("原片已改变，请重新导入")

    def _commit(self, snapshot, operation, **options):
        """Recheck workflow and review state inside the same transaction as the write."""
        def checked(current, run):
            self._source_ok()
            if run["status"] != "running" or project_version(current) != project_version(snapshot):
                raise ProjectConflict("任务已暂停，或项目、复核及记忆状态已变化")
            return operation(current, run)

        return event_update(self.editing.repo, self.project_id, self.workflow_id, checked,
                            expected=snapshot["revision"], **options)

    def _run(self, run_id):
        run = self.editing.runs.get(run_id)
        if (not run or not self._visible_run(run) or run["media_id"] != self.source_media["id"]
                or retrieval_signature(run) != self._source_signature):
            raise ToolError("候选检索不属于当前素材或已失效")
        return run

    def candidates(self, project, shot_id, run_id):
        self._source_ok()
        shot = shot_in(project, shot_id)
        if not shot:
            raise ToolError("工具引用的镜头不存在")
        work = current_shot_work(project, shot) or {}
        run_id = run_id or work.get("retrieval_id") or (shot["pick"] or {}).get("run_id") or project.get("last_query_run")
        if not run_id and not project.get("task_candidate_floor"):
            with self.lock:
                latest = max((run for run in self.editing.runs.values()
                              if run["media_id"] == self.source_media["id"] and self._visible_run(run)),
                             key=lambda run: run["updated_at"], default=None)
            run_id = latest["id"] if latest else None
        if not run_id:
            return {"run_id": None, "candidates": [], "message": "还没有候选，可先检索该镜头"}
        run = self._run(run_id)
        return {"run_id": run_id, "query": run["request"], "candidates": [
            {"candidate_id": row["candidate_id"], "start": row["start_seconds"], "end": row["end_seconds"],
             "evidence": [ev["label"][:120] for ev in row.get("model_evidence", [])[:3]]}
            for row in run["candidates"][:12]
        ]}

    def _candidate(self, _draft, _shot_id, run_id, candidate_id):
        run = self._run(run_id)
        found = next((row for row in run["candidates"] if row["candidate_id"] == candidate_id), None)
        if found is None:
            raise ToolError("检索结果里没有这个候选")
        return {"run_id": run_id, "candidate_id": candidate_id,
                "title": run.get("request") or "候选片段",
                "start": found["start_seconds"], "end": found["end_seconds"]}

    def verify_candidate_label(self, run_id, candidate_id, label):
        matches = [row["candidate_id"] for row in self._run(run_id)["candidates"] if label == row["candidate_id"]
                   or any(entry["label"] == label for entry in row.get("model_evidence", []))]
        if matches != [candidate_id]:
            raise ToolError("候选代号没有唯一对应的编号，请核对候选或向用户询问。")

    def write(self, snapshot, commands):
        self._source_ok()
        splits = []
        def selectable(draft, shot_id, run_id, candidate_id):
            if snapshot.get("task_candidate_floor"):
                current = {snapshot.get("last_query_run"), *(entry.get("retrieval_id")
                           for entry in (snapshot.get("run") or {}).get("shots", {}).values())}
                if run_id not in current:
                    raise ToolError("候选来自旧任务目标，请先重新检索")
            return self._candidate(draft, shot_id, run_id, candidate_id)
        revised = apply_tools(
            snapshot["draft"], commands, selectable,
            lambda pick: self.editing.validate_pick(pick, self.source_media, self.project_id),
            lambda revision: self.editing.repo.revision(self.project_id, revision),
            media_id=self.source_media["id"], resolve_media=self.editing.media_by_id, splits=splits,
        )
        if revised.get("sequence"):
            self.editing.timeline_sources(timeline_clips(revised, self.source_media["id"]))
        changed = Draft.model_validate(snapshot["draft"]).model_dump(mode="json") != revised

        def edit(project, _run):
            targets = {(kind, getattr(args, kind)) for _, args in commands
                       for kind in ("clip_id", "shot_id") if getattr(args, kind, None)}
            action = dict(targets) if len(targets) == 1 else None
            if action:
                if any(name == "split_video_clip" for name, _ in commands):
                    action = None
                else:
                    clip = next((c for c in timeline_clips(revised, self.source_media["id"])
                                 if action.get("clip_id") == c["id"] or
                                 action.get("shot_id") and action["shot_id"] == c.get("shot_id")), None)
                    if clip:
                        action["range"] = [clip["start"], clip["end"]]
            event = {"tools": [name for name, _ in commands], "target_ids": sorted({key for _, key in targets})}
            if splits:
                event["splits"] = splits
            if changed:
                replace_draft(project, revised)
                event["action"] = action
            return ("tools.applied" if changed else "tools.no_change", "Agent 剪辑工具已提交" if changed else "未产生新的剪辑修改", None,
                    event)

        return self._commit(snapshot, edit)

    def media(self, args):
        query = args.query.strip().casefold()
        with self.lock:
            rows = [_public_asset(item) for item in self.media_index.values() if item.get("role") == "source"
                    and (args.include_hidden or not item.get("library_hidden"))
                    and (query in item["name"].casefold() or query in item["filename"].casefold())]
        return {"media": rows[:60], "total": len(rows)}

    def history(self, args):
        key = args.media_id or self.source_media["id"]
        with self.lock:
            if self.media_index.get(key, {}).get("role") != "source":
                raise ToolError("素材不存在")
            rows = sorted((run for run in self.editing.runs.values() if run["media_id"] == key and self._visible_run(run)),
                          key=lambda run: run.get("updated_at", 0), reverse=True)
        return {"runs": [{"run_id": run["id"], "query": run["request"], "candidate_count": len(run["candidates"])}
                         for run in rows[:30]]}

    async def catalog(self, snapshot, name, args):
        imported = None
        if name == "import_media_path":
            path = Path(args.path)
            suffix = r"(?=$|[\s\"'`，。；、,;）)\]])"
            if not path.is_absolute() or ".." in path.parts or not re.search(re.escape(args.path) + suffix, self.instruction):
                raise ToolError("请在本次指令中直接给出要导入的视频绝对路径")
            imported = await run_sync(self.describe_media, path)
        with self.lock:
            if imported:
                previous = self.media_index.get(imported["id"], imported)
                item = {**previous, "role": "source", "library_hidden": False, "updated_at": time.time()}
                if media_id(item["path"]) != item["id"]:
                    raise ToolError("文件导入期间发生变化")
                message = "已将指定视频加入素材库"
            else:
                changes = args.model_dump(exclude_none=True, exclude={"media_id"})
                item = self.media_preferences(self.media_index[args.media_id], changes)
                if changes.get("hidden") is True:
                    message = "已从素材库移除，原文件和序列引用仍保留"
                elif changes.get("hidden") is False:
                    message = "已恢复到素材库"
                else:
                    message = "素材信息已更新"
            latest = self._commit(
                snapshot, lambda _p, _run: ("catalog.changed", message, None, {"tools": [name]}), catalog_asset=item,
            )
            self.media_index[item["id"]] = item
        return {"ok": True, "media": _public_asset(item), "message": message}, latest

    def view(self, snapshot, name, args):
        if name == "layout_storyboard":
            nodes = args.model_dump()["nodes"]
            ids = [node["shot_id"] for node in nodes]
            if len(ids) != len(set(ids)) or not all(shot_in(snapshot, key) for key in ids):
                raise ToolError("画布位置只能引用互不重复的现有镜头")
            command, terminal = {"board_nodes": nodes}, False
        else:
            command, terminal = self._workspace_view(snapshot, args)
        message = "已同步工作台视图"
        latest = self._commit(
            snapshot, lambda _p, _run: ("workspace.view", message, None, {"tools": [name], "view": command}),
        )
        return {"ok": True, "message": message, "terminal": terminal}, latest

    def _workspace_view(self, snapshot, args):
        command = args.model_dump(exclude_none=True)
        if not command:
            raise ToolError("未指定需要更新的视图")
        terminal = False
        if args.open_media_id:
            if len(command) != 1 or self.editing.media_by_id(args.open_media_id).get("role") != "source":
                raise ToolError("切换素材必须单独执行，而且只能打开素材库中的视频")
            terminal = args.open_media_id != self.source_media["id"]
        if args.history_run_id:
            if len(command) != 1:
                raise ToolError("打开历史检索必须单独执行")
            self._run(args.history_run_id)
        if args.candidate_id or args.candidate_run_id:
            if not args.candidate_id or not args.candidate_run_id or set(command) - {"candidate_id", "candidate_run_id", "shot_id"}:
                raise ToolError("预览候选须同时提供检索与候选编号，不和其他视图操作混合")
            self._candidate(snapshot, args.shot_id, args.candidate_run_id, args.candidate_id)
        if args.shot_id and not shot_in(snapshot, args.shot_id):
            raise ToolError("选中的镜头不存在")

        clips = {clip["id"]: clip for clip in timeline_clips(snapshot["draft"], self.source_media["id"])}
        selected = args.clip_ids or []
        if len(selected) != len(set(selected)) or any(key not in clips for key in selected):
            raise ToolError("选中的序列片段不存在或重复")
        if args.monitor == "fine_tune" and len(selected) != 1:
            raise ToolError("原片精调必须指定一个序列片段")
        delivery = current_delivery(snapshot) if args.monitor == "delivery" else None
        if args.monitor == "delivery" and not delivery:
            raise ToolError("当前版本还没有成片，请先由用户确认导出")
        if args.monitor == "sequence" and not clips:
            raise ToolError("当前序列还没有能播放的片段")
        if args.position is not None or args.playing is not None:
            monitor = command.setdefault("monitor", "sequence" if selected else "source")
            limit = self._playback_limit(monitor, clips, selected, delivery)
            if args.position is not None and args.position > limit + 1e-6:
                raise ToolError("播放位置超出了对应素材的范围")
        return command, terminal

    def _playback_limit(self, monitor, clips, selected, delivery):
        if monitor == "sequence":
            if selected:
                return sum(clips[key]["end"] - clips[key]["start"] for key in selected)
            return timeline_length(clips.values())
        if monitor == "delivery":
            return delivery["media"]["duration"]
        if monitor == "fine_tune":
            return self.editing.media_by_id(clips[selected[0]]["media_id"])["duration"]
        return self.source_media["duration"]

    async def stage(self, snapshot, mode, shot_id):
        self._source_ok()
        repo = self.editing.repo
        baseline = snapshot["revision"], snapshot.get("checks")
        current = repo.get(self.project_id)
        if (current["revision"], current.get("checks")) != baseline:
            raise ProjectConflict("时间线已变化")
        shot = shot_in(current, shot_id)
        if mode == "full" and not current["draft"]["shots"]:
            raise ToolError("请先生成分镜计划")
        if mode != "full" and (not shot or (shot["locked"] and mode != "review")):
            raise ToolError("镜头不可用或已锁定")
        if mode in {"refine", "review"} and not shot["pick"]:
            raise ToolError("请先为该镜头选片")
        result = await execute_edit(
            repo, self.project_id, self.workflow_id, self.metadata, self.cloud, self.search,
            self.editing.candidate_for, self.directory / uuid4().hex, self.notify,
            scoped_mode=mode, scoped_shot=shot_id, scoped_baseline=baseline,
            scoped_context_revision=snapshot["context_revision"],
        )
        latest = repo.get(self.project_id)
        if (result.get("conflict") or (latest["revision"], latest.get("checks")) != (result["revision"], result["checks"])
                or latest["context_revision"] != snapshot["context_revision"]):
            raise ProjectConflict("时间线已变化，停止后续操作")
        result.pop("checks")
        if mode == "full":
            return result, latest
        return {**result, "revision": latest["revision"], "shot": shot_in(latest, shot_id)}, latest

    async def search_project(self, snapshot, query):
        self._source_ok()
        if not query.strip():
            raise ToolError("请填写检索内容")
        task, route = await collab_edit.parse_shot(
            {"target": query.strip(), "title": "", "visual_query_en": "", "route": "auto"}, self.metadata, self.cloud)
        if project_version(self.editing.repo.get(self.project_id)) != project_version(snapshot):
            raise ProjectConflict("项目已变化，请重新发起检索")
        key = fingerprint("project-search-v1", self._source_signature, task.model_dump(mode="json"), route, self.cloud)
        saved = self.editing.repo.evidence(self.project_id, key)
        result = self.search.existing(saved["run_id"], self.metadata) if saved else None
        if result is None:
            result = await self.search(task, route, self.cloud, self.notify)
            self.editing.repo.evidence(self.project_id, key, {"run_id": result["id"]})
        message = f"找到 {len(result['candidates'])} 个候选，未修改时间线"
        def update(project, _run):
            project["last_query_run"] = result["id"]
            return ("candidates.ready", message, None, {"retrieval_id": result["id"]})
        latest = self._commit(snapshot, update)
        return {"message": message, "run_id": result["id"],
                "candidates": [{k: row[k] for k in ("candidate_id", "start_seconds", "end_seconds")}
                               for row in result["candidates"][:12]]}, latest

    async def inspect_sequence(self, snapshot, args, *, refine):
        self._source_ok()
        clip = next((c for c in timeline_clips(snapshot["draft"], self.source_media["id"])
                     if c["id"] == args.clip_id), None)
        target = args.target.strip()
        if not clip or clip.get("shot_id") or not target:
            raise ToolError("请指定没有关联分镜的序列片段及明确的审核目标")
        asset = self.editing.media_by_id(clip["media_id"])
        signature = source_signature(asset["path"])
        if media_id(asset["path"]) != asset["id"]:
            raise ProjectConflict("该片段的原素材已改变")
        meta = await run_sync(VideoReader().read_metadata, asset["path"])
        task, _ = await collab_edit.parse_shot(
            {"target": target, "title": "", "visual_query_en": "", "route": "auto"}, meta, self.cloud)
        if task.audio_condition_type == "spoken_content":
            raise ToolError("对白片段请先通过对白检索分镜取证，再进行审核")
        candidate = ClipCandidate(candidate_id=clip["id"], start_seconds=clip["start"], end_seconds=clip["end"],
                                  relevance_score=0., evidence_source="manual_range")
        inspection = await collab_edit.inspect_pick(task, candidate, meta, self.directory / uuid4().hex,
                                                    self.cloud, self.notify, refine=refine)
        bounds = inspection.bounds
        if (inspection.verdict == "pass" and (not bounds or not 0 <= bounds[0] < bounds[1] <= meta.duration_seconds
                                               or inspection.candidate.candidate_id != candidate.candidate_id
                                               or not refine and bounds != (clip["start"], clip["end"]))):
            raise ToolError("复核返回的范围不适用于此片段")
        adjusted = refine and inspection.verdict == "pass" and bounds != (clip["start"], clip["end"])

        def update(project, _run):
            if source_signature(asset["path"]) != signature:
                raise ProjectConflict("该片段的原素材在核对期间已改变")
            if adjusted:
                revised = apply_tools(
                    project["draft"], [("trim_video_clip", TrimClip(clip_id=clip["id"], start=bounds[0], end=bounds[1]))], self._candidate,
                    lambda pick: self.editing.validate_pick(pick, self.source_media, self.project_id),
                    lambda version: self.editing.repo.revision(self.project_id, version),
                    media_id=self.source_media["id"], resolve_media=self.editing.media_by_id,
                )
                replace_draft(project, revised)
            expected_bounds = bounds if adjusted else (clip["start"], clip["end"])
            project.setdefault("sequence_reviews", {})[clip["id"]] = {
                "key": fingerprint(signature, expected_bounds, target), "target": target,
                "range": list(expected_bounds), "verdict": inspection.verdict, "reason": inspection.reason,
            }
            if project["sequence_reviews"] != snapshot.get("sequence_reviews", {}):
                project["context_revision"] += 1
            return ("tools.applied" if adjusted else "sequence.reviewed", inspection.reason, None,
                    {"action": {"clip_id": clip["id"], "range": list(bounds)} if adjusted else None,
                     "target_ids": [clip["id"]], "review_outcome": inspection.verdict,
                     "review_range": list(expected_bounds), "tools": ["refine_sequence_clip" if refine else "review_sequence_clip"]})
        latest = self._commit(snapshot, update)
        return {"message": inspection.reason, "verdict": inspection.verdict, "refined": bool(adjusted),
                "range": bounds}, latest

    async def plan(self, snapshot, prompt):
        self._source_ok()
        if any(shot["locked"] for shot in snapshot["draft"]["shots"]):
            raise ToolError("计划中存在锁定镜头，不能重建")
        if has_edit_content(snapshot["draft"]) and not confirms_rebuild(self.instruction):
            raise ToolError("重建会替换现有分镜。若确定，请发送「确认重建：你的剪辑需求」。")
        if not prompt.strip():
            raise ToolError("重新规划需要具体需求")
        self.notify("正在生成新的分镜计划")
        draft = await plan_draft(prompt.strip(), None)

        def install(project, run):
            project.update(draft=draft, checks={})
            run["shots"] = {}
            return ("plan.ready", "已提交新的分镜计划", None, None)

        latest = self._commit(snapshot, install)
        return {"ok": True, "draft": latest["draft"], "revision": latest["revision"], "message": "分镜计划已生成"}, latest

    def export_issues(self, snapshot):
        self._source_ok()
        issues = assembly_issues(snapshot)
        with self.editing.repo.store.connection() as conn:
            if issue := self.editing.repo.sessions.duration_issue(conn, snapshot):
                issues.append(issue)
        if not issues:
            self.editing.timeline_sources(timeline_clips(snapshot["draft"], self.source_media["id"]))
        return issues

    def downloads(self, snapshot):
        self._source_ok()
        items = []
        if delivered := current_delivery(snapshot):
            items.append({"label": "下载成片", "url": f"/api/media/{delivered['media']['id']}", "filename": "cutliner.mp4"})
        runs = dict.fromkeys([snapshot.get("last_query_run"), *[
            (current_shot_work(snapshot, shot) or {}).get("retrieval_id") or (shot.get("pick") or {}).get("run_id")
            for shot in snapshot["draft"]["shots"]]])
        for run_id in runs:
            if not run_id:
                continue
            try:
                run = self._run(run_id)
            except ToolError:
                continue
            if run.get("transcript"):
                items.append({"label": "下载字幕", "url": f"/api/transcripts/{run_id}/srt", "filename": "cutliner.srt"})
                break
        return items
