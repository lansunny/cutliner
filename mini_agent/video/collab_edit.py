"""One-source editing jobs. The workflow can propose edits; it cannot authorize delivery."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Never
from uuid import uuid4

import cv2
from openai import APIError
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mini_agent.config import Settings
from mini_agent.video.audio_integrity import verify_export_audio
from mini_agent.video.boundary_repair import apply_boundary_proposal
from mini_agent.video.dialogue import choose_dialogue
from mini_agent.video.edit_timeline import EditTimeline, MAX_VIDEO_CLIPS, timeline_clips, timeline_length
from mini_agent.video.edit_workflow import Identifier, Second, ShotWork, inspect_local, proposal_for
from mini_agent.video.job_control import checkpoint, run_sync
from mini_agent.video.media_identity import media_id
from mini_agent.video.neural_retriever import audio_evidence_for_candidate, route_task
from mini_agent.video.reader import VideoReader
from mini_agent.video.review_agent import VideoReviewAgent
from mini_agent.video.schemas import ClipCandidate, VideoTaskSpec
from mini_agent.video.storyboard import MAX_ASSEMBLY_SECONDS, MAX_SHOTS, plan_storyboard, render_storyboard
from mini_agent.video.studio_history import source_signature
from mini_agent.video.task_planner import VideoTaskPlanner
from studio_projects import ProjectConflict, fingerprint


JOB = "collaborative_edit"
LIVE = {"running", "pausing", "cancelling", "rendering"}
RESUMABLE = {"paused", "interrupted", "needs_input", "failed", "cancelled"}
LIMIT = 3


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: Identifier | None = None
    candidate_id: Identifier | None = None
    start: Second
    end: Second

    @model_validator(mode="after")
    def valid_pick(self):
        if self.end - self.start < .099999 or (self.run_id is None) != (self.candidate_id is None):
            raise ValueError("选段至少 0.1 秒，候选须同时指定检索及候选编号")
        return self


class Shot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Identifier
    title: str = Field(max_length=80)
    target: str = Field(default="", max_length=400)
    visual_query_en: str = Field(default="", max_length=400)
    required: bool = True
    locked: bool = False
    route: Literal["auto", "visual", "dialogue", "audio_visual", "hybrid"] = "auto"
    target_seconds: float | None = Field(default=None, ge=.1, le=300)
    pick: Pick | None = None


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(default="", max_length=2000)
    max_seconds: float | None = Field(default=None, ge=.1, le=MAX_ASSEMBLY_SECONDS)
    shots: list[Shot] = Field(default_factory=list, max_length=MAX_SHOTS)
    sequence: EditTimeline | None = None

    @model_validator(mode="after")
    def unique_shots(self):
        if len({s.id for s in self.shots}) != len(self.shots):
            raise ValueError("镜头编号重复")
        return self


def shot_in(project, key):
    return next((s for s in project["draft"]["shots"] if s["id"] == key), None)


def goal(shot):
    return shot["target"].strip() or shot["title"].strip() or shot["visual_query_en"].strip()


def search_scope(project, shot):
    return fingerprint("search-v1", model_profile(), project["source_signature"], goal(shot), shot["route"],
                       shot["visual_query_en"], shot["target_seconds"])


def proof_scope(project, shot):
    return fingerprint("proof-v1", search_scope(project, shot), shot["pick"])


@lru_cache(maxsize=1)
def model_profile():
    import os
    # Version the proof as well as the model expectation; never include credentials.
    return [os.getenv("DEEPSEEK_MODEL", "deepseek-chat"), os.getenv("QWEN_VL_MODEL", "qwen3-vl-flash"),
            *[os.getenv(k, "") for k in ("CUTLINER_ASR_MODEL", "CUTLINER_ASR_LANGUAGE", "CUTLINER_ASR_DEVICE")]]


def current_check(project, shot):
    entry = project.get("checks", {}).get(shot["id"], {})
    return entry if entry.get("key") == proof_scope(project, shot) else {}


def review_status(project, shot):
    status = current_check(project, shot).get("status")
    return status if status in {"agent", "manual"} else "pending"


def assembly_issues(project):
    draft = project["draft"]
    shots = draft["shots"]
    clips = timeline_clips(draft, project["media_id"])
    issues = []
    if not clips:
        issues.append("尚未选片")
    if len(clips) > MAX_VIDEO_CLIPS:
        issues.append(f"时间线最多可放置 {MAX_VIDEO_CLIPS} 个片段")
    for i, shot in enumerate(shots, 1):
        if shot["required"] and not shot["pick"]:
            issues.append(f"第{i}镜缺少必选片段")
        elif shot["pick"] and review_status(project, shot) not in ("agent", "manual"):
            issues.append(f"第{i}镜需要复核")
    total = timeline_length(clips)
    if total > (project["draft"]["max_seconds"] or MAX_ASSEMBLY_SECONDS) + 1e-6:
        issues.append("初剪超过总时长上限")
    return issues


def current_delivery(project):
    delivered = project.get("deliveries", {}).get(str(project["revision"]))
    if delivered and not any(current_check(project, shot).get("status") == "rejected"
                             for shot in project["draft"]["shots"] if shot["pick"]):
        media = delivered["media"]
        try:
            if media_id(media["path"]) == media["id"]:
                return delivered
        except OSError:
            pass
    return None


def current_shot_work(project, shot):
    run = project["run"] or {}
    work = run.get("shots", {}).get(shot["id"])
    if work and work.get("key") == search_scope(project, shot):
        if not work.get("pick_key") or work["pick_key"] == proof_scope(project, shot):
            return work
    return None


def public_project(project):
    run = project["run"] or {}
    public = {k: project[k] for k in ("id", "media_id", "revision", "event_seq", "draft", "run")}
    public.update(name=project.get("name", "默认剪辑"), goal=project.get("goal", ""),
                  context_revision=project.get("context_revision", 0), last_query_run=project.get("last_query_run"),
                  session_seq=project.get("session_seq", 0))
    public["checks"] = {s["id"]: review_status(project, s) for s in project["draft"]["shots"]}
    public["work"] = {k: work for k in run.get("shots", {})
                      if (s := shot_in(project, k)) and (work := current_shot_work(project, s))}
    public.update(delivery=current_delivery(project), issues=assembly_issues(project))
    return public


def event_update(repo, project_id, run_id, update, **persistence):
    def apply(project):
        run = project["run"]
        if not run or run["id"] != run_id:
            raise ProjectConflict("已切换执行任务")
        return update(project, run)
    return repo.change(project_id, apply, **persistence)


async def plan_draft(prompt, forced_route):
    text = prompt
    if forced_route == "dialogue":
        text += "\n优先按对白线索规划，但不要删除用户明确指定的画面或声音条件。"
    result = await plan_storyboard(text)
    return Draft(prompt=prompt, max_seconds=result.max_total_duration_seconds, shots=[
        Shot(id=uuid4().hex, route="dialogue" if forced_route == "dialogue" else "auto", **row.model_dump())
        for row in result.shots]).model_dump(mode="json")


async def parse_shot(shot, metadata, cloud, feedback=False):
    query = goal(shot)
    if not query:
        raise ValueError("请填写镜头目标")
    if not cloud:
        if shot["route"] == "dialogue":
            return VideoTaskSpec(query=query, audio_condition_type="spoken_content"), "dialogue"
        if shot["route"] not in {"auto", "visual"} or not shot["visual_query_en"].strip():
            raise ValueError("此镜头需要授权解析，或填写英文视觉查询")
        return VideoTaskSpec(query=query, visual_query_en=shot["visual_query_en"]), "visual"
    planner = VideoTaskPlanner(Settings.from_env())
    try:
        clue = "\n附加要求：上一轮候选都没通过，请用不同的检索表达，但不要放宽原始条件。" if feedback else ""
        task = await planner.parse_task(query + clue, metadata)
        # A retry changes retrieval cues, not the semantics passed to the reviewer.
        task = task.model_copy(update={"query": query})
    finally:
        await planner.close()
    if task.audio_condition_type == "spoken_content":
        if task.requires_extra_visual_grounding:
            raise ValueError("暂不支持用同一次检索同时定位具体台词和画面条件")
        if shot["route"] not in {"auto", "dialogue"}:
            raise ValueError("镜头要求具体对白，请使用对白检索")
        return task, "dialogue"
    route, _ = route_task(task)
    if shot["route"] not in {"auto", route}:
        raise ValueError("镜头指定的检索路径与需求不符")
    return task, route


@dataclass(frozen=True)
class ShotInspection:
    verdict: Literal["pass", "reject", "uncertain", "blocked"]
    reason: str
    candidate: ClipCandidate | None = None

    def __post_init__(self):
        if self.verdict in {"pass", "reject"} and self.candidate is None:
            raise ValueError("明确的复核结论必须绑定实际检查的选段")

    @property
    def bounds(self):
        return (self.candidate.start_seconds, self.candidate.end_seconds) if self.candidate is not None else None


def reviewed_pick(pick, inspection, duration, *, refine):
    if inspection.verdict != "pass":
        return None
    if pick.candidate_id and inspection.candidate.candidate_id != pick.candidate_id:
        raise ValueError("复核结果不属于当前候选")
    start, end = inspection.bounds
    if not refine and (start, end) != (pick.start, pick.end):
        raise ValueError("仅复核模式不采用新切点，请单独发起精调")
    selected = Pick.model_validate({**pick.model_dump(), "start": start, "end": end})
    if selected.end > duration + 1e-6:
        raise ValueError("复核范围超出源视频")
    return selected.model_dump(mode="json")


async def inspect_pick(task, candidate, meta, directory, cloud, notify, *, refine=True) -> ShotInspection:
    if task.audio_condition_type == "spoken_content":
        cues = [e for e in candidate.model_evidence if e.modality == "dialogue"]
        if not cues or any(e.start_seconds < candidate.start_seconds - .001
                           or e.end_seconds > candidate.end_seconds + .001 for e in cues):
            return ShotInspection("uncertain", "当前范围没有完整的对白证据")
        if not cloud:
            return ShotInspection("uncertain", "请人工核对对白，或授权文本复核")
        chosen, reason = await choose_dialogue(task.query, [candidate])
        if not chosen:
            return ShotInspection("uncertain", reason)
        if refine:
            work = ShotWork(meta, candidate, task, source_signature(meta.file_path))
            bounds = proposal_for(work, inspect_local(work))["proposed"]
            if bounds:
                candidate = candidate.model_copy(update={"start_seconds": bounds["start"], "end_seconds": bounds["end"]})
        return ShotInspection("pass", "字幕语义及完整时间范围已核对", candidate)
    if not cloud:
        return ShotInspection("uncertain", "请人工核对当前范围，或授权语义复核")
    agent = VideoReviewAgent(Settings.from_env())
    try:
        arguments = {"initial_av_evidence": audio_evidence_for_candidate(candidate, meta.file_path)}
        verdict = await agent.review_interval(task, meta.file_path, candidate.candidate_id, directory,
                                              candidate.start_seconds, candidate.end_seconds,
                                              allow_boundary_repair=refine, **arguments)
        if verdict.blocked_by_provider:
            return ShotInspection("blocked", "模型服务拦截，未重复发送画面")
        if verdict.boundary_proposal:
            if not refine:
                return ShotInspection("uncertain", "仅复核模式不采用新切点，请单独发起精调")
            checkpoint()
            notify("已提出新切点，正在复核实际范围")
            try:
                candidate = apply_boundary_proposal(candidate, verdict.boundary_proposal, meta)
            except ValueError:
                return ShotInspection("uncertain", "切点建议与观察帧不符")
            verdict = await agent.review_interval(task, meta.file_path, candidate.candidate_id, directory.parent / "refined",
                                                  candidate.start_seconds, candidate.end_seconds,
                                                  initial_av_evidence=audio_evidence_for_candidate(candidate, meta.file_path))
            if verdict.blocked_by_provider:
                return ShotInspection("blocked", "模型服务拦截，未重复发送画面")
        if verdict.verdict == "pass":
            return ShotInspection("pass", verdict.reason[:300], candidate)
        if verdict.verdict == "reject":
            return ShotInspection("reject", "检查的范围未通过语义复核", candidate)
        return ShotInspection("uncertain", "当前证据不足，无法确认是否符合要求")
    finally:
        await agent.close()


@dataclass(frozen=True)
class ShotStep:
    project: dict | None = None
    shot: dict | None = None
    mode: str = "full"
    stop: bool = False


async def execute_edit(repo, project_id, run_id, meta, cloud, search, candidate_for, directory, emit,
                       *, scoped_mode=None, scoped_shot=None, scoped_baseline=None, scoped_context_revision=None):
    """MAF orders the steps. Stage evidence survives across new attempts, not provider consent."""
    from agent_framework import Case, Default, WorkflowBuilder, WorkflowContext, executor

    attempted = set()
    selections = 0
    expected_scope = scoped_baseline
    scope_conflict = False

    def in_scope(project):
        return ((not expected_scope or (project["revision"], project.get("checks")) == expected_scope) and
                (scoped_context_revision is None or project.get("context_revision", 0) == scoped_context_revision))

    def get():
        checkpoint()
        project = repo.get(project_id)
        if project["run"]["id"] != run_id:
            raise ProjectConflict("任务已被替换")
        if source_signature(meta.file_path) != project["source_signature"]:
            raise ValueError("源文件已改变，请重新导入")
        return project

    def update(operation):
        return event_update(repo, project_id, run_id, operation)

    def note(kind, message, shot_id=None, **payload):
        update(lambda p, r: (kind, message, shot_id, payload))
        emit(message)

    def allowed(project):
        return project["run"]["status"] == "running"

    @executor(id="plan")
    async def plan(_: str, ctx: WorkflowContext[ShotStep, Never]) -> None:
        project = get()
        run = project["run"]
        if not scoped_mode and run.get("plan_pending") and project["revision"] != run["plan_revision"]:
            def skip(_, state):
                state["plan_pending"] = False
                return ("proposal.conflict", "计划已被人工修改，不重新规划", None, None)
            update(skip)
            run = get()["run"]
        if not scoped_mode and run.get("plan_pending") and allowed(project):
            note("plan.started", "正在拆解剪辑需求")
            planned = await plan_draft(run["prompt"], run.get("route"))
            get()

            def install(current, state):
                state["plan_pending"] = False
                if (current["revision"] == project["revision"] and current.get("checks") == project.get("checks")
                        and state["status"] == "running"):
                    current.update(draft=planned, checks={})
                    return ("plan.ready", "分镜计划已生成", None, None)
                return ("proposal.conflict", "用户已修改计划，保留当前时间线", None, {"draft": planned})
            update(install)
        await ctx.send_message(ShotStep())

    @executor(id="select_shot")
    async def select_shot(_: ShotStep, ctx: WorkflowContext[ShotStep, Never]) -> None:
        nonlocal scope_conflict, selections
        project = get()
        if not allowed(project):
            await ctx.send_message(ShotStep(stop=True))
            return
        if not in_scope(project):
            scope_conflict = True
            note("proposal.conflict", "镜头工具尚未执行，时间线已更新", scoped_shot)
            await ctx.send_message(ShotStep(stop=True))
            return
        if selections >= MAX_SHOTS * 3:
            note("shots.limit", "已达到镜头处理上限，保留当前初剪")
            await ctx.send_message(ShotStep(stop=True))
            return
        mode = scoped_mode or project["run"]["mode"]
        selected_id = scoped_shot if scoped_mode else project["run"].get("shot_id")
        shot = next((s for s in project["draft"]["shots"] if (not selected_id or s["id"] == selected_id)
                     and (not s["locked"] or mode == "review")
                     and (mode != "full" or review_status(project, s) not in {"manual", "agent"})
                     and (s["id"], search_scope(project, s), proof_scope(project, s)) not in attempted), None)
        selections += int(shot is not None)
        await ctx.send_message(ShotStep(project=project, shot=shot, mode=mode, stop=shot is None))

    @executor(id="process_shot")
    async def process_shot(step: ShotStep, ctx: WorkflowContext[ShotStep, Never]) -> None:
        nonlocal expected_scope, scope_conflict
        project, shot, mode = step.project, step.shot, step.mode
        now = get()
        if not allowed(now) or not in_scope(now):
            scope_conflict = not in_scope(now)
            if scope_conflict:
                note("proposal.conflict", "时间线已更新，未执行旧镜头工具", shot["id"])
            await ctx.send_message(ShotStep(stop=True))
            return
        # Full standalone runs may accept human edits between shots. Never process
        # a stale shot selected in an earlier superstep.
        if (now["revision"], now.get("checks")) != (project["revision"], project.get("checks")):
            await ctx.send_message(ShotStep())
            return
        # Workbench runs choose the route from the new request; imported
        # drafts and old API clients can still carry a specific route.
        routed_shot = {**shot, "route": "auto"} if project["run"].get("auto_route") else shot
        shot_id, baseline = shot["id"], proof_scope(project, shot)
        starting_check = project.get("checks", {}).get(shot_id)
        attempted.add((shot_id, search_scope(project, shot), baseline))
        note("shot.started", f"处理「{shot['title']}」", shot_id)
        found_run = None
        selected = None
        inspection = None
        reason = "没有可用镜头"
        try:
            if shot["pick"] and mode != "search":
                pick = Pick.model_validate(shot["pick"])
                candidate, task = candidate_for(pick, meta)
                # A manually chosen range may point to another query; review the current goal.
                if task.query != goal(shot) or routed_shot["route"] not in {"auto", "dialogue" if task.audio_condition_type == "spoken_content" else route_task(task)[0]}:
                    task, _ = await parse_shot(routed_shot, meta, cloud)
                now = get()
                if not allowed(now) or not in_scope(now):
                    scope_conflict = not in_scope(now)
                    if scope_conflict:
                        note("proposal.conflict", "时间线已更新，未执行旧复核", shot_id)
                    await ctx.send_message(ShotStep(stop=True))
                    return
                refine = mode == "refine"
                inspection = await inspect_pick(task, candidate, meta, directory / uuid4().hex / "review", cloud,
                                                lambda msg: note("shot.review", msg, shot_id), refine=refine)
                reason = inspection.reason
                selected = reviewed_pick(pick, inspection, meta.duration_seconds, refine=refine)
            elif mode not in {"refine", "review"}:
                for attempt in range(2 if cloud and mode == "full" else 1):
                    now = get()
                    if not allowed(now) or not in_scope(now):
                        break
                    digest = fingerprint(search_scope(project, routed_shot), attempt, cloud)
                    saved = repo.evidence(project_id, digest)
                    if saved and (restored := search.existing(saved["run_id"], meta)):
                        result = restored
                        task = VideoTaskSpec.model_validate(result["task"])
                        note("evidence.reused", "复用已有候选", shot_id)
                    else:
                        task, route = await parse_shot(routed_shot, meta, cloud, bool(attempt))
                        now = get()
                        if not allowed(now) or not in_scope(now):
                            break
                        result = await search(task, route, cloud, lambda msg: note("shot.search", msg, shot_id))
                        repo.evidence(project_id, digest, {"run_id": result["id"]})
                    found_run = result["id"]
                    count = len(result["candidates"])
                    def candidates_ready(current, state):
                        if state["status"] != "running":
                            return None
                        active_shot = shot_in(current, shot_id)
                        if (not in_scope(current) or not active_shot or active_shot["locked"]
                                or proof_scope(current, active_shot) != baseline):
                            return ("proposal.conflict", "时间线已更新，未采用旧候选", shot_id, None)
                        state.setdefault("shots", {})[shot_id] = {"key": search_scope(current, active_shot),
                            "pick_key": baseline, "retrieval_id": found_run, "status": "working",
                            "message": f"找到 {count} 个候选"}
                        return ("candidates.ready", f"找到 {count} 个候选", shot_id, {"retrieval_id": found_run})
                    update(candidates_ready)
                    if mode == "search":
                        reason = f"找到 {count} 个候选，请选择" if count else "没有找到候选，请调整镜头需求"
                        break
                    if not count:
                        reason = "没有找到候选，请调整镜头需求"
                        inspection = None
                    for raw in result["candidates"][:LIMIT]:
                        now = get()
                        current = shot_in(now, shot_id)
                        if (not allowed(now) or not current or current["locked"] or proof_scope(now, current) != baseline
                                or not in_scope(now)):
                            break
                        pick = Pick(run_id=found_run, candidate_id=raw["candidate_id"], start=raw["start_seconds"], end=raw["end_seconds"])
                        candidate, _ = candidate_for(pick, meta)
                        inspection = await inspect_pick(task, candidate, meta, directory / uuid4().hex / "review", cloud,
                                                        lambda msg: note("shot.review", msg, shot_id))
                        reason = inspection.reason
                        selected = reviewed_pick(pick, inspection, meta.duration_seconds, refine=True)
                        if selected or inspection.verdict == "blocked":
                            break
                    if selected or not cloud or (inspection and inspection.verdict == "blocked"):
                        break
            else:
                reason = "请先为当前镜头选片"
        except ValueError as error:
            reason = str(error)[:180]
            inspection = ShotInspection("uncertain", reason)
        except APIError:
            reason = "本镜头的模型服务请求未完成，请检查配置或人工核对"
            inspection = ShotInspection("uncertain", reason)
        get()

        committed = False
        def record(current, state):
            nonlocal committed
            item = shot_in(current, shot_id)
            manual = current.get("checks", {}).get(shot_id)
            if (not item or item["locked"] and mode != "review" or proof_scope(current, item) != baseline
                    or state["status"] != "running" or manual and manual["status"] == "manual" and manual != starting_check
                    or not in_scope(current)):
                return ("proposal.conflict", "镜头已更新，未应用旧结果", shot_id,
                        {"pick": selected, "retrieval_id": found_run})
            previous = current_check(current, item)
            message = reason
            if selected:
                same_pick = selected == item["pick"]
                item["pick"] = selected
                requires_audio = task.audio_condition_type in {"event_activity", "spoken_content"}
                if same_pick and previous.get("status") == "manual":
                    # Another pass is useful evidence but does not replace who approved the range.
                    if requires_audio:
                        previous["requires_audio"] = True
                else:
                    current.setdefault("checks", {})[shot_id] = {"status": "agent", "key": proof_scope(current, item),
                                                                   "requires_audio": requires_audio}
                attempted.add((shot_id, search_scope(current, item), proof_scope(current, item)))
            elif item["pick"] and inspection and inspection.verdict == "reject":
                same_range = inspection.bounds == (item["pick"]["start"], item["pick"]["end"])
                candidate_id = item["pick"]["candidate_id"]
                same_candidate = not candidate_id or inspection.candidate.candidate_id == candidate_id
                if not (same_range and same_candidate):
                    message = "建议范围未通过复核，保留现有切点与核对状态"
                elif previous.get("status") == "manual":
                    message = f"{reason}；保留原人工核对"
                else:
                    current.setdefault("checks", {})[shot_id] = {"status": "rejected", "key": baseline}
            work = {"key": search_scope(current, item), "pick_key": proof_scope(current, item),
                "retrieval_id": found_run or (item["pick"] or {}).get("run_id"),
                "status": "ready" if selected else "needs_input", "message": message}
            if inspection:
                work["review_outcome"] = inspection.verdict
                if inspection.bounds:
                    start, end = inspection.bounds
                    work["review_range"] = {"start": start, "end": end}
            state.setdefault("shots", {})[shot_id] = work
            committed = True
            evidence = {key: work[key] for key in ("review_outcome", "review_range", "retrieval_id") if work.get(key)}
            if selected and not same_pick:
                evidence["action"] = {"shot_id": shot_id, "range": [selected["start"], selected["end"]]}
            return ("shot.ready" if selected else "shot.needs_input", message, shot_id, evidence)
        updated = update(record)
        if scoped_mode:
            scope_conflict = not committed and not in_scope(updated)
            if committed:
                expected_scope = updated["revision"], updated.get("checks")
        await ctx.send_message(ShotStep(stop=mode != "full" or scope_conflict))

    @executor(id="draft_check")
    async def finish(_: ShotStep, ctx: WorkflowContext[Never, dict]) -> None:
        if scoped_mode == "full":
            project = get()
            issues = assembly_issues(project)
            conflict = scope_conflict or not in_scope(project)
            await ctx.yield_output({"status": "needs_input" if issues or conflict else "ready",
                                    "conflict": conflict, "revision": project["revision"],
                                    "checks": project.get("checks"),
                                    "message": "时间线已更新，未应用旧结果" if conflict else
                                    issues[0] if issues else "初剪就绪，等待你确认导出"})
            return
        if scoped_mode:
            project = get()
            step = project["run"].get("shots", {}).get(scoped_shot, {})
            conflict = scope_conflict or not in_scope(project)
            if conflict:
                await ctx.yield_output({"status": "needs_input", "conflict": True,
                                        "message": "时间线已更新，未应用旧结果"})
                return
            await ctx.yield_output({"status": step.get("status", "needs_input"),
                                    "revision": project["revision"], "checks": project.get("checks"),
                                    "review_outcome": step.get("review_outcome"),
                                    "review_range": step.get("review_range"),
                                    "retrieval_id": step.get("retrieval_id"), "message": step.get("message", "工具未提交修改")})
            return
        def check(project, run):
            if run["status"] == "pausing":
                run.update(status="paused", message="已暂停，当前时间线已保存")
            elif run["status"] == "running":
                issues = assembly_issues(project)
                run.update(status="needs_input" if issues else "awaiting_confirmation",
                           message=issues[0] if issues else "初剪就绪，等待确认导出")
            return ("run." + run["status"], run.get("message", "已停止"), None, None)
        final = update(check)
        await ctx.yield_output({"status": final["run"]["status"], "message": final["run"]["message"]})

    flow = (WorkflowBuilder(name="collaborative-edit-v2", start_executor=plan, output_from=[finish],
                            max_iterations=6 * MAX_SHOTS + 8)
            .add_edge(plan, select_shot)
            .add_switch_case_edge_group(select_shot, [Case(condition=lambda step: not step.stop, target=process_shot),
                                                       Default(target=finish)])
            .add_switch_case_edge_group(process_shot, [Case(condition=lambda step: not step.stop, target=select_shot),
                                                        Default(target=finish)])
            .build())
    output = None
    async with flow.run(project_id, stream=True) as stream:
        async for event in stream:
            checkpoint()
            if event.type in {"executor_invoked", "executor_completed"}:
                note("step.started" if event.type == "executor_invoked" else "step.completed",
                     {"plan": "检查分镜计划", "select_shot": "选择待处理镜头", "process_shot": "处理单个镜头",
                      "draft_check": "初剪检查"}[event.executor_id],
                     step=event.executor_id)
            elif event.type == "output":
                output = event.data
            elif event.type in {"failed", "executor_failed", "error"}:
                raise RuntimeError("剪辑工作流步骤执行失败")
    if output is None:
        raise RuntimeError("剪辑工作流未返回初剪状态")
    return output


def verify_assembly(source, output, picks, notify, audio_required):
    """Verify the file actually being delivered, using source/output offsets for each shot."""
    original, rendered = cv2.VideoCapture(str(source)), cv2.VideoCapture(str(output))
    def thumb(reader, timestamp):
        reader.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        good, frame = reader.read()
        if not good:
            raise ValueError("成片或原片片段无法解码")
        return cv2.resize(frame, (48, 28)).astype("float32")
    try:
        offset = 0.
        for i, pick in enumerate(picks):
            checkpoint()
            length = pick.end - pick.start
            notify(i)
            distances = []
            for fraction in (.35, .65):
                point = length * fraction
                a, b = thumb(original, pick.start + point), thumb(rendered, offset + point)
                distances.append(float(abs(a-b).mean()))
            if min(distances) > 35 or max(distances) > 65:
                raise ValueError(f"成片第{i+1}镜和原片范围不一致")
            margin = min(.14, length * .19)
            if not verify_export_audio(source, pick.start + margin, length - margin * 2, output,
                                       output_start=offset + margin, allow_silence=not audio_required[i])["verified"]:
                raise ValueError(f"成片第{i+1}镜音轨未通过核对")
            offset += length
    finally:
        original.release()
        rendered.release()


async def render_confirmed(source, picks, output, emit, audio_required):
    await run_sync(render_storyboard, source, picks, output, lambda i, n: emit("render.progress", i-1, f"正在渲染 {i}/{n}"))
    await run_sync(verify_assembly, source, output, picks, lambda i: emit("output.review", i, "正在核对成片"), audio_required)
