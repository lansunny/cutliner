"""Run one evidence-backed cut proposal through Microsoft Agent Framework."""

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Annotated, Literal, Never

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints, model_validator

from mini_agent.video.boundary_repair import apply_boundary_proposal
from mini_agent.video.job_control import checkpoint
from mini_agent.video.media_identity import file_signature
from mini_agent.video.schemas import ClipCandidate, VideoMetadata, VideoTaskSpec


REFINE_JOB = "agent_refine_shot"
WORKFLOW_NAME = "refine-shot-v1"
Identifier = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9_-]{1,120}$")]
Second = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class RefineShotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: Identifier
    candidate_id: Identifier
    shot_id: Identifier
    base_revision: Identifier
    start: Second | None = None
    end: Second | None = None
    strategy: Literal["local_evidence", "visual_review"] = "local_evidence"
    allow_cloud: StrictBool = False

    @model_validator(mode="after")
    def valid_bounds(self):
        if (self.start is None) != (self.end is None) or (
            self.start is not None and self.end - self.start < .099999
        ):
            raise ValueError("请同时提供入点和出点，且范围至少 0.1 秒")
        return self


def framework_available():
    return find_spec("agent_framework") is not None


@dataclass(frozen=True)
class ShotWork:
    metadata: VideoMetadata
    candidate: ClipCandidate
    task: VideoTaskSpec
    source: dict

    @property
    def bounds(self):
        return self.candidate.start_seconds, self.candidate.end_seconds

    def ensure_source(self):
        checkpoint()
        if file_signature(self.metadata.file_path) != self.source:
            raise ValueError("原素材已改变，不能继续使用本次选段证据")


@dataclass(frozen=True)
class Inspection:
    kind: str
    facts: dict
    suggested: tuple[float, float] | None
    outcome: Literal["unchanged", "needs_evidence", "blocked"]
    reason: str


def inspect_local(work: ShotWork):
    candidate = work.candidate
    start, end = work.bounds
    if candidate.evidence_source == "dialogue":
        cues = [item for item in candidate.model_evidence if item.modality == "dialogue"]
        if cues:
            left, right = min(c.start_seconds for c in cues), max(c.end_seconds for c in cues)
            facts = {"start": left, "end": right, "models": sorted({c.model_name for c in cues}),
                     "excerpts": [c.label[:300] for c in cues[:4]]}
            if start - .001 <= left < right <= end + .001:
                return Inspection("dialogue_timestamps", facts, (max(start, left - .18), min(end, right + .22)),
                                  "unchanged", "根据命中台词的时间戳缩短前后余量，保留完整字幕区间")
            return Inspection("dialogue_timestamps", facts, None, "needs_evidence",
                              "当前切点未完整覆盖原台词，不自动裁短")
    refinement = candidate.boundary_refinement
    if work.task.audio_condition_type == "none" and refinement is not None:
        lo, hi = refinement.proposed_start_seconds, refinement.proposed_end_seconds
        facts = {"model": refinement.model_name, "start": lo, "end": hi,
                 "observed_frames": refinement.observed_frames}
        if start <= lo < hi <= end:
            return Inspection("visual_boundary_model", facts, (lo, hi), "unchanged", "沿用局部边界模型已有的观察结果")
        return Inspection("visual_boundary_model", facts, None, "needs_evidence", "已有边界建议不在当前精调范围内")
    return Inspection("candidate_metadata", {"source": candidate.evidence_source}, None, "needs_evidence",
                      "没有足够的边界证据，保留当前范围")


async def inspect_visual(work: ShotWork, directory: Path):
    from mini_agent.config import Settings
    from mini_agent.video.review_agent import VideoReviewAgent

    agent = VideoReviewAgent(Settings.from_env())
    try:
        result = await agent.review_interval(work.task, work.metadata.file_path, work.candidate.candidate_id,
                                             directory, *work.bounds, allow_boundary_repair=True)
    finally:
        await agent.close()
    facts = {"verdict": result.verdict, "sampled_frames": result.sampled_frames,
             "blocked_by_provider": result.blocked_by_provider}
    if result.blocked_by_provider:
        return Inspection("visual_review", facts, None, "blocked", "视觉复核受模型服务限制，未提出修改")
    if result.boundary_proposal is None:
        outcome = "unchanged" if result.verdict == "pass" else "needs_evidence"
        return Inspection("visual_review", facts, None, outcome, result.reason[:400] or "没有观察到可修正的边界")
    try:
        revised = apply_boundary_proposal(work.candidate, result.boundary_proposal, work.metadata)
    except ValueError:
        return Inspection("visual_review", facts, None, "needs_evidence", "模型提出的边界未通过观察帧校验")
    facts["observed_frames"] = [frame.model_dump(mode="json") for frame in result.boundary_proposal.observed_frames]
    return Inspection("visual_review", facts, (revised.start_seconds, revised.end_seconds), "unchanged",
                      result.boundary_proposal.reason[:400])


def proposal_for(work: ShotWork, inspection: Inspection):
    start, end = work.bounds
    proposed = inspection.suggested
    outcome, reason = inspection.outcome, inspection.reason
    if proposed is not None:
        lo, hi = proposed
        if not 0 <= lo < hi <= work.metadata.duration_seconds or hi - lo < .099999:
            proposed, outcome, reason = None, "needs_evidence", "建议范围没有通过时长或素材边界校验"
        elif abs(start - lo) + abs(end - hi) < 1 / work.metadata.fps:
            proposed, reason = None, "切点差异小于一帧，保留当前范围"
        else:
            outcome = "proposed"
    return {"outcome": outcome, "original": {"start": start, "end": end},
            "proposed": {"start": proposed[0], "end": proposed[1]} if proposed else None,
            "reason": reason, "requires_review": proposed is not None, "applied": False}


async def run_refinement(work: ShotWork, request: RefineShotRequest, directory: Path, emit):
    # Optional dependency: loading the rest of the studio does not require MAF.
    from agent_framework import WorkflowBuilder, WorkflowContext, executor

    @executor(id="collect_evidence")
    async def collect(item: ShotWork, ctx: WorkflowContext[Inspection, dict]) -> None:
        item.ensure_source()
        if request.strategy == "visual_review":
            if not request.allow_cloud or item.task.audio_condition_type != "none" or item.task.audio_event_classes:
                raise ValueError("本次没有授权纯视觉复核")
            inspection = await inspect_visual(item, directory)
        else:
            inspection = inspect_local(item)
        item.ensure_source()
        await ctx.yield_output({"evidence_kind": inspection.kind, **inspection.facts})
        await ctx.send_message(inspection)

    @executor(id="propose_cut")
    async def propose(inspection: Inspection, ctx: WorkflowContext[Never, dict]) -> None:
        work.ensure_source()
        await ctx.yield_output(proposal_for(work, inspection))

    flow = (WorkflowBuilder(name=WORKFLOW_NAME, start_executor=collect, output_from=[propose],
                            intermediate_output_from=[collect], max_iterations=4)
            .add_edge(collect, propose).build())
    names = {"collect_evidence": "读取当前镜头的证据", "propose_cut": "校验切点修改建议"}
    proposal = None
    async with flow.run(work, stream=True) as events:
        async for event in events:
            checkpoint()
            if event.type == "started":
                emit("run.started", "workflow", "单镜头精调已开始", {"strategy": request.strategy})
            elif event.type in {"executor_invoked", "executor_completed"} and event.executor_id in names:
                started = event.type == "executor_invoked"
                emit("step.started" if started else "step.completed", event.executor_id, names[event.executor_id])
            elif event.type == "intermediate" and event.executor_id == "collect_evidence":
                emit("evidence.recorded", event.executor_id, "已记录本轮选段证据", event.data)
            elif event.type == "output" and event.executor_id == "propose_cut":
                proposal = event.data
            elif event.type in {"failed", "executor_failed", "error"}:
                # Never publish raw framework exception payloads to a frontend stream.
                raise RuntimeError("单镜头精调步骤未完成，请检查素材或模型配置")
    work.ensure_source()
    if proposal is None:
        raise RuntimeError("单镜头工作流没有返回建议结果")
    message = "已生成切点建议，时间线未修改" if proposal["outcome"] == "proposed" else "本轮没有可应用的切点修改"
    emit("proposal.evaluated", "propose_cut", message, proposal)
    return {"workflow": WORKFLOW_NAME, "shot_id": request.shot_id, "base_revision": request.base_revision,
            "candidate_id": request.candidate_id, **proposal, "message": message}
