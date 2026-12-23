"""Task-evidence routing and local neural retrieval, without VLM prescreening."""

import asyncio
import json
import math
import os
import subprocess
from pathlib import Path

from mini_agent.video.audio_visual_events import DEFAULT_PYTHON, PROJECT, LocalAudioVisualEventTool, canonical_events
from mini_agent.video.boundary_refiner import LocalBoundaryRefiner
from mini_agent.video.candidate_pool import finalize_refined_pool
from mini_agent.video.job_control import terminate_process
from mini_agent.video.schemas import ClipCandidate, ModelIntervalEvidence, VideoMetadata, VideoTaskSpec
from mini_agent.video.visual_backend import visual_model


def route_task(task: VideoTaskSpec):
    if task.audio_condition_type == "spoken_content":
        raise ValueError("具体台词请使用「对白」检索；对白与画面组合条件暂不支持自动交付")
    if task.audio_condition_type == "unsupported":
        raise ValueError("画外声和否定声音条件尚不支持，不能改成语音活动或纯视觉检索")
    if task.audio_condition_type == "none":
        if task.audio_event_classes:
            raise ValueError("纯视觉任务不能附加声音类别约束")
        route, classes = "visual", []
    else:
        classes = canonical_events(task.audio_event_classes)
        if not classes:
            raise ValueError("声画检索需要明确的受支持事件类别")
        route = "hybrid" if task.requires_extra_visual_grounding else "audio_visual"
    if route in ("visual", "hybrid") and not task.visual_query_en:
        raise ValueError("视觉定位需要准确英文查询，请通过任务解析或visual_query_en提供，不能静默使用中文替代")
    return route, classes


def audio_evidence_for_candidate(candidate: ClipCandidate, file_path: Path):
    events = []
    for item in candidate.model_evidence:
        if item.modality != "audio_visual":
            continue
        lo, hi = max(candidate.start_seconds, item.start_seconds), min(candidate.end_seconds, item.end_seconds)
        if lo < hi:
            events.append({"event_class": item.label, "source_start_seconds": item.start_seconds,
                           "source_end_seconds": item.end_seconds, "target_overlap_start_seconds": lo,
                           "target_overlap_end_seconds": hi, "mean_score": item.score})
    if not events:
        return []
    return [{"status": "ok", "source_file": str(file_path), "origin": "neural_retrieval",
             "events": events, "certifies_full_query": False, "absence_not_proven": True,
             "timestamp_resolution_seconds": 1.}]


class NeuralVideoRetriever:
    def __init__(self, python: Path = DEFAULT_PYTHON, top_k: int = 12, padding_seconds: float = 1., device="auto",
                 refine_visual_boundaries: bool = True, *, visual_ranking="auto", visual_model_override=None):
        self.python, self.top_k, self.padding_seconds, self.device = Path(python), top_k, padding_seconds, device
        self.refine_visual_boundaries = refine_visual_boundaries
        if visual_ranking not in {"auto", "legacy", "frame", "consensus"}:
            raise ValueError("Unknown visual ranking mode")
        self.visual_ranking = visual_ranking
        self.visual_model_override = visual_model_override

    async def retrieve(self, task: VideoTaskSpec, metadata: VideoMetadata, *, on_progress=None,
                       source_window=None, metrics=False):
        route, classes = route_task(task)
        selected_model = visual_model(self.visual_model_override) if route == "visual" else "qd_detr"
        start, end = (0., metadata.duration_seconds) if source_window is None else map(float, source_window)
        if source_window is not None and (route != "visual" or not all(map(math.isfinite, (start, end)))
                                           or not 0 <= start < end <= metadata.duration_seconds):
            raise ValueError("无效的纯视觉检索时间范围")
        duration = end - start
        initial_stat = metadata.file_path.stat()
        signature = {"path": str(metadata.file_path), "size": initial_stat.st_size, "mtime_ns": initial_stat.st_mtime_ns}
        av_tool = LocalAudioVisualEventTool.from_env() if classes else None
        if classes and av_tool is None:
            raise ValueError("声画模型未配置，不能自动降级成纯视觉或全视频VLM扫描")
        if not self.python.is_file():
            raise FileNotFoundError(f"本地模型Python环境不存在：{self.python}")
        ranking = self.visual_ranking
        if ranking == "auto":
            ranking = ("consensus" if task.visual_search_hints_en else "frame") if duration >= 60 else "legacy"
        request = {"route": route, "video": str(metadata.file_path), "start_seconds": start,
                   "duration_seconds": duration, "source_duration_seconds": metadata.duration_seconds,
                   "visual_query_en": task.visual_query_en, "visual_model": selected_model, "metrics": metrics,
                   "visual_search_hints_en": task.visual_search_hints_en if route == "visual" else [],
                   "visual_ranking": ranking if route == "visual" else "legacy",
                   "multi_context": route == "visual" and self.visual_ranking == "auto",
                   "audio_event_classes": classes, "audio_match_mode": task.audio_match_mode,
                   "av_run": str(av_tool.run_dir) if av_tool else None, "top_k": self.top_k,
                   "padding_seconds": self.padding_seconds, "device": self.device}
        refiner = LocalBoundaryRefiner.from_env() if route == "visual" and self.refine_visual_boundaries else None
        missing_boundary = refiner is not None and not refiner.installed()
        if missing_boundary:
            if os.getenv("LOCAL_BOUNDARY_MODEL", "").strip() or os.getenv("LOCAL_BOUNDARY_ARTIFACT_ROOT", "").strip():
                raise FileNotFoundError("已指定的边界模型资产不完整，请检查清单、权重和模型环境")
            refiner = None
        shared_boundary = refiner is not None and refiner.python.resolve() == self.python.resolve()
        if shared_boundary:
            request["shared_boundary"] = {"manifest": str(refiner.manifest.resolve())}
            artifact_root = os.getenv("LOCAL_BOUNDARY_ARTIFACT_ROOT")
            if artifact_root:
                request["shared_boundary"]["artifact_root"] = artifact_root
        elif refiner is not None:
            request["retain_candidate_reserve"] = True
        command = PROJECT/"experiments/neural_retrieval/retrieve_worker.py"
        if route in ("visual", "hybrid"):
            print(f"[本地模型] {route} coarse model: {selected_model} (fallback: explicit only)", flush=True)
        process = await asyncio.create_subprocess_exec(str(self.python), "-X", "utf8", str(command),
            cwd=str(command.parent), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        async def progress():
            recent = []
            while line := await process.stderr.readline():
                text = line.decode("utf-8", errors="replace").rstrip()
                if text == "CUTLINER_STAGE:refinement":
                    if on_progress is not None:
                        on_progress({"stage_id": "refinement", "kind": "action", "message": "读取候选附近画面，修正边界并重排"})
                    continue
                print(f"[本地模型] {text}", flush=True)
                recent.append(text)
                recent = recent[-12:]
            return recent

        monitor = asyncio.create_task(progress())
        try:
            process.stdin.write((json.dumps(request, ensure_ascii=False)+"\n").encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
            stdout = await asyncio.wait_for(process.stdout.read(), timeout=3600 if shared_boundary else 1800)
            await process.wait()
            recent = await monitor
            if process.returncode:
                raise RuntimeError("本地神经检索失败："+"\n".join(recent))
            result = json.loads(stdout.decode("utf-8"))
            if route == "visual" and result["details"]["visual"].get("model") != selected_model:
                raise RuntimeError("粗检索返回了非本轮指定模型的结果")
            for index, item in enumerate(result["predictions"], 1):
                item.setdefault("candidate_id", f"neural_{index:04d}")
            if route == "visual" and self.refine_visual_boundaries and result["predictions"]:
                if shared_boundary:
                    refinement = result["details"]["boundary_refinement"]
                    if on_progress is not None:
                        count = refinement.get("application", {}).get("applied_count", len(refinement["refinements"]))
                        on_progress({"stage_id": "refinement", "kind": "result", "message": f"局部观察完成，采用 {count} 个边界修正"})
                elif refiner is not None:
                    if on_progress is not None:
                        on_progress({"stage_id": "refinement", "kind": "action", "message": "读取候选附近画面，修正边界并重排"})
                    result["coarse_predictions"] = result["predictions"]
                    result["predictions"], result["details"]["boundary_refinement"] = await refiner.refine(
                        task, metadata, result["predictions"], device=self.device)
                    finalize_refined_pool(result, self.top_k)
                    if on_progress is not None:
                        refinement = result["details"]["boundary_refinement"]
                        count = refinement.get("application", {}).get("applied_count", len(refinement["refinements"]))
                        on_progress({"stage_id": "refinement", "kind": "result", "message": f"局部观察完成，采用 {count} 个边界修正"})
                else:
                    result["details"]["boundary_refinement"] = {"status": "unavailable" if missing_boundary else "disabled_explicitly"}
            else:
                result["details"]["boundary_refinement"] = {"status": "skipped", "reason":
                    "audio_constraints_preserved" if route != "visual" else "disabled_or_no_candidates"}
            result.pop("candidate_reserve", None)
            candidates = []
            source = {"visual": selected_model, "audio_visual": "av_event", "hybrid": "hybrid_neural"}[route]
            for item in result["predictions"]:
                lo, hi = max(0., item["start_seconds"]), min(metadata.duration_seconds, item["end_seconds"])
                if lo < hi:
                    candidates.append(ClipCandidate(candidate_id=item["candidate_id"], start_seconds=lo, end_seconds=hi,
                        evidence_source=source, model_evidence=[ModelIntervalEvidence.model_validate(e) for e in item["model_evidence"]],
                        relevance_score=item["score"], retrieval_notes=item.get("retrieval_notes", []),
                        review_priority=item.get("review_priority"), boundary_refinement=item.get("boundary_refinement"),
                        boundary_note=item.get("boundary_note", "深度学习模型预测区间，非逐帧语义保证；需Agent审核完整条件")))
            final_stat = metadata.file_path.stat()
            if (final_stat.st_size, final_stat.st_mtime_ns) != (initial_stat.st_size, initial_stat.st_mtime_ns):
                raise ValueError("源视频在粗检索与边界精修期间被修改，不能复用不同版本的证据")
            result["source_signature"] = signature
            return candidates, result
        finally:
            if process.returncode is None:
                await terminate_process(process, stderr_owned=True)
            if not monitor.done():
                await monitor
