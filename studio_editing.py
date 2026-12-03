"""Project-level editing rules shared by the workbench and the Agent."""

import re
from math import isclose
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from mini_agent.video.collab_edit import Draft, Pick, assembly_issues, proof_scope, public_project, shot_in
from mini_agent.video.edit_timeline import timeline_clips
from mini_agent.video.schemas import ClipCandidate, VideoTaskSpec
from mini_agent.video.studio_history import read_json, scoped_candidate, source_signature
from studio_projects import EditProjects, fingerprint
from studio_sessions import request_key, short_text


def revision_of(body):
    revision = body.get("expected_revision")
    if type(revision) is not int or revision < 1:
        raise ValueError("请提供当前剪辑版本")
    return revision


def retrieval_signature(run):
    return read_json(Path(run["path"]) / "retrieval.json", {}).get("source_signature")


def operation_candidates(run, body, metadata):
    selected = body.get("candidate_id")
    has_bounds = "start" in body or "end" in body
    if has_bounds and not selected:
        raise ValueError("调整范围时需要指定候选片段")
    if has_bounds and (body.get("start") is None or body.get("end") is None):
        raise ValueError("请填写有效的入点和出点")
    frozen = body.get("_frozen_ranges")
    ranges = {r["candidate_id"]: r for r in frozen} if frozen is not None else None
    candidates = []
    for candidate in run["candidates"]:
        key = candidate["candidate_id"]
        if (selected and key != selected) or (ranges is not None and key not in ranges):
            continue
        if ranges is None:
            start, end = body.get("start"), body.get("end")
        else:
            start, end = ranges[key]["start"], ranges[key]["end"]
        candidates.append(scoped_candidate(candidate, metadata, start, end))
    if not candidates:
        raise ValueError("找不到待处理的候选片段")
    signature = retrieval_signature(run)
    if signature and signature != source_signature(metadata.file_path):
        raise ValueError("源视频已改变，请重新检索后再剪辑")
    return candidates


@dataclass(frozen=True, slots=True)
class ProjectEditing:
    repo: EditProjects
    media_by_id: Callable[[str], dict]
    runs: Mapping[str, dict]

    def open(self, media_id, draft=None):
        media = self.media_by_id(media_id)
        if media.get("role") != "source":
            raise ValueError("请选择原片素材")
        if existing := self.repo.for_media(media_id):
            return existing
        initial = Draft.model_validate(draft if draft is not None else {}).model_dump(mode="json")
        for shot in initial["shots"]:
            if shot["pick"]:
                # A missing legacy candidate must not hide the rest of a draft.
                try:
                    self.validate_pick(shot["pick"], media)
                except (ValueError, KeyError, OSError):
                    shot["pick"] = None
        return self.repo.for_media(media_id, initial, source_signature(media["path"]))

    def create(self, body):
        media = self.media_by_id(body.get("media_id"))
        if media.get("role") != "source":
            raise ValueError("请选择原片素材")
        name = short_text(body.get("name"), 80, "项目名称")
        goal = short_text(body.get("goal", ""), 500, "项目目标", empty=True)
        return self.repo.for_media(media["id"], Draft().model_dump(mode="json"), source_signature(media["path"]),
                                   name=name, goal=goal, create_key=request_key(body.get("request_id")))

    def validate_pick(self, raw, media, project_id=None):
        pick = Pick.model_validate(raw)
        if pick.end > media["duration"] + 1e-6:
            raise ValueError("选段必须位于原片内")
        if pick.run_id:
            run = self.runs[pick.run_id]
            if project_id and run.get("project_id") and run["project_id"] != project_id:
                raise ValueError("候选不属于当前剪辑项目")
            if run["media_id"] != media["id"] or not any(
                    row["candidate_id"] == pick.candidate_id for row in run["candidates"]):
                raise ValueError("候选不属于当前素材")
            if retrieval_signature(run) != source_signature(media["path"]):
                raise ValueError("候选依据的素材版本已失效")
        return pick

    def candidate_for(self, pick, metadata):
        if pick.run_id:
            run = self.runs[pick.run_id]
            options = pick.model_dump(exclude_none=True)
            return operation_candidates(run, options, metadata)[0], VideoTaskSpec.model_validate(run["task"])
        return ClipCandidate(candidate_id="manual", start_seconds=pick.start, end_seconds=pick.end,
                             relevance_score=0., evidence_source="manual_range",
                             boundary_note="人工选段，尚无模型证据"), VideoTaskSpec(query="手动选段")

    def timeline_sources(self, clips):
        assets = {}
        for clip in clips:
            key = clip["media_id"]
            if key not in assets:
                try:
                    asset = self.media_by_id(key)
                except KeyError:
                    raise ValueError("时间线包含无法访问的素材") from None
                if asset.get("role") != "source":
                    raise ValueError("时间线只能使用素材库中的视频")
                assets[key] = asset
            if clip["end"] > assets[key]["duration"] + 1e-6:
                raise ValueError("时间线片段超过素材时长")
        return assets

    def _split_details(self, project, draft, raw):
        if (not isinstance(raw, dict) or set(raw) != {"parent", "child"}
                or not all(isinstance(key, str) for key in raw.values())):
            raise ValueError("拆分关系无效")
        before = {c["id"]: c for c in timeline_clips(project["draft"], project["media_id"])}
        after = {c["id"]: c for c in timeline_clips(draft, project["media_id"])}
        parent, child = raw["parent"], raw["child"]
        original, left, right = before.get(parent), after.get(parent), after.get(child)
        if (not original or not left or not right or child in before or right.get("shot_id")
                or original["media_id"] != left["media_id"] or left["media_id"] != right["media_id"]
                or original["track"] != left["track"] or left["track"] != right["track"]
                or not all(isclose(a, b, abs_tol=1e-6) for a, b in ((original["start"], left["start"]),
                    (original["end"], right["end"]), (left["end"], right["start"]), (original["at"], left["at"]),
                    (left["at"] + left["end"] - left["start"], right["at"])))):
            raise ValueError("新时间线和拆分关系不一致")
        return {"tools": ["split_video_clip"], "splits": [raw]}

    def command(self, project_id, body):
        project = self.repo.get(project_id)
        media = self.media_by_id(project["media_id"])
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
            if op == "set_draft":
                raw = body.get("draft")
            else:
                target = revision_of({"expected_revision": body.get("revision")})
                raw = self.repo.revision(project_id, target)
            draft = Draft.model_validate(raw).model_dump(mode="json")
            for shot in draft["shots"]:
                if shot["pick"]:
                    self.validate_pick(shot["pick"], media, project_id)
            if draft.get("sequence"):
                clips = timeline_clips(draft, media["id"])
                assets = self.timeline_sources(clips)
                for clip in clips:
                    if clip.get("run_id"):
                        self.validate_pick({k: clip[k] for k in ("run_id", "candidate_id", "start", "end")},
                                           assets[clip["media_id"]], project_id)
        elif op == "verify_manual":
            shot_id = body.get("shot_id")
            shot = shot_in(project, shot_id)
            if not shot or not shot["pick"] or body.get("confirmed") is not True:
                raise ValueError("请先选片并明确标记为人工核对")
            self.validate_pick(shot["pick"], media, project_id)
        else:
            raise ValueError("不支持的剪辑操作")

        def edit(current):
            details = self._split_details(current, draft, body["split"]) if op == "set_draft" and "split" in body else None
            if draft is not None:
                replace_draft(current, draft)
                message = "时间线已更新"
            else:
                shot = shot_in(current, shot_id)
                current.setdefault("checks", {})[shot_id] = {
                    "status": "manual", "key": proof_scope(current, shot), "request_id": request_id,
                }
                message = "当前选段已由人工核对"
            run = current["run"]
            if run and run["status"] in {"awaiting_confirmation", "needs_input", "delivered"}:
                issues = assembly_issues(current)
                run.update(status="needs_input" if issues else "awaiting_confirmation",
                           message=issues[0] if issues else "初剪就绪，等待确认导出")
            phrase = body.get("chat_instruction")
            chat = {"chat_instruction": phrase, "turn_id": request_id} if op == "verify_manual" and (
                isinstance(phrase, str) and re.fullmatch(r"我已核对当前镜头[。！!]?", phrase.strip())) else None
            return ("user." + op, message, shot_id, details or chat)

        updated = self.repo.change(project_id, edit, expected=expected, request_id=request_id,
                                   request_hash=fingerprint(body))
        return public_project(updated)


def replace_draft(project, draft):
    """Drop checks for deleted shots. Retained checks still require a matching proof key."""
    project["draft"] = draft
    ids = {shot["id"] for shot in draft["shots"]}
    project["checks"] = {key: value for key, value in project.get("checks", {}).items() if key in ids}
