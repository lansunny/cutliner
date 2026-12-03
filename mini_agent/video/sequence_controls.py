"""Deterministic operations on the same video tracks used by the workbench."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from mini_agent.video.edit_timeline import MAX_VIDEO_CLIPS, MAX_VIDEO_TRACKS, timeline_clips, timeline_length
from mini_agent.video.edit_workflow import Identifier, Second
from mini_agent.video.storyboard import MAX_ASSEMBLY_SECONDS


class SequenceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TrackArgs(SequenceArgs):
    track: int = Field(ge=1, le=MAX_VIDEO_TRACKS, description="V1=1，V2=2，以此类推")


class Placement(SequenceArgs):
    track: int | None = Field(default=None, ge=1, le=MAX_VIDEO_TRACKS, description="空值表示自动找空轨")
    at: Second | None = Field(default=None, le=MAX_ASSEMBLY_SECONDS, description="序列上的位置（秒）；空值表示续接末尾")


class InsertMedia(Placement):
    media_id: Identifier
    start: Second = 0
    end: Second | None = None


class InsertCandidate(Placement):
    run_id: Identifier
    candidate_id: Identifier


class ClipArgs(SequenceArgs):
    clip_id: Identifier


class MoveClip(ClipArgs, Placement):
    pass


class TrimClip(ClipArgs):
    start: Second
    end: Second


class RelativeTrim(ClipArgs):
    edge: Literal["start", "end"]
    delta_seconds: float = Field(ge=-300, le=300)


class SplitClip(ClipArgs):
    at: Second = Field(le=MAX_ASSEMBLY_SECONDS, description="播放头在序列上的位置（秒）")


class TitleClip(ClipArgs):
    title: str = Field(min_length=1, max_length=80)


SEQUENCE_TOOLS = {
    "add_video_track": (SequenceArgs, "在序列末尾新增一条视频轨"),
    "remove_video_track": (TrackArgs, "移除指定空轨；有素材的轨道不能删除"),
    "insert_media_clip": (InsertMedia, "插入素材库视频。start/end 是原片时间，at 是序列时间。默认单独开轨并接到末尾"),
    "insert_candidate_clip": (InsertCandidate, "将当前原片的真实检索候选直接加入序列，可指定轨道和序列位置"),
    "move_video_clip": (MoveClip, "按真实 clip_id 调整轨道和/或序列位置，不改变原片切点"),
    "trim_video_clip": (TrimClip, "按真实 clip_id 设置原片的入点和出点；不能只凭描述猜测时间"),
    "trim_clip_relative": (RelativeTrim, "按真实片段 ID 对一个切点加减秒数：片尾剪掉半秒为 end、-0.5"),
    "split_video_clip": (SplitClip, "按序列时间拆分指定视频片段，拆分结果连续摆放"),
    "remove_video_clip": (ClipArgs, "从序列移除指定片段，若关联分镜也删除该分镜；不动源文件"),
    "rename_video_clip": (TitleClip, "给序列片段重命名；若关联分镜则改它的名称，不改素材库名称"),
}


def apply_sequence_tool(draft, media_id, name, args, resolve_media, resolve_candidate):
    shots = {shot["id"]: shot for shot in draft["shots"]}
    clips = timeline_clips(draft, media_id)
    tracks = max((draft.get("sequence") or {}).get("tracks", 1), max((clip["track"] + 1 for clip in clips), default=1))
    split = None

    def clip_on_track(clip):
        return clip["at"] + clip["end"] - clip["start"]

    def store_range(clip, start, end):
        if end - start < .099999:
            raise ValueError("序列片段至少需要 0.1 秒")
        if end > resolve_media(clip["media_id"])["duration"] + 1e-6:
            raise ValueError("序列片段超过原片范围")
        clip.update(start=start, end=end)
        if clip.get("shot_id"):
            shots[clip["shot_id"]]["pick"].update(start=start, end=end)

    if name == "add_video_track":
        tracks += 1
    elif name == "remove_video_track":
        target = args.track - 1
        if tracks <= 1 or target >= tracks or any(c["track"] == target for c in clips):
            raise ValueError("只能移除存在的空视频轨，且至少保留一轨")
        for clip in clips:
            if clip["track"] > target:
                if clip.get("shot_id") and shots[clip["shot_id"]]["locked"]:
                    raise ValueError("移除该轨道会移动已锁定镜头")
                clip["track"] -= 1
        tracks -= 1
    elif name in {"insert_media_clip", "insert_candidate_clip"}:
        occupied = {c["track"] for c in clips}
        track = args.track - 1 if args.track is not None else next((i for i in range(MAX_VIDEO_TRACKS) if i not in occupied), MAX_VIDEO_TRACKS)
        if track > tracks:
            raise ValueError("请先添加需要的视频轨")
        tracks = max(tracks, track + 1)
        at = args.at if args.at is not None else timeline_length(clips)
        if name == "insert_media_clip":
            asset = resolve_media(args.media_id)
            start, end = args.start, args.end if args.end is not None else asset["duration"]
            key, title = args.media_id, asset["name"]
        else:
            pick = resolve_candidate(draft, None, args.run_id, args.candidate_id)
            start, end = pick["start"], pick["end"]
            key, title = media_id, pick.get("title", "候选片段")
        clip = {"id": uuid4().hex, "media_id": key, "title": title[:160], "at": at, "track": track}
        if name == "insert_candidate_clip":
            clip.update(run_id=args.run_id, candidate_id=args.candidate_id)
        store_range(clip, start, end)
        clips.append(clip)
    else:
        clip = next((c for c in clips if c["id"] == args.clip_id), None)
        if not clip:
            raise ValueError("序列片段不存在；先查看时间线获取 ID")
        linked = shots.get(clip.get("shot_id"))
        if linked and linked["locked"]:
            raise ValueError("不能修改已锁定镜头")
        if name == "move_video_clip":
            if args.track is None and args.at is None:
                raise ValueError("需提供要移动到的轨道或时间位置")
            if args.track is not None:
                if args.track > tracks:
                    raise ValueError("目标视频轨不存在")
                clip["track"] = args.track - 1
            if args.at is not None:
                clip["at"] = args.at
        elif name == "trim_video_clip":
            store_range(clip, args.start, args.end)
        elif name == "trim_clip_relative":
            store_range(clip, clip["start"] + (args.delta_seconds if args.edge == "start" else 0),
                        clip["end"] + (args.delta_seconds if args.edge == "end" else 0))
        elif name == "split_video_clip":
            if args.at - clip["at"] < .099999 or clip_on_track(clip) - args.at < .099999:
                raise ValueError("拆分点须在片段内，且两侧均至少 0.1 秒")
            middle = clip["start"] + args.at - clip["at"]
            tail = {k: v for k, v in clip.items() if k != "shot_id"}
            tail.update(id=uuid4().hex, at=args.at, start=middle)
            if linked and linked["pick"].get("run_id"):
                tail.update({key: linked["pick"][key] for key in ("run_id", "candidate_id")})
            store_range(clip, clip["start"], middle)
            clips.append(tail)
            split = {"parent": clip["id"], "child": tail["id"]}
        elif name == "remove_video_clip":
            clips.remove(clip)
            if linked:
                draft["shots"].remove(linked)
        elif name == "rename_video_clip":
            if not args.title.strip():
                raise ValueError("片段名称不能为空")
            clip["title"] = args.title.strip()
            if linked:
                linked["title"] = clip["title"]
        else:
            raise ValueError("不支持的轨道操作")

    if tracks > MAX_VIDEO_TRACKS or len(clips) > MAX_VIDEO_CLIPS or timeline_length(clips) > (draft.get("max_seconds") or MAX_ASSEMBLY_SECONDS) + 1e-6:
        raise ValueError("操作超过视频轨、片段数量或序列时长上限")
    frozen = []
    for clip in clips:
        keys = ("id", "track", "at", "shot_id") if clip.get("shot_id") else ("id", "track", "at", "media_id", "title", "start", "end")
        item = {key: clip[key] for key in keys}
        if not clip.get("shot_id") and clip.get("run_id"):
            item.update({key: clip[key] for key in ("run_id", "candidate_id")})
        frozen.append(item)
    draft["sequence"] = {"tracks": tracks, "clips": frozen}
    return split
