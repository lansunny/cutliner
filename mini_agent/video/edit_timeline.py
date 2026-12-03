"""Persisted video placements and deterministic multi-source timeline rendering."""

import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mini_agent.video.edit_workflow import Identifier, Second
from mini_agent.video.job_control import checkpoint, run_process
from mini_agent.video.reader import VideoReader
from mini_agent.video.storyboard import MAX_ASSEMBLY_SECONDS


MAX_VIDEO_TRACKS = 48
MAX_VIDEO_CLIPS = 48


class TimelineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Identifier
    track: int = Field(strict=True, ge=0, lt=MAX_VIDEO_TRACKS)
    at: Second = Field(le=MAX_ASSEMBLY_SECONDS)
    shot_id: Identifier | None = None
    media_id: Identifier | None = None
    title: str = Field(default="", max_length=160)
    start: Second | None = None
    end: Second | None = None
    run_id: Identifier | None = None
    candidate_id: Identifier | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if self.shot_id is not None:
            if self.id != self.shot_id or any(value is not None for value in (self.media_id, self.start, self.end, self.run_id, self.candidate_id)):
                raise ValueError("关联镜头不能指定其他素材或范围")
        elif self.media_id is None or self.start is None or self.end is None or self.end - self.start < .099999:
            raise ValueError("视频轨道片段至少需要 0.1 秒的素材")
        elif (self.run_id is None) != (self.candidate_id is None):
            raise ValueError("候选引用需要同时提供检索和候选编号")
        return self


class EditTimeline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tracks: int = Field(strict=True, ge=1, le=MAX_VIDEO_TRACKS)
    clips: list[TimelineItem] = Field(default_factory=list, max_length=MAX_VIDEO_CLIPS)

    @model_validator(mode="after")
    def validate_tracks(self):
        if len({clip.id for clip in self.clips}) != len(self.clips) or any(clip.track >= self.tracks for clip in self.clips):
            raise ValueError("片段编号重复或轨道不存在")
        return self


def timeline_clips(draft, media_id):
    timeline = draft.get("sequence") or {"clips": []}
    shots = {shot["id"]: shot for shot in draft["shots"] if shot["pick"]}
    clips = []
    for item in timeline["clips"]:
        if item.get("shot_id"):
            shot = shots.pop(item["shot_id"], None)
            if shot is None:
                continue
            item = {**item, "start": shot["pick"]["start"], "end": shot["pick"]["end"],
                    "media_id": media_id, "title": shot["title"]}
        clips.append(item)
    tail = max((item["at"] + item["end"] - item["start"] for item in clips), default=0.)
    for shot in shots.values():
        pick = shot["pick"]
        occupied = {item["track"] for item in clips}
        track = next((index for index in range(MAX_VIDEO_TRACKS) if index not in occupied), MAX_VIDEO_TRACKS - 1)
        clips.append({"id": shot["id"], "shot_id": shot["id"], "media_id": media_id, "title": shot["title"],
                      "at": tail, "track": track, "start": pick["start"], "end": pick["end"]})
        tail += pick["end"] - pick["start"]
    return clips


def timeline_length(clips):
    return max((item["at"] + item["end"] - item["start"] for item in clips), default=0.)


def flatten_timeline(clips):
    """Picture and its audio come from the highest visible video track."""
    events = sorted({0., *(round(point, 6) for clip in clips for point in
                         (clip["at"], clip["at"] + clip["end"] - clip["start"]))})
    pieces = []
    for start, end in zip(events, events[1:]):
        center = (start + end) / 2
        active = (clip for clip in clips if clip["at"] <= center < clip["at"] + clip["end"] - clip["start"])
        front = max(active, key=lambda clip: (clip["track"], clip["at"], clip["id"]), default=None)
        if pieces and pieces[-1][2] is front:
            pieces[-1] = (pieces[-1][0], end, front)
        else:
            pieces.append((start, end, front))
    return pieces


def render_video_timeline(clips, media, output: Path, canvas, on_segment):
    duration = timeline_length(clips)
    if not 0 < duration <= MAX_ASSEMBLY_SECONDS + 1e-6:
        raise ValueError("时间线时长无效")
    fps = 25
    scale = min(1, 1920 / canvas[0], 1080 / canvas[1])
    width, height = (max(2, int(size * scale) // 2 * 2) for size in canvas)
    base = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-n"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    audio = {}
    output.parent.mkdir(parents=True, exist_ok=True)

    def ffmpeg(args, cwd, timeout, *, probe=False):
        result = run_process(base + args, cwd=cwd, timeout=timeout, creationflags=flags)
        if result.returncode and not probe:
            raise ValueError("时间线渲染失败，请检查素材编码和范围")
        return result.returncode == 0

    with TemporaryDirectory(prefix="cutliner-tracks-", dir=output.parent) as folder:
        root = Path(folder)
        pieces = [(round(start * fps), round(end * fps), start, clip) for start, end, clip in flatten_timeline(clips)]
        pieces = [piece for piece in pieces if piece[1] > piece[0]]
        entries = []
        for i, (first, last, at, clip) in enumerate(pieces, 1):
            checkpoint()
            on_segment(i, len(pieces))
            length = (last - first) / fps
            silent = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            if clip is None:
                inputs = ["-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps}", *silent]
                audio_input = "1:a:0"
            else:
                key = clip["media_id"]
                path = str(media[key]["path"])
                if key not in audio:
                    audio[key] = ffmpeg(["-i", path, "-map", "0:a:0", "-t", "0", "-f", "null", "-"], root, 30, probe=True)
                start = min(clip["end"] - .000001, clip["start"] + max(0., at - clip["at"]))
                inputs = ["-ss", f"{start:.6f}", "-i", path, *([] if audio[key] else silent)]
                audio_input = "0:a:0" if audio[key] else "1:a:0"
            name = f"piece-{i:03d}.mkv"
            vf = (f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                  f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,tpad=stop_mode=clone:stop_duration={length:.4f}")
            ffmpeg([*inputs, "-map", "0:v:0", "-map", audio_input, "-vf", vf, "-af", "apad", "-t", f"{length:.4f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-threads", "2",
                    "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", name], root, max(90, length * 8))
            entries.append(f"file {name}\nduration {length:.4f}\n")
        manifest = root / "sequence.ffconcat"
        manifest.write_text("ffconcat version 1.0\n" + "".join(entries), encoding="ascii")
        joined = root / "cutliner.mp4"
        ffmpeg(["-f", "concat", "-safe", "1", "-i", manifest.name, "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart",
                joined.name], root, max(90, duration * 2))
        actual = VideoReader().read_metadata(joined)
        if actual.frame_count < 1 or not math.isclose(actual.duration_seconds, duration, abs_tol=.12):
            raise ValueError("成片时长与时间线不一致")
        checkpoint()
        joined.rename(output)
