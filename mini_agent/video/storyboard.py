"""Storyboard planning and ordered, single-source assembly."""

import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import imageio_ffmpeg
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from mini_agent.config import Settings
from mini_agent.video.job_control import checkpoint, run_process
from mini_agent.video.reader import VideoReader


MAX_SHOTS = 12
MAX_ASSEMBLY_SECONDS = 1200
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class PlannedShot(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    title: Title
    target: Description
    visual_query_en: Description
    required: bool = True
    target_seconds: float | None = Field(default=None, ge=.1, le=300)


class StoryboardPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shots: list[PlannedShot] = Field(min_length=2, max_length=5)
    max_total_duration_seconds: float | None = Field(default=None, gt=0, le=MAX_ASSEMBLY_SECONDS)


class ShotPick(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    run_id: str = Field(min_length=1, max_length=120)
    candidate_id: str = Field(min_length=1, max_length=120)
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.end - self.start < .099999:
            raise ValueError("每个镜头至少需要 0.1 秒")
        return self


class AssemblyShot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Title
    required: bool
    pick: ShotPick | None


class StoryboardAssembly(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    shots: list[AssemblyShot] = Field(min_length=1, max_length=MAX_SHOTS)

    @model_validator(mode="after")
    def complete(self):
        missing = [shot.title for shot in self.shots if shot.required and shot.pick is None]
        if missing:
            raise ValueError("必选分镜还没选片：" + "、".join(missing))
        ranges = [shot.pick for shot in self.shots if shot.pick is not None]
        if not ranges or sum(pick.end - pick.start for pick in ranges) > MAX_ASSEMBLY_SECONDS:
            raise ValueError("请选片，且成片总时长不能超过 20 分钟")
        return self


async def plan_storyboard(description: str) -> StoryboardPlan:
    """Plan the intended shots without claiming they exist in the source."""
    settings = Settings.from_env()
    async with AsyncOpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url,
                           timeout=35, max_retries=0) as client:
        completion = await client.chat.completions.create(
            model=settings.deepseek_model,
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=1600,
            messages=[
                {"role": "system", "content":
                 "为单个已有长视频制定可编辑分镜，不查看素材、不得猜测时间戳、不得声称找到镜头。"
                 "按叙事或用户指定顺序拆成 2–5 个视觉检索目标，不新增用户未要求的必选条件。"
                 "只返回 JSON：{\"shots\":[{\"title\":\"简短中文标题\",\"target\":\"清晰目标\","
                 "\"visual_query_en\":\"English visual search query\",\"required\":true,\"target_seconds\":null}]}。"
                 "时长仅在用户明确提到时填写。若用户明确给出总时长上限，顶层增加 max_total_duration_seconds，单位秒，不要把单镜头长度当作总时长。"
                 "音频、对白需求必须原样保留在 target 中，"
                 "但 visual_query_en 仅描述可见内容；不要把有画面候选当成已验证声音。"},
                {"role": "user", "content": description},
            ],
        )
    checkpoint()
    return StoryboardPlan.model_validate_json(completion.choices[0].message.content or "")


def render_storyboard(source: Path, picks: list[ShotPick], output: Path, on_segment=None):
    """Cut in storyboard order and encode audio once after joining PCM segments."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    expected = sum(pick.end - pick.start for pick in picks)
    if not math.isfinite(expected) or not 0 < expected <= MAX_ASSEMBLY_SECONDS:
        raise ValueError("成片时长无效")
    output.parent.mkdir(parents=True, exist_ok=True)
    base = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n"]
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def run(arguments, cwd, seconds):
        result = run_process(base + arguments, cwd=cwd, timeout=seconds, creationflags=no_window)
        if result.returncode != 0:
            raise ValueError("FFmpeg 无法处理当前分镜素材，请检查源文件编码与选段")

    with TemporaryDirectory(prefix="cutliner-segments-", dir=output.parent) as directory:
        pieces = []
        for i, pick in enumerate(picks, 1):
            checkpoint()
            if on_segment:
                on_segment(i, len(picks))
            name = f"shot_{i:03d}.mkv"
            length = pick.end - pick.start
            run(["-ss", f"{pick.start:.6f}", "-i", str(source), "-t", f"{length:.6f}",
                 "-map", "0:v:0", "-map", "0:a?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                 "-threads", "2", "-c:a", "pcm_s16le", name], directory, max(90, length * 8))
            pieces.append(f"file {name}\n")
        manifest = Path(directory) / "sequence.ffconcat"
        manifest.write_text("ffconcat version 1.0\n" + "".join(pieces), encoding="ascii")
        checkpoint()
        # Contain partial results in the temporary directory; publish only a validated file.
        joined = Path(directory) / "joined.mp4"
        run(["-f", "concat", "-safe", "1", "-i", manifest.name, "-map", "0:v:0", "-map", "0:a?",
             "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", joined.name], directory, max(90, expected * 2))
        actual = VideoReader().read_metadata(joined)
        tolerance = max(.20, len(picks) * (2 / actual.fps + .04))
        if actual.frame_count < 1 or abs(actual.duration_seconds - expected) > tolerance:
            raise ValueError("拼接成片的实际时长超出容差")
        checkpoint()
        if output.exists():
            raise ValueError("该成片已存在，请重新提交导出")
        joined.rename(output)
    return actual
