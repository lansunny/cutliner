"""Exercise routing and the worker contract without downloading any assets."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mini_agent.video import neural_retriever as retrieval
from mini_agent.video.schemas import VideoMetadata, VideoTaskSpec
from mini_agent.video.visual_backend import visual_health


@pytest.fixture
def search(monkeypatch, tmp_path):
    monkeypatch.delenv("CUTLINER_VISUAL_MODEL", raising=False)
    video = tmp_path / "fixture.mp4"
    video.touch()
    meta = VideoMetadata(file_path=video, duration_seconds=20, fps=30, frame_count=600, width=320, height=180)
    task = VideoTaskSpec(query="画面", visual_query_en="A scene")
    worker = SimpleNamespace(
        stdin=Mock(drain=AsyncMock()), stdout=Mock(), stderr=Mock(readline=AsyncMock(return_value=b"")),
        wait=AsyncMock(), returncode=0)
    monkeypatch.setattr(retrieval.asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    retriever = retrieval.NeuralVideoRetriever(python=sys.executable, refine_visual_boundaries=False)

    def run(model, spec=task, window=None):
        row = {"start_seconds": 3., "end_seconds": 5., "score": .8,
               "model_evidence": [{"modality": "visual", "model_name": model, "label": "A scene",
                                   "start_seconds": 3., "end_seconds": 5., "score": .8}]}
        result = {"predictions": [row], "details": {"visual": {"model": model}}}
        worker.stdout.read = AsyncMock(return_value=json.dumps(result).encode())
        rows, _ = asyncio.run(retriever.retrieve(spec, meta, source_window=window))
        return json.loads(worker.stdin.write.call_args.args[0]), rows[0]

    return run


def test_default_and_source_offset(search):
    assert visual_health()["model"] == "flashvtg"
    request, row = search("flashvtg", window=(2, 18))
    assert request["visual_model"] == row.evidence_source == "flashvtg"
    assert (request["start_seconds"], request["duration_seconds"], request["source_duration_seconds"]) == (2, 16, 20)
    assert row.start_seconds == 3
    with pytest.raises(ValueError, match="时间范围"):
        search("flashvtg", window=(2, 21))


def test_no_silent_model_switch(search, monkeypatch):
    with pytest.raises(RuntimeError, match="指定模型"):
        search("qd_detr")
    monkeypatch.setenv("CUTLINER_VISUAL_MODEL", "qd_detr")
    request, row = search("qd_detr")
    assert request["visual_model"] == row.evidence_source == "qd_detr"
    monkeypatch.setenv("CUTLINER_VISUAL_MODEL", "typo")
    assert visual_health()["status"] == "invalid_config"
    with pytest.raises(ValueError, match="CUTLINER_VISUAL_MODEL"):
        search("flashvtg")


def test_hybrid_uses_its_own_visual_support(search, monkeypatch, tmp_path):
    monkeypatch.setattr(retrieval.LocalAudioVisualEventTool, "from_env", lambda: SimpleNamespace(run_dir=tmp_path))
    hybrid = VideoTaskSpec(query="一只叫的黑狗", visual_query_en="A black dog",
                           audio_condition_type="event_activity", audio_event_classes=["Bark"],
                           requires_extra_visual_grounding=True)
    request, row = search("qd_detr", hybrid)
    assert request["route"] == "hybrid" and request["visual_model"] == "qd_detr"
    assert row.evidence_source == "hybrid_neural"
