"""Configuration and lightweight asset check for the pure visual route."""

import hashlib
import os

from mini_agent.video.audio_visual_events import DEFAULT_PYTHON, PROJECT

DEFAULT_VISUAL_MODEL = "flashvtg"
MODELS = {"qd_detr": "QD-DETR / CLIP", "flashvtg": "FlashVTG / SlowFast R-50 + CLIP ViT-B/32"}
ROOT = PROJECT / "experiments/video_grounding_local/weights"
FLASH = ROOT / "flashvtg_qv_slowclip"
DEPS = ROOT / "flashvtg_deps"
FLASH_SRC = ROOT / "upstream/FlashVTG"
HERO_SRC = ROOT / "upstream/HERO_Video_Feature_Extractor"
FLASH_COMMIT = "25b95916feed900038fa762985c196ee14f16c59"
HERO_COMMIT = "edcc012a655f00a18a34e12b75719e08c7e2f034"
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
FLASH_SHA = "a0455b7b7b406e7a5abb8b1b51bac11ba7ea7bdc9e56095a069572ff251e2101"
OPT_SHA = "8a83816e2b4305ef65f3c1eeec5e3844d3b22c31ba17d6c8b00d00e45c697c5a"
SLOWFAST_SHA = "8988deb84b65226669eba1a5da6d14fd170dba374891b21439079c90dd80c026"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visual_model(override=None):
    name = override if override is not None else os.getenv("CUTLINER_VISUAL_MODEL", DEFAULT_VISUAL_MODEL)
    name = name.strip().lower()
    if name not in MODELS:
        raise ValueError("CUTLINER_VISUAL_MODEL 必须为 flashvtg 或 qd_detr")
    return name


def visual_health():
    """Cheap check; a retrieval still has to verify weights and execute on device."""
    try:
        name = visual_model()
    except ValueError as error:
        return {"status": "invalid_config", "error": str(error)}
    required = [ROOT / "ViT-B-32.pt", DEFAULT_PYTHON]
    if name == "flashvtg":
        required += [FLASH / "model_best.ckpt", FLASH / "opt.json", FLASH / "SLOWFAST_8x8_R50.pkl",
                     FLASH_SRC / "FlashVTG/model.py", HERO_SRC / "slowfast/slowfast/models/video_model_builder.py",
                     DEPS / "nncore/__init__.py", DEPS / "fvcore/__init__.py"]
    else:
        required += [ROOT / "clip_qd_detr_qvhighlight.ckpt"]
    missing = [path.name for path in required if not path.is_file()]
    return {"model": name, "label": MODELS[name], "hybrid_visual_model": "qd_detr",
            "status": "missing_assets" if missing else "assets_present", "missing": missing,
            "fallback": "explicit_only"}
