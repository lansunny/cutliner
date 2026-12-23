"""Inference adapter for the published QVHighlights SlowFast + CLIP checkpoint."""

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from mini_agent.video.frame_geometry import FIT_PROFILE, square_geometry
from mini_agent.video.visual_backend import (CLIP_SHA, DEPS, FLASH, FLASH_COMMIT, FLASH_SHA, FLASH_SRC,
    HERO_COMMIT, HERO_SRC, OPT_SHA, ROOT, SLOWFAST_SHA, sha256)

MODEL_NAME = "FlashVTG / SlowFast R-50 + CLIP ViT-B/32 QVHighlights"
CADENCE = 2
FAST_SOURCE_FPS = 30
SOURCE_FRAMES = FAST_SOURCE_FPS * CADENCE
PROFILE = "hero_kinetics400_r50_8x8_rgb_30fps_2s_v1"
_dll_handles = []


def verified(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"FlashVTG: SHA-256 mismatch for {path.name}")
    return path


def _upstream():
    paths = (FLASH_SRC, HERO_SRC / "slowfast", DEPS)
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(f"FlashVTG asset missing: {path}; run prepare_flashvtg.py")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    dll_dir = DEPS / "pywin32_system32"
    if os.name == "nt" and dll_dir.is_dir() and not _dll_handles:
        _dll_handles.append(os.add_dll_directory(str(dll_dir)))
        sys.path[:0] = [str(DEPS / "win32"), str(DEPS / "win32/lib")]


def load_head(device):
    _upstream()
    from nncore import Config
    from FlashVTG.model import build_model1

    config_path = verified(FLASH / "opt.json", OPT_SHA)
    options = json.loads(config_path.read_text(encoding="utf-8"))
    dims = [Path(folder).name for folder in options["v_feat_dirs"]]
    if (dims != ["slowfast_features", "clip_features"] or options["v_feat_dim"] != 2816
            or options["t_feat_dim"] != 512 or options["clip_length"] != CADENCE
            or options["ctx_mode"] != "video_tef" or options["q_feat_type"] != "last_hidden_state"
            or options["no_norm_vfeat"] or options["no_norm_tfeat"]
            or options["span_loss_type"] != "l1" or options["config"] != "data/MR.py"):
        raise ValueError("FlashVTG: release config is incompatible with the SlowFast+CLIP adapter")
    config = argparse.Namespace(**options)
    config.v_feat_dim += 2   # TestOptions adds window-relative TEF.
    config.device = device
    config.cfg = Config.from_file(str(FLASH_SRC / config.config))
    path = verified(FLASH / "model_best.ckpt", FLASH_SHA)
    with torch.serialization.safe_globals([argparse.Namespace, Config]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model, _ = build_model1(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().requires_grad_(False).to(device)
    print(f"FlashVTG QVHighlights SlowFast+CLIP loaded strictly; device={device}; SHA256={FLASH_SHA}", flush=True)
    return model, config


def load_slowfast(device):
    _upstream()
    from slowfast.config.defaults import get_cfg
    from slowfast.models.video_model_builder import SlowFastModel
    from slowfast.utils.c2_model_loading import get_name_convert_func

    cfg = get_cfg()
    cfg.merge_from_file(str(HERO_SRC / "slowfast/configs/Kinetics/c2/extract_SLOWFAST_8x8_R50.yaml"))
    model = SlowFastModel(cfg, last_fc=True)
    # Only the byte-identical official Facebook Caffe2 release is accepted.
    with verified(FLASH / "SLOWFAST_8x8_R50.pkl", SLOWFAST_SHA).open("rb") as stream:
        blobs = pickle.load(stream, encoding="latin1")["blobs"]
    convert = get_name_convert_func()
    expected = model.state_dict()
    state = {}
    for key, blob in blobs.items():
        mapped = convert(key)
        if mapped in expected and tuple(blob.shape) == tuple(expected[mapped].shape):
            state[mapped] = torch.from_numpy(blob)
    missing = set(expected) - set(state)
    if any(not key.endswith(".num_batches_tracked") for key in missing):
        raise ValueError(f"SlowFast: incomplete Caffe2 mapping: {sorted(missing)[:8]}")
    model.load_state_dict({**expected, **state}, strict=True)
    print(f"SlowFast Kinetics-400 R-50 loaded: {len(state)} tensors; device={device}", flush=True)
    return model.eval().requires_grad_(False).to(device), cfg


def _rows(array, width):
    if array.ndim != 2 or not len(array) or array.shape[1] != width or not np.isfinite(array).all():
        raise ValueError(f"Invalid FlashVTG features; expected finite [N,{width}], got {array.shape}")
    return array


def _sample_indices(source_fps, cfg, device):
    # Match HERO temporal_sampling on a 2s chunk, including its clamping.
    sample_span = cfg.DATA.NUM_FRAMES * cfg.DATA.SAMPLING_RATE * math.floor(source_fps) / FAST_SOURCE_FPS
    fast = torch.linspace(0, sample_span - 1, cfg.DATA.NUM_FRAMES).clamp(0, SOURCE_FRAMES - 1).long()
    slow = torch.linspace(0, cfg.DATA.NUM_FRAMES - 1, cfg.DATA.NUM_FRAMES // cfg.SLOWFAST.ALPHA).long()
    return fast.tolist(), slow.to(device)


def _slowfast_stream(qd, model, cfg, video, start, duration, device, source_fps, tone_map, backend, view):
    indices, slow_indices = _sample_indices(source_fps, cfg, device)
    selected = set(indices)
    reader = qd._sample_frames(video, start, duration, 1 / FAST_SOURCE_FPS, tone_map, backend, frame_view=view)
    slots, vectors = {}, []
    last, count = None, 0

    def encode():
        # Transfer only the 32 input frames of this chunk, never a whole window.
        array = np.stack([np.frombuffer(slots.get(i, last), np.uint8) for i in indices])
        fast = torch.from_numpy(array.reshape(1, -1, 224, 224, 3)).permute(0, 4, 1, 2, 3).to(device)
        fast = (fast.float().div_(255).sub_(0.45).div_(0.225 + 1e-8)).contiguous()
        result = model([fast.index_select(2, slow_indices), fast])
        vectors.append(result.detach().to(device="cpu", dtype=torch.float16).numpy())
        slots.clear()
        if len(vectors) % 50 == 0:
            print(f"SlowFast encoded {len(vectors)} × {CADENCE}s", flush=True)

    try:
        for count, frame in enumerate(reader, 1):
            last = frame
            offset = (count - 1) % SOURCE_FRAMES
            if offset in selected:
                slots[offset] = frame
            if offset == SOURCE_FRAMES - 1:
                encode()
        if count < max(1, math.floor(duration * FAST_SOURCE_FPS) - 2):
            raise RuntimeError(f"SlowFast decode ended early: {count} frames for {duration}s")
        if count % SOURCE_FRAMES:
            encode()  # HERO repeats only the last observed image to finish the tail cell.
        return _rows(np.concatenate(vectors), 2304), count
    finally:
        reader.close()


def slowfast_features(qd, video, start, duration, device, info, tone_map, view):
    square_geometry(view)
    stat = video.stat()
    fps = float(info["fps"])
    if not math.isfinite(fps) or fps < 1:
        raise ValueError("SlowFast requires a valid video-frame rate")
    signature = {"source": str(video.resolve()), "mtime_ns": stat.st_mtime_ns, "size": stat.st_size,
                 "start": start, "duration": duration, "input_fps": fps, "cadence": CADENCE,
                 "frame_view": "center224" if view == "center" else FIT_PROFILE, "tone_map": tone_map,
                 "profile": PROFILE, "slowfast_sha256": SLOWFAST_SHA, "extractor": HERO_COMMIT,
                 "flash_config_sha256": OPT_SHA, "pixel_format": info.get("pix_fmt")}
    backends = qd._decode_profiles("auto", device, duration, info.get("pix_fmt"))
    root = ROOT.parent / "cache/flashvtg_qv_slowclip_v1"

    def path_for(backend):
        key = hashlib.sha256(json.dumps({**signature, "decoder": backend}, sort_keys=True).encode()).hexdigest()
        return root / f"{key}.npz"

    if os.getenv("CUTLINER_BYPASS_VISUAL_CACHE") != "1":
        for backend in backends:
            path = path_for(backend)
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    array = _rows(data["features"], 2304)
                    count = int(data["decode_frames"])
                if len(array) != math.ceil(count / SOURCE_FRAMES) or abs(count - duration * FAST_SOURCE_FPS) > 3:
                    raise ValueError("SlowFast cache length does not match its requested interval")
                return array, {"cache": str(path), "hit": True, "decoder": backend, "decode_frames": count}

    model, cfg = load_slowfast(device)
    started = time.perf_counter()
    for backend in backends:
        print(f"SlowFast decoder: {backend}", flush=True)
        try:
            array, count = _slowfast_stream(qd, model, cfg, video, start, duration, device, fps, tone_map, backend, view)
            break
        except (OSError, RuntimeError) as error:
            if backend == backends[-1] or isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            print(f"SlowFast decode backend {backend} failed; trying next decoder: {str(error)[-260:]}", flush=True)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    end_stat = video.stat()
    if (stat.st_size, stat.st_mtime_ns) != (end_stat.st_size, end_stat.st_mtime_ns):
        raise RuntimeError("Source changed during SlowFast extraction; cache not saved")
    path = path_for(backend)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        pending = Path(temp.name)
    try:
        np.savez_compressed(pending, features=array, decode_frames=count)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return array, {"cache": str(path), "hit": False, "decoder": backend, "decode_frames": count,
                   "decode_encode_seconds": time.perf_counter() - started}


def unit_rows(x):
    # A separate norm for each stream (not one norm over 2816 columns).
    return x / (x.norm(dim=-1, keepdim=True) + 1e-5)


def locate(qd, model, visual, text, text_mask, config, start, duration, device, *, window_stride=None):
    length, starts = qd.window_layout(len(visual), config.max_v_l, window_stride)
    left = torch.arange(length, dtype=torch.float32) / length
    tef = torch.stack((left, left + 1 / length), dim=-1)
    mask = torch.ones(1, length, device=device)
    rows = []
    for window, offset in enumerate(starts):
        chunk = torch.cat((visual[offset:offset + length], tef), dim=-1).unsqueeze(0).to(device)
        raw = model(src_vid=chunk, src_vid_mask=mask, src_txt=text, src_txt_mask=text_mask,
                    vid=None, qid=None, targets={})["_out"]["boundary"]
        window_start = start + offset * CADENCE
        window_end = min(start + duration, window_start + length * CADENCE)
        for lo, hi, score in raw.cpu().tolist():
            if not all(map(math.isfinite, (lo, hi, score))):
                raise ValueError("Non-finite FlashVTG boundary")
            # FlashVTG already returns seconds, not normalized centers/widths.
            lo, hi = max(window_start, window_start + lo), min(window_end, window_start + hi)
            if lo < hi:
                rows.append({"start": lo, "end": hi, "score": score, "window": window})
    selected = []
    for row in sorted(rows, key=lambda item: -item["score"]):
        if all(qd.temporal_iou(row, kept) < config.nms_thd for kept in selected):
            selected.append(row)
    return selected, len(starts)


def flash_proposals(qd, request, device, info, rank_visual_features, visual_rows, encoder_sink=None):
    duration, start = request["duration_seconds"], request["start_seconds"]
    if not all(map(math.isfinite, (duration, start))) or start < 0 or start + duration > info["duration"] + 0.1:
        raise ValueError("Invalid FlashVTG source interval")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FlashVTG requested CUDA, but CUDA is unavailable")
    if device != "cuda" and request.get("device", "auto") == "auto":
        raise RuntimeError("FlashVTG requires CUDA in auto mode; choose CPU explicitly or select qd_detr")
    for path in (FLASH / "opt.json", FLASH / "model_best.ckpt", FLASH / "SLOWFAST_8x8_R50.pkl"):
        if not path.is_file():
            raise FileNotFoundError(f"FlashVTG asset missing: {path.name}; run prepare_flashvtg.py or explicitly select qd_detr")
    view = request.get("frame_view", "fit")
    if view not in {"center", "fit"}:
        raise ValueError("Coarse FlashVTG supports only center and fit")
    tone_map = any(tag in info.get("pix_fmt", "") for tag in ("smpte2084", "arib-std-b67", "bt2020"))
    video = Path(request["video"])
    started = time.perf_counter()
    with torch.inference_mode():
        motion, slowfast = slowfast_features(qd, video, start, duration, device, info, tone_map, view)
        slow_seconds = time.perf_counter() - started
        started = time.perf_counter()
        validator = verified(ROOT / "ViT-B-32.pt", CLIP_SHA)
        encoder, _ = qd.clip.load(str(validator), device=device, jit=False)
        encoder.eval().requires_grad_(False)
        decode = {}
        clip, cache, hit = qd.extract_features(video, start, duration, encoder, device, float(CADENCE), 4,
            tone_map, "auto", pixel_format=info.get("pix_fmt"), diagnostics=decode, frame_view=view)
        _rows(clip.numpy(), 512)
        if abs(len(motion) - len(clip)) > 1:
            raise ValueError(f"FlashVTG feature clocks differ: SlowFast={len(motion)}, CLIP={len(clip)}")
        count = min(len(motion), len(clip))
        aligned_clip = clip[:count]
        fused = torch.cat((unit_rows(torch.from_numpy(motion[:count]).float()), unit_rows(aligned_clip.float())), dim=-1)
        clip_seconds = time.perf_counter() - started
        started = time.perf_counter()
        model, config = load_head(device)

        def infer(text, mask, cfg, stride):
            return locate(qd, model, fused, text, mask, cfg, start, duration, device, window_stride=stride)

        proposals, windows, ranking = rank_visual_features(
            qd, (model, config, encoder), aligned_clip, request, device, rank_all=True,
            locate_fn=infer, max_query_tokens=config.max_q_l, text_norm=unit_rows)
        head_seconds = time.perf_counter() - started
    if encoder_sink is not None:
        encoder_sink.append(encoder)
    return visual_rows(request, proposals, ranking, MODEL_NAME, rank_all=True), {
        "model": "flashvtg", "revision": FLASH_COMMIT, "checkpoint_sha256": FLASH_SHA,
        "feature_cache": cache, "feature_cache_hit": hit and slowfast["hit"], "clip_cache_hit": hit,
        "feature_windows": windows, "sample_interval_seconds": CADENCE, "tone_map": tone_map, "decode": decode,
        "slowfast": {**slowfast, "profile": PROFILE, "sample_fps": FAST_SOURCE_FPS},
        "feature_counts": {"slowfast": len(motion), "clip": len(clip), "paired": count},
        "ranking": ranking, "timing_seconds": {"slowfast": slow_seconds, "clip": clip_seconds, "head": head_seconds},
        "limitations": "Uncalibrated temporal proposals, not verification of the requested action",
    }
