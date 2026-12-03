"""Local, film-scoped face clustering. No cast gallery or external service."""
from __future__ import annotations

import base64
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


INDEX_VERSION = 1
SAMPLE_FPS = 4
MODEL_NAMES = ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx")


def merged(ranges):
    result = []
    for start, end in sorted((start, end) for start, end in ranges):
        if end <= start:
            continue
        if result and start <= result[-1][1] + 1e-7:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


@dataclass
class Track:
    shot: int
    spans: list = field(default_factory=list)
    exemplars: list = field(default_factory=list)
    avatar: str = ""
    quality: float = 0
    box: tuple = ()
    last: int = -1
    count: int = 0

    def add(self, i, span, box, feature, quality, avatar):
        self.last, self.box, self.count = i, box, self.count + 1
        self.spans = merged([*self.spans, span])
        self.exemplars = sorted([*self.exemplars, (quality, i, feature)],
                                key=lambda item: (item[0], item[1]), reverse=True)[:4]
        if quality > self.quality:
            self.avatar, self.quality = avatar(), quality

    def similarity(self, other):
        scores = sorted((float(a @ b) for _, _, a in self.exemplars
                         for _, _, b in other.exemplars), reverse=True)
        return sum(scores[:3]) / len(scores[:3])


def overlap(a, b):
    return any(x < v - 1e-7 and u < y - 1e-7 for x, y in a for u, v in b)


def summarize(tracks, duration, threshold=.52, checkpoint=lambda: None):
    # Seed with reliable tracks. Never let two simultaneously visible faces share an ID.
    groups = []
    for track in sorted(tracks, key=lambda t: (-t.count, t.spans[0][0])):
        checkpoint()
        choices = []
        for group in groups:
            if any(t.shot == track.shot and overlap(t.spans, track.spans) for t in group):
                continue
            score = max(track.similarity(anchor) for anchor in group[:4])
            if score >= threshold:
                choices.append((score, group))
        choices.sort(key=lambda row: -row[0])
        if choices and (len(choices) == 1 or choices[0][0] - choices[1][0] >= .04):
            choices[0][1].append(track)
        else:
            groups.append([track])
    rows = []
    for group in groups:
        # A valid short reappearance can attach to an established person, but an
        # isolated one-frame detection cannot establish an identity of its own.
        if sum(t.count for t in group) < 2:
            continue
        by_shot = {}
        for t in group:
            by_shot.setdefault(t.shot, []).extend(t.spans)
        spans = sorted(span for group_spans in by_shot.values() for span in merged(group_spans))
        seen = sum(end - start for start, end in merged(spans))
        rows.append({"avatar": max(group, key=lambda t: t.quality).avatar, "ranges": spans,
                     "visible_seconds": seen, "share": min(1, seen / duration)})
    rows.sort(key=lambda p: (-p["visible_seconds"], p["ranges"][0]))
    return [dict(p, id=str(i)) for i, p in enumerate(rows, 1)]


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    common = max(0, min(x+w, u+s)-max(x, u)) * max(0, min(y+h, v+t)-max(y, v))
    return common / max(1, w*h+s*t-common)


def model_paths(default_dir):
    directory = Path(os.environ.get("CUTLINER_FACE_MODELS", str(default_dir))).expanduser()
    paths = [directory / name for name in MODEL_NAMES]
    if not all(p.is_file() for p in paths):
        raise ValueError("缺少本地人脸模型。请按 docs/person-index.md 配置 YuNet 和 SFace，再重新分析。")
    return paths


def analyze(metadata, model_dir, checkpoint, progress):
    import cv2
    import imageio_ffmpeg
    from mini_agent.video.shot_detector import ShotDetector

    det_path, rec_path = model_paths(model_dir)
    width, height = metadata.width, metadata.height
    scale = min(1, 1280 / max(width, height))
    width, height = max(2, round(width*scale/2)*2), max(2, round(height*scale/2)*2)
    detector = cv2.FaceDetectorYN.create(str(det_path), "", (width, height), .85, .3, 3000)
    recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
    duration = float(metadata.duration_seconds)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("无法读取整部影片的有效时长")
    progress("检测镜头边界")
    cuts = set()
    windows = ShotDetector().iter_windows(metadata)
    try:
        for window in windows:
            checkpoint()
            start = window.shot.start_seconds
            if 0 < start < duration:
                cuts.add(start)
    finally:
        windows.close()
    cuts = sorted(cuts)
    fps = min(SAMPLE_FPS, float(metadata.fps))
    reader = imageio_ffmpeg.read_frames(str(metadata.file_path), pix_fmt="bgr24",
        output_params=["-vf", f"fps={fps}:start_time=0,scale={width}:{height}", "-vsync", "0"])
    tracks, active = [], []
    shot, previous_shot = 0, -1
    try:
        next(reader)
        for i, raw in enumerate(reader):
            checkpoint()
            at = i / fps
            if at >= duration:
                break
            while shot < len(cuts) and at >= cuts[shot]:
                shot += 1
            if shot != previous_shot:
                active.clear()
                previous_shot = shot
            if i % max(1, int(10*fps)) == 0:
                progress(f"扫描露脸区间 · {min(99, int(at/duration*100))}%")
            image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            _, faces = detector.detect(image)
            active[:] = [t for t in active if i-t.last <= 2]
            detections = []
            for face in faces if faces is not None else ():
                box = tuple(float(x) for x in face[:4])
                if min(box[2:]) < 24:
                    continue
                crop = recognizer.alignCrop(image, face)
                feature = recognizer.feature(crop).reshape(-1)
                norm = np.linalg.norm(feature)
                if norm > 0 and np.isfinite(norm):
                    detections.append((box, feature/norm, crop, float(face[-1])*min(box[2:])))
            pairs = []
            for j, (box, feature, _, _) in enumerate(detections):
                for k, track in enumerate(active):
                    affinity = max(float(feature @ vec) for _, _, vec in track.exemplars)
                    spatial = iou(box, track.box)
                    if spatial >= .12 and affinity >= .36:
                        pairs.append((affinity + .35*spatial, j, k))
            assigned, used = {}, set()
            for _, j, k in sorted(pairs, reverse=True):
                if j not in assigned and k not in used:
                    assigned[j] = active[k]
                    used.add(k)
            for j, (box, feature, crop, quality) in enumerate(detections):
                track = assigned.get(j)
                if track is None:
                    track = Track(shot)
                    active.append(track)
                    tracks.append(track)
                def avatar():
                    ok, encoded = cv2.imencode(".jpg", cv2.resize(crop, (80, 80)), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    return base64.b64encode(encoded.tobytes()).decode("ascii") if ok else ""
                track.add(i, (at, min(duration, at+1/fps, cuts[shot] if shot < len(cuts) else duration)),
                          box, feature, quality, avatar)
    finally:
        reader.close()
    progress("合并跨镜头人物")
    checkpoint()
    return {"version": INDEX_VERSION, "duration": duration, "sample_fps": fps,
            "people": summarize(tracks, duration, checkpoint=checkpoint)}
