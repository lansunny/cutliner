"""Bound concurrent thumbnail decodes and share cache misses across HTTP requests."""

import math
from pathlib import Path
from threading import BoundedSemaphore, Lock
from uuid import uuid4

import cv2

from mini_agent.video.frame_extractor import _display_frame


def decode_jpeg(path, seconds):
    capture = cv2.VideoCapture(path)
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, frame = capture.read()
        if not ok:
            raise ValueError("无法生成缩略图：原片不可访问，或该位置无法解码")
        frame = _display_frame(frame, capture, max_side=640)
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if not ok:
            raise ValueError("无法编码缩略图")
        return data.tobytes()
    finally:
        capture.release()


class ThumbnailCache:
    def __init__(self, max_decoders=2, decode=decode_jpeg):
        self.decode = decode
        self.slots = BoundedSemaphore(max_decoders)
        self.locks = tuple(Lock() for _ in range(32))

    def get(self, folder: Path, media, at):
        if not math.isfinite(at):
            raise ValueError("缩略图时间无效，请重新定位")
        at = max(0, min(at, media["duration"] - .04))
        path = folder / f"{media['id']}_{at:.2f}.jpg"
        if path.is_file():
            return path
        lock = self.locks[hash(path) % len(self.locks)]
        with lock:
            if path.is_file():
                return path
            folder.mkdir(parents=True, exist_ok=True)
            with self.slots:
                jpeg = self.decode(media["path"], at)
            temporary = folder / f".{uuid4().hex}.tmp"
            try:
                temporary.write_bytes(jpeg)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return path
