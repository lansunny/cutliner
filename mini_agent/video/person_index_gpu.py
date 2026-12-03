"""Opt-in local CUDA batch pipeline. Its output uses the existing People cache schema."""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
import torch
from torch.nn import functional as F
from torchvision.ops import nms

from mini_agent.video.person_index import INDEX_VERSION, SAMPLE_FPS, Track, iou, merged, model_paths, overlap
from mini_agent.video.shot_detector import ScanPoint, ShotDetector


CUDA = torch.device("cuda:0")
FACE_TEMPLATE = [(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
                 (41.5493, 92.3655), (70.7299, 92.2041)]


def scaled_shape(width, height, maximum):
    ratio = min(1, maximum / max(width, height))
    return tuple(max(2, round(x * ratio / 2) * 2) for x in (width, height))


def model_graph(path, *, detection, height=112, width=112):
    """Adapt only shape metadata and YuNet's three batch-1 Reshape constants."""
    graph = onnx.load(path)
    weights = {x.name: x for x in graph.graph.initializer}
    inputs = [x.name for x in graph.graph.input if x.name not in weights]
    if len(inputs) != 1:
        raise ValueError("Unexpected face model input signature")
    graph.graph.ClearField("input")
    graph.graph.input.append(onnx.helper.make_tensor_value_info(
        inputs[0], onnx.TensorProto.FLOAT, ["batch", 3, height, width]))
    graph.graph.ClearField("value_info")
    for output in graph.graph.output:
        for dim in output.type.tensor_type.shape.dim:
            dim.ClearField("dim_value")
    if detection:
        refs = {node.input[1] for node in graph.graph.node if node.op_type == "Reshape"}
        for name in refs:
            value = numpy_helper.to_array(weights[name]).tolist()
            if len(value) != 3 or value[:2] != [1, -1] or value[2] not in (1, 4, 10):
                raise ValueError(f"Unsupported YuNet reshape constant: {name}")
            weights[name].CopyFrom(numpy_helper.from_array(np.array([0, -1, value[2]], np.int64), name))
    return graph.SerializeToString()


class CudaModel:
    def __init__(self, path, log_dir, *, detection, height=112, width=112):
        self.detection, self.height, self.width = detection, height, width
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CUDAExecutionProvider")
        opt = ort.SessionOptions()
        opt.log_severity_level = 3
        opt.enable_profiling = True
        opt.profile_file_prefix = str(log_dir / ("yunet_cuda" if detection else "sface_cuda"))
        opt.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = ort.InferenceSession(model_graph(path, detection=detection, height=height, width=width),
            opt, providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0,
                                                        "cudnn_conv_algo_search": "HEURISTIC",
                                                        "gpu_mem_limit": 1_350_000_000})])
        self.session.disable_fallback()
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime did not initialize its CUDA provider")
        self.name = self.session.get_inputs()[0].name
        self.outputs = [x.name for x in self.session.get_outputs()]

    def __call__(self, data):
        if not data.is_cuda or data.dtype != torch.float32:
            raise ValueError("Face inference requires CUDA float32 input")
        data = data.contiguous()
        count = len(data)
        if self.detection:
            sizes = {name: (count, self.height // int(name.split("_")[1]) *
                            (self.width // int(name.split("_")[1])),
                            {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}[name.split("_")[0]])
                     for name in self.outputs}
        else:
            sizes = {self.outputs[0]: (count, 128)}
        out = {name: torch.empty(shape, dtype=torch.float32, device=CUDA) for name, shape in sizes.items()}
        binding = self.session.io_binding()
        binding.bind_input(self.name, "cuda", 0, np.float32, tuple(data.shape), data.data_ptr())
        for name, value in out.items():
            binding.bind_output(name, "cuda", 0, np.float32, tuple(value.shape), value.data_ptr())
        # FFmpeg, PyTorch and ORT own separate scheduling/streams. Use explicit
        # synchronization at the library boundaries with device-resident I/O.
        torch.cuda.current_stream().synchronize()
        self.session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return out

    def verify(self, batch):
        self(torch.zeros((batch, 3, self.height, self.width), dtype=torch.float32, device=CUDA))
        path = Path(self.session.end_profiling())
        with path.open(encoding="utf-8") as stream:
            rows = json.load(stream)
        events = Counter(row["args"]["provider"] for row in rows
                         if row.get("cat") == "Node" and row.get("args", {}).get("provider"))
        if not events or set(events) != {"CUDAExecutionProvider"}:
            raise RuntimeError(f"Unexpected model execution providers: {dict(events)}")
        return {"profile": path.name, "nodes": dict(events), "batch": batch}


def cuda_frames(source, start, samples, fps, width, height, batch, log, stats):
    """NVDEC + scale_cuda. The pipe carries only sampled NV12 frames, not BGR."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "verbose", "-nostdin",
               "-xerror", "-hwaccel", "cuda", "-hwaccel_device", "0", "-hwaccel_output_format", "cuda"]
    if start:
        command += ["-ss", f"{start:.9f}"]
    command += ["-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn", "-vf",
                f"fps={fps:.10g}:start_time=0:eof_action=pass,"
                f"scale_cuda={width}:{height}:format=nv12:interp_algo=bilinear,hwdownload,format=nv12",
                "-frames:v", str(samples), "-pix_fmt", "nv12", "-c:v", "rawvideo", "-threads", "1",
                "-f", "rawvideo", "pipe:1"]
    size = width * height * 3 // 2
    with log.open("x", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            seen = 0
            while seen < samples:
                t = time.perf_counter()
                raw = process.stdout.read(size * min(batch, samples - seen))
                stats["decode_pipe_wait"] += time.perf_counter() - t
                if not raw:
                    break
                if len(raw) % size:
                    raise RuntimeError("NVDEC pipe ended inside a frame")
                seen += len(raw) // size
                buffer = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height * 3 // 2, width).copy()
                yield torch.from_numpy(buffer).to(CUDA)
            if process.wait(timeout=30) != 0:
                raise RuntimeError(f"CUDA decode failed; see {log}")
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
    evidence = log.read_text(encoding="utf-8", errors="replace")
    if not ("pixfmt:cuda" in evidence and re.search(r"Parsed_scale_cuda.*fmt:nv12", evidence)
            and "NVDEC capabilities" in evidence):
        raise RuntimeError("Decode log did not prove NVDEC and scale_cuda; refusing index")


def bgr_nv12(frames, height):
    # Source is limited-range YUV. Keep the color matrix explicit (BT.709).
    _, _, width = frames.shape
    y = (frames[:, :height].float() - 16) * (255 / 219)
    uv = frames[:, height:].reshape(-1, height // 2, width // 2, 2).permute(0, 3, 1, 2).float()
    u, v = (F.interpolate(uv, scale_factor=2, mode="nearest") - 128).unbind(1)
    return torch.stack((y + 2.1124 * u, y - .2132 * u - .5329 * v, y + 1.7927 * v), 1).clamp_(0, 255)


def shot_stats(bgr, previous, size):
    thumb = F.interpolate(bgr, size=size, mode="bilinear", align_corners=False, antialias=True) / 255
    b, g, r = thumb.unbind(1)
    value, arg = thumb.max(dim=1)
    delta = value - thumb.min(dim=1).values
    div = delta.clamp_min(1e-6)
    hue = torch.where(arg == 2, (g-b)/div, torch.where(arg == 1, (b-r)/div+2, (r-g)/div+4))
    hue = (hue.remainder(6) * (16 / 6)).long().clamp(0, 15)
    sat = ((delta / value.clamp_min(1e-6)) * 4).long().clamp(0, 3)
    val = (value * 4).long().clamp(0, 3)
    bins = (hue * 16 + sat * 4 + val).flatten(1)
    hist = torch.zeros((len(bgr), 256), dtype=torch.float32, device=bgr.device)
    hist.scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.float32))
    hist /= bins.shape[1]
    prev_thumb, prev_hist = previous if previous is not None else (thumb[:1], hist[:1])
    colors = (thumb - torch.cat((prev_thumb, thumb[:-1]))).abs().mean((1, 2, 3))
    distances = (1 - (hist * torch.cat((prev_hist, hist[:-1]))).sqrt().sum(1)).clamp_min(0).sqrt()
    gray = (r * .299 + g * .587 + b * .114) * 255
    lap = gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1] + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:] - 4 * gray[:, 1:-1, 1:-1]
    scores = torch.stack((distances, colors, lap.var((1, 2), correction=0), gray.mean((1, 2))), 1)
    return hist, scores, (thumb[-1:].clone(), hist[-1:].clone())


class FaceBatch:
    def __init__(self, models, log_dir, width, height, batch):
        self.width, self.height = width, height
        self.pw, self.ph = (width + 31) // 32 * 32, (height + 31) // 32 * 32
        self.det = CudaModel(models[0], log_dir, detection=True, width=self.pw, height=self.ph)
        self.rec = CudaModel(models[1], log_dir, detection=False)
        self.proof = {"yunet": self.det.verify(batch), "sface": self.rec.verify(batch)}
        self.centers = {}
        for stride in (8, 16, 32):
            y, x = torch.meshgrid(torch.arange(self.ph//stride, device=CUDA),
                                  torch.arange(self.pw//stride, device=CUDA), indexing="ij")
            self.centers[stride] = torch.stack((x.flatten(), y.flatten()), 1)
        self.template = torch.tensor(FACE_TEMPLATE, dtype=torch.float32, device=CUDA)
        y, x = torch.meshgrid(torch.arange(112, device=CUDA), torch.arange(112, device=CUDA), indexing="ij")
        self.grid = torch.stack((x, y), -1).float() - self.template.mean(0)

    def boxes(self, frames):
        out = self.det(F.pad(frames, (0, self.pw-self.width, 0, self.ph-self.height)))
        parts = []
        for stride, centers in self.centers.items():
            score = (out[f"cls_{stride}"].clamp(0, 1) * out[f"obj_{stride}"].clamp(0, 1)).sqrt()[..., 0]
            reg = out[f"bbox_{stride}"]
            wh = reg[..., 2:].exp() * stride
            b, j = torch.where((score >= .85) & (wh.amin(-1) >= 24))
            wh = wh[b, j]
            left = (reg[b, j, :2] + centers[j]) * stride - wh / 2
            marks = (out[f"kps_{stride}"][b, j].reshape(-1, 5, 2) + centers[j, None]) * stride
            parts.append((b, torch.cat((left, wh, marks.flatten(1), score[b, j, None]), 1)))
        owners, boxes = (torch.cat(items) for items in zip(*parts))
        if not len(boxes):
            return owners, boxes
        xyxy = torch.cat((boxes[:, :2], boxes[:, :2] + boxes[:, 2:4]), 1)
        offset = (xyxy.max() - xyxy.min() + 1) * owners[:, None]
        keep = nms(xyxy + offset, boxes[:, -1].contiguous(), .3)
        return owners[keep], boxes[keep]

    def align(self, frames, owners, faces):
        points = faces[:, 4:14].reshape(-1, 5, 2)
        center = points.mean(1, keepdim=True)
        x, y = (points - center).unbind(-1)
        u, v = (self.template - self.template.mean(0)).unbind(-1)
        denom = (x*x+y*y).sum(1).clamp_min(1e-6)
        a = ((x*u+y*v).sum(1)/denom)[:, None, None]
        b = ((x*v-y*u).sum(1)/denom)[:, None, None]
        dx, dy = self.grid.unbind(-1)
        mag = (a*a+b*b).clamp_min(1e-10)
        cx, cy = center[:, None].unbind(-1)
        sx = cx + (a*dx+b*dy)/mag
        sy = cy + (a*dy-b*dx)/mag
        coords = torch.stack((sx * (2/(self.width-1)) - 1, sy * (2/(self.height-1)) - 1), -1)
        return F.grid_sample(frames[owners], coords, align_corners=True).round().clamp_(0, 255)

    def features(self, frames, owners, boxes):
        vectors, avatars = [], []
        for i in range(0, len(boxes), 12):
            crop = self.align(frames, owners[i:i+12], boxes[i:i+12])
            vec = next(iter(self.rec(crop.flip(1)).values()))
            vectors.append(F.normalize(vec, dim=1))
            avatars.append(F.interpolate(crop, size=(80, 80), mode="bilinear", align_corners=False)
                           .round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy())
        return vectors, avatars


def _exemplars(tracks):
    vectors = np.zeros((len(tracks), 4, 128), dtype=np.float32)
    mask = np.zeros((len(tracks), 4), dtype=bool)
    for i, track in enumerate(tracks):
        for j, (_, _, v) in enumerate(track.exemplars):
            vectors[i, j], mask[i, j] = v, True
    return torch.from_numpy(vectors).to(CUDA), torch.from_numpy(mask).to(CUDA)


def track_faces(observations, cuts, fps, duration):
    tracks, active, shot, pos = [], [], 0, 0
    for frame, detections in enumerate(observations):
        at = frame / fps
        if pos < len(cuts) and cuts[pos] <= at:
            while pos < len(cuts) and cuts[pos] <= at:
                pos += 1
            shot, active = pos, []
        active = [t for t in active if frame-t.last <= 2]
        pairs = []
        if active and detections:
            gallery, valid = _exemplars(active)
            current = torch.from_numpy(np.stack([d[1] for d in detections])).to(CUDA)
            sims = (current @ gallery.flatten(0, 1).T).view(len(detections), len(active), 4)
            affinity = sims.masked_fill(~valid, -2).amax(2).cpu().numpy()
            for j, (box, _, _, _) in enumerate(detections):
                for k, track in enumerate(active):
                    spatial = iou(box, track.box)
                    if spatial >= .12 and affinity[j, k] >= .36:
                        pairs.append((float(affinity[j, k]) + .35*spatial, j, k))
        assigned, used = {}, set()
        for _, j, k in sorted(pairs, reverse=True):
            if j not in assigned and k not in used:
                assigned[j] = active[k]
                used.add(k)
        for j, (box, vec, avatar, quality) in enumerate(detections):
            track = assigned.get(j)
            if track is None:
                track = Track(shot)
                active.append(track)
                tracks.append(track)
            stop = min(duration, at+1/fps, cuts[pos] if pos < len(cuts) else duration)
            track.add(frame, (at, stop), box, vec, quality, lambda: avatar)
    return tracks


def summarize_cuda(tracks, duration, batch=24):
    """Preserve greedy group decisions; compute only pair scores in bounded CUDA tiles."""
    if not tracks:
        return [], 0
    tracks = sorted(tracks, key=lambda t: (-t.count, t.spans[0][0]))
    g, valid = _exemplars(tracks)
    groups, tiles = [], 0
    for start in range(0, len(tracks), batch):
        end = min(start + batch, len(tracks))
        scores = np.empty((end-start, end), dtype=np.float32)
        for lo in range(0, end, 512):
            hi = min(lo+512, end)
            sim = (g[start:end].flatten(0, 1) @ g[lo:hi].flatten(0, 1).T)
            sim = sim.reshape(end-start, 4, hi-lo, 4).transpose(1, 2).reshape(end-start, hi-lo, 16)
            live = (valid[start:end, None, :, None] & valid[None, lo:hi, None, :]).flatten(2)
            best = sim.masked_fill(~live, -2).topk(3, dim=2).values
            good = live.sum(2).clamp(min=1, max=3)
            best = best.masked_fill(torch.arange(3, device=CUDA) >= good[..., None], 0)
            scores[:, lo:hi] = (best.sum(2)/good).cpu().numpy()
            tiles += 1
        for i in range(start, end):
            track = tracks[i]
            choices = []
            for group in groups:
                score = max(float(scores[i-start, j]) for j in group[:4])
                if score >= .52 and not any(tracks[j].shot == track.shot and overlap(tracks[j].spans, track.spans)
                                            for j in group):
                    choices.append((score, group))
            choices.sort(key=lambda pair: -pair[0])
            if choices and (len(choices) == 1 or choices[0][0]-choices[1][0] >= .04):
                choices[0][1].append(i)
            else:
                groups.append([i])
    people = []
    for ids in groups:
        group = [tracks[i] for i in ids]
        if sum(t.count for t in group) < 2:
            continue
        shots = defaultdict(list)
        for track in group:
            shots[track.shot].extend(track.spans)
        ranges = sorted(span for spans in shots.values() for span in merged(spans))
        visible = sum(b-a for a,b in merged(ranges))
        people.append({"avatar": max(group, key=lambda t: t.quality).avatar, "ranges": ranges,
                       "visible_seconds": visible, "share": min(1, visible/duration)})
    people.sort(key=lambda p: (-p["visible_seconds"], p["ranges"][0]))
    return [dict(p, id=str(i)) for i,p in enumerate(people, 1)], tiles


@torch.inference_mode()
def analyze_gpu(meta, models, log_dir, *, start=0., duration=None, batch=8, progress=lambda **_values: None):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA device 0 unavailable; no CPU fallback")
    if not 1 <= batch <= 12:
        raise ValueError("CUDA batch must be 1–12")
    duration = meta.duration_seconds-start if duration is None else duration
    if not math.isfinite(duration) or not 0 <= start < start+duration <= meta.duration_seconds + 1e-6:
        raise ValueError("Invalid analysis bounds")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    fps = min(SAMPLE_FPS, meta.fps)
    frames = math.ceil(duration*fps-1e-8)
    w,h = scaled_shape(meta.width, meta.height, 1280)
    sw,sh = scaled_shape(w,h,160)
    t = time.perf_counter()
    net = FaceBatch(model_paths(models), log_dir, w, h, batch)
    stats = {"load_verify": time.perf_counter()-t, "decode_pipe_wait": 0.0}
    cuda_ms = defaultdict(float)
    proof = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
             "onnxruntime": ort.__version__, "models": net.proof, "resolution": [w,h]}
    observations, points, prev = [], [], None

    def timed(label, work):
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before.record()
        value = work()
        after.record()
        after.synchronize()
        cuda_ms[label] += before.elapsed_time(after)
        return value

    t = time.perf_counter()
    with __import__("contextlib").closing(cuda_frames(meta.file_path, start, frames, fps, w, h, batch,
                                                      log_dir / "nvdec.log", stats)) as decoded:
        for raw in decoded:
            bgr = timed("nv12_to_bgr", lambda: bgr_nv12(raw, h))
            hist, scores, prev = timed("shot_pixels", lambda: shot_stats(bgr, prev, (sh,sw)))
            for vector, values in zip(hist.cpu().numpy(), scores.cpu().numpy()):
                points.append(ScanPoint(len(points)/fps, vector, *map(float, values), 0))
            owners, faces = timed("yunet_decode_nms", lambda: net.boxes(bgr))
            vectors, avatars = timed("align_sface", lambda: net.features(bgr, owners, faces))
            found = [[] for _ in raw]
            if vectors:
                data = torch.cat(vectors).cpu().numpy()
                for i, row, vector, avatar in zip(owners.cpu().tolist(), faces.cpu().numpy(), data, np.concatenate(avatars)):
                    if not np.all(np.isfinite(vector)) or not np.any(vector):
                        raise RuntimeError("Invalid SFace embedding")
                    ok, jpg = cv2.imencode(".jpg", avatar, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    found[i].append((tuple(map(float, row[:4])), vector, base64.b64encode(jpg).decode("ascii") if ok else "",
                                     float(row[14] * min(row[2:4]))))
            observations.extend(found)
            if len(observations) % max(batch, round(60*fps)//batch*batch) == 0:
                progress(stage="nvdec_shots_faces", sampled=len(observations), expected=frames,
                         source_seconds=start + len(observations)/fps)
    stats["scan_wall"] = time.perf_counter()-t
    if not observations or len(observations) < frames-1:
        raise RuntimeError(f"Incomplete sampled coverage: {len(observations)}/{frames}")
    if not any(observations):
        raise RuntimeError("No faces were detected; cannot verify the SFace stage on source footage")
    t = time.perf_counter()
    detector = ShotDetector()
    cuts = [points[i].timestamp_seconds for i in detector._find_peaks(points, fps, duration)]
    stats["cut_decisions"] = time.perf_counter()-t
    progress(stage="track_association", sampled=len(observations), shots=len(cuts)+1)
    t = time.perf_counter()
    tracks = track_faces(observations, cuts, fps, duration)
    stats["track_association"] = time.perf_counter()-t
    progress(stage="cross_shot_cuda", sampled=len(observations), tracks=len(tracks))
    t = time.perf_counter()
    people, tiles = summarize_cuda(tracks, duration)
    stats["cross_shot_cuda"] = time.perf_counter()-t
    details = {"gpu": proof, "stage_seconds": stats, "cuda_event_seconds": {k: v/1000 for k,v in cuda_ms.items()},
               "sampled_frames": len(observations), "expected_samples": frames, "face_observations": sum(map(len,observations)),
               "cuts": cuts, "tracks": len(tracks), "similarity_tiles": tiles,
               "torch_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
               "torch_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20}
    return {"version": INDEX_VERSION, "duration": duration, "sample_fps": fps, "people": people}, details
