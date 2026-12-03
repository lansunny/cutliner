"""Build a local Cutliner-compatible cache; windowed runs never publish one."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import subprocess
import threading
from time import perf_counter
import traceback

from mini_agent.video.media_identity import file_signature, media_id
from mini_agent.video.reader import VideoReader
from mini_agent.video.studio_history import save_json


ROOT = Path(__file__).resolve().parents[1]


class GpuTelemetry:
    """GPU-wide telemetry includes Windows desktop and unrelated processes."""

    def __init__(self):
        self.stop = threading.Event()
        self.rows = []
        self.error = None
        self.thread = threading.Thread(target=self.collect, daemon=True)

    def collect(self):
        command = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.decoder",
                   "--format=csv,noheader,nounits"]
        try:
            while not self.stop.is_set():
                row = subprocess.check_output(command, text=True, timeout=6,
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip().split(",")
                used, total, sm, dec = [int(v.strip()) if v.strip().isdigit() else None for v in row]
                self.rows.append({"used_mib": used, "total_mib": total, "gpu_percent": sm, "decoder_percent": dec})
                self.stop.wait(.8)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.error = str(exc)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_error):
        self.stop.set()
        self.thread.join(8)

    def summarize(self):
        keys = ("used_mib", "total_mib", "gpu_percent", "decoder_percent")
        return {"samples": len(self.rows), "first": self.rows[0] if self.rows else None,
                "max": {k: max((r[k] for r in self.rows if r[k] is not None), default=None) for k in keys},
                "error": self.error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "studio_data/weights/faces")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "studio_data")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--seconds", type=float, help="Pilot length. Never writes to the Cutliner cache.")
    parser.add_argument("--start", type=float, default=0.)
    args = parser.parse_args()
    if args.full and args.start != 0.:
        parser.error("Full analysis must start at zero")
    source = args.video.resolve(strict=True)
    meta = VideoReader().read_metadata(source)
    sig = file_signature(source)
    key = media_id(source)
    cache = args.data_dir.resolve() / "person_index" / f"{key}.json"
    if args.full and cache.exists():
        parser.error(f"Refusing to overwrite an existing index: {cache}")
    report = args.report.resolve()
    report.mkdir(parents=True, exist_ok=False)
    wall = perf_counter()
    base = {"source": sig, "media_id": key, "source_duration": meta.duration_seconds,
            "duration_seconds": meta.duration_seconds if args.full else args.seconds, "start_seconds": args.start,
            "mode": "full_cuda" if args.full else "pilot_cuda", "started": datetime.now().isoformat(),
            "index_path": str(cache if args.full else report / "pilot_index.json")}
    stage = {"stage": "initializing"}

    def write_status(status, **changes):
        info = {**base, **stage, "status": status, "elapsed_seconds": perf_counter()-wall, **changes}
        save_json(report / "status.json", info)
        return info

    def progress(**changes):
        stage.update(changes)
        info = write_status("running")
        print(f"{info['elapsed_seconds']:.1f}s {changes}", flush=True)

    print(f"Report: {report}", flush=True)
    write_status("running")
    try:
        from mini_agent.video.person_index_gpu import analyze_gpu

        with GpuTelemetry() as telemetry:
            result, detail = analyze_gpu(meta, args.models, report, start=args.start, duration=args.seconds,
                                         batch=args.batch, progress=progress)
        detail["telemetry"] = telemetry.summarize()
        if file_signature(source) != sig:
            raise RuntimeError("Original video changed during analysis")
        if args.full and cache.exists():
            raise FileExistsError("Another job created the index during analysis")
        if args.full and (result["duration"] != meta.duration_seconds or not result["people"]):
            raise RuntimeError("Full-film index was not produced")
        save_json(report / "gpu_details.json", detail)
        t = perf_counter()
        destination = Path(base["index_path"])
        save_json(destination, result)
        payload = destination.read_bytes()
        info = write_status("complete", stage="complete", samples=detail["sampled_frames"],
              people=len(result["people"]), above_3_percent=sum(p["share"] >= .03 for p in result["people"]),
              write_readback_seconds=perf_counter()-t, index_sha256=hashlib.sha256(payload).hexdigest(),
              completed=datetime.now().isoformat())
        print(f"Completed in {info['elapsed_seconds']:.1f}s: {destination}", flush=True)
    except BaseException as exc:
        write_status("failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
