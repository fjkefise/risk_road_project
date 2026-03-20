# main.py (в корне проекта)
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional


ROOT = Path(__file__).resolve().parent


def run(cmd: List[str], cwd: Optional[Path] = None) -> None:
    p = subprocess.run(cmd, cwd=str(cwd or ROOT))
    if p.returncode != 0:
        raise SystemExit(p.returncode)


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Road Risk launcher: run demo processing or start web server."
    )
    sub = p.add_subparsers(dest="mode", required=True)

    # ---- demo: обработать локальное видео ----
    d = sub.add_parser("demo", help="Process video with overlay + exports (CLI pipeline).")
    d.add_argument("--source", default="test.mp4", help="Path to input video (default: test.mp4)")
    d.add_argument("--weights", default="weights/yolo11n_bdd_vehicle13_best.pt", help="Path to weights")
    d.add_argument("--tracker", default="cfg/botsort_stable.yaml", help="Path to tracker yaml")
    d.add_argument("--out", default="runs/risk/demo", help="Output folder")
    d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--conf", type=float, default=0.35)
    d.add_argument("--device", default="cpu")
    d.add_argument("--max_frames", type=int, default=0, help="0 = all")
    d.add_argument("--save-video", action="store_true", help="Write out.mp4 with overlay")
    d.add_argument("--show", action="store_true", help="Live preview window (q to quit)")

    # ---- web: поднять API ----
    w = sub.add_parser("web", help="Start FastAPI backend.")
    w.add_argument("--host", default="0.0.0.0")
    w.add_argument("--port", type=int, default=8015)
    w.add_argument("--reload", action="store_true")

    # ---- clips: нарезать клипы по summary/events ----
    c = sub.add_parser("clips", help="Cut clips from a completed run folder.")
    c.add_argument("--run_dir", required=True, help="e.g. runs/risk/demo")
    c.add_argument("--pre", type=float, default=3.0)
    c.add_argument("--post", type=float, default=3.0)
    c.add_argument("--topk", type=int, default=5)
    c.add_argument("--from_events", action="store_true")
    c.add_argument("--event_types", default="", help="Comma-separated (LOW_TTC,CUT_IN,...)")
    c.add_argument("--reencode", action="store_true")

    # ---- highlight: склейка клипов ----
    h = sub.add_parser("highlight", help="Concatenate clips into highlight.mp4.")
    h.add_argument("--clips_dir", required=True, help="e.g. runs/risk/demo/clips")
    h.add_argument("--out", default="", help="Default: <clips_dir>/highlight.mp4")

    return p.parse_args()


def check_paths(source: str, weights: str, tracker: str) -> None:
    sp = (ROOT / source).resolve() if not Path(source).is_absolute() else Path(source)
    wp = (ROOT / weights).resolve() if not Path(weights).is_absolute() else Path(weights)
    tp = (ROOT / tracker).resolve() if not Path(tracker).is_absolute() else Path(tracker)

    if not sp.exists():
        raise SystemExit(f"[ERR] source not found: {sp}")
    if not wp.exists():
        raise SystemExit(f"[ERR] weights not found: {wp}")
    if not tp.exists():
        raise SystemExit(f"[ERR] tracker not found: {tp}")


def main() -> None:
    args = parse_args()

    if args.mode == "demo":
        check_paths(args.source, args.weights, args.tracker)

        cmd = [
            sys.executable, "core/run_video.py",
            "--weights", str(args.weights),
            "--source", str(args.source),
            "--tracker", str(args.tracker),
            "--out", str(args.out),
            "--imgsz", str(args.imgsz),
            "--conf", str(args.conf),
            "--device", str(args.device),
            "--max_frames", str(args.max_frames),
        ]
        if args.save_video:
            cmd.append("--save-video")
        if args.show:
            cmd.append("--show")

        print("[RUN]", " ".join(cmd))
        run(cmd)

        print(f"[OK] Done. Output: {args.out}")
        return

    if args.mode == "web":
        if not have("uvicorn"):
            raise SystemExit("[ERR] uvicorn not found. Install: pip install uvicorn fastapi python-multipart")

        cmd = [
            "uvicorn",
            "app.backend.main:app",
            "--host", str(args.host),
            "--port", str(args.port),
        ]
        if args.reload:
            cmd.append("--reload")

        print("[RUN]", " ".join(cmd))
        run(cmd)
        return

    if args.mode == "clips":
        # core/clips.py currently is standalone; it expects --run_dir like before (if you kept it that way)
        cmd = [
            sys.executable, "core/clips.py",
            "--run_dir", str(args.run_dir),
            "--pre", str(args.pre),
            "--post", str(args.post),
            "--topk", str(args.topk),
        ]
        if args.from_events:
            cmd.append("--from_events")
        if args.event_types.strip():
            cmd += ["--event_types", args.event_types.strip()]
        if args.reencode:
            cmd.append("--reencode")

        print("[RUN]", " ".join(cmd))
        run(cmd)
        return

    if args.mode == "highlight":
        cmd = [
            sys.executable, "core/highlight.py",
            "--clips_dir", str(args.clips_dir),
        ]
        if args.out.strip():
            cmd += ["--out", args.out.strip()]

        print("[RUN]", " ".join(cmd))
        run(cmd)
        return


if __name__ == "__main__":
    main()
