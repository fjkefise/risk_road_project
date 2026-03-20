# clips.py
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple


def run(cmd: List[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\nSTDERR:\n{p.stderr}")


def ffprobe_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        # если ffprobe не смог — не валимся, пусть будет бесконечно
        return float("inf")
    try:
        return float(p.stdout.strip())
    except Exception:
        return float("inf")


def cut_clip(video_path: str, start: float, end: float, out_path: str, reencode: bool = False) -> None:
    start = max(0.0, start)
    end = max(start + 0.01, end)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Быстро (без перекодирования). Иногда может быть не идеально точно по кадру.
    if not reencode:
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", video_path,
            "-c", "copy",
            out_path,
        ]
        run(cmd)
        return

    # Точно, но медленнее (перекодирование)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-to", f"{end:.3f}",
        "-i", video_path,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-c:a", "aac",
        "-b:a", "128k",
        out_path,
    ]
    run(cmd)


def merge_close_times(times: List[float], window_s: float) -> List[float]:
    if not times:
        return []
    times = sorted(times)
    merged = [times[0]]
    for t in times[1:]:
        if t - merged[-1] > window_s:
            merged.append(t)
    return merged


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="Folder with trip_summary.json and events.json (your --out)")
    p.add_argument("--video", default="", help="Override source video path (otherwise taken from trip_summary.json)")
    p.add_argument("--out_dir", default="", help="Output dir for clips (default: <run_dir>/clips)")

    p.add_argument("--pre", type=float, default=3.0, help="Seconds BEFORE moment/event")
    p.add_argument("--post", type=float, default=3.0, help="Seconds AFTER moment/event")

    p.add_argument("--topk", type=int, default=5, help="How many top moments to cut")
    p.add_argument("--merge_window", type=float, default=2.0, help="Merge moments closer than this")
    p.add_argument("--from_events", action="store_true", help="Also cut clips around events from events.json")
    p.add_argument("--event_types", default="", help="Comma-separated event types filter (e.g. LOW_TTC,CUT_IN)")
    p.add_argument("--reencode", action="store_true", help="Re-encode clips for frame-accurate cuts")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    run_dir = args.run_dir
    summary_path = os.path.join(run_dir, "trip_summary.json")
    events_path = os.path.join(run_dir, "events.json")

    summary = load_json(summary_path)
    video_path = args.video.strip() or summary.get("video", "")
    if not video_path:
        raise RuntimeError("Video path not found. Provide --video or ensure trip_summary.json has 'video'.")

    out_dir = args.out_dir.strip() or os.path.join(run_dir, "clips")
    os.makedirs(out_dir, exist_ok=True)

    dur = ffprobe_duration(video_path)

    # --- clips from top moments ---
    top_moments = summary.get("top_moments", [])
    times = [float(m["t"]) for m in top_moments[: max(0, args.topk)] if "t" in m]
    times = merge_close_times(times, args.merge_window)

    made = 0
    for i, t in enumerate(times, start=1):
        start = max(0.0, t - args.pre)
        end = t + args.post
        if math.isfinite(dur):
            end = min(dur, end)

        out_path = os.path.join(out_dir, f"top_{i:02d}_t{t:.2f}.mp4")
        cut_clip(video_path, start, end, out_path, reencode=args.reencode)
        made += 1

    # --- clips from events ---
    if args.from_events:
        if not os.path.exists(events_path):
            raise RuntimeError(f"{events_path} not found, but --from_events set.")
        events = load_json(events_path)

        allowed = None
        if args.event_types.strip():
            allowed = {s.strip() for s in args.event_types.split(",") if s.strip()}

        j = 0
        for e in events:
            etype = e.get("type", "")
            if allowed is not None and etype not in allowed:
                continue

            t0 = float(e.get("t_start", 0.0))
            t1 = float(e.get("t_end", t0))
            center = 0.5 * (t0 + t1)

            start = max(0.0, center - args.pre)
            end = center + args.post
            if math.isfinite(dur):
                end = min(dur, end)

            tid = e.get("track_id", None)
            tid_s = "none" if tid is None else str(tid)
            j += 1
            out_path = os.path.join(out_dir, f"ev_{j:03d}_{etype}_id{tid_s}_t{center:.2f}.mp4")
            cut_clip(video_path, start, end, out_path, reencode=args.reencode)
            made += 1

    print(f"[OK] Made {made} clips in: {out_dir}")


if __name__ == "__main__":
    main()
