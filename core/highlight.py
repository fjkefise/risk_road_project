# highlight.py
from __future__ import annotations
import argparse
import os
import subprocess
from pathlib import Path
from typing import List


def run(cmd: List[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\nSTDERR:\n{p.stderr}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--clips_dir", required=True, help="Folder with *.mp4 clips")
    p.add_argument("--out", default="", help="Output highlight mp4 (default: <clips_dir>/highlight.mp4)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    clips_dir = Path(args.clips_dir)

    clips = sorted([p for p in clips_dir.glob("*.mp4") if p.is_file()])
    if not clips:
        raise RuntimeError(f"No mp4 clips found in {clips_dir}")

    out_path = args.out.strip() or str(clips_dir / "highlight.mp4")
    list_path = clips_dir / "_concat_list.txt"

    # ffmpeg concat demuxer list
    with open(list_path, "w", encoding="utf-8") as f:
        for c in clips:
            # safe 0 allows absolute paths
            f.write(f"file '{c.as_posix()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_path),
        "-c", "copy",
        out_path,
    ]
    run(cmd)
    print(f"[OK] Highlight: {out_path}")


if __name__ == "__main__":
    main()
