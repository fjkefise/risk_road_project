# app/backend/workers.py
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Any

ROOT = Path(__file__).resolve().parents[2]


def resolve_path(p: str, fallbacks: list[str]) -> str:
    p = (p or "").strip()

    # 1) пусто -> берём первый существующий fallback
    if not p:
        for fb in fallbacks:
            cand = ROOT / fb
            if cand.exists():
                return str(cand)
        return str(ROOT / fallbacks[0])

    # 2) абсолютный путь
    cand = Path(p)
    if cand.is_absolute() and cand.exists():
        return str(cand)

    # 3) относительный от корня проекта
    cand2 = ROOT / p
    if cand2.exists():
        return str(cand2)

    # 4) если пришло только имя типа "botsort_stable.yaml" — попробуем в cfg/
    if "/" not in p and "\\" not in p:
        cand3 = ROOT / "cfg" / p
        if cand3.exists():
            return str(cand3)
        cand4 = ROOT / "weights" / p
        if cand4.exists():
            return str(cand4)

    # 5) fallback
    for fb in fallbacks:
        cand5 = ROOT / fb
        if cand5.exists():
            return str(cand5)

    return str(cand2)  # пусть упадёт с понятным путём


async def run_job(job_id: str, job: Dict[str, Any]) -> None:
    job["status"] = "running"
    job["progress"] = 1
    job["message"] = "processing"

    p = job["params"]
    source = job["paths"]["source"]
    out_dir = job["paths"]["dir"]

    weights = resolve_path(str(p.get("weights", "")), [
        "weights/yolo11n_bdd_vehicle13_best.pt",
        "runs/train/yolo11n_bdd_vehicle13/weights/best.pt",
    ])

    tracker = resolve_path(str(p.get("tracker", "")), [
        "cfg/botsort_stable.yaml",
    ])

    cmd = [
        "python", "core/run_video.py",
        "--weights", weights,
        "--source", str(source),
        "--tracker", tracker,
        "--out", str(out_dir),
        "--imgsz", str(int(p.get("imgsz", 640))),
        "--conf", str(float(p.get("conf", 0.35))),
        "--device", str(p.get("device", "cpu")),
        "--progress",
    ]
    if str(p.get("save_video", "1")) == "1":
        cmd.append("--save-video")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    tail = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue

            if line.startswith("PROGRESS "):
                try:
                    job["progress"] = int(line.split()[1])
                except Exception:
                    pass
            else:
                tail.append(line)
                tail = tail[-30:]
                job["message"] = tail[-1]

        rc = proc.wait()
    except Exception as e:
        proc.kill()
        job["status"] = "failed"
        job["progress"] = 100
        job["message"] = f"worker error: {e}"
        return

    if rc != 0:
        job["status"] = "failed"
        job["progress"] = 100
        job["message"] = "\n".join(tail)[-2000:] if tail else "failed"
        return

    job["status"] = "done"
    job["progress"] = 100
    job["message"] = "ok"
