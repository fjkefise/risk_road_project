from __future__ import annotations
import os
import uuid
import json
from pathlib import Path
from typing import Dict, Any
import asyncio

from fastapi import UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from .workers import run_job

RUNS_DIR = Path(os.environ.get("RR_RUNS_DIR", "runs/web"))
RUNS_DIR.mkdir(parents=True, exist_ok=True)

_JOBS: Dict[str, Dict[str, Any]] = {}

async def create_job(file: UploadFile, params: Dict[str, Any]) -> str:
    job_id = uuid.uuid4().hex[:16]
    job_dir = RUNS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    src_path = job_dir / "input.mp4"
    with src_path.open("wb") as f:
        f.write(await file.read())

    _JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "",
        "params": params,
        "paths": {
            "dir": str(job_dir),
            "source": str(src_path),
            "video": str(job_dir / "out.mp4"),
            "events": str(job_dir / "events.json"),
            "summary": str(job_dir / "trip_summary.json"),
            "risk": str(job_dir / "risk.csv"),
        },
    }

    asyncio.create_task(run_job(job_id, _JOBS[job_id]))
    return job_id

async def get_job(job_id: str) -> Dict[str, Any]:
    return _JOBS.get(job_id, {"job_id": job_id, "status": "not_found"})

async def get_output(job_id: str, kind: str):
    job = _JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "not_found"}, status_code=404)

    p = job["paths"].get(kind)
    if not p or not Path(p).exists():
        return JSONResponse({"error": "not_ready"}, status_code=404)

    if kind == "risk":
        return PlainTextResponse(Path(p).read_text(encoding="utf-8"), media_type="text/csv")
    if kind in ("events", "summary"):
        return JSONResponse(json.loads(Path(p).read_text(encoding="utf-8")))
    return FileResponse(p, media_type="video/mp4")
