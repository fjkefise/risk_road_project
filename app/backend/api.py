from __future__ import annotations
from fastapi import APIRouter, UploadFile, File, Form

from .jobs import create_job, get_job, get_output

router = APIRouter()

@router.post("/jobs")
async def create_job_endpoint(
    file: UploadFile = File(...),
    weights: str = Form("weights/yolo11n_bdd_vehicle13_best.pt"),
    tracker: str = Form("cfg/botsort_stable.yaml"),
    imgsz: int = Form(640),
    conf: float = Form(0.35),
    device: str = Form("cpu"),
    save_video: str = Form("1"),
    make_clips: str = Form("0"),
):
    job_id = await create_job(
        file=file,
        params=dict(
            weights=weights, tracker=tracker, imgsz=imgsz, conf=conf, device=device,
            save_video=save_video, make_clips=make_clips
        )
    )
    return {"job_id": job_id}

@router.get("/jobs/{job_id}")
async def get_job_endpoint(job_id: str):
    return await get_job(job_id)

@router.get("/jobs/{job_id}/output/video")
async def get_video(job_id: str):
    return await get_output(job_id, kind="video")

@router.get("/jobs/{job_id}/output/events")
async def get_events(job_id: str):
    return await get_output(job_id, kind="events")

@router.get("/jobs/{job_id}/output/summary")
async def get_summary(job_id: str):
    return await get_output(job_id, kind="summary")

@router.get("/jobs/{job_id}/output/risk")
async def get_risk(job_id: str):
    return await get_output(job_id, kind="risk")
