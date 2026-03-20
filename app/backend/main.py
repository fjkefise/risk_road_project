# app/backend/main.py
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import router as api_router

ROOT = Path(__file__).resolve().parents[2]          # корень проекта
FRONTEND_DIR = ROOT / "app" / "frontend"


app = FastAPI(title="Road Risk API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API
app.include_router(api_router, prefix="/api")

# статика (/static/styles.css и т.п.)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/styles.css")
def styles():
    return FileResponse(str(FRONTEND_DIR / "styles.css"))
