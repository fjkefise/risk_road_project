# export.py
from __future__ import annotations
import json
import os
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

from risk import Event


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_events_json(events: List[Event], out_path: str) -> None:
    payload = [asdict(e) for e in events]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_risk_csv(risk_rows: List[Dict[str, Any]], out_path: str) -> None:
    # risk_rows: [{"t":..., "risk":..., "lead_id":..., "R_ttc":..., ...}, ...]
    if not risk_rows:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("t,risk,lead_id\n")
        return

    # стабильный порядок колонок
    base_cols = ["t", "risk", "lead_id"]
    # остальные — по алфавиту
    extra_cols = sorted({k for r in risk_rows for k in r.keys()} - set(base_cols))
    cols = base_cols + extra_cols

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in risk_rows:
            vals = []
            for c in cols:
                v = r.get(c, "")
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v))
            f.write(",".join(vals) + "\n")


def _merge_peaks(peaks: List[Tuple[float, float]], merge_window_s: float = 2.0) -> List[Tuple[float, float]]:
    """
    peaks: list of (t, risk). Merge peaks close in time, keep max risk in cluster.
    """
    if not peaks:
        return []
    peaks = sorted(peaks, key=lambda x: x[0])
    merged = []
    cur_t, cur_r = peaks[0]
    for t, r in peaks[1:]:
        if t - cur_t <= merge_window_s:
            # same cluster -> keep higher risk and update time to that peak's time
            if r >= cur_r:
                cur_t, cur_r = t, r
        else:
            merged.append((cur_t, cur_r))
            cur_t, cur_r = t, r
    merged.append((cur_t, cur_r))
    return merged


def make_trip_summary(
    risk_rows: List[Dict[str, Any]],
    events: List[Event],
    video_path: str,
    fps: float,
) -> Dict[str, Any]:
    duration = 0.0
    if risk_rows:
        duration = max(0.0, float(risk_rows[-1]["t"]) - float(risk_rows[0]["t"]))

    risks = [float(r["risk"]) for r in risk_rows] if risk_rows else []
    mean_risk = sum(risks) / len(risks) if risks else 0.0
    max_risk = max(risks) if risks else 0.0

    # counts by type
    counts: Dict[str, int] = {}
    for e in events:
        counts[e.type] = counts.get(e.type, 0) + 1

    # top moments by risk (берём пики)
    peaks = []
    for r in risk_rows:
        peaks.append((float(r["t"]), float(r["risk"])))
    # грубо: берём top N по risk, потом мерджим близкие
    peaks_sorted = sorted(peaks, key=lambda x: x[1], reverse=True)[:40]
    peaks_merged = _merge_peaks(peaks_sorted, merge_window_s=2.0)
    top5 = sorted(peaks_merged, key=lambda x: x[1], reverse=True)[:5]

    return {
        "video": video_path,
        "fps": fps,
        "duration_s": duration,
        "mean_risk": mean_risk,
        "max_risk": max_risk,
        "event_counts": counts,
        "top_moments": [{"t": t, "risk": r} for (t, r) in top5],
    }


def write_trip_summary(summary: Dict[str, Any], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
