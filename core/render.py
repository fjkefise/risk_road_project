# render.py
from __future__ import annotations
from typing import List, Optional, Tuple

import cv2

from scene import ROI, SceneTracker


def draw_roi(frame, roi: ROI, frame_w: int, frame_h: int):
    x1, y1, x2, y2 = roi.to_pixels(frame_w, frame_h)
    p1 = (int(x1), int(y1))
    p2 = (int(x2), int(y2))
    cv2.rectangle(frame, p1, p2, (255, 255, 255), 1)


def draw_tracks(frame, scene: SceneTracker, lead_id: Optional[int], frame_w: int, frame_h: int):
    """
    Рисуем bbox и ID; lead выделяем толще.
    """
    for tid, st in scene.tracks.items():
        b = st.last_box()
        if b is None:
            continue
        x1, y1, x2, y2 = map(int, b)
        is_lead = (lead_id is not None and tid == lead_id)
        thick = 3 if is_lead else 1

        # цвет: lead зелёный, остальные серый
        color = (0, 255, 0) if is_lead else (200, 200, 200)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

        role = scene.classify_lane_role(tid, frame_w)
        label = f"ID {tid} {role}"
        cv2.putText(frame, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_hud(frame, risk: float, components: dict, active_event_names: List[str]):
    """
    Вверху слева: risk и компоненты.
    """
    x, y = 10, 22
    cv2.putText(frame, f"RISK: {risk:5.1f}/100", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    y += 22

    # Компоненты (коротко)
    r_ttc = components.get("R_ttc", 0.0)
    r_close = components.get("R_close", 0.0)
    r_den = components.get("R_density", 0.0)
    r_cutin = components.get("R_cutin", 0.0)
    n_roi = int(components.get("n_roi", 0.0))

    cv2.putText(frame, f"TTC:{r_ttc:4.0f}  CLOSE:{r_close:3.0f}  DENS:{r_den:3.0f} (n={n_roi})  CUTIN:{r_cutin:3.0f}",
                (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    y += 20

    if active_event_names:
        text = " | ".join(active_event_names[:4])
        cv2.putText(frame, f"EVENTS: {text}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
