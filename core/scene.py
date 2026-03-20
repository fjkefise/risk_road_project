# scene.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import time

Box = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def box_area(b: Box) -> float:
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_center(b: Box) -> Tuple[float, float]:
    x1, y1, x2, y2 = b
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = box_area(a) + box_area(b) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class TrackPoint:
    t: float
    box: Box
    cx: float
    cy: float
    w: float
    h: float
    area: float


@dataclass
class TrackState:
    track_id: int
    history: List[TrackPoint] = field(default_factory=list)

    # EMA-сглаженные величины (чтобы не дёргалось)
    ema_cx: Optional[float] = None
    ema_cy: Optional[float] = None
    ema_area: Optional[float] = None

    last_seen_t: float = 0.0

    def update(self, t: float, box: Box, ema_alpha: float, max_history: int):
        x1, y1, x2, y2 = box
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        a = w * h
        cx, cy = box_center(box)

        # EMA init
        if self.ema_cx is None:
            self.ema_cx, self.ema_cy, self.ema_area = cx, cy, a
        else:
            self.ema_cx = ema_alpha * cx + (1 - ema_alpha) * self.ema_cx
            self.ema_cy = ema_alpha * cy + (1 - ema_alpha) * self.ema_cy
            self.ema_area = ema_alpha * a + (1 - ema_alpha) * self.ema_area

        self.history.append(TrackPoint(t=t, box=box, cx=cx, cy=cy, w=w, h=h, area=a))
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]

        self.last_seen_t = t

    def last_box(self) -> Optional[Box]:
        return self.history[-1].box if self.history else None


@dataclass
class ROI:
    # ROI задаём в долях кадра (0..1)
    x1: float = 0.25
    y1: float = 0.40
    x2: float = 0.75
    y2: float = 1.00

    def to_pixels(self, frame_w: int, frame_h: int) -> Box:
        return (self.x1 * frame_w, self.y1 * frame_h, self.x2 * frame_w, self.y2 * frame_h)

    def contains_center(self, box: Box, frame_w: int, frame_h: int) -> bool:
        rx1, ry1, rx2, ry2 = self.to_pixels(frame_w, frame_h)
        cx, cy = box_center(box)
        return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)


@dataclass
class Detection:
    track_id: int
    box: Box
    conf: float = 1.0
    cls: int = 0  # если надо


class SceneTracker:
    """
    Хранит треки, обновляется каждый кадр (уже с track_id от BoT-SORT).
    Умеет:
      - поддерживать историю и EMA-сглаживание
      - выбирать lead vehicle в ROI
      - выдавать базовые метрики
    """

    def __init__(
        self,
        roi: ROI | None = None,
        ema_alpha: float = 0.25,
        max_history: int = 90,          # ~3 сек при 30 fps
        max_lost_time: float = 2.0,     # удалять трек если не видели N секунд
        center_corridor: Tuple[float, float] = (0.40, 0.60),  # коридор "полосы" в долях ширины
    ):
        self.roi = roi or ROI()
        self.ema_alpha = ema_alpha
        self.max_history = max_history
        self.max_lost_time = max_lost_time
        self.center_corridor = center_corridor
        self.tracks: Dict[int, TrackState] = {}

    def update(self, detections: List[Detection], frame_w: int, frame_h: int, t: Optional[float] = None):
        if t is None:
            t = time.time()

        # обновляем треки
        seen_ids = set()
        for det in detections:
            seen_ids.add(det.track_id)
            st = self.tracks.get(det.track_id)
            if st is None:
                st = TrackState(track_id=det.track_id)
                self.tracks[det.track_id] = st
            st.update(t=t, box=det.box, ema_alpha=self.ema_alpha, max_history=self.max_history)

        # чистим потерянные
        dead = []
        for tid, st in self.tracks.items():
            if (t - st.last_seen_t) > self.max_lost_time:
                dead.append(tid)
        for tid in dead:
            self.tracks.pop(tid, None)

    def _in_roi(self, st: TrackState, frame_w: int, frame_h: int) -> bool:
        b = st.last_box()
        if b is None:
            return False
        return self.roi.contains_center(b, frame_w, frame_h)

    def pick_lead_vehicle(self, frame_w: int, frame_h: int) -> Optional[int]:
        """
        Lead = машина впереди в ROI.
        Логика: среди кандидатов в ROI выбираем по приоритету:
          1) bbox с максимальной площадью (обычно ближе всего)
          2) при равенстве — чья нижняя граница y2 ниже (ещё ближе)
        """
        best_id = None
        best_key = None

        for tid, st in self.tracks.items():
            b = st.last_box()
            if b is None:
                continue
            if not self._in_roi(st, frame_w, frame_h):
                continue
            a = box_area(b)
            x1, y1, x2, y2 = b
            key = (a, y2)
            if best_key is None or key > best_key:
                best_key = key
                best_id = tid

        return best_id

    def get_metrics(self, track_id: int, fps_hint: float = 30.0) -> Dict[str, float]:
        """
        Базовые метрики (пиксельные):
          - area, sqrt_area
          - d_area_dt (по EMA)
          - speed_px (по EMA центру)
          - inv_size, inv_size_rate, ttc_proxy
        """
        st = self.tracks.get(track_id)
        if st is None or not st.history:
            return {}

        # используем EMA
        cx = st.ema_cx if st.ema_cx is not None else st.history[-1].cx
        cy = st.ema_cy if st.ema_cy is not None else st.history[-1].cy
        area = st.ema_area if st.ema_area is not None else st.history[-1].area
        area = max(area, 1e-6)

        # производные по двум последним точкам (если есть)
        d_area_dt = 0.0
        speed_px = 0.0
        inv_size_rate = 0.0

        if len(st.history) >= 2:
            p2 = st.history[-1]
            p1 = st.history[-2]
            dt = max(1e-6, p2.t - p1.t)

            # dA/dt по EMA — приблизим через текущую EMA и предыдущую EMA(грубо),
            # поэтому лучше считать по raw area на двух последних кадрах:
            d_area_dt = (p2.area - p1.area) / dt

            dx = (p2.cx - p1.cx)
            dy = (p2.cy - p1.cy)
            speed_px = math.sqrt(dx * dx + dy * dy) / dt

            inv1 = 1.0 / (math.sqrt(max(p1.area, 1e-6)) + 1e-6)
            inv2 = 1.0 / (math.sqrt(max(p2.area, 1e-6)) + 1e-6)
            inv_size_rate = (inv2 - inv1) / dt

        sqrt_area = math.sqrt(area)
        inv_size = 1.0 / (sqrt_area + 1e-6)

        # ttc_proxy: если inv_size падает быстро (отриц. rate), значит сближаемся
        closing = max(-inv_size_rate, 1e-6)
        ttc_proxy = inv_size / closing

        return {
            "cx": float(cx),
            "cy": float(cy),
            "area": float(area),
            "sqrt_area": float(sqrt_area),
            "d_area_dt": float(d_area_dt),
            "speed_px": float(speed_px),
            "inv_size": float(inv_size),
            "inv_size_rate": float(inv_size_rate),
            "ttc_proxy": float(ttc_proxy),
        }

    def classify_lane_role(self, track_id: int, frame_w: int) -> str:
        """
        Простая роль по x (для left/center/right):
        """
        st = self.tracks.get(track_id)
        if st is None or st.last_box() is None:
            return "unknown"
        cx = st.ema_cx if st.ema_cx is not None else st.history[-1].cx
        x = cx / max(1.0, frame_w)
        left, right = self.center_corridor
        if x < left:
            return "left"
        if x > right:
            return "right"
        return "center"
