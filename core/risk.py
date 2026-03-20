# c:contentReference[oaicite:3]{index=3}ture__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import time

from scene import SceneTracker  # core/scene.py рядом


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def safe_div(a: float, b: float, eps: float = 1e-9) -> float:
    return a / (b if abs(b) > eps else (eps if b >= 0 else -eps))


@dataclass
class Event:
    t_start: float
    t_end: float
    type: str
    track_id: Optional[int] = None
    confidence: float = 1.0
    details: Dict[str, float] = field(default_factory=dict)


@dataclass
class ActiveEvent:
    type: str
    track_id: Optional[int]
    t_start: float
    last_t: float
    peak_score: float = 0.0
    details: Dict[str, float] = field(default_factory=dict)


@dataclass
class RiskOutput:
    t: float
    risk: float
    lead_id: Optional[int]
    components: Dict[str, float]
    events_started: List[Event]
    events_ended: List[Event]
    active_events: List[ActiveEvent]


class RiskScorer:
    """
    Risk scoring v2 (practical, monocular-friendly):
      - per-object risk in ROI (not only lead)
      - looming TTC proxy using bbox area growth: tau ~= area / d(area)/dt
      - centerline weighting (more risk if object is in center corridor)
      - cut-in proxy uses lateral motion + looming
      - density adds small baseline
      - smoothing (EMA) to reduce flicker

    Notes:
      We don't have true distances/velocities, so everything is a proxy derived from bbox dynamics.
      This is inspired by common surrogate safety measures (TTC/headway/DRAC families),
      adapted to what we can measure from video.
    """

    def __init__(
        self,
        fps: float = 30.0,
        # --- ROI / per-object thresholds ---
        tau_imminent: float = 2.0,      # seconds (very high risk)
        tau_warn: float = 2.5,          # seconds (medium risk)
        tau_fade: float = 5.0,          # above => almost 0

        area_frac_warn: float = 0.05,   # bbox_area / frame_area
        area_frac_high: float = 0.10,

        # center corridor weighting (lane-role proxy)
        center_boost: float = 1.20,     # multiplier if role=="center"
        side_penalty: float = 0.85,     # multiplier if role != "center"

        # cut-in detection proxy
        cutin_window_s: float = 1.0,
        cutin_dx_frac: float = 0.10,    # |dx| >= frac*W over window
        cutin_tau_max: float = 3.0,     # only if tau is not huge (i.e., it's actually approaching)

        # density
        density_warn: int = 6,
        density_high: int = 10,

        # smoothing
        ema_alpha: float = 0.25,        # 0..1 (higher = less smoothing)

        # events
        min_event_duration: float = 0.35,
        end_grace: float = 0.6,
    ):
        self.fps = float(fps)

        self.tau_imminent = tau_imminent
        self.tau_warn = tau_warn
        self.tau_fade = tau_fade

        self.area_frac_warn = area_frac_warn
        self.area_frac_high = area_frac_high

        self.center_boost = center_boost
        self.side_penalty = side_penalty

        self.cutin_window_s = cutin_window_s
        self.cutin_dx_frac = cutin_dx_frac
        self.cutin_tau_max = cutin_tau_max

        self.density_warn = density_warn
        self.density_high = density_high

        self.ema_alpha = clamp(ema_alpha, 0.01, 1.0)

        self.min_event_duration = min_event_duration
        self.end_grace = end_grace

        self._active: Dict[Tuple[str, Optional[int]], ActiveEvent] = {}
        self._prev_role: Dict[int, str] = {}
        self._risk_ema: float = 0.0

    # -------------------------
    # components
    # -------------------------
    def _risk_from_tau(self, tau: float) -> float:
        """
        Looming TTC proxy (tau): smaller => more dangerous.
        Map to 0..70 points.
        """
        if not math.isfinite(tau) or tau <= 0:
            return 0.0
        if tau <= self.tau_imminent:
            return 70.0
        if tau <= self.tau_warn:
            # tau_imminent -> 70, tau_warn -> 40
            return 40.0 + 30.0 * (self.tau_warn - tau) / max(1e-6, (self.tau_warn - self.tau_imminent))
        if tau <= self.tau_fade:
            # tau_warn -> 40, tau_fade -> 0
            return 40.0 * (self.tau_fade - tau) / max(1e-6, (self.tau_fade - self.tau_warn))
        return 0.0

    def _risk_from_area_frac(self, area_frac: float) -> float:
        """
        "Too close" proxy via bbox area fraction. 0..25 points.
        """
        if area_frac >= self.area_frac_high:
            return 25.0
        if area_frac >= self.area_frac_warn:
            return 10.0 + 15.0 * (area_frac - self.area_frac_warn) / max(
                1e-6, (self.area_frac_high - self.area_frac_warn)
            )
        return 0.0

    def _risk_from_density(self, n: int) -> float:
        """
        Small baseline risk. 0..10 points.
        """
        if n >= self.density_high:
            return 10.0
        if n >= self.density_warn:
            return 5.0 + 5.0 * (n - self.density_warn) / max(1, (self.density_high - self.density_warn))
        return 0.0

    # -------------------------
    # events
    # -------------------------
    def _start_event(self, t: float, etype: str, track_id: Optional[int], score: float, details: Dict[str, float]):
        key = (etype, track_id)
        if key in self._active:
            ae = self._active[key]
            ae.last_t = t
            ae.peak_score = max(ae.peak_score, score)
            ae.details.update(details)
            return None

        self._active[key] = ActiveEvent(
            type=etype, track_id=track_id, t_start=t, last_t=t, peak_score=score, details=dict(details)
        )
        return Event(t_start=t, t_end=t, type=etype, track_id=track_id, confidence=1.0, details=dict(details))

    def _touch_event(self, t: float, etype: str, track_id: Optional[int], score: float, details: Dict[str, float]):
        key = (etype, track_id)
        if key in self._active:
            ae = self._active[key]
            ae.last_t = t
            ae.peak_score = max(ae.peak_score, score)
            ae.details.update(details)

    def _end_stale_events(self, t: float) -> List[Event]:
        ended: List[Event] = []
        dead = []
        for key, ae in self._active.items():
            if (t - ae.last_t) > self.end_grace:
                dur = ae.last_t - ae.t_start
                if dur >= self.min_event_duration:
                    ended.append(
                        Event(
                            t_start=ae.t_start,
                            t_end=ae.last_t,
                            type=ae.type,
                            track_id=ae.track_id,
                            confidence=clamp(ae.peak_score / 100.0, 0.0, 1.0),
                            details=dict(ae.details),
                        )
                    )
                dead.append(key)
        for k in dead:
            self._active.pop(k, None)
        return ended

    # -------------------------
    # per-track feature extraction
    # -------------------------
    def _track_tau_from_history(self, st, t: float) -> Tuple[float, float]:
        """
        Return (tau, area_rate) based on last two history points.
        tau ~= area / d(area)/dt when d(area)/dt > 0 else +inf
        """
        if not getattr(st, "history", None) or len(st.history) < 2:
            return (float("inf"), 0.0)

        p1 = st.history[-1]
        # find a previous point with dt > 0
        p0 = st.history[-2]
        dt = float(p1.t - p0.t)
        if dt <= 1e-6:
            return (float("inf"), 0.0)

        a1 = float(getattr(p1, "area", 0.0))
        a0 = float(getattr(p0, "area", 0.0))
        da = a1 - a0
        area_rate = da / dt

        if area_rate <= 1e-6:
            return (float("inf"), area_rate)

        # looming TTC proxy (tau): seconds
        tau = safe_div(a1, area_rate)
        return (tau, area_rate)

    def _center_weight(self, scene: SceneTracker, tid: int, frame_w: int) -> float:
        role = scene.classify_lane_role(tid, frame_w)
        self._prev_role[tid] = role
        return self.center_boost if role == "center" else self.side_penalty

    def _detect_cutin(self, scene: SceneTracker, frame_w: int, frame_h: int, t: float) -> List[Tuple[int, float, Dict[str, float]]]:
        """
        Cut-in: track moved into center corridor within window AND is approaching (tau small enough)
        Returns list (tid, score 0..30, details).
        """
        out: List[Tuple[int, float, Dict[str, float]]] = []
        dx_need = self.cutin_dx_frac * frame_w

        for tid, st in scene.tracks.items():
            if not scene._in_roi(st, frame_w, frame_h):
                self._prev_role[tid] = scene.classify_lane_role(tid, frame_w)
                continue

            role = scene.classify_lane_role(tid, frame_w)
            prev_role = self._prev_role.get(tid, role)
            self._prev_role[tid] = role

            # entering center
            if role != "center" or prev_role == "center":
                continue

            if not getattr(st, "history", None) or len(st.history) < 3:
                continue

            t0 = t - self.cutin_window_s
            p_last = st.history[-1]
            p_old = None
            for p in reversed(st.history):
                if p.t <= t0:
                    p_old = p
                    break
            if p_old is None:
                continue

            dx = abs(float(p_last.cx - p_old.cx))
            if dx < dx_need:
                continue

            tau, _ = self._track_tau_from_history(st, t)
            if not math.isfinite(tau) or tau > self.cutin_tau_max:
                continue

            # 0..30, stronger if tau is small
            base = 15.0
            tau_boost = 15.0 * clamp((self.cutin_tau_max - tau) / max(1e-6, self.cutin_tau_max), 0.0, 1.0)
            score = base + tau_boost
            out.append((tid, score, {"dx_px": float(dx), "tau": float(tau), "from_role": 0.0, "to_role": 0.0}))

        return out

    # -------------------------
    # main step
    # -------------------------
    def step(self, scene: SceneTracker, frame_w: int, frame_h: int, t: Optional[float] = None) -> RiskOutput:
        if t is None:
            t = time.time()

        frame_area = float(frame_w * frame_h) if frame_w > 0 and frame_h > 0 else 1.0

        # lead still useful for UI + some events
        lead_id = scene.pick_lead_vehicle(frame_w, frame_h)

        # density in ROI
        n_roi = sum(1 for _, st in scene.tracks.items() if scene._in_roi(st, frame_w, frame_h))
        R_density = self._risk_from_density(n_roi)

        # per-object risk
        per_obj: List[Tuple[int, float, Dict[str, float]]] = []
        for tid, st in scene.tracks.items():
            if not scene._in_roi(st, frame_w, frame_h):
                continue

            # area frac
            metrics = scene.get_metrics(tid, fps_hint=self.fps)
            area = float(metrics.get("area", 0.0))
            area_frac = area / frame_area

            # looming tau from history
            tau, area_rate = self._track_tau_from_history(st, t)

            R_tau = self._risk_from_tau(tau)          # 0..70
            R_close = self._risk_from_area_frac(area_frac)  # 0..25

            w_center = self._center_weight(scene, tid, frame_w)
            raw = (R_tau + R_close) * w_center

            # cap per object contribution
            raw = clamp(raw, 0.0, 100.0)

            per_obj.append((
                tid,
                raw,
                {
                    "tau": float(tau if math.isfinite(tau) else 999.0),
                    "area_frac": float(area_frac),
                    "area_rate": float(area_rate),
                    "w_center": float(w_center),
                }
            ))

        # combine objects: softmax-ish max to avoid “two medium == huge”
        # score_obj ≈ max(obj) + small density baseline
        if per_obj:
            m = max(s for _, s, _ in per_obj)
            # smooth max: m + log(sum(exp((s-m)/k)))*k ; k ~ 10 gives gentle bump
            k = 10.0
            sm = m + math.log(sum(math.exp((s - m) / k) for _, s, _ in per_obj)) * k
            R_obj = clamp(sm, 0.0, 95.0)
        else:
            R_obj = 0.0

        # cut-in adds, but limited
        cutins = self._detect_cutin(scene, frame_w, frame_h, float(t))
        R_cutin = 0.0
        if cutins:
            R_cutin = min(30.0, max(score for _, score, _ in cutins))

        # final risk (pre-smooth)
        risk_raw = clamp(R_obj + R_density + R_cutin, 0.0, 100.0)

        # EMA smoothing
        self._risk_ema = (1.0 - self.ema_alpha) * self._risk_ema + self.ema_alpha * risk_raw
        risk = float(clamp(self._risk_ema, 0.0, 100.0))

        # components for csv/debug
        components: Dict[str, float] = {
            "R_obj": float(R_obj),
            "R_density": float(R_density),
            "R_cutin": float(R_cutin),
            "n_roi": float(n_roi),
            "risk_raw": float(risk_raw),
        }

        # Optionally expose “top threat”
        top_id: Optional[int] = None
        top_score = 0.0
        if per_obj:
            top_id, top_score, top_details = max(per_obj, key=lambda x: x[1])
            components["top_id"] = float(top_id)
            components["top_score"] = float(top_score)
            components["top_tau"] = float(top_details["tau"])
            components["top_area_frac"] = float(top_details["area_frac"])

        # ---- events ----
        started: List[Event] = []

        # Per-object "IMMINENT" / "WARN" based on tau
        for tid, score, det in per_obj:
            tau = det["tau"]
            if tau <= self.tau_imminent:
                s = clamp(score, 0.0, 100.0)
                ev = self._start_event(float(t), "IMMINENT_COLLISION", tid, s, {"tau": float(tau), "score": float(score)})
                if ev:
                    started.append(ev)
                else:
                    self._touch_event(float(t), "IMMINENT_COLLISION", tid, s, {"tau": float(tau), "score": float(score)})
            elif tau <= self.tau_warn:
                s = clamp(score * 0.8, 0.0, 100.0)
                ev = self._start_event(float(t), "COLLISION_WARNING", tid, s, {"tau": float(tau), "score": float(score)})
                if ev:
                    started.append(ev)
                else:
                    self._touch_event(float(t), "COLLISION_WARNING", tid, s, {"tau": float(tau), "score": float(score)})

        # High density
        if n_roi >= self.density_warn:
            s = clamp(self._risk_from_density(n_roi) / 10.0 * 100.0, 0.0, 100.0)
            ev = self._start_event(float(t), "HIGH_DENSITY", None, s, {"n_roi": float(n_roi)})
            if ev:
                started.append(ev)
            else:
                self._touch_event(float(t), "HIGH_DENSITY", None, s, {"n_roi": float(n_roi)})

        # Cut-in events
        for tid, score, details in cutins:
            ev = self._start_event(float(t), "CUT_IN", tid, float(score), details)
            if ev:
                started.append(ev)
            else:
                self._touch_event(float(t), "CUT_IN", tid, float(score), details)

        ended = self._end_stale_events(float(t))

        return RiskOutput(
            t=float(t),
            risk=risk,
            lead_id=lead_id,
            components=components,
            events_started=started,
            events_ended=ended,
            active_events=list(self._active.values()),
        )
