# main.py
from __future__ import annotations

import argparse
import os
from typing import List, Dict, Any

import cv2
from ultralytics import YOLO

from scene import SceneTracker, Detection
from risk import RiskScorer, Event
from export import (
    ensure_dir,
    write_events_json,
    write_risk_csv,
    make_trip_summary,
    write_trip_summary,
)
from render import draw_roi, draw_tracks, draw_hud


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--progress", action="store_true", help="Print progress lines: 'PROGRESS <0-100>'")
    p.add_argument("--weights", required=True, help="Path to best.pt")
    p.add_argument("--source", required=True, help="Path to input video")
    p.add_argument("--tracker", required=True, help="Path to tracker yaml (botsort_stable.yaml)")
    p.add_argument("--out", default="./runs/risk_run", help="Output folder")

    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fps", type=float, default=30.0, help="Fallback fps if video doesn't report")
    p.add_argument("--max_frames", type=int, default=0, help="0 = all")

    p.add_argument("--save-video", action="store_true", help="Save annotated output video (out.mp4)")
    p.add_argument("--codec", default="mp4v", help="FourCC codec (mp4v, avc1, XVID...)")
    p.add_argument("--show", action="store_true", help="Show live preview window (press q to quit)")

    return p.parse_args()


def safe_video_fps(cap: cv2.VideoCapture, fallback: float) -> float:
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps:  # NaN check
        return float(fallback)
    if fps <= 1e-3:
        return float(fallback)
    return float(fps)


def main() -> None:
    args = parse_args()
    ensure_dir(args.out)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.source}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = safe_video_fps(cap, args.fps)

    model = YOLO(args.weights)

    scene = SceneTracker()
    risker = RiskScorer(fps=fps)

    all_events: List[Event] = []
    risk_rows: List[Dict[str, Any]] = []

    # video writer
    writer = None
    video_out_path = os.path.join(args.out, "out.mp4")
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*args.codec)
        writer = cv2.VideoWriter(video_out_path, fourcc, fps, (vw, vh))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(
                f"Failed to open VideoWriter for {video_out_path}. "
                f"Try another --codec (e.g. avc1, XVID, mp4v)."
            )

    frame_i = 0
    last_t = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_i += 1
            if args.progress and total_frames > 0 and frame_i % 10 == 0:
                pct = int(frame_i * 100 / total_frames)
                if pct > 99:
                    pct = 99
                print(f"PROGRESS {pct}", flush=True)
            if args.max_frames and frame_i > args.max_frames:
                break

            t = (frame_i - 1) / fps
            last_t = t

            # YOLO track on a single frame. persist=True keeps tracker state.
            results = model.track(
                source=frame,
                tracker=args.tracker,
                persist=True,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )
            r0 = results[0]

            dets: List[Detection] = []
            if r0.boxes is not None and r0.boxes.id is not None:
                ids = r0.boxes.id.cpu().numpy().astype(int).tolist()
                xyxy = r0.boxes.xyxy.cpu().numpy().tolist()
                confs = r0.boxes.conf.cpu().numpy().tolist() if r0.boxes.conf is not None else [1.0] * len(ids)
                clss = (
                    r0.boxes.cls.cpu().numpy().astype(int).tolist()
                    if r0.boxes.cls is not None
                    else [0] * len(ids)
                )

                for tid, b, cf, cs in zip(ids, xyxy, confs, clss):
                    x1, y1, x2, y2 = map(float, b)
                    dets.append(Detection(track_id=int(tid), box=(x1, y1, x2, y2), conf=float(cf), cls=int(cs)))

            # update scene + risk
            scene.update(dets, vw, vh, t=t)
            out = risker.step(scene, vw, vh, t=t)

            # row for csv
            row: Dict[str, Any] = {
                "t": out.t,
                "risk": out.risk,
                "lead_id": out.lead_id if out.lead_id is not None else -1,
            }
            for k, v in out.components.items():
                row[k] = v
            risk_rows.append(row)

            # collect ended events
            all_events.extend(out.events_ended)

            # render overlays
            if writer is not None or args.show:
                draw_roi(frame, scene.roi, vw, vh)
                draw_tracks(frame, scene, out.lead_id, vw, vh)
                active_names = [ae.type for ae in out.active_events]
                draw_hud(frame, out.risk, out.components, active_names)

                if writer is not None:
                    writer.write(frame)

                if args.show:
                    cv2.imshow("risk", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    # flush active events at the end
    ended_tail = risker._end_stale_events(last_t + risker.end_grace + 1.0)  # type: ignore[attr-defined]
    all_events.extend(ended_tail)

    # write artifacts
    events_path = os.path.join(args.out, "events.json")
    risk_csv_path = os.path.join(args.out, "risk.csv")
    summary_path = os.path.join(args.out, "trip_summary.json")

    write_events_json(all_events, events_path)
    write_risk_csv(risk_rows, risk_csv_path)
    summary = make_trip_summary(risk_rows, all_events, args.source, float(fps))
    write_trip_summary(summary, summary_path)

    print(f"[OK] Wrote:\n  {events_path}\n  {risk_csv_path}\n  {summary_path}")
    if args.progress:
        print("PROGRESS 100", flush=True)
    if args.save_video:
        print(f"[OK] Video:\n  {video_out_path}")


if __name__ == "__main__":
    main()
