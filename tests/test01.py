from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from artemis_orche.inferencers.cam import run_cam_receiver
from artemis_orche.inferencers.cv import FrameRelayTrack, pick_detection_point, run_detector
from artemis_orche.inferencers.pt import clamp_pitch_yaw, run_pt_stream
from artemis_orche.protos.pt import pitch_yaw_control_pb2 as pt_pb2

HFOV_DEG = 60.0
KEY_LEFT = {81, 2424832}
KEY_UP = {82, 2490368}
KEY_RIGHT = {83, 2555904}
KEY_DOWN = {84, 2621440}


@dataclass
class State:
    pitch: float = 0.0
    yaw: float = 0.0
    bias_pitch: float = 0.0
    bias_yaw: float = 0.0
    feedback: pt_pb2.PitchYawFeedback | None = None
    detection: object | None = None


def crosshair_in_box(shape: tuple[int, ...], det) -> bool:
    if det is None or not det.geometry.HasField("box"):
        return False
    h, w = shape[:2]
    cx, cy = w // 2, h // 2
    box = det.geometry.box
    x1, y1, x2, y2 = map(int, [box.x_min, box.y_min, box.x_max, box.y_max])
    return x1 <= cx <= x2 and y1 <= cy <= y2


def track_target(state: State, point: tuple[int, int], shape: tuple[int, ...]) -> tuple[float, float]:
    h, w = shape[:2]
    hfov = np.deg2rad(HFOV_DEG)
    vfov = 2 * np.arctan(np.tan(hfov / 2) * (h / w))
    x = (point[0] - w / 2) / max(w / 2, 1)
    y = (point[1] - h / 2) / max(h / 2, 1)
    yaw_off = np.arctan(x * np.tan(hfov / 2))
    pitch_off = np.arctan(y * np.tan(vfov / 2))
    base_pitch = state.feedback.state.pitch.position_rad if state.feedback else state.pitch
    base_yaw = state.feedback.state.yaw.position_rad if state.feedback else state.yaw
    return clamp_pitch_yaw(base_pitch - pitch_off + state.bias_pitch, base_yaw - yaw_off + state.bias_yaw)


def draw_detections(image, reply) -> None:
    if reply is None:
        return
    for det in reply.detections:
        anchor: tuple[int, int] | None = None
        if det.geometry.HasField("box"):
            box = det.geometry.box
            x1, y1, x2, y2 = map(int, [box.x_min, box.y_min, box.x_max, box.y_max])
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.circle(image, center, 6, (0, 255, 255), -1)
            anchor = (x1, max(20, y1 - 8))
        elif det.geometry.HasField("point"):
            px, py = int(det.geometry.point.x), int(det.geometry.point.y)
            cv2.circle(image, (px, py), 8, (0, 0, 255), -1)
            cv2.circle(image, (px, py), 10, (255, 255, 255), 2)
            anchor = (px + 12, max(20, py - 8))
        elif det.geometry.HasField("circle"):
            cx, cy = int(det.geometry.circle.center.x), int(det.geometry.circle.center.y)
            radius = max(1, int(det.geometry.circle.radius))
            cv2.circle(image, (cx, cy), radius, (0, 0, 255), 2)
            cv2.circle(image, (cx, cy), 6, (0, 255, 255), -1)
            anchor = (cx + radius + 8, max(20, cy - 8))
        if anchor is not None:
            cv2.putText(image, f"{det.class_name} {det.score:.2f}", anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


async def run(cam_addr: str, cv_addr: str, pt_addr: str, send_hz: float, step_deg: float, score_threshold: float) -> None:
    stop_event = asyncio.Event()
    relay = FrameRelayTrack()
    state = State()
    step = np.deg2rad(step_deg)

    async def on_feedback(feedback: pt_pb2.PitchYawFeedback) -> None:
        state.feedback = feedback
        if feedback.is_faulted:
            stop_event.set()

    async def on_detection(reply) -> None:
        state.detection = reply

    async def on_frame(image) -> None:
        await relay.push_frame(image, getattr(on_frame, "frame_id", 0))
        on_frame.frame_id = getattr(on_frame, "frame_id", 0) + 1
        point, det = pick_detection_point(state.detection)
        if point and not crosshair_in_box(image.shape, det):
            state.pitch, state.yaw = track_target(state, point, image.shape)
        draw_detections(image, state.detection)
        h, w = image.shape[:2]
        cv2.line(image, (w // 2 - 16, h // 2), (w // 2 + 16, h // 2), (255, 0, 0), 2)
        cv2.line(image, (w // 2, h // 2 - 16), (w // 2, h // 2 + 16), (255, 0, 0), 2)
        cv2.putText(image, f"pitch={np.rad2deg(state.pitch):.1f} yaw={np.rad2deg(state.yaw):.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("tracker", image)
        key = cv2.waitKeyEx(1)
        if key in {ord("q"), ord("Q"), 27}:
            stop_event.set()
        elif key in KEY_LEFT:
            state.bias_yaw += step
        elif key in KEY_RIGHT:
            state.bias_yaw -= step
        elif key in KEY_UP:
            state.bias_pitch += step
        elif key in KEY_DOWN:
            state.bias_pitch -= step

    try:
        await asyncio.gather(
            run_cam_receiver(cam_addr, on_frame, stop_event),
            run_detector(cv_addr, relay, stop_event, score_threshold=score_threshold, on_detection=on_detection),
            run_pt_stream(pt_addr, lambda: (state.pitch, state.yaw), stop_event, send_hz=send_hz, on_feedback=on_feedback),
        )
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam-host", default="192.168.1.26")
    parser.add_argument("--cam-port", type=int, default=50051)
    parser.add_argument("--cv-host", default="192.168.1.24")
    parser.add_argument("--cv-port", type=int, default=40001)
    parser.add_argument("--pt-host", default="192.168.1.26")
    parser.add_argument("--pt-port", type=int, default=50052)
    parser.add_argument("--send-hz", type=float, default=20.0)
    parser.add_argument("--key-step-deg", type=float, default=1.5)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    args = parser.parse_args()
    asyncio.run(
        run(
            f"{args.cam_host}:{args.cam_port}",
            f"{args.cv_host}:{args.cv_port}",
            f"{args.pt_host}:{args.pt_port}",
            args.send_hz,
            args.key_step_deg,
            args.score_threshold,
        )
    )


if __name__ == "__main__":
    main()
