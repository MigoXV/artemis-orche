from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from artemis_orche.inferencers.cam import run_cam_receiver
from artemis_orche.inferencers.cv import FrameRelayTrack, run_detector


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
            cv2.putText(
                image,
                f"{det.class_name} {det.score:.3f}",
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )


async def run(cam_addr: str, yoloe_addr: str, score_threshold: float) -> None:
    stop_event = asyncio.Event()
    relay = FrameRelayTrack()
    latest_detection = None
    frame_id = 0

    async def on_detection(reply) -> None:
        nonlocal latest_detection
        latest_detection = reply

    async def on_frame(image) -> None:
        nonlocal frame_id
        await relay.push_frame(image, frame_id)
        frame_id += 1

        draw_detections(image, latest_detection)
        cv2.imshow("YOLOE Camera Demo", image)

        key = cv2.waitKey(1) & 0xFF
        if key in {ord("q"), ord("Q"), 27}:
            stop_event.set()

    try:
        await asyncio.gather(
            run_cam_receiver(cam_addr, on_frame, stop_event),
            run_detector(yoloe_addr, relay, stop_event, score_threshold=score_threshold, on_detection=on_detection),
        )
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam-host", default="192.168.1.26")
    parser.add_argument("--cam-port", type=int, default=50051)
    parser.add_argument("--yoloe-host", default="192.168.1.24")
    parser.add_argument("--yoloe-port", type=int, default=40001)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    args = parser.parse_args()
    asyncio.run(
        run(
            f"{args.cam_host}:{args.cam_port}",
            f"{args.yoloe_host}:{args.yoloe_port}",
            args.score_threshold,
        )
    )


if __name__ == "__main__":
    main()
