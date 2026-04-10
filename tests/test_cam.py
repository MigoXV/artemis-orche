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


async def preview(address: str) -> None:
    stop_event = asyncio.Event()

    def on_frame(image) -> None:
        cv2.imshow("Artemis Camera Preview", image)
        if cv2.waitKey(1) & 0xFF in {ord("q"), 27}:
            stop_event.set()

    try:
        await run_cam_receiver(address, on_frame, stop_event)
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.1.26")
    parser.add_argument("--port", type=int, default=50051)
    args = parser.parse_args()
    asyncio.run(preview(f"{args.host}:{args.port}"))


if __name__ == "__main__":
    main()
