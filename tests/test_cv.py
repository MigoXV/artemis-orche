from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from artemis_orche.inferencers.cv import run_video_detector_demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="192.168.1.24:40001")
    parser.add_argument("--video", default=str(ROOT / "data-bin" / "slow.mp4"))
    parser.add_argument("--score-threshold", type=float, default=0.0)
    args = parser.parse_args()
    asyncio.run(
        run_video_detector_demo(args.server, Path(args.video), score_threshold=args.score_threshold, title="Demo Infer Client")
    )


if __name__ == "__main__":
    main()
