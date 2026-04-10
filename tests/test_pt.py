from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from artemis_orche.inferencers.pt import run_pt_demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.1.26")
    parser.add_argument("--port", type=int, default=50052)
    parser.add_argument("--update-hz", type=float, default=5.0)
    parser.add_argument("--segment-duration", type=float, default=1.0)
    args = parser.parse_args()
    asyncio.run(run_pt_demo(f"{args.host}:{args.port}", update_hz=args.update_hz, segment_duration=args.segment_duration))


if __name__ == "__main__":
    main()
