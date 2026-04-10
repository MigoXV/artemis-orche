from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from test01 import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam-host", default="192.168.1.26")
    parser.add_argument("--cam-port", type=int, default=50051)
    parser.add_argument("--cve-host", default="192.168.1.24")
    parser.add_argument("--cve-port", type=int, default=50051)
    parser.add_argument("--pt-host", default="192.168.1.26")
    parser.add_argument("--pt-port", type=int, default=50052)
    parser.add_argument("--send-hz", type=float, default=20.0)
    parser.add_argument("--key-step-deg", type=float, default=1.5)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    args = parser.parse_args()
    asyncio.run(
        run(
            f"{args.cam_host}:{args.cam_port}",
            f"{args.cve_host}:{args.cve_port}",
            f"{args.pt_host}:{args.pt_port}",
            args.send_hz,
            args.key_step_deg,
            args.score_threshold,
        )
    )


if __name__ == "__main__":
    main()
