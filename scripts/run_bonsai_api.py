#!/usr/bin/env python3
"""Serve a sealed input/v2 adapter without modifying its backbone or decoder."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asa_arknight_story_agent.bonsai_service import BonsaiEngine, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--arm", choices=["input", "v2"], required=True)
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--memory-limit-gib", type=float, default=20)
    parser.add_argument("--min-free-gib", type=float, default=22)
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--idle-timeout", type=int, default=0)
    args = parser.parse_args()
    if args.max_requests < 0 or args.idle_timeout < 0:
        parser.error("Request and idle limits cannot be negative")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    engine = BonsaiEngine(args.source, args.adapter, args.arm,
                         memory_limit_gib=args.memory_limit_gib, min_free_gib=args.min_free_gib)
    serve(engine, port=args.port, max_requests=args.max_requests, idle_timeout=args.idle_timeout)


if __name__ == "__main__":
    main()
