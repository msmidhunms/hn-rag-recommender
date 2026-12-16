"""Command line entry point: `hnrag <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import get_settings


def _settings(args):
    return get_settings(
        data_mode=getattr(args, "mode", None),
        data_dir=getattr(args, "data_dir", None),
    )


def cmd_ingest(args) -> None:
    from .ingest import run_ingest

    s = _settings(args)
    if args.sample_stories:
        s.sample_stories = args.sample_stories
    stats = run_ingest(s, topics=args.topic)
    print(json.dumps({"mode": s.data_mode, **stats.__dict__}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hnrag", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--mode", choices=["sample", "full"], help="data mode (default: HNRAG_DATA_MODE or sample)")
        sp.add_argument("--data-dir", help="data root (default: HNRAG_DATA_DIR or ./data)")

    sp = sub.add_parser("ingest", help="Stage 1: download HN threads and comments")
    common(sp)
    sp.add_argument("--topic", action="append", help="extra topic to search for (repeatable)")
    sp.add_argument("--sample-stories", type=int, help="threads to keep in sample mode")
    sp.set_defaults(func=cmd_ingest)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())