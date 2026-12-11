"""Add Deal_Mismatch to every session of the FFBridge hierarchical archive.

Deal_Mismatch (ffbridge_deal_check) is true where a club's results do not fit
the official deal. It is computed from the stored results, so nothing is
downloaded or augmented again. Each session gets a new revision whose results
gain the column; boards are hard-linked. metadata.json gains the mapping last.

Run with stage 4 and the postmortem container stopped. Afterwards rebuild the
compacted dataset with src/elo/compact_ffbridge_hierarchical_domains.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from datetime import datetime

import ffbridge_postmortem_normalized as normalized


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hierarchical-dir",
        type=pathlib.Path,
        required=True,
        help="Archive directory to update in place.",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    started = datetime.now()
    clock = time.perf_counter()
    print(f"Started {started:%Y-%m-%d %H:%M:%S}: {args.hierarchical_dir}", flush=True)
    summary = normalized.add_deal_mismatch_to_archive(
        args.hierarchical_dir.resolve(), workers=args.workers
    )
    print(json.dumps(summary, indent=2))
    print(
        "Rebuild the compacted dataset: src/elo/compact_ffbridge_hierarchical_domains.py",
        flush=True,
    )
    print(
        f"Ended {datetime.now():%Y-%m-%d %H:%M:%S} "
        f"(elapsed {time.perf_counter() - clock:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
