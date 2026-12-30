"""Verify the frozen ISM and PVF-10 splits and their leakage controls.

Usage:
    python -m scripts.verify_splits            # fingerprints and leakage checks
    python -m scripts.verify_splits --images   # also decode every image (needs data/raw)

Exit code 1 if any check fails.
"""

import argparse
import sys

from src.datasets.splits_lock import check_images, verify


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", action="store_true", help="decode and hash every image")
    args = parser.parse_args()
    results = verify()
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not ok for _, ok, _ in results)
    if args.images:
        bad = check_images()
        print(f"{'PASS' if not bad else 'FAIL'}  decoded pixels match manifest hashes ({len(bad)} mismatches)")
        failed += bool(bad)
    print(f"\n{len(results) + args.images - failed} passed, {failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
