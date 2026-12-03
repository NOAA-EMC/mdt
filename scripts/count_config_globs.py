"""Count the GRIB files matched by an example config's globs."""

import glob
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "docs/examples/gcafs_global_verification_20260501_20261031.yaml"

patterns = [line.strip()[2:] for line in open(path) if line.strip().startswith("- /gpfs/")]
total = 0
for pattern in patterns:
    matched = glob.glob(pattern)
    total += len(matched)
    print(f"{len(matched):4d}  {pattern}")

print(f"patterns={len(patterns)} files={total}")
reachable = 737  # 184 days x 4 leads = 736 expected
print("expected ~736 (184 days x 4 leads):", total, "OK" if total >= reachable - 4 else "LOW")
