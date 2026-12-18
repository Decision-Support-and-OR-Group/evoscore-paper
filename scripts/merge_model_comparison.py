"""Merge the shard results of scripts/run_model_comparison.sh into one results.csv per arm."""
import sys
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/model_comparison_20261105")
for arm in sorted(p for p in out.iterdir() if p.is_dir()):
    parts = [pd.read_csv(f) for f in sorted(arm.glob("shard*/results.csv"))]
    if not parts:
        print(f"{arm.name}: no shard results yet"); continue
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(arm / "results.csv", index=False)
    print(f"{arm.name}: {df['category'].nunique()} classes, {len(df)} rows -> {arm/'results.csv'}")
