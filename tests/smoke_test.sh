#!/usr/bin/env bash
# End-to-end test on a small subset (a few minutes on one GPU; ESM-2 only, two layers): copies
# a subset of each data set to a temporary data root, runs the sweep and the selection, and
# checks that the result tables are written.
#
#   bash tests/smoke_test.sh            # WORK=/path/to/tmpdir to choose the directory
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
WORK="${WORK:-$(mktemp -d)}"
export PROTCOMP_DATA="$WORK/data"
echo "[INFO] test data root: $PROTCOMP_DATA"
"$PYTHON" - "$ROOT/data" "$PROTCOMP_DATA" <<'PY'
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(0)
# SCOPe40: whole folds, about 300 domains, half of them in tuning folds.
p = pd.read_csv(src / "scope40/proteins.tsv", sep="\t", dtype=str, keep_default_na=False)
split = json.loads((src / "scope40/splits.json").read_text())
tuning = set(split["tuning_folds"])
with_q = p[p["is_query"] == "True"]["fold"].unique()
folds = [f for f in rng.permutation(with_q) if f in tuning][:4] + [f for f in rng.permutation(with_q) if f not in tuning][:4]
sub = p[p["fold"].isin(folds) & (p["length"].astype(int) <= 300)]
(dst / "scope40").mkdir(parents=True, exist_ok=True)
sub.to_csv(dst / "scope40/proteins.tsv", sep="\t", index=False)
shutil.copy(src / "scope40/splits.json", dst / "scope40/splits.json")
print(f"scope40: {len(sub)} domains, {int((sub['is_query'] == 'True').sum())} queries")
# Pair lists: proteins of at most 300 residues, a few thousand pairs.
for name, n in (("uscg", 3000), ("species4", 3000)):
    prot = pd.read_csv(src / name / "proteins.tsv", sep="\t", dtype=str, keep_default_na=False)
    pairs = pd.read_parquet(src / name / "pairs.parquet")
    short = set(prot.loc[prot["length"].astype(int) <= 300, "id"])
    pairs = pairs[pairs["query"].isin(short) & pairs["target"].isin(short)]
    if name == "uscg":
        keep = pd.concat([pairs[pairs["same_cog"] == 1].sample(n // 3, random_state=0), pairs[pairs["same_cog"] != 1].sample(2 * n // 3, random_state=0)])
    else:
        keep = pd.concat([pairs[pairs["origin"] == "hit"].sample(2 * n // 3, random_state=0), pairs[pairs["origin"] != "hit"].sample(n // 3, random_state=0)])
    keep = keep.sort_index()
    ids = set(keep["query"]) | set(keep["target"])
    (dst / name).mkdir(parents=True, exist_ok=True)
    prot[prot["id"].isin(ids)].to_csv(dst / name / "proteins.tsv", sep="\t", index=False)
    keep.to_parquet(dst / name / "pairs.parquet", index=False)
    shutil.copy(src / name / "splits.json", dst / name / "splits.json")
    print(f"{name}: {len(ids)} proteins, {len(keep)} pairs")
PY
cd "$ROOT"
MODELS=esm2 LAYERS="17,33" LAYER_BATCH=2 bash scripts/run_sweep.sh
"$PYTHON" -m protcomp select
for f in results/sweep.csv results/selection.csv results/tools.csv scope40/results/layers/esm2_l33/summary.csv uscg/results/layers/esm2_l33/auc.csv \
         species4/results/layers/esm2_l17_raw/correlations.csv; do
  [[ -s "$PROTCOMP_DATA/$f" ]] || { echo "[FAIL] $f missing" >&2; exit 1; }
done
echo "[OK] smoke test passed ($PROTCOMP_DATA)"
