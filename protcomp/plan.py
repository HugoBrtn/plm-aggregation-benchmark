"""Representations of the layer sweep still to do (used by scripts/run_sweep.sh and
slurm/submit_sweep.sh).

    python -m protcomp.plan DATASET MODEL

prints one "rep layer status" line per representation of MODEL (every layer, normalised and
raw) not done yet on DATASET; status "compute" (measures to compute) or "evaluate" (measures
already there, only to evaluate). A representation is done when results/layers/<rep>/
summary.csv (scope40) or auc.csv (species4, uscg) exists.

Only the standard library is used, so that submission scripts can call it anywhere.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PROTCOMP_DATA", ROOT / "data"))
MODELS = ("esm2", "prott5", "esmc")
DATASETS = ("scope40", "species4", "uscg")
FIRST = {"esm2": 1, "prott5": 0, "esmc": 1}
BLOCKS = {"esm2": 33, "prott5": 24, "esmc": 36}
OUT = "layers"


def sweep(dataset: str, model: str) -> list[tuple[str, int, str]]:
    base = DATA / dataset
    out = []
    for layer in range(FIRST[model], BLOCKS[model] + 1):
        for rep in (f"{model}_l{layer}", f"{model}_l{layer}_raw"):
            if dataset == "scope40":
                if (base / "results" / OUT / rep / "summary.csv").exists():
                    continue
                d = base / "scores" / "all" / rep
                scored = all((d / j).exists() for j in ("cos.json", "kmeans.json", "swe.json", "dtw.json")) and any(d.glob("dtw_*.npz")) \
                    and any(d.glob("cos_*.npz")) and not any(d.glob("dtw_work_*"))
            else:
                if (base / "results" / OUT / rep / "auc.csv").exists():
                    continue
                d = base / "pair_measures" / rep
                scored = all((d / f"{f}.parquet").exists() for f in ("cos", "kmeans", "swe", "dtw"))
            out.append((rep, layer, "evaluate" if scored else "compute"))
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in DATASETS or argv[1] not in MODELS:
        print(__doc__)
        return 2
    for rep, layer, status in sweep(argv[0], argv[1]):
        print(rep, layer, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
