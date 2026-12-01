"""Tuning / held-out halves of the pair lists (uscg, species4), for choosing a variant and a
layer on one half and reporting the other.

- uscg: by COG, half of the COGs (60 of 120) in each half; a pair belongs to a half when both
  its proteins are in COGs of that half (pairs across halves are ignored);
- species4: by protein, drawn within each species (halves balanced per species); a pair belongs
  to a half when both its proteins are in it (about half of the pairs are across halves).

The split is written once in <dataset>/splits.json (make-split; never overwritten) with its seed
and the explicit lists of COGs or protein ids, so that it does not depend on the code that drew
it. correlate._analyze reads it, when present, to add the subsets "tuning" and "heldout".
"""
from __future__ import annotations

import datetime
import json

import numpy as np
import pandas as pd

from .datasets import Dataset

DEFAULT_SEED = 20261124


def make_split(dataset: str, data, seed: int = DEFAULT_SEED) -> int:
    ds = Dataset(dataset, data)
    path = ds.dir / "splits.json"
    if path.exists():
        print(f"[INFO] {path} exists: kept (remove it by hand to draw another split)", flush=True)
        return 0
    proteins = ds.proteins()
    rng = np.random.default_rng(seed)
    if dataset == "uscg":
        cogs = np.array(sorted(proteins["cog"].unique()))
        order = rng.permutation(len(cogs))
        half = len(cogs) // 2
        tuning, heldout = sorted(cogs[order[:half]]), sorted(cogs[order[half:]])
        content = {"kind": "cog", "unit": "COG (proteins.tsv column cog)"}
    elif dataset == "species4":
        tuning, heldout = [], []
        for species in sorted(proteins["species"].unique()):
            ids = np.array(sorted(proteins.loc[proteins["species"] == species, "id"]))
            order = rng.permutation(len(ids))
            half = len(ids) // 2
            tuning += ids[order[:half]].tolist()
            heldout += ids[order[half:]].tolist()
        tuning, heldout = sorted(tuning), sorted(heldout)
        content = {"kind": "protein", "unit": "protein id, drawn within each species"}
    else:
        raise SystemExit(f"[ERROR] make-split: uscg or species4, not {dataset}")
    content.update({"seed": seed, "created": datetime.date.today().isoformat(),
                    "rule": "a pair belongs to a half when both its proteins are in it; pairs across halves are ignored",
                    "tuning": [str(x) for x in tuning], "heldout": [str(x) for x in heldout]})
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    masks = pair_masks(ds, ds.pairs())
    print(f"[INFO] {dataset}: {len(tuning)} / {len(heldout)} {content['kind']}s, seed {seed}; pairs tuning {int(masks['tuning'].sum())}, "
          f"heldout {int(masks['heldout'].sum())}, across {int((~masks['tuning'] & ~masks['heldout']).sum())} -> {path}", flush=True)
    return 0


def pair_masks(ds: Dataset, pairs: pd.DataFrame) -> dict[str, np.ndarray] | None:
    """{"tuning": mask, "heldout": mask} over the pairs, or None without splits.json (or with the
    SCOPe40 fold split, which has no "kind")."""
    path = ds.dir / "splits.json"
    if not path.exists():
        return None
    split = json.loads(path.read_text(encoding="utf-8"))
    kind = split.get("kind")
    if kind not in ("cog", "protein"):
        return None
    tuning, heldout = set(split["tuning"]), set(split["heldout"])
    if tuning & heldout:
        raise SystemExit(f"[ERROR] {path}: units in both halves")
    if kind == "cog":
        q, t = pairs["query_cog"].astype(str), pairs["target_cog"].astype(str)
    else:
        q, t = pairs["query"].astype(str), pairs["target"].astype(str)
    unknown = (set(q) | set(t)) - tuning - heldout
    if unknown:
        raise SystemExit(f"[ERROR] {path}: {len(unknown)} {kind}s of the pair list in no half (e.g. {sorted(unknown)[:3]}); split drawn on another data set?")
    out = {}
    for name, units in (("tuning", tuning), ("heldout", heldout)):
        out[name] = (q.isin(units) & t.isin(units)).to_numpy()
    return out
