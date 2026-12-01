"""Variant and layer of each level chosen on the tuning half of each data set and criterion,
value reported on the held-out half; values of the search tools on the same halves.

Reads the results of the layer sweep (nothing is recomputed from embeddings):
- scope40/results/layers/<rep>/summary.csv and scope40/results/tools/summary.csv;
- uscg/results/layers/<rep>/auc.csv and uscg/pairs.parquet (tools);
- species4/results/layers/<rep>/{correlations,auc}.csv and species4/pairs.parquet (tools).

Criteria:
  scope40   SCOPe40, mean over family, superfamily and fold of the sensitivity up to the
            first false positive (tuning / held-out folds);
  uscg      single-copy genes, AUC separating pairs of the same COG from the other pairs
            (tuning / held-out COGs);
  s4_tm     four proteomes, Spearman correlation with the Foldseek TM-score;
  s4_id     four proteomes, Spearman correlation with the MMseqs2 identity;
  s4_auc    four proteomes, AUC separating pairs with a TM-score above 0.5 from random pairs
            (tuning / held-out proteins).

For each criterion, model and level, two choices, both made on the tuning half:
  last      variant at the final layer of the model (normalised hidden states, i.e. the
            usual output: esm2_l33, prott5_l24, esmc_l36);
  best      layer and variant among every layer, normalised hidden states.

Writes, in <data>/results/:
  sweep.csv       every (criterion, representation, measure) with its tuning, held-out and
                  whole-data-set values;
  selection.csv   the choices above (one row per criterion, model, level and choice);
  tools.csv       the search tools on the same halves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import data_root
from .correlate import auc, corr, references

MODELS = ("esm2", "prott5", "esmc")
LAST = {"esm2": "esm2_l33", "prott5": "prott5_l24", "esmc": "esmc_l36"}
# Variants of each level (measure names of protcomp/measures).
LEVELS = {
    "pooling": ["cos_mean", "cos_mean_pca100", "cos_max", "cos_max_pca100", "cos_bos", "cos_bos_pca100"],
    "kmeans": ["kmeans_cosine_mean", "kmeans_cosine_weighted", "kmeans_euclidean_weighted"],
    "swe": ["swefull_cosine", "swefull_l2_distance", "swefull_shape_l2_distance", "swefull_white_l2_distance"],
    "dtw": ["dtw_cosine_path", "dtw_euclid_path", "dtw_cosine_total", "dtw_euclid_total"],
}
LEVEL_OF = {m: lv for lv, ms in LEVELS.items() for m in ms}
CRITERIA = {
    "scope40": "SCOPe40, mean sensitivity up to the first false positive",
    "uscg": "Single-copy genes, AUC same COG",
    "s4_tm": "Four proteomes, Spearman with the TM-score",
    "s4_id": "Four proteomes, Spearman with the sequence identity",
    "s4_auc": "Four proteomes, AUC TM-score > 0.5 against random pairs",
}
SENS = ("fam", "sfam", "fold")


def _read_all(base: Path, name: str) -> pd.DataFrame:
    files = sorted(base.glob(f"*/{name}"))
    if not files:
        raise SystemExit(f"[ERROR] no {name} under {base}: run the layer sweep first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def sweep_table(data: Path) -> pd.DataFrame:
    out = []
    sc = _read_all(data / "scope40" / "results" / "layers", "summary.csv")
    out.append(pd.DataFrame({"rep": sc["rep"], "measure": sc["measure"], "criterion": "scope40",
                             "tuning": sc[[f"sens_{x}_tuning" for x in SENS]].mean(axis=1),
                             "heldout": sc[[f"sens_{x}_heldout" for x in SENS]].mean(axis=1),
                             "all": sc[[f"sens_{x}" for x in SENS]].mean(axis=1)}))

    def from_auc(ds, task, crit):
        a = _read_all(data / ds / "results" / "layers", "auc.csv")
        w = a.pivot_table(index=["rep", "measure"], columns="task", values="auc", dropna=False, sort=False)
        return pd.DataFrame({"tuning": w[f"{task}_tuning"], "heldout": w[f"{task}_heldout"], "all": w[task]}).reset_index().assign(criterion=crit)

    def from_corr(ds, ref, crit):
        c = _read_all(data / ds / "results" / "layers", "correlations.csv")
        c = c[c["reference"] == ref]
        w = c.pivot_table(index=["rep", "measure"], columns="subset", values="spearman", dropna=False, sort=False)
        return pd.DataFrame({"tuning": w["tuning"], "heldout": w["heldout"], "all": w["all"]}).reset_index().assign(criterion=crit)

    out += [from_auc("uscg", "same_cog", "uscg"), from_corr("species4", "tm", "s4_tm"), from_corr("species4", "identity", "s4_id"),
            from_auc("species4", "tm>0.5_vs_background", "s4_auc")]
    d = pd.concat(out, ignore_index=True)
    d = d[d["rep"].str.contains(r"_l\d+", regex=True)].copy()
    d["model"] = d["rep"].str.split("_l").str[0]
    d["layer"] = d["rep"].str.extract(r"_l(\d+)")[0].astype(int)
    d["states"] = np.where(d["rep"].str.endswith("_raw"), "raw", "normalised")
    d["level"] = d["measure"].map(LEVEL_OF)
    d = d[d["level"].notna() & d["model"].isin(MODELS)].reset_index(drop=True)
    return d[["criterion", "model", "level", "rep", "layer", "states", "measure", "tuning", "heldout", "all"]]


def _pick(d: pd.DataFrame, crit: str, model: str, level: str, choice: str) -> pd.Series | None:
    e = d[(d["criterion"] == crit) & (d["model"] == model) & (d["level"] == level)]
    e = e[e["rep"] == LAST[model]] if choice == "last" else e[e["states"] == "normalised"]
    e = e[np.isfinite(e["tuning"])]
    return e.loc[e["tuning"].idxmax()] if len(e) else None


def selection_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for crit in CRITERIA:
        for model in MODELS:
            for level in LEVELS:
                for choice in ("last", "best"):
                    r = _pick(d, crit, model, level, choice)
                    if r is None:
                        continue
                    rows.append({"criterion": crit, "model": model, "level": level, "choice": choice, "rep": r["rep"], "layer": int(r["layer"]),
                                 "measure": r["measure"], "tuning": r["tuning"], "heldout": r["heldout"], "all": r["all"]})
    return pd.DataFrame(rows)


def _halves(ds_dir: Path, pairs: pd.DataFrame, kind: str) -> dict[str, np.ndarray]:
    sp = json.loads((ds_dir / "splits.json").read_text(encoding="utf-8"))
    q, t = (pairs["query_cog"], pairs["target_cog"]) if kind == "cog" else (pairs["query"], pairs["target"])
    q, t = q.astype(str), t.astype(str)
    out = {h: (q.isin(set(sp[h])) & t.isin(set(sp[h]))).to_numpy() for h in ("tuning", "heldout")}
    out["all"] = np.ones(len(pairs), dtype=bool)
    return out


def tools_table(data: Path) -> pd.DataFrame:
    rows = []
    path = data / "scope40" / "results" / "tools" / "summary.csv"
    if path.exists():
        s = pd.read_csv(path)
        for r in s.itertuples():
            rows.append({"criterion": "scope40", "tool": r.measure, "score": r.label,
                         **{h: float(np.mean([getattr(r, f"sens_{x}{suffix}") for x in SENS])) for h, suffix in
                            (("tuning", "_tuning"), ("heldout", "_heldout"), ("all", ""))}})
    else:
        print(f"[WARN] {path} missing: SCOPe40 tools left out (scripts/scope40_tools.sh, then scope-evaluate-tools)", flush=True)

    # Single-copy genes: AUC same COG over every pair of the half. A pair without a hit is
    # ranked last, all such pairs tied.
    ds = data / "uscg"
    pairs = pd.read_parquet(ds / "pairs.parquet")
    same = (pairs["same_cog"] == 1).to_numpy()
    masks = _halves(ds, pairs, "cog")
    scores = {"lolalign_single": ("LoL-score", pairs["lolalign_lolscore"].to_numpy(np.float64)),
              "foldseek": ("TM-score, best direction", pairs[["foldseek_tm_direct", "foldseek_tm_reverse"]].max(axis=1).to_numpy(np.float64)),
              "mmseqs2": ("-E-value", (-pairs["mmseqs2_evalue"]).to_numpy(np.float64))}
    for tool, (label, v) in scores.items():
        v = np.where(np.isfinite(v), v, np.nanmin(v) - 1.0)
        rows.append({"criterion": "uscg", "tool": tool, "score": label, **{h: auc(v[m], same[m]) for h, m in masks.items()}})

    # Four proteomes: Spearman with the references (coverage 0.2) over the pairs of the half.
    ds = data / "species4"
    pairs = pd.read_parquet(ds / "pairs.parquet")
    refs = references(pairs, 0.2)
    masks = _halves(ds, pairs, "protein")
    cand = {"lolalign_single": ("LoL-score", pairs["lolalign_lolscore"].to_numpy(np.float64)),
            "lolalign_tm": ("LoL-align TM-score", pairs["lolalign_tm"].to_numpy(np.float64)),
            "foldseek": ("Foldseek TM-score (reference of s4_tm)", refs["tm"].to_numpy(np.float64)),
            "mmseqs2": ("MMseqs2 identity (reference of s4_id)", refs["identity"].to_numpy(np.float64))}
    for crit, ref in (("s4_tm", "tm"), ("s4_id", "identity")):
        y = refs[ref].to_numpy(np.float64)
        for tool, (label, v) in cand.items():
            if (tool, ref) in (("foldseek", "tm"), ("mmseqs2", "identity")):
                continue
            rows.append({"criterion": crit, "tool": tool, "score": label, **{h: corr(v[m], y[m])[1] for h, m in masks.items()}})
    return pd.DataFrame(rows)


def run(data) -> int:
    data = data_root(data)
    out = data / "results"
    out.mkdir(parents=True, exist_ok=True)
    d = sweep_table(data)
    d.to_csv(out / "sweep.csv", index=False)
    s = selection_table(d)
    s.to_csv(out / "selection.csv", index=False)
    t = tools_table(data)
    t.to_csv(out / "tools.csv", index=False)
    print(f"[INFO] {len(d)} sweep rows, {len(s)} choices, {len(t)} tool rows -> {out}", flush=True)
    for crit in CRITERIA:
        e = s[(s["criterion"] == crit)]
        if not len(e):
            continue
        print(f"\n{CRITERIA[crit]} (held-out half)")
        w = e.pivot_table(index=["model", "level"], columns="choice", values="heldout", sort=False)
        print(w.round(3).to_string())
    return 0
