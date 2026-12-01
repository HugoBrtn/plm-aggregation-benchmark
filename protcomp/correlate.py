"""Agreement of the measures with the references on a pair list (species4, uscg).

References, with a coverage threshold (`--coverage`, 0.2 for the four proteomes, 0.5 for
the single-copy genes):
- identity: MMseqs2 pident when both coverages exceed the threshold;
- TM-score: best Foldseek TM-score over the directions whose two coverages exceed it.

Outputs in <dataset>/results/:
- correlations.csv: Pearson and Spearman of every measure (sign set so that higher means
  more similar) with each reference, on all pairs with a reference value and on subsets:
  intra / inter species (species4), same COG (uscg); for uscg also the mean Spearman
  within each COG of at least 10 pairs;
- with the pair split (<dataset>/splits.json, pair_split.py), extra subsets "tuning" and
  "heldout" (and AUC tasks suffixed _tuning / _heldout);
- auc.csv: area under the ROC curve, same COG against other pairs (uscg); TM-score > 0.5
  against random background pairs (species4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .datasets import Dataset

LOWER_IS_SIMILAR = ("kmeans_euclidean_weighted", "swefull_l2_distance", "swefull_shape_l2_distance", "swefull_white_l2_distance")


def references(pairs: pd.DataFrame, coverage: float) -> pd.DataFrame:
    out = pd.DataFrame(index=pairs.index)
    ok = (pairs["mmseqs2_qcov"] > coverage) & (pairs["mmseqs2_tcov"] > coverage)
    out["identity"] = pairs["mmseqs2_pident"].where(ok)
    direct = pairs["foldseek_tm_direct"].where(pairs["foldseek_cov_direct"] > coverage)
    reverse = pairs["foldseek_tm_reverse"].where(pairs["foldseek_cov_reverse"] > coverage)
    out["tm"] = pd.concat([direct, reverse], axis=1).max(axis=1)
    return out


def load_measures(ds: Dataset) -> pd.DataFrame:
    import pyarrow.parquet as pq
    frames = []
    base = ds.dir / "pair_measures"
    for rep_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for path in sorted(rep_dir.glob("*.parquet")):
            table = pq.read_table(path).to_pandas()
            frames.append(table.add_prefix(f"{rep_dir.name}:"))
    if not frames:
        raise SystemExit(f"[ERROR] no measure in {base}")
    return pd.concat(frames, axis=1)


def oriented(name: str, values: np.ndarray) -> np.ndarray:
    measure = name.split(":", 1)[1]
    return -values if measure in LOWER_IS_SIMILAR else values


def corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    keep = np.isfinite(x) & np.isfinite(y)
    n = int(keep.sum())
    if n < 10:
        return np.nan, np.nan, n
    x, y = x[keep], y[keep]
    pearson = float(np.corrcoef(x, y)[0, 1])
    spearman = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return pearson, spearman, n


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    keep = np.isfinite(scores)
    scores, positive = scores[keep], positive[keep]
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def analyze(dataset: str, data, coverage: float, reps: list[str] | None = None, out_name: str = "layers", remove: bool = False) -> int:
    """All measures of pair_measures/ -> results/{correlations,auc}.csv; with `reps`, one
    representation at a time -> results/<out_name>/<rep>/{correlations,auc}.csv (layer sweep),
    and with remove=True its pair_measures/<rep>/ is deleted once the results are written."""
    ds = Dataset(dataset, data)
    pairs = ds.pairs()
    refs = references(pairs, coverage)
    from .pair_split import pair_masks
    halves = pair_masks(ds, pairs)
    if halves is None:
        raise SystemExit(f"[ERROR] {ds.dir}/splits.json missing: the tuning / held-out split is needed")
    if reps is None:
        measures = load_measures(ds)
        rows, aucs = _analyze(dataset, pairs, refs, measures, halves)
        out = ds.dir / "results"
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "correlations.csv", index=False)
        pd.DataFrame(aucs).to_csv(out / "auc.csv", index=False)
        print(f"[INFO] {dataset}: {measures.shape[1]} measures, coverage {coverage} -> {out}", flush=True)
        return 0
    import pyarrow.parquet as pq
    missing = []
    for rep in reps:
        src = ds.dir / "pair_measures" / rep
        files = [src / f"{family}.parquet" for family in ("cos", "kmeans", "swe", "dtw")]
        if not all(p.exists() for p in files):
            print(f"[WARN] {rep}: measures incomplete in {src} (cos, kmeans, swe, dtw); skipped", flush=True)
            missing.append(rep)
            continue
        measures = pd.concat([pq.read_table(p).to_pandas().add_prefix(f"{rep}:") for p in files], axis=1)
        rows, aucs = _analyze(dataset, pairs, refs, measures, halves)
        out = ds.dir / "results" / out_name / rep
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "correlations.csv", index=False)
        # auc.csv last: its presence marks the representation as done (protcomp/plan.py)
        pd.DataFrame(aucs).to_csv(out / "auc.csv.tmp", index=False)
        (out / "auc.csv.tmp").replace(out / "auc.csv")
        if remove:
            for p in src.iterdir():
                p.unlink()
            src.rmdir()
        print(f"[INFO] {dataset} {rep}: {measures.shape[1]} measures, coverage {coverage} -> {out}" + (", measures removed" if remove else ""), flush=True)
    return 1 if missing else 0


def _analyze(dataset: str, pairs: pd.DataFrame, refs: pd.DataFrame, measures: pd.DataFrame, halves: dict | None = None) -> tuple[list, list]:
    """Rows of correlations.csv and auc.csv. With `halves` (pair_split.pair_masks: tuning and
    held-out halves of splits.json), extra rows after the usual ones, which stay identical:
    correlation subsets "tuning" and "heldout" (uscg also "same_cog_<half>" and
    "per_cog_mean_<half>"), AUC tasks "<task>_tuning" and "<task>_heldout"."""
    if len(measures) != len(pairs):
        raise SystemExit("[ERROR] measure files and pair list differ in length")
    subsets = {"all": np.ones(len(pairs), dtype=bool)}
    if dataset == "species4":
        intra = (pairs["query_species"] == pairs["target_species"]).to_numpy()
        subsets.update({"intra": intra, "inter": ~intra})
    else:
        subsets["same_cog"] = (pairs["same_cog"] == 1).to_numpy()
    halves = halves or {}
    extra = {}
    for half, mask in halves.items():
        extra[half] = mask
        if dataset == "uscg":
            extra[f"same_cog_{half}"] = mask & subsets["same_cog"]
    cog_groups = []
    if dataset == "uscg":
        same = pairs["same_cog"].to_numpy() == 1
        for _, idx in pairs.groupby("query_cog").groups.items():
            idx = np.asarray(idx)
            idx = idx[same[idx]]
            if len(idx) >= 10:
                cog_groups.append(idx)
    rows, aucs = [], []
    for name in measures.columns:
        values = oriented(name, measures[name].to_numpy(np.float64))
        rep, measure = name.split(":", 1)
        for ref in ("identity", "tm"):
            y = refs[ref].to_numpy(np.float64)
            for subset, mask in subsets.items():
                p, s, n = corr(values[mask], y[mask])
                rows.append({"rep": rep, "measure": measure, "reference": ref, "subset": subset, "pearson": p, "spearman": s, "n": n})
            if dataset == "uscg":
                per = [corr(values[idx], y[idx])[1] for idx in cog_groups]
                rows.append(_per_cog_row(rep, measure, ref, "per_cog_mean", per))
            for subset, mask in extra.items():
                p, s, n = corr(values[mask], y[mask])
                rows.append({"rep": rep, "measure": measure, "reference": ref, "subset": subset, "pearson": p, "spearman": s, "n": n})
            if dataset == "uscg":
                for half, mask in halves.items():
                    per = [corr(values[idx], y[idx])[1] for idx in cog_groups if mask[idx].all()]
                    rows.append(_per_cog_row(rep, measure, ref, f"per_cog_mean_{half}", per))
        if dataset == "uscg":
            task, base = "same_cog", np.ones(len(pairs), dtype=bool)
            positive = subsets["same_cog"]
        else:
            tm = refs["tm"].to_numpy()
            task, positive = "tm>0.5_vs_background", tm > 0.5
            base = positive | (pairs["origin"] == "background").to_numpy()
        aucs.append({"rep": rep, "measure": measure, "task": task, "auc": auc(values[base], positive[base])})
        for half, mask in halves.items():
            keep = base & mask
            aucs.append({"rep": rep, "measure": measure, "task": f"{task}_{half}", "auc": auc(values[keep], positive[keep])})
    return rows, aucs


def _per_cog_row(rep: str, measure: str, ref: str, subset: str, per: list) -> dict:
    return {"rep": rep, "measure": measure, "reference": ref, "subset": subset, "pearson": np.nan,
            "spearman": float(np.nanmean(per)) if per else np.nan, "n": len(per)}
