"""SCOPe40: scores of the four levels and evaluation.

Scores are written per representation: <scope40>/scores/all/<rep>/<measure>.npz (compact
form, scope.ScoreStore), every query against every domain.

- classic: pooled vectors, K-means and SWE (levels 1 to 3);
- dtw: DTW (level 4), sharded over the query rows (`--shard i/n`, one GPU job per shard)
  and resumable; `scope-dtw-merge` gathers the shards once all are done;
- evaluate_reps: sensitivity up to the first false positive at three levels and
  precision-recall, over all queries and separately over the queries of the tuning and
  held-out folds; one results/layers/<rep>/ per representation;
- evaluate_tools: the same for the hit lists of the search tools (baselines/<tool>.m8).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import Bench, StopFlag, parse_rep, read_json, torch_device, write_json
from .datasets import Dataset
from .measures import engine as E
from .measures.classic import build
from .scope import LEVELS, ScopeView, ScoreStore, Truth, evaluate_scores, first_fp_sensitivity, load_scores, pr_curve
from .store import EmbeddingStore

# Hit lists of the search tools (scripts/scope40_tools.sh): name -> (label, score column of
# the .m8 file, higher is better). MMseqs2 and Foldseek rank by E-value.
BASELINES = {
    "mmseqs2": ("MMseqs2", 10, False),
    "foldseek": ("Foldseek (3Di+AA)", 10, False),
    "foldseek_tmalign": ("Foldseek, TM-align mode (exhaustive)", 10, True),
    "lolalign_single": ("LoL-align, single-domain mode (exhaustive)", 10, True),
    "tmalign": ("TM-align (published results, TM-score normalised by the query)", 10, True),
    "dali": ("DALI (published results, Z-score)", 10, True),
}
PART = "all"
CURVE_POINTS = 400


def scores_dir(ds: Dataset, rep: str) -> Path:
    return ds.dir / "scores" / PART / rep


def classic(data, rep_key: str, families: list[str], device: str, workers: int) -> int:
    ds = Dataset("scope40", data)
    rep = parse_rep(rep_key)
    store = EmbeddingStore(ds.dir, rep).require()
    view = ScopeView(ds.proteins(), ds.splits(), PART)
    out_dir = scores_dir(ds, rep.key)
    truth = view.truth
    for family in families:
        done_json = out_dir / f"{family}.json"
        if done_json.exists() and read_json(done_json).get("domains") == len(view.ids):
            # Written after every .npz of the family (atomic saves): the family is complete.
            print(f"[INFO] {rep.key} {family}: already computed in {out_dir}, skipped (remove {done_json.name} to recompute)", flush=True)
            continue
        bench = Bench(ds.dir.parent, f"scope_{family}", "scope40", rep.key, "rows", device, workers)
        measure = build(family, store, device=device, workers=workers)
        stores = {name: ScoreStore(truth, measure.higher[name]) for name in measure.names}
        local = np.arange(len(view.ids))
        for r, q in enumerate(truth.queries):
            values = measure.values(int(q), local)
            for name, row in values.items():
                row = row.astype(np.float32, copy=True)
                row[q] = np.nan
                stores[name].put(r, row)
            bench.add(1)
        for name, s in stores.items():
            s.save(out_dir / f"{name}.npz")
        write_json(out_dir / f"{family}.json", {"rep": rep.key, "part": PART, "queries": len(truth.queries), "domains": len(view.ids),
                                                **getattr(measure, "settings", {}), "kmeans_ambiguous": getattr(measure, "ambiguous", None)})
        bench.close()
        print(f"[INFO] {rep.key} {family}: {len(measure.names)} measures -> {out_dir}", flush=True)
    return 0


def dtw(data, rep_key: str, shard: str, device_name: str, threads: int, budget: int, max_batch: int, block: int = 32) -> int:
    """DTW (measures/dtw.py, euclidean and cosine) of a stored representation: measures
    dtw_<sim>_{total,path} under scores/all/<rep>/. Sharded and resumable (work directories
    dtw_work_<i>of<n>); with one shard the scores are saved at the end, otherwise run
    `scope-dtw-merge` once every shard is done."""
    from .measures import dtw as D
    ds = Dataset("scope40", data)
    rep = parse_rep(rep_key)
    store = EmbeddingStore(ds.dir, rep).require()
    view = ScopeView(ds.proteins(), ds.splits(), PART)
    truth = view.truth
    index, count = (int(x) for x in shard.split("/"))
    rows = np.arange(len(truth.queries))
    mine = rows[rows % count == index]
    out_dir = scores_dir(ds, rep.key)
    work = out_dir / f"dtw_work_{index}of{count}"
    if not work.exists() and (out_dir / "dtw.json").exists() and all((out_dir / f"{name}.npz").exists() for name in D.measure_names()):
        print(f"[INFO] {rep.key}: DTW already merged in {out_dir}, skipped (remove dtw.json to recompute)", flush=True)
        return 0
    run_params = {"method": "dtw", "rep": rep.key, "part": PART, "queries": int(len(truth.queries)), "shard": shard, "sims": list(D.SIMS)}
    if (work / "params.json").exists() and read_json(work / "params.json") != run_params:
        raise SystemExit(f"[ERROR] {work} holds another run ({read_json(work / 'params.json')}): remove it first")
    write_json(work / "params.json", run_params)
    names = D.measure_names()
    stores = {name: ScoreStore.open_rows(truth, True, work, name) for name in names}
    done = np.asarray(stores[names[0]].a["done"]).copy()
    todo = [r for r in mine if not done[r]]
    device = torch_device(device_name)
    E.setup_torch(threads)
    stop = StopFlag()
    if todo:
        emb = D.load(store, device, view.ids)
        runner = D.runner(emb, device, threads, budget, max_batch)
        bench = Bench(ds.dir.parent, "scope_dtw", "scope40", rep.key, "pairs", str(device), threads)
        n = len(view.ids)
        print(f"[INFO] DTW {rep.key} shard {shard}: {len(todo)}/{len(mine)} rows to do, {n} domains", flush=True)
        import torch
        with torch.inference_mode():
            for b0 in range(0, len(todo), block):
                if stop:
                    break
                rows_b = todo[b0:b0 + block]
                items = [(int(truth.queries[r]), np.delete(np.arange(n, dtype=np.int64), int(truth.queries[r]))) for r in rows_b]
                for r, (q, targets), res in zip(rows_b, items, runner.run_many(items)):
                    for name, v in D.values(res).items():
                        row = np.full(n, np.nan)
                        row[targets] = v
                        stores[name].put(r, row)
                    bench.add(len(targets))
                for s in stores.values():
                    s.flush()
                print(f"[INFO] DTW {rep.key}: {b0 + len(rows_b)}/{len(todo)} rows, {bench.rate():.0f} pairs/s", flush=True)
        for s in stores.values():
            s.flush()
        runner.close()
        bench.close(note=f"shard={shard},sims={len(D.SIMS)}")
    if stop:
        print("[WARN] SIGTERM: progress saved, rerun the same command to resume", flush=True)
        return 143
    if count == 1:
        return merge_shards(data, rep_key)
    return 0


def merge_shards(data, rep_key: str, work_prefix: str = "dtw") -> int:
    """Gathers the shards <work_prefix>_work_* of a representation into one .npz per measure."""
    ds = Dataset("scope40", data)
    key = parse_rep(rep_key).key
    view = ScopeView(ds.proteins(), ds.splits(), PART)
    out_dir = scores_dir(ds, key)
    works = sorted(out_dir.glob(f"{work_prefix}_work_*"))
    if not works:
        raise SystemExit(f"[ERROR] no {work_prefix} work directory in {out_dir}")
    names = sorted({p.name.split(".")[0] for w in works for p in w.glob("*.done.npy")})
    for name in names:
        merged = ScoreStore(view.truth, True)
        for w in works:
            part_store = ScoreStore.open_rows(view.truth, True, w, name)
            rows = np.flatnonzero(np.asarray(part_store.a["done"]))
            for k in merged.a:
                merged.a[k][rows] = np.asarray(part_store.a[k])[rows]
        merged.save(out_dir / f"{name}.npz")
    write_json(out_dir / f"{work_prefix}.json", {"shards": [read_json(w / "params.json") for w in works]})
    for w in works:
        for p in w.iterdir():
            p.unlink()
        w.rmdir()
    print(f"[INFO] {key}: {len(names)} {work_prefix} measures merged into {out_dir}", flush=True)
    return 0


# --------------------------------------------------------------------------- evaluation

def read_hits(path: Path, truth: Truth) -> pd.DataFrame:
    hits = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 10, 11], names=["query", "target", "col10", "col11"], dtype={"query": str, "target": str})
    hits["q"] = hits["query"].map(truth.index)
    hits["t"] = hits["target"].map(truth.index)
    return hits


def evaluate_hits(truth: Truth, hits: pd.DataFrame, score_col: int, higher: bool, points: int = 0) -> tuple[np.ndarray, dict]:
    """Hits in the order of the tool (sensitivity up to the first false positive); a target
    absent from the domain table ends the list of its query."""
    sens = np.zeros((len(truth.queries), 3))
    row_of = {int(q): r for r, q in enumerate(truth.queries)}
    hits = hits[hits["q"].isin(row_of)]
    for q, group in hits.groupby("q", sort=False):
        ranked = group["t"].fillna(-1).astype(np.int64).to_numpy()
        if (ranked < 0).any():
            ranked = ranked[: np.flatnonzero(ranked < 0)[0]]
        sens[row_of[int(q)]] = first_fp_sensitivity(truth, int(q), ranked)
    known = hits.dropna(subset=["t"])
    return sens, pr_curve(truth, known["q"].to_numpy(np.int64), known["t"].to_numpy(np.int64), known[f"col{score_col}"].to_numpy(np.float64), higher, points)


def _heldout(ds: Dataset, view: ScopeView) -> np.ndarray:
    """True for the queries of the held-out folds."""
    tuning = set(ds.splits()["tuning_folds"])
    return ~view.domains["fold"].iloc[view.truth.queries].isin(tuning).to_numpy()


def _outputs(method: str, rep: str, measure: str, label: str, sens: np.ndarray, pr: dict, heldout: np.ndarray, names: np.ndarray):
    """Summary row, per-query table and precision-recall curves of one measure or tool."""
    row = {"method": method, "rep": rep, "family": measure.split("_")[0] if method == "embedding" else "tool", "measure": measure, "label": label,
           **{f"sens_{lv}": float(sens[:, k].mean()) for k, lv in enumerate(LEVELS)},
           **{k: v for k, v in pr.items() if not k.startswith("curve_")}, "queries": len(sens)}
    for k, lv in enumerate(LEVELS):
        row[f"sens_{lv}_heldout"] = float(sens[heldout, k].mean())
        row[f"sens_{lv}_tuning"] = float(sens[~heldout, k].mean())
    key = f"{rep}:{measure}" if method == "embedding" else measure
    per_query = pd.DataFrame({"method": key, "query": names, **{f"sens_{lv}": sens[:, k] for k, lv in enumerate(LEVELS)}})
    curves = [pd.DataFrame({"rep": rep, "measure": measure, "level": lv, "recall": pr[f"curve_{lv}"][:, 0].astype(np.float32),
                            "precision": pr[f"curve_{lv}"][:, 1].astype(np.float32)}) for lv in LEVELS if f"curve_{lv}" in pr]
    return row, per_query, curves


def _write(out: Path, rows: list, per_query: list, curves: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(per_query, ignore_index=True).to_parquet(out / "per_query.parquet", index=False)
    if curves:
        pd.concat(curves, ignore_index=True).to_parquet(out / "pr_curves.parquet", index=False)
    # summary.csv last: its presence marks the results as complete (protcomp/plan.py)
    tmp = out / "summary.csv.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(out / "summary.csv")


def evaluate_tools(data) -> int:
    """Search tools of BASELINES whose hit list is in baselines/: results/tools/ (summary.csv,
    per_query.parquet, pr_curves.parquet)."""
    ds = Dataset("scope40", data)
    view = ScopeView(ds.proteins(), ds.splits(), PART)
    truth, heldout = view.truth, _heldout(ds, view)
    names = view.domains["id"].to_numpy()[truth.queries]
    rows, per_query, curves = [], [], []
    for name, (label, col, higher) in BASELINES.items():
        path = ds.dir / "baselines" / f"{name}.m8"
        if not path.exists():
            print(f"[WARN] {path} missing: {name} not evaluated (scripts/scope40_tools.sh)", flush=True)
            continue
        sens, pr = evaluate_hits(truth, read_hits(path, truth), col, higher, CURVE_POINTS)
        row, pq_, cv = _outputs("tool", name, name, label, sens, pr, heldout, names)
        rows.append(row)
        per_query.append(pq_)
        curves += cv
    if not rows:
        raise SystemExit(f"[ERROR] no hit list in {ds.dir / 'baselines'}")
    _write(ds.dir / "results" / "tools", rows, per_query, curves)
    print(f"[INFO] {len(rows)} tools evaluated -> {ds.dir / 'results' / 'tools' / 'summary.csv'}", flush=True)
    return 0


# Score files of the sweep: the alignment-free families and DTW.
SWEEP_PREFIXES = ("cos_", "kmeans_", "swefull_", "dtw_")
SWEEP_DONE = ("cos.json", "kmeans.json", "swe.json", "dtw.json")


def evaluate_reps(data, reps: list[str], out_name: str = "layers", remove: bool = False) -> int:
    """For each representation, the measures of scores/all/<rep>/ are evaluated and written in
    results/<out_name>/<rep>/ (summary.csv, per_query.parquet, pr_curves.parquet). With
    remove=True, these .npz are deleted once the results are written (the <family>.json stay,
    so that scope-classic does not recompute them); a representation whose four families are
    not all complete is left untouched and reported (exit code 1)."""
    ds = Dataset("scope40", data)
    view = ScopeView(ds.proteins(), ds.splits(), PART)
    truth, heldout = view.truth, _heldout(ds, view)
    names = view.domains["id"].to_numpy()[truth.queries]
    missing = []
    for rep_key in reps:
        rep = parse_rep(rep_key)
        src = scores_dir(ds, rep.key)
        files = sorted(p for p in src.glob("*.npz") if p.name.startswith(SWEEP_PREFIXES) and not p.name.endswith(".tmp.npz"))
        if not all((src / j).exists() for j in SWEEP_DONE) or any(src.glob("dtw_work_*")) or not files:
            print(f"[WARN] {rep.key}: scores incomplete in {src} (need {', '.join(SWEEP_DONE)} and their .npz); skipped", flush=True)
            missing.append(rep.key)
            continue
        rows, per_query, curves = [], [], []
        for path in files:
            scores = load_scores(path)
            sens, pr = evaluate_scores(truth, scores, points=CURVE_POINTS)
            row, pq_, cv = _outputs("embedding", rep.key, path.stem, f"{rep.label} · {path.stem}", sens, pr, heldout, names)
            row["len_rho"] = float(np.nanmean(scores["len_rho"]))
            rows.append(row)
            per_query.append(pq_)
            curves += cv
        _write(ds.dir / "results" / out_name / rep.key, rows, per_query, curves)
        if remove:
            for path in files:
                path.unlink()
        print(f"[INFO] {rep.key}: {len(rows)} measures -> {ds.dir / 'results' / out_name / rep.key}" + (f", {len(files)} score files removed" if remove else ""),
              flush=True)
    return 1 if missing else 0
