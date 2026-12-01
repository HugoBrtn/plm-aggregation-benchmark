"""Measures on the explicit pair list of a data set (species4, uscg).

Output: <dataset>/pair_measures/<rep>/<family>.parquet, one row per pair in the order of
pairs.parquet, one column per measure, plus pairs_sha1 in the file metadata.

Pairs are grouped by query: one call per query covers all its targets (one GPU pass per
length batch for DTW, one vectorised call for the other levels).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .common import Bench, StopFlag, parse_rep, torch_device
from .datasets import Dataset
from .measures import engine as E
from .measures.classic import build
from .store import EmbeddingStore


def pair_indices(ds: Dataset) -> tuple[np.ndarray, np.ndarray, str]:
    pairs = ds.pairs(["query", "target"])
    index = ds.index()
    q = pairs["query"].map(index)
    t = pairs["target"].map(index)
    if q.isna().any() or t.isna().any():
        raise SystemExit(f"[ERROR] {int(q.isna().sum() + t.isna().sum())} pair members are absent from {ds.proteins_path}")
    digest = hashlib.sha1(pd.util.hash_pandas_object(pairs, index=False).to_numpy().tobytes()).hexdigest()
    return q.to_numpy(np.int64), t.to_numpy(np.int64), digest


def groups(q: np.ndarray):
    order = np.argsort(q, kind="stable")
    bounds = np.flatnonzero(np.diff(q[order])) + 1
    return np.split(order, bounds)


def blocks(gs: list[np.ndarray], max_pairs: int):
    """Consecutive query groups, about max_pairs pairs per block."""
    block, size = [], 0
    for rows in gs:
        block.append(rows)
        size += len(rows)
        if size >= max_pairs:
            yield block
            block, size = [], 0
    if block:
        yield block


def write(path, columns: dict[str, np.ndarray], digest: str, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    table = table.replace_schema_metadata({b"pairs_sha1": digest.encode(), **{k.encode(): str(v).encode() for k, v in meta.items()}})
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def classic(dataset: str, data, rep_key: str, families: list[str], device: str, workers: int) -> int:
    """Levels 1 to 3 (measures/classic.py): pair_measures/<rep>/{cos,kmeans,swe}.parquet."""
    ds = Dataset(dataset, data)
    rep = parse_rep(rep_key)
    store = EmbeddingStore(ds.dir, rep).require()
    q, t, digest = pair_indices(ds)
    for family in families:
        bench = Bench(ds.dir.parent, f"pairs_{family}", dataset, rep.key, "pairs", device, workers)
        measure = build(family, store, device=device, workers=workers)
        out = {name: np.full(len(q), np.nan, dtype=np.float32) for name in measure.names}
        for rows in groups(q):
            values = measure.values(int(q[rows[0]]), t[rows])
            for name, v in values.items():
                out[name][rows] = v
            bench.add(len(rows))
        write(ds.dir / "pair_measures" / rep.key / f"{family}.parquet", out, digest, {"rep": rep.key, "family": family})
        bench.close()
    return 0


def dtw(dataset: str, data, rep_key: str, device_name: str, threads: int, budget: int, max_batch: int, block_pairs: int = 100_000) -> int:
    """Level 4 (measures/dtw.py, euclidean and cosine): pair_measures/<rep>/dtw.parquet,
    columns dtw_<sim>_total and dtw_<sim>_path (the DTW score is symmetric, so the canonical
    order of the pairs does not matter)."""
    from .measures import dtw as D
    ds = Dataset(dataset, data)
    rep = parse_rep(rep_key)
    store = EmbeddingStore(ds.dir, rep).require()
    q, t, digest = pair_indices(ds)
    device = torch_device(device_name)
    E.setup_torch(threads)
    emb = D.load(store, device)
    runner = D.runner(emb, device, threads, budget, max_batch)
    out = {name: np.full(len(q), np.nan, dtype=np.float32) for name in D.measure_names()}
    stop = StopFlag()
    bench = Bench(ds.dir.parent, "pairs_dtw", dataset, rep.key, "pairs", str(device), threads)
    import torch
    with torch.inference_mode():
        for block in blocks(groups(q), block_pairs):
            if stop:
                print("[WARN] SIGTERM: stopped, nothing written (rerun the step)", flush=True)
                return 143
            for rows, res in zip(block, runner.run_many([(int(q[rows[0]]), t[rows]) for rows in block])):
                for name, v in D.values(res).items():
                    out[name][rows] = v
                bench.add(len(rows))
            print(f"[INFO] {dataset} DTW {rep.key}: {bench.units}/{len(q)} pairs, {bench.rate():.0f} pairs/s", flush=True)
    runner.close()
    write(ds.dir / "pair_measures" / rep.key / "dtw.parquet", out, digest, {"rep": rep.key, "family": "dtw", "sims": list(D.SIMS)})
    bench.close()
    return 0
