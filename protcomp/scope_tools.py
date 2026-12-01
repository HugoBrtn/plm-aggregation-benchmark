"""SCOPe40 hit lists of DALI and TM-align from the published all-against-all results of the
Foldseek study (van Kempen et al., 2024), also used by the LoL-align article (Reifenrath et
al., 2026): scop.benchmark.result.tar.gz of https://wwwuser.gwdguser.de/~compbiol/lolalign/
(dali.txt: DaliLite v5 Z-score; TMalign.txt: TM-score normalised by the query; columns
query, target, score, names possibly ending with .pdb).

Each tool is written as <data>/scope40/baselines/<tool>.m8, in the layout of the other hit
lists (12 tab-separated columns: query, target, zeros, score in columns 10 and 11), sorted by
query then by decreasing score, the self hit removed and at most --max-hits targets per query
(default 2,000; the first false positive comes much earlier).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import Dataset

PUBLISHED_URL = "https://wwwuser.gwdguser.de/~compbiol/lolalign/scop.benchmark.result.tar.gz"
PUBLISHED_FILES = {"dali": "dali.txt", "tmalign": "TMalign.txt"}


def _domain(name: str) -> str:
    """Domain identifier from a file name (path, .pdb, :chain)."""
    name = name.rsplit("/", 1)[-1].split(":", 1)[0]
    return re.sub(r"\.(pdb|ent|cif)(\.gz)?$", "", name)


def _read_published(path: Path, queries: set) -> pd.DataFrame:
    """Whitespace table query, target, score (further columns ignored), read by chunks."""
    frames = []
    for chunk in pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2], names=["query", "target", "score"],
                             dtype={"query": str, "target": str, "score": np.float64}, chunksize=5_000_000, engine="c"):
        chunk["query"] = chunk["query"].map(_domain)
        chunk = chunk[chunk["query"].isin(queries)]
        chunk["target"] = chunk["target"].map(_domain)
        frames.append(chunk)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["query", "target", "score"])


def _write_m8(hits: pd.DataFrame, known: set, path: Path, max_hits: int) -> int:
    hits = hits[(hits["query"] != hits["target"]) & hits["target"].isin(known)].dropna(subset=["score"])
    hits = hits.sort_values(["query", "score"], ascending=[True, False], kind="stable")
    if max_hits > 0:
        hits = hits[hits.groupby("query", sort=False).cumcount() < max_hits]
    out = pd.DataFrame({"query": hits["query"], "target": hits["target"]})
    for k in range(2, 10):
        out[f"c{k}"] = 0
    out["score"] = hits["score"].to_numpy()
    out["score2"] = out["score"]
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".m8.part")
    out.to_csv(part, sep="\t", header=False, index=False, float_format="%.6g")
    part.replace(path)
    return len(out)


def import_published(data, source: Path, tools: list[str], max_hits: int = 2000) -> int:
    """source: the directory where scop.benchmark.result.tar.gz was extracted (it holds
    dali.txt and TMalign.txt, possibly in a subdirectory)."""
    ds = Dataset("scope40", data)
    domains = ds.proteins()
    known = set(domains["id"])
    queries = set(domains.loc[domains["is_query"], "id"])
    for tool in tools:
        if tool not in PUBLISHED_FILES:
            raise SystemExit(f"[ERROR] unknown tool {tool!r} ({', '.join(PUBLISHED_FILES)})")
        found = sorted(Path(source).rglob(PUBLISHED_FILES[tool]))
        if not found:
            raise SystemExit(f"[ERROR] {PUBLISHED_FILES[tool]} not found under {source} (download {PUBLISHED_URL})")
        hits = _read_published(found[0], queries)
        n = _write_m8(hits, known, ds.dir / "baselines" / f"{tool}.m8", max_hits)
        print(f"[INFO] {tool}: {n} hits for {hits['query'].nunique()} queries -> {ds.dir / 'baselines' / f'{tool}.m8'}", flush=True)
    return 0
