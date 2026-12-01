"""The three data sets. Their input files are provided in data/ (see the README):

- scope40: the 11,211 SCOPe40 domains of the Foldseek and LoL-align benchmark (SCOPe 2.01,
  40 % identity), sequences read from the structures; columns id, file_name, sccs, family,
  superfamily, fold, is_query (the 3,566 queries), sequence, length. splits.json: 46 tuning
  folds, the other folds are held out.
- uscg: 2,399 proteins of the 120 bacterial single-copy marker genes (COGs) in 23 reference
  proteomes; columns id, sequence, genome, cog, phylum, length. pairs.parquet: all
  2,876,401 pairs, with the MMseqs2, Foldseek and LoL-align results. splits.json: 60 tuning
  and 60 held-out COGs.
- species4: 7,478 proteins of E. coli K-12, B. subtilis 168, M. jannaschii and S. cerevisiae
  (AlphaFold mean pLDDT > 90); columns id, species, sequence, length. pairs.parquet: the
  913,505 pairs aligned by MMseqs2 or Foldseek (origin "hit") and 1,000,000 random pairs
  without a hit (origin "background"), with the MMseqs2, Foldseek and LoL-align results.
  splits.json: tuning and held-out proteins, drawn within each species.

Every data set has a protein table, proteins.tsv, in a fixed order shared by every array
(embeddings, scores). Pairs are canonical: query < target.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import TRUNCATE, dataset_dir


class Dataset:
    def __init__(self, name: str, data: str | Path | None = None):
        self.name = name
        self.dir = dataset_dir(name, data)
        self._proteins: pd.DataFrame | None = None

    @property
    def proteins_path(self) -> Path:
        return self.dir / "proteins.tsv"

    @property
    def pairs_path(self) -> Path:
        return self.dir / "pairs.parquet"

    def proteins(self) -> pd.DataFrame:
        if self._proteins is None:
            if not self.proteins_path.exists():
                raise SystemExit(f"[ERROR] {self.proteins_path} missing (input files are in data/ of the repository)")
            df = pd.read_csv(self.proteins_path, sep="\t", dtype={"id": str, "sequence": str, "file_name": str, "sccs": str}, keep_default_na=False)
            if "is_query" in df:
                df["is_query"] = df["is_query"].astype(str).str.lower().isin(["true", "1"])
            self._proteins = df
        return self._proteins

    def lengths(self, family: str) -> np.ndarray:
        """Number of residue embeddings per protein for a model family (truncated lengths)."""
        lengths = self.proteins()["length"].to_numpy(np.int64)
        limit = TRUNCATE[family]
        return np.minimum(lengths, limit) if limit > 0 else lengths

    def index(self) -> dict[str, int]:
        return {p: i for i, p in enumerate(self.proteins()["id"])}

    def pairs(self, columns: list[str] | None = None) -> pd.DataFrame:
        if not self.pairs_path.exists():
            raise SystemExit(f"[ERROR] {self.pairs_path} missing (input files are in data/ of the repository)")
        return pd.read_parquet(self.pairs_path, columns=columns)

    def splits(self) -> dict:
        path = self.dir / "splits.json"
        if not path.exists():
            raise SystemExit(f"[ERROR] {path} missing (tuning / held-out split)")
        return json.loads(path.read_text(encoding="utf-8"))
