"""Paths, representations, benchmark log and small helpers shared by every module.

Layout of the data root (default <repo>/data, or PROTCOMP_DATA, or --data):

  <dataset>/proteins.tsv           one row per protein, in the fixed order of every array (provided)
  <dataset>/pairs.parquet          pair list with reference measures (species4, uscg; provided)
  <dataset>/splits.json            tuning / held-out halves (provided): SCOPe40 folds, USCG COGs,
                                   four-proteome proteins
  <dataset>/embeddings/<store>/    residue embeddings (see store.py)
  <dataset>/scores/all/<rep>/      SCOPe40 compact scores, one .npz per measure (scope.py)
  <dataset>/pair_measures/<rep>/   measures on the pair list, one parquet per family
  <dataset>/baselines/             SCOPe40 hit lists of the search tools (scripts/scope40_tools.sh)
  <dataset>/results/               result tables (CSV)
  results/                         selection tables (python -m protcomp select)
  logs/bench.tsv, resources.tsv    time and memory of every step (run.sh, monitor.py)
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("scope40", "species4", "uscg")

# Truncation before the model (residues): context of ESM-2 (1024 tokens), ESM C (2048);
# none for ProtT5, whose official embedder never truncates.
TRUNCATE = {"esm2": 1022, "esmc": 2046, "prott5": 0}
ESMC_BLOCKS = 36
BLOCKS = {"esmc": ESMC_BLOCKS, "esm2": 33, "prott5": 24}
# First layer of the sweeps: layer 0 (token embeddings, before the first block, without
# context) only for ProtT5, which has no BOS token: column 0 is the first residue.
FIRST_LAYER = {"esmc": 1, "esm2": 1, "prott5": 0}
POOLINGS = ("mean", "max", "bos")


def data_root(value: str | Path | None = None) -> Path:
    return Path(value or os.environ.get("PROTCOMP_DATA") or ROOT / "data").resolve()


def dataset_dir(name: str, data: str | Path | None = None) -> Path:
    if name not in DATASETS:
        raise SystemExit(f"[ERROR] unknown dataset {name!r} (known: {', '.join(DATASETS)})")
    return data_root(data) / name


# --------------------------------------------------------------------------- representations

@dataclass(frozen=True)
class Rep:
    """One embedding representation.

    key      name used in file names and tables:
             - <model>_l<N>: hidden states after block N of the model (ESM-2: 33 blocks,
               ProtT5 encoder: 24, ESM C: 36) passed through the final normalisation of the
               model; for the last block, the usual output (esm2_l33, prott5_l24, esmc_l36);
             - <model>_l<N>_raw: the same hidden states without the final normalisation;
             - esm2, prott5: last hidden state stored directly (equal to esm2_l33 and
               prott5_l24 up to the float16 storage; not used by the benchmark);
    family   esm2, prott5 or esmc (model to run)
    layer    block of the model, None for the last hidden state (esm2, prott5)
    norm     True if the final normalisation of the model is applied when reading
    store    directory of the stored embeddings (both variants of a layer share one store)
    """
    key: str
    family: str
    layer: int | None
    norm: bool
    store: str

    @property
    def label(self) -> str:
        if self.family == "esmc":
            name = "ESM C" if self.layer == ESMC_BLOCKS else f"ESM C c{self.layer}"
        else:
            name = "ESM-2" if self.family == "esm2" else "ProtT5"
            if self.layer is None:
                return name
            name = f"{name} c{self.layer}"
        return name if self.norm else f"{name} (raw)"


_REP = re.compile(r"^(esmc|esm2|prott5)(?:_l(\d+))?(_raw)?$")


def parse_rep(key: str) -> Rep:
    key = key.strip()
    if key in ("esm2", "prott5"):
        return Rep(key, key, None, False, key)
    match = _REP.match(key)
    if not match or (match.group(1) != "esmc" and match.group(2) is None):
        raise SystemExit(f"[ERROR] unknown representation {key!r} (esm2, prott5, esmc, <model>_l<N>, <model>_l<N>_raw)")
    family = match.group(1)
    layer = int(match.group(2) or BLOCKS[family])
    if not FIRST_LAYER[family] <= layer <= BLOCKS[family]:
        raise SystemExit(f"[ERROR] {family}: layers {FIRST_LAYER[family]} to {BLOCKS[family]}, layer {layer} requested")
    raw = bool(match.group(3))
    store = f"{family}_l{layer}"
    return Rep(store + ("_raw" if raw else ""), family, layer, not raw, store)


def layer_key(family: str, layer: int, variant: str = "norm") -> str:
    return f"{family}_l{layer}" + ("" if variant == "norm" else "_raw")


def parse_reps(value: str) -> list[Rep]:
    return [parse_rep(v) for v in value.replace(" ", ",").split(",") if v.strip()]


def parse_layers(value: str) -> list[int]:
    """'20-36:2' -> 20, 22, ..., 36; '30,32' -> 30, 32."""
    layers: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            span, _, step = part.partition(":")
            lo, hi = (int(x) for x in span.split("-"))
            layers.extend(range(lo, hi + 1, int(step or 1)))
        else:
            layers.append(int(part))
    return sorted(set(layers))


# --------------------------------------------------------------------------- helpers

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class StopFlag:
    """Set by SIGTERM (e.g. a Slurm time limit, --signal=B:TERM@300): long loops check it,
    save their progress and exit with 143, so that the same command resumes the work."""

    def __init__(self) -> None:
        self.signum = 0
        signal.signal(signal.SIGTERM, self._set)

    def _set(self, signum, _frame) -> None:
        self.signum = signum

    def __bool__(self) -> bool:
        return bool(self.signum)


class Bench:
    """Benchmark line of one step: wall time, work units per second, peak GPU memory and (in
    `note`) peak resident memory, appended to <data>/logs/bench.tsv."""

    COLUMNS = ("step", "dataset", "rep", "units", "unit", "seconds", "per_second", "peak_gpu_gb", "device", "threads", "host", "job_id", "ended_at", "note")

    def __init__(self, data: Path, step: str, dataset: str = "", rep: str = "", unit: str = "items", device: str = "cpu", threads: int = 0):
        self.path = Path(data) / "logs" / "bench.tsv"
        self.step, self.dataset, self.rep, self.unit, self.device, self.threads = step, dataset, rep, unit, device, threads
        self.start = time.time()
        self.units = 0
        if device.startswith("cuda"):
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

    def add(self, n: int) -> None:
        self.units += n

    def rate(self) -> float:
        return self.units / max(time.time() - self.start, 1e-9)

    def close(self, note: str = "") -> None:
        seconds = time.time() - self.start
        peak = 0.0
        if self.device.startswith("cuda"):
            import torch
            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_allocated() / 2 ** 30
        # Peak resident memory of the process (Linux: kilobytes).
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        note = f"{note};peak_rss_gb={rss:.2f}" if note else f"peak_rss_gb={rss:.2f}"
        if os.environ.get("PROTCOMP_STEP_ID"):  # join key with logs/resources.tsv (monitor.py)
            note += f";step_id={os.environ['PROTCOMP_STEP_ID']}"
        row = (self.step, self.dataset, self.rep, self.units, self.unit, f"{seconds:.1f}", f"{self.units / max(seconds, 1e-9):.1f}", f"{peak:.2f}",
               self.device, self.threads, socket.gethostname(), os.environ.get("SLURM_JOB_ID", ""), time.strftime("%Y-%m-%dT%H:%M:%S"), note)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with self.path.open("a", encoding="utf-8") as handle:
            if new:
                handle.write("\t".join(self.COLUMNS) + "\n")
            handle.write("\t".join(str(v) for v in row) + "\n")
        print(f"[BENCH] {self.step} {self.dataset} {self.rep}: {self.units} {self.unit} in {seconds:.0f} s ({self.units / max(seconds, 1e-9):.1f}/s), peak GPU {peak:.2f} GB", flush=True)


def torch_device(name: str):
    import torch
    return torch.device(name if name.startswith("cuda") and torch.cuda.is_available() else "cpu")


def default_threads() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("THREADS") or os.cpu_count() or 1)
