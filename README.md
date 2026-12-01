# PLM aggregation benchmark

Code of the article *To pool or not to pool: from average pooling to order-aware alignment
of protein language model embeddings* (Breton, Szafranski, Gautreau, Ambroise).

Protein language models give one embedding per residue. To compare two proteins, these
embeddings must be aggregated. This repository compares four levels of aggregation, each
keeping more of the residue embeddings than the one before:

| Level | Representation of a protein | Comparison |
|---|---|---|
| 1. Pooling | one vector: average, max or first token, raw or after a PCA to 100 dimensions | cosine |
| 2. K-means | 3 centroids weighted by their cluster sizes | optimal matching, weighted Euclidean distance or cosine |
| 3. SWE | frozen sliced-Wasserstein embedding: 16 quantiles on 64 principal axes | four distances between descriptors |
| 4. DTW | the ordered sequence of residue embeddings | dynamic time warping, Euclidean or cosine similarity, total score or score per step |

No component is trained. Each level is computed at **every layer** of three models:

- ESM-2 650M (layers 1 to 33);
- ProtT5-XL (encoder, layers 0 to 24);
- ESM C 600M (layers 1 to 36).

Each layer is used with its normalised hidden states (final normalisation of the model
applied) and with its raw hidden states. The levels are evaluated on three data sets:

| Data set | Task | Criterion |
|---|---|---|
| Universal single-copy genes (USCG) | separate pairs of the same gene family (COG) from the other pairs | AUC |
| SCOPe40 | homology search, every query against 11,211 domains | sensitivity up to the first false positive (family, superfamily, fold) |
| Four proteomes | agreement with structural and sequence similarity | Spearman correlation with the Foldseek TM-score and the MMseqs2 identity |

Each data set is split into a tuning half and a held-out half. For each data set and
criterion, the variant of each level (and, for the best layer, the layer) is chosen on the
tuning half, and the value is reported on the held-out half.

![Overview of the four levels and of the evaluation](docs/figures/fig-overview.png)

*Overview (Figure 1 of the article). **A.** Each protein is embedded by a protein language
model; the residue embeddings can be read from any layer, not only the final one. They are
compared at four levels: one pooled vector, K-means centroids, a sliced-Wasserstein
descriptor of their distribution, or the ordered sequence aligned by dynamic time warping.
Only the last level keeps the order of the residues. **B.** The three evaluations.*

## Main results

- The final layer of the three models keeps little of the homology signal: read from an
  intermediate layer, average pooling gains 0.25 to 0.36 in mean sensitivity on SCOPe40.
- At the final layer, dynamic time warping is the best aggregation for the three models
  (0.14 to 0.48, against at most 0.23 for the other levels); with ProtT5 it comes close to
  Foldseek (0.48 against 0.51).
- At the best layer, dynamic time warping still ranks first (0.46 to 0.53, against 0.42 to
  0.48 for the best other level), with a smaller margin.
- Choosing the layer improves results as much as or more than changing the aggregation, at
  no extra cost once the layer is known, whereas dynamic time warping needs about 6,000 times
  more operations than pooled vectors.

![Every level at every layer](docs/figures/layer-sweep.png)

*Held-out value of each level at every layer (normalised hidden states). Open markers: layer
chosen on the tuning half. Horizontal lines: search tools.*

![Gains over average pooling at the final layer](docs/figures/gains.png)

*Gain over average pooling at the final layer (value under each model) when changing the
level only, the layer only, or both.*

## Contents

```
protcomp/            Python package, entry point: python -m protcomp <command>
  embed.py           residue embeddings at every layer (one pass of the model)
  measures/          levels 1-3 (classic.py) and DTW (dtw.py, engine.py)
  scope.py, scope_run.py, scope_tools.py   SCOPe40 scores and evaluation
  pairs.py, correlate.py                   pair lists (USCG, four proteomes)
  select.py          choice on the tuning halves, final tables
scripts/
  run_sweep.sh       the whole layer sweep on one machine
  scope40_tools.sh   MMseqs2, Foldseek and LoL-align on SCOPe40; DALI and TM-align (published)
slurm/               the same sweep as Slurm jobs
run.sh               runs one step and records its time and resources
tests/               DTW test and end-to-end test on a subset
data/                input files (below); results are written next to them
docs/figures/        figures of the article shown in this README
```

## Installation

You need Linux, conda, and an NVIDIA GPU for the embeddings and for DTW. A GPU with 16 GB of
memory or more is recommended (ProtT5). The other levels run on CPU.

```bash
git clone https://github.com/HugoBrtn/plm-aggregation-benchmark
cd plm-aggregation-benchmark
conda env create -f environment.yml
conda activate plmagg
```

If the PyTorch build installed by pip does not match your CUDA driver, install the right one
from https://pytorch.org first. The model weights are downloaded from Hugging Face the first
time each model is used:

- `facebook/esm2_t33_650M_UR50D`;
- `Rostlab/prot_t5_xl_half_uniref50-enc`;
- `esmc_600m` through the `esm` package.

Check the installation:

```bash
python tests/test_dtw.py          # DTW against a naive implementation (seconds)
bash tests/smoke_test.sh          # whole pipeline on a subset, ESM-2, two layers (about 10 min)
```

## Input data

The input files are in `data/`, so that the results do not depend on external services that
change over time. Each data set has:

- `proteins.tsv`: identifier, sequence, length and labels;
- `pairs.parquet` (pair lists only): pairs with the reference values;
- `splits.json`: the tuning / held-out halves.

| Data set | Proteins | Pairs | Source | Halves |
|---|---|---|---|---|
| `scope40` | 11,211 domains, 3,566 queries | every query against every domain | SCOPe 2.01 at 40 % identity, benchmark of Foldseek and LoL-align; sequences read from the structures | 46 of 92 folds |
| `uscg` | 2,399 proteins of 120 COGs, 23 UniProt reference proteomes, 22 phyla | all 2,876,401 pairs, 23,786 of the same COG | the 120 bacterial single-copy markers of Parks et al. (2017), COGs from Wang et al. (2022), proteins with exactly one copy per genome (eggNOG cross-references of UniProt) | 60 / 60 COGs |
| `species4` | 7,478 proteins of *E. coli* K-12, *B. subtilis* 168, *M. jannaschii*, *S. cerevisiae* (AlphaFold mean pLDDT > 90) | 913,505 pairs aligned by MMseqs2 or Foldseek, and 1,000,000 random pairs | UniProt and AlphaFold DB | proteins, within each species |

Columns of the pair lists:

- MMseqs2: `mmseqs2_pident`, `mmseqs2_qcov`, `mmseqs2_tcov`, `mmseqs2_evalue`;
- Foldseek, both directions: `foldseek_tm_*`, `foldseek_cov_*`;
- LoL-align: `lolalign_lolscore`, `lolalign_tm`.

References:

- structural reference: Foldseek TM-score, best direction in which both coverages exceed
  the threshold;
- sequence reference: MMseqs2 identity when both coverages exceed the threshold;
- coverage threshold: 0.2 for the four proteomes, 0.5 for the single-copy genes.

For SCOPe40, the structures and the published results of DALI and TM-align are downloaded
by `scripts/scope40_tools.sh`.

## Running the benchmark

Every command reads and writes under `data/` (or `$PROTCOMP_DATA`, or `--data DIR`). Steps
already done are skipped, so every script can be stopped and run again.

### 1. Layer sweep (embeddings and the four levels)

On one machine:

```bash
bash scripts/run_sweep.sh                                   # everything
DATASETS="uscg" MODELS="prott5" bash scripts/run_sweep.sh    # one data set and one model
```

On a Slurm cluster (one GPU job per data set, model and batch of four layers; edit the
`#SBATCH` lines of `slurm/sweep.sbatch` or pass options through `SBATCH_ARGS`):

```bash
DRY_RUN=1 bash slurm/submit_sweep.sh                         # show the jobs
SBATCH_ARGS="--account=myproject --partition=gpu" CONDA_ENV=plmagg bash slurm/submit_sweep.sh
```

For each batch of layers, the script:

1. runs the model once and stores the embeddings of the batch;
2. computes levels 1 to 3 (`scope-classic`, `pairs-classic`) and DTW (`scope-dtw`,
   `pairs-dtw`) for each representation;
3. evaluates them (`scope-evaluate`, `pairs-analyze`);
4. removes the embeddings, scores and pair measures (`KEEP_EMBEDDINGS=1` and
   `KEEP_MEASURES=1` keep them).

Representations are named `<model>_l<layer>` (normalised hidden states) and
`<model>_l<layer>_raw`. The final layer, as usually used, is `esm2_l33`, `prott5_l24` and
`esmc_l36`. There are 188 representations per data set.

Cost per representation on SCOPe40, measured on one NVIDIA L40S GPU and 16 to 32 CPU cores
(article, Table 3):

| Step | Time |
|---|---|
| Embeddings | 4 to 5 min per model, all layers |
| Levels 1 to 3 | 30 to 40 min on CPU |
| DTW | about 20 min on the GPU |

![Sensitivity against compute time on SCOPe40](docs/figures/scope-pareto.png)

*SCOPe40: mean sensitivity against compute time per representation (embeddings included),
at the final layer (filled) and at the best layer (open).*

Disk use: about 5 GB of embeddings per SCOPe40 layer, 6 GB per four-proteome layer and
2.3 GB per single-copy-gene layer, for the layers of one batch only.

### 2. Search tools on SCOPe40

```bash
bash scripts/scope40_tools.sh
```

The script runs MMseqs2, Foldseek, Foldseek in TM-align mode and LoL-align, with the
settings of the Foldseek benchmark. It imports the published all-against-all results of DALI
and TM-align, and evaluates all of them (`scope40/results/tools/`). On the pair lists, the
values of the tools are read from `pairs.parquet` by the next step.

### 3. Choice on the tuning halves

```bash
python -m protcomp select
```

The command writes three tables in `data/results/`:

- `sweep.csv`: one row per criterion, representation and measure, with the values on the
  tuning half, on the held-out half and on the whole data set;
- `selection.csv`: for each criterion, model and level, two choices made on the tuning half,
  with their held-out values:
  - `last`: the variant at the final layer;
  - `best`: the layer and the variant, among the normalised hidden states;
- `tools.csv`: the search tools on the same halves.

### Commands

| Command | Role |
|---|---|
| `embed <dataset> --family esm2\|prott5\|esmc --layers 1-33` | residue embeddings at the given layers |
| `scope-classic --rep R`, `scope-dtw --rep R [--shard i/n]`, `scope-dtw-merge --rep R` | SCOPe40 scores of one representation |
| `scope-evaluate --reps R1,R2 [--remove-scores]` | SCOPe40 results per representation |
| `scope-import-published --source DIR`, `scope-evaluate-tools` | SCOPe40 search tools |
| `pairs-classic <dataset> --rep R`, `pairs-dtw <dataset> --rep R` | measures on a pair list |
| `pairs-analyze <dataset> --reps R1,R2 [--remove-measures]` | correlations and AUC per representation |
| `select` | final tables |
| `make-split <dataset>` | draws a split (the splits of the article are provided) |

Run `python -m protcomp <command> -h` for the options. Each command can be wrapped by
`bash run.sh <command> ...`. The wrapper appends its time and resources to:

- `data/logs/steps.tsv`;
- `data/logs/bench.tsv`;
- `data/logs/resources.tsv` (wall and CPU time, peak memory, GPU memory and energy).

The scripts above use this wrapper.

## Where the results of the article come from

| Article | Files |
|---|---|
| Table 1 (single-copy genes, final layer) | `results/selection.csv` (`criterion` uscg, `choice` last), `results/sweep.csv` (DTW total score), `results/tools.csv` |
| Table 2 (SCOPe40, final and best layer) | `results/selection.csv` (`criterion` scope40), `results/tools.csv`; per level: `scope40/results/layers/<rep>/summary.csv` |
| Figure 2 (every layer) | `results/sweep.csv` (normalised states), `results/selection.csv` (open markers) |
| Figure 3 (precision-recall, ProtT5) | `scope40/results/layers/<rep>/pr_curves.parquet`, `scope40/results/tools/pr_curves.parquet` |
| Figure 4 (gains over average pooling at the final layer) | `results/selection.csv` |
| Table 3 and Figure 5 (cost) | `logs/resources.tsv`, `logs/bench.tsv` |
| Results on the four proteomes | `results/selection.csv` (`criterion` s4_tm, s4_id, s4_auc), `results/tools.csv` |
| Supplementary: raw hidden states | `results/sweep.csv` (`states` raw) |

Values may differ slightly from the article on other hardware or library versions:

- K-means and the randomised PCA depend on the BLAS library;
- float16 embeddings depend on the GPU kernels.

## Citation

If you use this code, please cite the article (reference to be added on publication).
