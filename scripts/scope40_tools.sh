#!/usr/bin/env bash
# Hit lists of the search tools on SCOPe40, in <data>/scope40/baselines/<tool>.m8, then their
# evaluation (results/tools/). Settings of the Foldseek benchmark (foldseek-analysis,
# runFoldseek.sh and runMMseqs.sh) and of the LoL-align article:
#
#   mmseqs2           MMseqs2 on the sequences: -s 7.5 -e 10000 --max-seqs 2000
#   foldseek          Foldseek 3Di+AA: -s 9.5 --max-seqs 2000 -e 10
#   foldseek_tmalign  Foldseek, TM-align mode (--alignment-type 1), exhaustive
#   lolalign_single   LoL-align (Foldseek --alignment-type 3), single-domain mode, exhaustive
#   dali, tmalign     published results of the Foldseek study (not recomputed)
#
#   bash scripts/scope40_tools.sh
#   TOOLS="mmseqs2 dali tmalign" bash scripts/scope40_tools.sh
#
# Needs: mmseqs (MMseqs2) and a Foldseek build with LoL-align (--alignment-type 3; the static
# build of https://mmseqs.com/foldseek/ has it, older bioconda builds do not), curl, tar.
# Downloads (about 1 GB): the SCOPe40 structures (scop40pdb.tar.gz) and the published results
# (scop.benchmark.result.tar.gz), into <data>/scope40/downloads/.
# Environment: PROTCOMP_DATA, THREADS, FOLDSEEK (binary, default foldseek), MMSEQS (default
# mmseqs), TOOLS (subset of the names above).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PROTCOMP_DATA="${PROTCOMP_DATA:-$ROOT/data}"
PYTHON="${PYTHON:-python}"
THREADS="${THREADS:-$(nproc)}"
FOLDSEEK="${FOLDSEEK:-foldseek}"
MMSEQS="${MMSEQS:-mmseqs}"
TOOLS="${TOOLS:-mmseqs2 foldseek foldseek_tmalign lolalign_single dali tmalign}"
DATA="$PROTCOMP_DATA/scope40"
DL="$DATA/downloads"
OUT="$DATA/baselines"
mkdir -p "$DL" "$OUT"
STRUCTURES_URL="https://wwwuser.gwdguser.de/~compbiol/foldseek/scop40pdb.tar.gz"
PUBLISHED_URL="https://wwwuser.gwdguser.de/~compbiol/lolalign/scop.benchmark.result.tar.gz"

fetch() {  # fetch <url> <file>
  [[ -s "$2" ]] && return
  echo "[INFO] downloading $1"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

needs_structures=0
for t in $TOOLS; do [[ "$t" == foldseek* || "$t" == lolalign* ]] && needs_structures=1; done
if [[ "$needs_structures" == 1 || " $TOOLS " == *" mmseqs2 "* ]]; then
  # Sequences for MMseqs2: the domain table (sequence read from each structure, one residue per CA).
  "$PYTHON" - "$DATA" <<'PY'
import sys, pandas as pd
d = sys.argv[1]
p = pd.read_csv(f"{d}/proteins.tsv", sep="\t", dtype=str, keep_default_na=False)
with open(f"{d}/downloads/scope40.fasta", "w") as all_, open(f"{d}/downloads/queries.fasta", "w") as q:
    for r in p.itertuples():
        all_.write(f">{r.id}\n{r.sequence}\n")
        if r.is_query.lower() in ("true", "1"):
            q.write(f">{r.id}\n{r.sequence}\n")
PY
fi
if [[ "$needs_structures" == 1 ]]; then
  fetch "$STRUCTURES_URL" "$DL/scop40pdb.tar.gz"
  if [[ ! -d "$DL/pdb" ]]; then
    mkdir -p "$DL/pdb.tmp" && tar xzf "$DL/scop40pdb.tar.gz" -C "$DL/pdb.tmp"
    # The archive holds one file per domain (possibly in a subdirectory): flatten it.
    mkdir -p "$DL/pdb" && find "$DL/pdb.tmp" -type f -exec mv -t "$DL/pdb" {} + && rm -rf "$DL/pdb.tmp"
  fi
  # Query structures only (the queries are searched against all domains).
  if [[ ! -d "$DL/pdb_queries" ]]; then
    mkdir -p "$DL/pdb_queries"
    "$PYTHON" - "$DATA" <<'PY'
import sys, os, pandas as pd
d = sys.argv[1]
p = pd.read_csv(f"{d}/proteins.tsv", sep="\t", dtype=str, keep_default_na=False)
for r in p[p["is_query"].str.lower().isin(["true", "1"])].itertuples():
    os.symlink(f"{d}/downloads/pdb/{r.file_name}", f"{d}/downloads/pdb_queries/{r.file_name}")
PY
  fi
  NTARGETS="$(ls "$DL/pdb" | wc -l)"
fi

search() {  # search <name> <binary> <query> <target> [options...]
  local name="$1" binary="$2" query="$3" target="$4"; shift 4
  if [[ -s "$OUT/$name.m8" ]]; then echo "[INFO] $name: already present"; return; fi
  bash "$ROOT/run.sh" --exec "$name" --category comparison -- "$binary" easy-search "$query" "$target" "$OUT/$name.m8.part" "$OUT/tmp_$name" "$@"
  mv "$OUT/$name.m8.part" "$OUT/$name.m8"
  rm -rf "$OUT/tmp_$name"
}

for t in $TOOLS; do
  case "$t" in
    mmseqs2) search mmseqs2 "$MMSEQS" "$DL/queries.fasta" "$DL/scope40.fasta" --threads "$THREADS" -s 7.5 -e 10000 --max-seqs 2000 ;;
    foldseek) search foldseek "$FOLDSEEK" "$DL/pdb_queries" "$DL/pdb" --threads "$THREADS" -s 9.5 --max-seqs 2000 -e 10 ;;
    foldseek_tmalign) search foldseek_tmalign "$FOLDSEEK" "$DL/pdb_queries" "$DL/pdb" --threads "$THREADS" --alignment-type 1 --exhaustive-search 1 \
                        --max-seqs "$NTARGETS" -e 10 ;;
    lolalign_single)
      "$FOLDSEEK" easy-search -h 2>&1 | grep -q lolalign-multidomain || { echo "[ERROR] $FOLDSEEK has no LoL-align (--alignment-type 3)" >&2; exit 1; }
      search lolalign_single "$FOLDSEEK" "$DL/pdb_queries" "$DL/pdb" --threads "$THREADS" --alignment-type 3 --lolalign-multidomain 0 \
        --exhaustive-search 1 --max-seqs "$NTARGETS" -e 10 ;;
    dali|tmalign)
      fetch "$PUBLISHED_URL" "$DL/scop.benchmark.result.tar.gz"
      if [[ ! -d "$DL/published" ]]; then mkdir -p "$DL/published" && tar xzf "$DL/scop.benchmark.result.tar.gz" -C "$DL/published"; fi
      [[ -s "$OUT/$t.m8" ]] || "$PYTHON" -m protcomp scope-import-published --source "$DL/published" --tools "$t" ;;
    *) echo "[ERROR] unknown tool $t" >&2; exit 1 ;;
  esac
done
"$PYTHON" -m protcomp scope-evaluate-tools
