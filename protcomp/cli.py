"""Command line: python -m protcomp <command> [options] (see the README for the order)."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import default_threads, parse_layers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="protcomp", description=__doc__)
    parser.add_argument("--data", default=None, help="Data root (default PROTCOMP_DATA or <repo>/data)")
    sub = parser.add_subparsers(dest="command", required=True)

    def device_option(p):
        p.add_argument("--device", default="cuda", help="cuda or cpu (cuda falls back to cpu when no GPU is visible)")

    def dtw_options(p):
        device_option(p)
        p.add_argument("--threads", type=int, default=default_threads(), help="CPU threads of the DTW")
        p.add_argument("--batch-cells", type=int, default=1 << 25, help="Maximum B x n x M cells of a GPU batch")
        p.add_argument("--max-batch", type=int, default=512, help="Maximum targets per GPU batch")

    p = sub.add_parser("embed", help="Residue embeddings of a data set at the given layers")
    p.add_argument("dataset", choices=["scope40", "species4", "uscg"])
    p.add_argument("--family", choices=["esm2", "prott5", "esmc"], required=True)
    p.add_argument("--layers", default="", help="Layers, e.g. 1-33, 0-24:4 or 17,33 (ESM-2 1-33, ProtT5 0-24, ESM C 1-36)")
    p.add_argument("--max-tokens", type=int, default=16384, help="Padded tokens per batch")
    p.add_argument("--max-batch", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="Only the first N proteins (tests)")
    p.add_argument("--overwrite", action="store_true")
    device_option(p)

    p = sub.add_parser("scope-classic", help="SCOPe40 scores of levels 1-3 (pooling, K-means, SWE) for one representation")
    p.add_argument("--rep", required=True, help="Representation, e.g. esm2_l33 or esmc_l20_raw")
    p.add_argument("--families", default="cos,kmeans,swe")
    p.add_argument("--workers", type=int, default=default_threads(), help="K-means processes")
    device_option(p)

    p = sub.add_parser("scope-dtw", help="SCOPe40 scores of level 4 (DTW) for one representation (resumable, sharded)")
    p.add_argument("--rep", required=True)
    p.add_argument("--shard", default="0/1", help="i/n: query rows r with r %% n == i")
    dtw_options(p)

    p = sub.add_parser("scope-dtw-merge", help="Gather the DTW shards of a representation")
    p.add_argument("--rep", required=True)

    p = sub.add_parser("scope-evaluate", help="SCOPe40 results of representations: results/layers/<rep>/")
    p.add_argument("--reps", required=True, help="Comma-separated representations")
    p.add_argument("--remove-scores", action="store_true", help="Delete their score files once evaluated (disk)")

    p = sub.add_parser("scope-import-published", help="SCOPe40 hit lists of DALI and TM-align from the published results")
    p.add_argument("--source", type=Path, required=True, help="Directory of the extracted scop.benchmark.result.tar.gz")
    p.add_argument("--tools", default="dali,tmalign")
    p.add_argument("--max-hits", type=int, default=2000, help="Targets kept per query (0 = all)")

    p = sub.add_parser("scope-evaluate-tools", help="SCOPe40 results of the search tools: results/tools/")

    p = sub.add_parser("pairs-classic", help="Levels 1-3 on the pair list for one representation")
    p.add_argument("dataset", choices=["species4", "uscg"])
    p.add_argument("--rep", required=True)
    p.add_argument("--families", default="cos,kmeans,swe")
    p.add_argument("--workers", type=int, default=default_threads())
    device_option(p)

    p = sub.add_parser("pairs-dtw", help="Level 4 (DTW) on the pair list for one representation")
    p.add_argument("dataset", choices=["species4", "uscg"])
    p.add_argument("--rep", required=True)
    dtw_options(p)

    p = sub.add_parser("pairs-analyze", help="Correlations with the references and AUC: results/layers/<rep>/")
    p.add_argument("dataset", choices=["species4", "uscg"])
    p.add_argument("--reps", required=True, help="Comma-separated representations")
    p.add_argument("--coverage", type=float, default=None, help="Coverage threshold of the references (default 0.2 species4, 0.5 uscg)")
    p.add_argument("--remove-measures", action="store_true", help="Delete their pair_measures/<rep>/ once analysed (disk)")

    p = sub.add_parser("make-split", help="Draw a tuning / held-out split (provided in data/; never overwritten)")
    p.add_argument("dataset", choices=["species4", "uscg"])
    p.add_argument("--seed", type=int, default=20261124)

    sub.add_parser("select", help="Choice of variant and layer on the tuning halves; results/{sweep,selection,tools}.csv")

    args = parser.parse_args(argv)
    if args.command == "embed":
        from .embed import run
        return run(args.dataset, args.family, parse_layers(args.layers) if args.layers else [], args.data, args.device, args.max_batch, args.max_tokens,
                   args.limit, args.overwrite)
    if args.command == "scope-classic":
        from .scope_run import classic
        return classic(args.data, args.rep, args.families.split(","), args.device, args.workers)
    if args.command == "scope-dtw":
        from .scope_run import dtw
        return dtw(args.data, args.rep, args.shard, args.device, args.threads, args.batch_cells, args.max_batch)
    if args.command == "scope-dtw-merge":
        from .scope_run import merge_shards
        return merge_shards(args.data, args.rep)
    if args.command == "scope-evaluate":
        from .scope_run import evaluate_reps
        return evaluate_reps(args.data, [r for r in args.reps.split(",") if r], remove=args.remove_scores)
    if args.command == "scope-import-published":
        from .scope_tools import import_published
        return import_published(args.data, args.source, [t for t in args.tools.split(",") if t], args.max_hits)
    if args.command == "scope-evaluate-tools":
        from .scope_run import evaluate_tools
        return evaluate_tools(args.data)
    if args.command == "pairs-classic":
        from .pairs import classic
        return classic(args.dataset, args.data, args.rep, args.families.split(","), args.device, args.workers)
    if args.command == "pairs-dtw":
        from .pairs import dtw
        return dtw(args.dataset, args.data, args.rep, args.device, args.threads, args.batch_cells, args.max_batch)
    if args.command == "pairs-analyze":
        from .correlate import analyze
        return analyze(args.dataset, args.data, args.coverage if args.coverage is not None else (0.2 if args.dataset == "species4" else 0.5),
                       [r for r in args.reps.split(",") if r], "layers", args.remove_measures)
    if args.command == "make-split":
        from .pair_split import make_split
        return make_split(args.dataset, args.data, args.seed)
    if args.command == "select":
        from .select import run
        return run(args.data)
    return 2
