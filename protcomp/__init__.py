"""Benchmark of four levels of aggregation of protein language model residue embeddings.

Embeddings of ESM-2 650M, ProtT5-XL and ESM C 600M at every layer; four levels (pooled
vectors, K-means centroids, sliced-Wasserstein embedding, dynamic time warping); three data
sets (SCOPe40, universal single-copy genes, four proteomes). Entry point:
``python -m protcomp <command>`` (see protcomp/cli.py and the README).
"""
