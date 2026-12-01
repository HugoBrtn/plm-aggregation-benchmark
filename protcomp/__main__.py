import os

# Before torch is imported: batches of varying sizes next to a resident buffer filling most of
# the GPU fragment the caching allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
