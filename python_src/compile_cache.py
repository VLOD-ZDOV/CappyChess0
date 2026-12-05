"""Persistent disk cache setup for torch.compile (Inductor + Triton)."""
import os
from typing import Optional


def configure_compile_cache(cache_root: Optional[str] = None) -> str:
    """Configure persistent Inductor FX graph and Triton caches before importing torch."""
    root = cache_root or os.environ.get(
        "CAPABLANCA_COMPILE_CACHE",
        os.path.join(os.path.expanduser("~"), ".cache", "capablanca_lc0", "compile_cache"),
    )
    inductor_dir = os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(root, "inductor"))
    triton_dir = os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "triton"))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.makedirs(inductor_dir, exist_ok=True)
    os.makedirs(triton_dir, exist_ok=True)
    return inductor_dir
