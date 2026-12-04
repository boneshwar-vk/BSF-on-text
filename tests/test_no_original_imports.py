"""bsf_text must never import the original `hallusae` package.

Both live in one repo; an un-renamed `from hallusae.x import y` would silently run
the Gemma Scope code (or fail only on the GPU box). The only allowed mention of the
original is as data: reuse.hallusae_root paths, read-only.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Also rejected: the other packages of the parent project (the earlier BSF fork and the
# KLE analysis). Code needed from them is copied, with a provenance note, never imported.
PAT = re.compile(r"^\s*(import|from)\s+(hallusae_bsf|hallusae|sae_analysis|kle_sae)(\s|\.|,|$)", re.M)


def test_no_imports_of_original_package():
    hits = []
    for sub in ("src", "scripts", "tests"):
        for f in (ROOT / sub).rglob("*.py"):
            for m in PAT.finditer(f.read_text()):
                hits.append(f"{f.relative_to(ROOT)}: {m.group(0).strip()}")
    assert not hits, hits


def test_pattern_catches_offenders():
    assert PAT.search("from hallusae.sae import JumpReLUSAE")
    assert PAT.search("import hallusae")
    assert PAT.search("    import hallusae.config")
    assert PAT.search("from hallusae_bsf.bsf import BSFCodec")
    assert PAT.search("from sae_analysis import kle_io")
    assert PAT.search("import kle_sae.sae_analysis.gpe as g")
    assert not PAT.search("from bsf_text.sae import x")
    assert not PAT.search("from bsf_text import kle_io")
    assert not PAT.search("import bsf_text")
