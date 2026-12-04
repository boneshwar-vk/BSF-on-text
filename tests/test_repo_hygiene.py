"""Repository hygiene: vendored code untouched, no personal data, scripts not collected."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "bsf_text" / "_vendor" / "bsf"
SKIP_DIRS = {".git", "artifacts", "results", "__pycache__", ".pytest_cache"}
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json", ".cfg", ".log", ""}


def _vendored_table():
    """{file name: sha256 of the VENDORED file} from VENDORED.md."""
    out = {}
    for line in (VENDOR / "VENDORED.md").read_text().splitlines():
        m = re.match(r"^\|\s*`([^`]+)`", line)
        if not m:
            continue
        hashes = re.findall(r"(?:(vendored)\s+)?`([0-9a-f]{64})`", line)
        if hashes:
            vend = [h for tag, h in hashes if tag] or [hashes[0][1]]
            out[m.group(1)] = vend[0]
    return out


def test_vendor_hashes():
    table = _vendored_table()
    assert set(table) == {"base.py", "vanilla.py", "grassmannian.py", "group_lasso.py", "kernels.py",
                          "train.py", "LICENSE", "__init__.py"}
    for name, want in table.items():
        got = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
        assert got == want, f"{name}: vendored file changed ({got} != {want})"
    on_disk = {p.name for p in VENDOR.iterdir() if p.is_file()}
    assert on_disk == set(table) | {"VENDORED.md"}, on_disk     # nothing added to the vendored dir


def _text_files():
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in TEXT_SUFFIXES:
            continue
        parts = set(p.relative_to(ROOT).parts)
        if parts & SKIP_DIRS or any(x.endswith(".egg-info") for x in parts):
            continue
        yield p


def test_no_personal_data():
    # patterns are assembled from pieces so that this file does not match itself
    sl = "/"
    paths = [sl + "home" + sl, sl + "Users" + sl, sl + "root" + sl]
    mail = re.compile(r"[A-Za-z0-9._%+-]+" + "@" + r"[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
    hits = []
    n = 0
    for p in _text_files():
        n += 1
        text = p.read_text(errors="replace")
        for needle in paths:
            if needle in text:
                hits.append(f"{p.relative_to(ROOT)}: contains {needle!r}")
        for m in mail.finditer(text):
            hits.append(f"{p.relative_to(ROOT)}: e-mail-like {m.group(0)!r}")
    assert n > 40 and not hits, hits


def test_no_reference_to_a_commit_of_the_unpublished_origin():
    """The package was forked from an unpublished repository. A commit id of that
    repository (name@hash) resolves to nothing for a reader of this one."""
    ref = re.compile("hallusae" + r"(_bsf)?" + "@" + r"[0-9a-f]{7,40}\b")
    hits = [f"{p.relative_to(ROOT)}: {m.group(0)}" for p in _text_files()
            for m in ref.finditer(p.read_text(errors="replace"))]
    assert not hits, hits


def test_new_scripts_not_collected():
    names = [p.name for p in (ROOT / "scripts").glob("*.py")]
    assert len(names) >= 15
    clash = [n for n in names if n.startswith("test_") or n.endswith("_test.py")]
    assert clash == ["00_smoke_test.py"], clash                 # kept out by testpaths = ["tests"]


def test_scripts_compile_and_need_no_network_imports_at_top():
    """Every script is valid Python, and the new modules import nothing that needs the
    network stack at module level (transformers, datasets, huggingface_hub, tqdm)."""
    for p in (ROOT / "scripts").glob("*.py"):
        compile(p.read_text(), str(p), "exec")
    heavy = re.compile(r"^(import|from)\s+(transformers|datasets|huggingface_hub|tqdm)\b", re.M)
    old = {"model.py"}                                           # pre-existing, loads Gemma
    bad = [p.name for p in (ROOT / "src" / "bsf_text").rglob("*.py")
           if p.name not in old and heavy.search(p.read_text())]
    assert not bad, bad
