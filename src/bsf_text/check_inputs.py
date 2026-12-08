"""Checks of the files from the earlier analysis that the evaluations read. No GPU, no
Gemma. scripts/17_check_inputs.py prints one PASS / FAIL line per check.

The variables are those of the run plan (configs/plan/presets.yaml):
    GS       Gemma Scope variants JSON {"<layer>": <average_l0>}
    OLD      manifest of the earlier 200M-token BSF run
    KLE_OUT  directory with records.json, resid_<variant>.npy, labels_rejudged.json
    KLE_VARIANT  which resid_<variant>.npy the plan's downstream commands read (default:
             downstream.variant of the config, `last`)
    KLE_RUN  directory with uncertainty_measures.pkl (or files/ below it)
    ID, OOD  labelled jsonl files of the two question-answering corpora; their activation
             caches are found as the pipeline finds them (config.acts_dir: this repo's
             artifacts/acts/<stem>, else <HALLUSAE_ROOT>/artifacts/acts/<stem>)

SECURITY: the KLE_RUN check unpickles uncertainty_measures.pkl with the package's reader.
Unpickling runs code from the file. Point it at your own files only.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

# which variables each kind of evaluation needs
NEEDS = {"repro": ("GS", "KLE_OUT", "KLE_RUN"),
         "health": ("GS", "OLD"),
         "downstream": ("GS", "OLD", "KLE_OUT", "KLE_RUN"),
         "probe": ("GS", "OLD", "ID", "OOD")}
VARIABLES = ("GS", "OLD", "KLE_OUT", "KLE_RUN", "ID", "OOD")


class Report:
    """Lines of (status, check, reason). PASS and FAIL; WARN for something that the
    evaluation asked about can run without, but that changes what it does."""

    def __init__(self):
        self.lines = []

    def add(self, ok: bool, check: str, reason: str) -> bool:
        self.lines.append(("PASS" if ok else "FAIL", check, reason))
        return ok

    def warn(self, check: str, reason: str) -> None:
        self.lines.append(("WARN", check, reason))

    @property
    def failed(self) -> list:
        return [l for l in self.lines if l[0] == "FAIL"]

    @property
    def warned(self) -> list:
        return [l for l in self.lines if l[0] == "WARN"]

    def text(self) -> str:
        return "\n".join(f"{s}  {c}: {r}" for s, c, r in self.lines)


def _exists(rep: Report, var: str, value, want_dir: bool) -> bool:
    if not value:
        return rep.add(False, var, "not set (environment variable or flag)")
    p = Path(value).expanduser()
    kind = "directory" if want_dir else "file"
    if not (p.is_dir() if want_dir else p.is_file()):
        return rep.add(False, var, f"{kind} {p.name!r} not found")
    return rep.add(True, var, f"{kind} {p.name!r} exists")


def check_gs(rep: Report, gs, layers: list, label: str = "GS layers") -> None:
    """The variants JSON parses and names an average_l0 for every layer needed."""
    if not _exists(rep, "GS", gs, False):
        return
    try:
        var = {int(k): int(v) for k, v in json.loads(Path(gs).read_text()).items()}
    except (ValueError, AttributeError, TypeError) as e:
        rep.add(False, "GS format", f'not a JSON object {{"<layer>": <average_l0>}}: {e}')
        return
    missing = [l for l in layers if l not in var]
    rep.add(not missing, label,
            f"no entry for layer(s) {missing}; has {sorted(var)}" if missing
            else f"average_l0 for layers {layers[0]}..{layers[-1]}: "
                 f"{sorted({var[l] for l in layers})}")


def check_old(rep: Report, old, layers: list, load: bool = False) -> None:
    """The manifest loads (also one written under the package's earlier name), has the
    layers, every layer directory resolves and holds its weights file; with load=True
    each layer is also loaded on the CPU (sha256 checked)."""
    from .bsf import BSFCodec, load_manifest, resolve_path
    if not _exists(rep, "OLD", resolve_path(old) if old else old, False):   # as load_manifest finds it
        return
    try:
        m = load_manifest(old)
    except Exception as e:                       # a broken file must give a FAIL line, not a traceback
        rep.add(False, "OLD manifest", f"does not load: {type(e).__name__}: {e}")
        return
    rep.add(True, "OLD manifest", f"run {m.get('run_name')!r}: {m.get('variant')} "
                                  f"G={m.get('n_groups')} S={m.get('group_size')} l0={m.get('l0')}, "
                                  f"{len(m['layers'])} layers")
    missing = [l for l in layers if l not in m["layers"]]
    rep.add(not missing, "OLD layers", f"no layer(s) {missing}; has {sorted(m['layers'])}" if missing
            else f"has layers {layers}")
    for l in [l for l in layers if l in m["layers"]]:
        e = m["layers"][l]
        d = e.get("_abs_dir")
        if not d:
            rep.add(False, f"OLD layer {l}", f"directory {e.get('dir')!r} not found from this repo "
                                             "or from the manifest's own location")
            continue
        w = Path(d) / str(e.get("weights"))
        if not w.is_file():
            rep.add(False, f"OLD layer {l}", f"weights file {w.name!r} missing in {Path(d).name!r}")
            continue
        if not load:
            bad = safetensors_defect(w)
            rep.add(bad is None, f"OLD layer {l}",
                    f"{w.name}: {bad}" if bad else
                    f"{w.name} present ({w.stat().st_size / 2 ** 30:.2f} GiB), its size is what "
                    "its header says; content not read (--load loads it on the CPU and "
                    "checks the sha256)")
            continue
        try:
            c = BSFCodec.load(e, "cpu", verify=True)
            rep.add(True, f"OLD layer {l}", f"loads on the CPU: {c.n_blocks} x {c.block_size}, "
                                            f"d={c.d_model}, sha256 matches")
            c.free()
        except Exception as ex:
            rep.add(False, f"OLD layer {l}", f"does not load: {type(ex).__name__}: {ex}")


RECORD_KEYS = ("qid", "q_index", "gen_index", "question", "accuracy", "is_most_likely")


def record_defect(recs) -> str | None:
    """None if EVERY record has the keys the downstream scripts read and a numeric
    accuracy; else the first defect, with how many records share it."""
    if not isinstance(recs, list) or not recs:
        return "not a non-empty JSON list"
    odd = [i for i, r in enumerate(recs) if not isinstance(r, dict)]
    if odd:
        return (f"{len(odd)} of {len(recs)} records are not JSON objects "
                f"(first: record {odd[0]}: {recs[odd[0]]!r:.60})")
    lacking = [(i, sorted(set(RECORD_KEYS) - set(r))) for i, r in enumerate(recs)
               if set(RECORD_KEYS) - set(r)]
    if lacking:
        i, keys = lacking[0]
        return f"{len(lacking)} of {len(recs)} records lack a key (first: record {i} lacks {keys})"
    for key in ("qid", "q_index", "gen_index"):
        unhash = [i for i, r in enumerate(recs) if isinstance(r[key], (list, dict))]
        if unhash:
            return (f"{len(unhash)} of {len(recs)} records have a list or object as {key!r} "
                    f"(first: record {unhash[0]})")
    bad = [i for i, r in enumerate(recs)
           if isinstance(r["accuracy"], bool) or not isinstance(r["accuracy"], (int, float))]
    if bad:
        return (f"{len(bad)} of {len(recs)} records have a non-numeric accuracy "
                f"(first: record {bad[0]}: {recs[bad[0]]['accuracy']!r})")
    return None


def safetensors_defect(path) -> str | None:
    """None if the file is as long as its own header says (8-byte length, JSON header,
    then the tensors); else what is wrong. Reads the header only."""
    import struct
    size = Path(path).stat().st_size
    try:
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n > size:
                return f"truncated or not a safetensors file ({size} bytes)"
            head = json.loads(f.read(n))
    except Exception as e:
        return f"header unreadable: {type(e).__name__}: {e}"
    try:
        end = max([int(v["data_offsets"][1]) for k, v in head.items() if k != "__metadata__"] or [0])
    except Exception as e:
        return f"not a safetensors header: {type(e).__name__}: {e}"
    if 8 + n + end != size:
        return f"is {size} bytes, its header says {8 + n + end}: truncated or damaged"
    return None


def npz_acts_shape(path) -> tuple:
    """(shape of `acts`, names in the file) of one activation cache file, from the
    headers only: nothing of the array is read."""
    import zipfile
    from numpy.lib import format as npf
    with zipfile.ZipFile(path) as z:
        names = {n[:-4] if n.endswith(".npy") else n for n in z.namelist()}
        if "acts" not in names:
            return None, names
        with z.open("acts.npy") as f:
            version = npf.read_magic(f)
            shape = (npf.read_array_header_1_0(f) if version == (1, 0)
                     else npf.read_array_header_2_0(f))[0]
    return tuple(shape), names


def check_kle_out(rep: Report, kle_out, n_layers: int, d_model: int, variant: str = "last",
                  only: str | None = None) -> None:
    """records.json (every record); resid_<variant>.npy for the position the plan will
    read (KLE_VARIANT), of shape [len(records), n_layers, d_model]; every other
    resid_*.npy; labels_rejudged.json and how many records it covers.

    only="repro": script 18 tries every position and runs on the SQuAD-F1 labels if there
    are no re-judged ones, so a missing resid_<variant>.npy or labels file is a WARN there."""
    if not _exists(rep, "KLE_OUT", kle_out, True):
        return
    from .kle_io import label_key
    root = Path(kle_out)
    try:
        recs = json.loads((root / "records.json").read_text())
    except Exception as e:
        rep.add(False, "KLE_OUT records.json", f"missing or unreadable: {type(e).__name__}: {e}")
        return
    bad = record_defect(recs)
    if not rep.add(bad is None, "KLE_OUT records.json", bad or
                   f"{len(recs)} generations of {len({r['q_index'] for r in recs})} questions; "
                   "every record has the keys and a numeric accuracy"):
        return
    files = sorted(root.glob("resid_*.npy"))
    if not files:
        rep.add(False, "KLE_OUT residuals", "no resid_<variant>.npy")
    have = [f.name[len("resid_"):-len(".npy")] for f in files]
    if files and variant not in have:
        msg = (f"resid_{variant}.npy is missing (KLE_VARIANT = {variant!r}, the position the "
               f"plan's downstream commands read); present: {have}")
        if only == "repro":
            rep.warn(f"KLE_OUT resid_{variant}.npy", msg + ". scripts/18_repro_check.py tries "
                     "every position that is present; set KLE_VARIANT to the one it reports")
        else:
            rep.add(False, f"KLE_OUT resid_{variant}.npy", msg + ". Set KLE_VARIANT to the "
                    "position scripts/18_repro_check.py reports")
    good = 0
    for f in files:
        v = f.name[len("resid_"):-len(".npy")]
        try:
            shape = tuple(np.load(f, mmap_mode="r").shape)
        except Exception as e:
            rep.add(False, f"KLE_OUT {f.name}", f"unreadable: {type(e).__name__}: {e}")
            continue
        want = (len(recs), n_layers, d_model)
        ok = shape == want
        good += ok
        rep.add(ok, f"KLE_OUT {f.name}", f"variant {v!r}"
                + (" (KLE_VARIANT, the one the plan reads)" if v == variant else "")
                + f", shape {list(shape)}"
                + ("" if ok else f", expected {list(want)} = [records, layers, d_model]"))
    if files and not good:
        rep.add(False, "KLE_OUT residuals", "no resid_<variant>.npy has the right shape")
    lab = root / "labels_rejudged.json"
    if not lab.is_file():
        if only == "repro":
            rep.warn("KLE_OUT labels_rejudged.json",
                     "missing: scripts/18_repro_check.py then compares the run's SQuAD-F1 "
                     "labels only. The plan's downstream commands need the file (--labels)")
        else:
            rep.add(False, "KLE_OUT labels_rejudged.json",
                    "missing (the plan's downstream commands pass it with --labels)")
        return
    try:
        labels = json.loads(lab.read_text())["labels"]
        n = sum(label_key(r["qid"], r["gen_index"]) in labels for r in recs)
        rep.add(n == len(recs), "KLE_OUT labels_rejudged.json",
                f"covers {n} of {len(recs)} records" + ("" if n == len(recs) else
                                                       "; every record needs a label"))
    except Exception as e:
        rep.add(False, "KLE_OUT labels_rejudged.json", f"unreadable: {type(e).__name__}: {e}")


def check_kle_run(rep: Report, kle_run, measure: str, kle_out=None) -> None:
    """uncertainty_measures.pkl (also under files/) holds the configured measure, one
    value per question. THIS UNPICKLES THE FILE (see the module docstring)."""
    if not _exists(rep, "KLE_RUN", kle_run, True):
        return
    from . import kle_io
    files = kle_io.find_run_files(kle_run)
    if "uncertainty" not in files:
        rep.add(False, "KLE_RUN uncertainty_measures.pkl", "not found there or in files/ below it")
        return
    try:
        tab = kle_io.measure_table(kle_io.load_uncertainty(files["uncertainty"]))
    except Exception as e:
        rep.add(False, "KLE_RUN uncertainty_measures.pkl", f"does not load: {type(e).__name__}: {e}")
        return
    where = "files/" if files["uncertainty"].parent.name == "files" else ""
    rep.add(True, "KLE_RUN uncertainty_measures.pkl",
            f"{where}uncertainty_measures.pkl unpickled with the package's reader (a pickle "
            f"runs code: your own files only); {len(tab)} measure columns")
    if measure not in tab:
        near = [k for k in sorted(tab) if "heat" in k or "kernel" in k][:6] or sorted(tab)[:6]
        rep.add(False, "KLE_RUN measure", f"column {measure!r} (downstream.kle_measure) is not "
                                          f"in the file; it has e.g. {near}")
        return
    n = len(tab[measure])
    n_q = None
    try:
        recs = json.loads((Path(kle_out) / "records.json").read_text()) if kle_out else None
        n_q = max(r["q_index"] for r in recs) + 1 if recs else None
    except Exception:
        pass
    rep.add(n_q is None or n == n_q, "KLE_RUN measure",
            f"column {measure!r}: {n} values" + ("" if n_q is None else
            (f", one per question of records.json" if n == n_q
             else f", but records.json has {n_q} questions: not the same run")))


def check_corpus(rep: Report, var: str, path, cfg) -> None:
    """The labelled jsonl exists (as the scripts resolve it), its rows have id, label and
    split, and the activation cache resolves, validates and holds a file for every row."""
    from .config import acts_dir, data_path
    from .data.build import read_jsonl
    if not path:
        rep.add(False, var, "not set (environment variable or flag)")
        return
    try:
        dp = data_path(cfg, path)
        rows = read_jsonl(dp)
    except Exception as e:
        rep.add(False, var, f"jsonl not found or unreadable: {type(e).__name__}: {e}")
        return
    lack = sorted({"id", "label", "split"} - set(rows[0])) if rows else ["any row"]
    if not rep.add(not lack, var, f"rows lack {lack}" if lack else
                   f"{Path(dp).name}: {len(rows)} rows, {sum(r['label'] == 1 for r in rows)} with "
                   f"label 1, splits {sorted({r['split'] for r in rows})}"):
        return
    try:
        d = acts_dir(cfg, dp)
    except Exception as e:
        rep.add(False, f"{var} activation cache", f"{type(e).__name__}: {e}")
        return
    gone = [r["id"] for r in rows if not (d / f"{r['id']}.npz").is_file()]
    if not rep.add(not gone, f"{var} activation cache",
                   f"{len(gone)} of {len(rows)} rows have no <id>.npz (first: {gone[0]})" if gone
                   else f"acts/{d.name}: a file for each of the {len(rows)} rows"):
        return
    # every file, headers only: the pipeline's own check looks at the first file
    L, D = int(cfg.activations.n_layers), int(cfg.activations.d_model)
    wrong = []
    for r in rows:
        try:
            shape, names = npz_acts_shape(d / f"{r['id']}.npz")
        except Exception as e:
            wrong.append((r["id"], f"unreadable: {type(e).__name__}"))
            continue
        lack = sorted({"acts", "gen_ids", "gold_ids"} - names)
        if lack:
            wrong.append((r["id"], f"lacks {lack}"))
        elif len(shape) != 3 or shape[0] != L or shape[2] != D:
            wrong.append((r["id"], f"acts has shape {list(shape)}"))
    rep.add(not wrong, f"{var} activation cache",
            f"{len(wrong)} of {len(rows)} files are not [{L}, T, {D}] with gen_ids and gold_ids "
            f"(first: {wrong[0][0]}.npz {wrong[0][1]})" if wrong
            else f"acts/{d.name}: every file is [{L}, T, {D}] with gen_ids and gold_ids "
                 "(headers read, not the arrays)")


def run_checks(values: dict, cfg, only: str | None = None, layers=(23, 30, 35),
               repro_layers=tuple(range(23, 36)), load: bool = False) -> Report:
    """values: {variable: path or None}, plus optionally "KLE_VARIANT". only: repro |
    health | downstream | probe | None (everything)."""
    rep = Report()
    need = set(NEEDS[only]) if only else set(VARIABLES)
    layers, repro_layers = list(layers), list(repro_layers or [])
    variant = str(values.get("KLE_VARIANT") or getattr(cfg.downstream, "variant", "last"))
    if "GS" in need:                                  # two layer sets; a repeated line is dropped below
        if only in (None, "repro"):
            check_gs(rep, values.get("GS"), repro_layers,
                     f"GS layers {repro_layers[0]}-{repro_layers[-1]} (reproduction check)")
        if only != "repro":
            check_gs(rep, values.get("GS"), layers)
    if "OLD" in need:
        check_old(rep, values.get("OLD"), layers, load)
    if "KLE_OUT" in need:
        check_kle_out(rep, values.get("KLE_OUT"), int(cfg.activations.n_layers),
                      int(cfg.activations.d_model), variant, only)
    if "KLE_RUN" in need:
        check_kle_run(rep, values.get("KLE_RUN"), str(cfg.downstream.kle_measure),
                      values.get("KLE_OUT"))
    for var in ("ID", "OOD"):
        if var in need:
            check_corpus(rep, var, values.get(var), cfg)
    seen, lines = set(), []
    for l in rep.lines:
        if l not in seen:
            seen.add(l)
            lines.append(l)
    rep.lines = lines
    return rep
