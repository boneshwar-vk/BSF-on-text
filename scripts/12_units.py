#!/usr/bin/env python
"""Top-activating contexts per unit, and the weekday / month known-answer search
(needs Gemma, GPU).

    # 42-layer scan of the raw residual stream on templates only (cheap, run first)
    python scripts/12_units.py --part weekday --source templates --featurizer raw:raw --layers all

    # everything, on 2M held-out tokens
    python scripts/12_units.py --part both --featurizer raw:raw \
        --featurizer topk:bsf:results/manifests/b_topk_s1.json \
        --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --layers 23,30,35 --tokens 2e6

--part contexts   per featurizer and layer: the --topk largest activations of every unit
                  (topk_<name>_L<l>.npz: val, pos, fire_count; pos indexes tokens.npy) and
                  readable contexts for --units and for the units the search selected
                  (contexts_<name>_L<l>.jsonl).
--part weekday    for the sets `weekday` and `month`: class tokens from the scanned text
                  and/or from templates (--source), statistics per featurizer as defined
                  in bsf_text/unit_search.py, including the comparison at equal subspace
                  size ("matched": the best S' single units against one block of S'
                  coordinates). Writes known_answer.json,
                  known_answer_<set>_<name>_L<l>.csv and known_answer_<set>_L<l>.png.

--max-loaded N (or eval.max_loaded) keeps at most N dictionaries on the GPU at a time: the
featurizers are processed in groups on the same rows, and the files are the same as with
everything loaded at once. The `matched` sets use the block sizes of every LISTED
featurizer (read from the manifests), whichever are loaded together.
"""
import argparse
import csv
import json

import numpy as np
import torch

from bsf_text.bsf import load_manifest, resolve_path
from bsf_text.bsf_train import harvest, valid_mask
from bsf_text.config import load_config
from bsf_text.evaltext import heldout_rows, iter_acts, resolve_skip_rows
from bsf_text.featurizers import load_featurizer, parse_specs, spec_layers, spec_unit_size
from bsf_text.seeds import seed_everything
from bsf_text.unit_search import (SETS, TEMPLATES, TopK, class_token_ids, known_answer,
                                  render_context, template_examples)

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--part", choices=["contexts", "weekday", "both"], default="both")
p.add_argument("--featurizer", action="append", required=True, metavar="NAME:KIND[:ARG][,k=v]")
p.add_argument("--layers", default=None, help="e.g. 23,30,35 or all")
p.add_argument("--tokens", type=float, default=2e6)
p.add_argument("--topk", type=int, default=20)
p.add_argument("--units", default="", help="unit ids to print contexts for, e.g. 1,2,3")
p.add_argument("--source", choices=["text", "templates", "both"], default="both")
p.add_argument("--skip-rows", default=None, help="auto | INT (default: eval.text.skip_rows)")
p.add_argument("--chunk", type=int, default=4096)
p.add_argument("--max-loaded", type=int, default=None,
               help="at most this many featurizers on the GPU at a time (default: "
                    "eval.max_loaded; unset = all at once). Same rows, same numbers, same "
                    "files; one more pass of Gemma forwards per group")
p.add_argument("--out", default="results/units")
p.add_argument("--device", default=None)
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
ev, t = cfg.eval, cfg.bsf.train
specs = parse_specs(a.featurizer)
n_layers = int(cfg.activations.n_layers)
layers = (list(range(n_layers)) if a.layers == "all" else
          [int(x) for x in a.layers.split(",")] if a.layers else list(ev.layers))
do_ctx, do_wd = a.part in ("contexts", "both"), a.part in ("weekday", "both")
use_text = do_ctx or a.source in ("text", "both")
use_tpl = do_wd and a.source in ("templates", "both")
ctx = int(ev.text.ctx or t.ctx)
dev = a.device or cfg.bsf.device
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)
want_units = [int(x) for x in a.units.split(",") if x.strip()]

from bsf_text.model import load_gemma
from bsf_text.runtime import preflight

preflight(cfg.runtime.min_free_gb, 0)
g = load_gemma(cfg)
g.model.requires_grad_(False)
tok = g.tok

rows, flat_ids = [], None
skip = {"skip_rows": None, "skip_rows_estimated": False, "skip_rows_estimated_for": []}   # no text scan
if use_text:
    skip = resolve_skip_rows(a.skip_rows, [load_manifest(s.arg) for s in specs if s.kind == "bsf"],
                             cfg, ctx)
    skip_rows = skip["skip_rows"]
    rows = heldout_rows(tok, t, int(a.tokens), skip_rows, ctx)
    flat_ids = torch.stack(rows).flatten()
    np.save(out / "tokens.npy", flat_ids.numpy().astype(np.int32))
    print(f"text: {len(rows):,} rows of {ctx} tokens after skipping {skip_rows:,}")

# class-token lookup tables (token id -> class index, -1 otherwise) and template residuals
lut, tpl = {}, {}
if do_wd:
    for name, names in SETS.items():
        m = class_token_ids(tok, names)
        lut[name] = torch.full((len(tok),), -1, dtype=torch.long)
        for tid, c in m.items():
            lut[name][tid] = c
        missing = [n for c, n in enumerate(names) if c not in m.values()]
        if missing:
            print(f"NOTE {name}: no single-token spelling for {missing}")
        if use_tpl:
            ex = template_examples(tok, names, TEMPLATES[name])
            cls_x = {l: [] for l in layers}
            bg_x = {l: [] for l in layers}
            for e in ex:                                           # short rows, one at a time
                ids = e["ids"][None].to(g.device)
                acts = harvest(g.model, ids, layers)
                vm = valid_mask(ids, tok.bos_token_id, tok.pad_token_id)[0]
                for l in layers:
                    cls_x[l].append(acts[l][0, e["pos"]].float().cpu())
                    bg_x[l].append(acts[l][0][vm].float().cpu())
            tpl[name] = {"cls": {l: torch.stack(v) for l, v in cls_x.items()},
                         "bg": {l: torch.cat(v) for l, v in bg_x.items()},
                         "labels": torch.tensor([e["cls"] for e in ex]),
                         "tokens": [int(e["ids"][e["pos"]]) for e in ex]}
            print(f"templates {name}: {len(ex)} sentences")

max_loaded = a.max_loaded if a.max_loaded is not None else getattr(ev, "max_loaded", None)
results = {name: {} for name in SETS} if do_wd else {}
for layer in layers:
    specs_l = [s for s in specs if layer in spec_layers(s, n_layers)]
    n_group = max(1, int(max_loaded)) if max_loaded else max(1, len(specs_l))
    # The block sizes of every LISTED featurizer at this layer, from the manifests: the
    # `matched` sets of an S=1 featurizer must not depend on which block featurizers
    # happen to be loaded with it.
    block_sizes = sorted({spec_unit_size(s) for s in specs_l} - {1})
    text_cls = {name: {"x": [], "labels": [], "tokens": []} for name in lut}
    pts = {name: {} for name in SETS}          # set -> featurizer -> 2-D points, for the figures
    wd = {}                                    # set -> (X, y, tokens, source), built once per layer
    for gi in range(0, max(1, len(specs_l)), n_group):
        feats = [load_featurizer(s, layer, dev, need_decoder=True, verify=cfg.bsf.verify_sha256, cfg=cfg)
                 for s in specs_l[gi:gi + n_group]]
        fire = {f.name: torch.zeros(f.n_units, dtype=torch.long, device=dev) for f in feats}
        topk = {f.name: TopK(f.n_units, a.topk, dev) for f in feats} if do_ctx else {}
        n_scanned, row0 = 0, 0
        if use_text:                           # one pass over the same rows per group
            for ids, m, acts in iter_acts(g, rows, [layer], int(ev.text.seqs_per_forward)):
                x = acts[layer].float()
                T = ids.shape[1]
                pos = (torch.arange(ids.numel(), device=ids.device).view_as(ids) + row0 * T)[m]
                row0 += ids.shape[0]
                n_scanned += len(x)
                if gi == 0:                    # class tokens do not depend on the featurizer
                    tid = ids[m].cpu()
                    for name in lut:
                        c = lut[name][tid]
                        keep = c >= 0
                        if keep.any():
                            text_cls[name]["x"].append(x[keep.to(x.device)].cpu())
                            text_cls[name]["labels"].append(c[keep])
                            text_cls[name]["tokens"].append(tid[keep])
                for f in feats:
                    for i in range(0, len(x), a.chunk):
                        nrm = f.features(f.encode(x[i:i + a.chunk]), "unit_norm")
                        fire[f.name] += (nrm > 0).sum(0)
                        if do_ctx:
                            topk[f.name].update(nrm, pos[i:i + a.chunk])
        selected = {f.name: set(want_units) for f in feats}
        if do_wd:
            for name, names in SETS.items():
                C = len(names)
                if gi == 0:
                    xs, ys, toks, src = [], [], [], []
                    if a.source in ("text", "both") and text_cls[name]["x"]:
                        xs.append(torch.cat(text_cls[name]["x"]))
                        ys.append(torch.cat(text_cls[name]["labels"]))
                        toks += torch.cat(text_cls[name]["tokens"]).tolist()
                        src += ["text"] * len(xs[-1])
                    if use_tpl and len(tpl[name]["labels"]):
                        xs.append(tpl[name]["cls"][layer])
                        ys.append(tpl[name]["labels"])
                        toks += tpl[name]["tokens"]
                        src += ["template"] * len(xs[-1])
                    if not xs:
                        print(f"L{layer} {name}: no class tokens")
                    wd[name] = (torch.cat(xs), torch.cat(ys), toks, src) if xs else None
                if wd[name] is None:
                    continue
                X, y, toks, src = wd[name]
                # precision = class firings / all firings. Both must come from the SAME tokens:
                # the text scan only if its class tokens are used, the templates only if theirs are.
                text_in = a.source in ("text", "both")
                for f in feats:
                    total = fire[f.name].clone() if text_in else torch.zeros_like(fire[f.name])
                    if use_tpl and f.sparse:
                        bg = tpl[name]["bg"][layer]
                        for i in range(0, len(bg), a.chunk):
                            total += (f.encode(bg[i:i + a.chunk]).norm(dim=-1) > 0).sum(0)
                    r = known_answer(f, X, y, C, total, chunk=1024, seed=cfg.seed,
                                     match_sizes=block_sizes if f.unit_size == 1 else ())
                    pt = r.pop("_points", None)
                    r["n_background_tokens"] = ((n_scanned if text_in else 0)
                                                + (len(tpl[name]["bg"][layer]) if use_tpl else 0))
                    results[name].setdefault(f.name, {})[str(layer)] = r
                    if isinstance(r.get("selected_units"), list):
                        selected[f.name] |= set(r["selected_units"]) | set(r.get("selected_units_top3", []))
                        for mr in r.get("matched", {}).values():
                            selected[f.name] |= set(mr["selected_units"])
                    circ = r.get("circ") or {}
                    print(f"L{layer} {name:8s} {f.name:12s} n={r['n_class_tokens']} "
                          f"selective={r.get('n_selective_units')} cover90={r.get('cover90_units')} "
                          f"adjacent={circ.get('adjacent_correct')}/{C} p={circ.get('perm_p')} "
                          f"var2={circ.get('var_top2')}")
                    if pt is not None:
                        pts[name][f.name] = pt
                        with open(out / f"known_answer_{name}_{f.name}_L{layer}.csv", "w", newline="") as fh:
                            w = csv.writer(fh)
                            w.writerow(["class_idx", "class_name", "token", "source", "pc1", "pc2", "norm"])
                            for i in range(len(y)):
                                w.writerow([int(y[i]), names[int(y[i])], tok.decode([toks[i]]), src[i],
                                            pt["xy"][i, 0], pt["xy"][i, 1], pt["norm"][i]])
        if do_ctx:
            for f in feats:
                tk = topk[f.name]
                np.savez(out / f"topk_{f.name}_L{layer}.npz", val=tk.val.cpu().numpy(),
                         pos=tk.pos.cpu().numpy(), fire_count=fire[f.name].cpu().numpy())
                with open(out / f"contexts_{f.name}_L{layer}.jsonl", "w") as fh:
                    for u in sorted(selected[f.name]):
                        if not 0 <= u < f.n_units:
                            continue
                        top = [{"value": float(v), "token": tok.decode([int(flat_ids[q])]),
                                "context": render_context(tok, flat_ids, int(q), 12, ctx)}
                               for v, q in zip(tk.val[:, u].tolist(), tk.pos[:, u].tolist())
                               if q >= 0 and v > 0]
                        fh.write(json.dumps({"unit": u, "n_active": int(fire[f.name][u]),
                                             "freq": float(fire[f.name][u]) / max(n_scanned, 1),
                                             "top": top}) + "\n")
        for f in feats:
            f.free()
        del feats, fire, topk
    for name, names in SETS.items():           # one figure per set and layer, every featurizer
        if not do_wd or not pts[name]:
            continue
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        C, yn = len(names), wd[name][1].numpy()
        fig, axes = plt.subplots(1, len(pts[name]), figsize=(4.4 * len(pts[name]), 4.2), squeeze=False)
        for ax, (fname, pt) in zip(axes[0], pts[name].items()):
            sc = ax.scatter(pt["xy"][:, 0], pt["xy"][:, 1], c=yn, cmap="hsv", s=8, alpha=0.6,
                            vmin=0, vmax=C)
            for c in range(C):
                sel_c = (yn == c) & np.isfinite(pt["xy"][:, 0])
                if sel_c.any():
                    ax.annotate(names[c][:3], pt["xy"][sel_c].mean(0), fontsize=9, weight="bold")
            ax.set_title(f"{fname}, layer {layer}")
            ax.set_xlabel("PC 1 of class centroids")
            ax.set_ylabel("PC 2 of class centroids")
            ax.set_aspect("equal", adjustable="datalim")
        fig.tight_layout()
        fig.savefig(out / f"known_answer_{name}_L{layer}.png", dpi=150)
        plt.close(fig)

if do_wd:
    (out / "known_answer.json").write_text(json.dumps(
        {"source": a.source, "tokens": int(a.tokens) if use_text else 0, **skip, "layers": layers,
         "max_loaded": max_loaded,
         "sets": {k: v for k, v in SETS.items()}, "results": results}, indent=2))
print(f"wrote results to {a.out}")
