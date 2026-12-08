# bsf_text: block-sparse featurizers on text

This package trains and compares dictionaries on the residual stream of Gemma-2-9B:

- **BSF**: Goodfire's Block-Sparse Featurizer (Fel, Kowal and Byun 2026 [1]). A feature is
  a block of S coordinates. Code: https://github.com/goodfire-ai/block-sparse-featurizer,
  commit `219f121e`, vendored.
- **TopK SAE**: the same code with block size 1 (signed codes, no ReLU), and a standard
  ReLU-TopK SAE (Gao et al. 2024 [2]) written here (`relu_topk`).
- **Gemma Scope**: the published JumpReLU SAE (Lieberum et al. 2024 [4]), downloaded, not
  trained here.
- **Raw**: the residual stream itself, as the baseline with no dictionary.

The BSF paper [1] tests vision models only. As we read it, its default is a Grassmannian
BSF with block size 3, and its authors write that they suspect block sparsity applied
directly to language would mismatch the prior. Our main arm is the vanilla variant at
block size 4 against block size 1; one Grassmannian run at block size 3 is a side arm
(`e_grass_s3`). Every statement about that paper in this README is our reading of it.
References are at the end.

All four go through one interface (`bsf_text.featurizers`). Every evaluation script
takes the same `--featurizer` arguments and gives every featurizer the same tokens.

> **Status: the experiments in this README have not been run.** The code was written and
> tested on CPU with tiny random models and a small fake language model. No Gemma
> weights, no GPU and no text stream were available. There are no results here.
> `results/` is empty. The GPU-hour figures are planning estimates.

## What is in this copy

It started as a copy of an earlier package that ran the HalluSAE pipeline with BSFs.
That pipeline is still here (scripts 00 to 07, see "The earlier pipeline"). New:

| | file | what it does |
|---|---|---|
| AuxK | `auxk.py` | Auxiliary loss for dead blocks. Off by default. |
| Exact dead tracking | `bsf_train.py` | Records which blocks fired on every step. Off by default. |
| Schedules, recipe | `bsf_train.py`, `train_cli.py` | Linear warm-up plus cosine decay; `--recipe paper`. |
| ReLU-TopK SAE | `topk_sae.py` | Variant `relu_topk`: scalar latents, codes >= 0, learned pre-bias. |
| Seeds, run metadata | `train_cli.py`, `bsf_train.py` | `--seed`; seed and options are stored in every output. |
| Featurizer interface | `featurizers.py`, `gemma_scope.py` | BSF, Gemma Scope and Raw behind one API. |
| Held-out text | `evaltext.py` | Rows of the training stream after the rows each compared BSF recorded as read. |
| Health and splicing | `eval_recon.py`, script 10 | nMSE, L0, dead fraction, spliced-in loss. |
| Block rank | `block_rank.py`, script 11 | Effective dimension of each block, with controls (untrained BSF, sparse and dense pseudo-blocks). |
| Toy calibration | `toy_calibration.py`, script 16 | What those statistics read on synthetic data with a known answer. CPU. |
| Units | `unit_search.py`, script 12 | Top contexts; weekday and month search. |
| Downstream | `energy.py`, `stats.py`, `kle_io.py`, script 13 | Energy against KLE, paired bootstrap. |
| Transfer probe | `probe_transfer.py`, script 14 | Probes with matched input counts. |
| Curves, plan | `plots.py`, `plan.py`, script 15, `run_plan.py` | Training curves; the run plan. |

With default settings the trainer does exactly what it did before. `tests/test_train_options.py`
checks this step by step.

## Install

```bash
pip install torch                 # matching your CUDA. CPU only, for the tests:
                                  #   pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .                  # package bsf_text
python -m pytest -q               # CPU only, no downloads
```

The tests need `torch`, `numpy`, `scipy`, `scikit-learn`, `einops`, `pyyaml`, `safetensors`
and `matplotlib`. They do not need `transformers`, `datasets` or `huggingface_hub`.
Run every script from this directory.

## Featurizer arguments

```
--featurizer NAME:KIND[:ARG][,key=val...]

raw:raw                                              the residual stream
gscope:gemmascope:variants=<sae_variants.json>       Gemma Scope, buckets from a JSON {"<layer>": <average_l0>}
gscope:gemmascope:dir=<local dir>,l0=30              Gemma Scope from local files, bucket nearest l0
topk:bsf:results/manifests/b_topk_s1.json            a trained run, by its manifest
bsf4c:bsf:results/manifests/b_bsf_s4.json,space=coords   the same kind, coordinates as features
```

`NAME` is the label in tables and file names. A unit is a block (BSF), a latent (SAE) or
a dimension (Raw). Feature spaces: `unit_norm` is the norm of each unit's code,
`coords` is every coordinate. The default is `unit_norm` for sparse featurizers and
`coords` for Raw.

## Run order

Print the plan first. Nothing runs without `--execute`.

```bash
python scripts/run_plan.py --list                 # every preset, with GPU-hour estimates
python scripts/run_plan.py --group a              # the commands of group a
python scripts/run_plan.py --group a --execute    # run them
```

0. **No GPU needed**: `python scripts/16_toy_calibration.py` (`f_toy_calibration`, a few
   minutes on a CPU). It says what the block statistics of script 11 read when the answer
   is known. Read "Block effective dimension" before interpreting script 11.
1. **Before anything on the GPU**: the four steps of "Check first on the GPU machine".
2. **Group a** (pilot size): no AuxK, AuxK, AuxK with the paper recipe.
   Then `python scripts/15_plot_training.py` (`f_curves`).
3. **Gate.** Go on only if AuxK lowers the dead fraction clearly without a higher
   held-out nMSE. Suggested: dead fraction below 0.10, or at least halved against
   `a_noauxk`. Take the recipe with the lowest held-out nMSE at layer 30. Read
   `elapsed_s` from the logs and replace the 1.3 cost factor with the measured ratio.
4. **Groups b to e**: matched TopK SAE and BSF, block-size sweep, seeds, Grassmannian.
   Add `--recipe paper` to `run_plan.py` if the paper recipe won the gate.
5. **Group f**: evaluations, scripts 10 to 14 and 16. Every trained run is read by one:
   the seed runs by `f_seed_health`, the ReLU-TopK run by `f_sweep_health`,
   `f_block_rank_relu`, `f_downstream_L30` and `f_probe_L30`, the optional group g by
   `f_units_early`.

Placeholders in the evaluation commands are environment variables. `--execute` stops
before it starts if one is not set.

| variable | meaning |
|---|---|
| `GS` | Gemma Scope variants JSON of the earlier analysis |
| `OLD` | manifest of the earlier 200M-token BSF run |
| `KLE_OUT` | directory with `records.json`, `resid_<variant>.npy`, `labels_rejudged.json` |
| `KLE_RUN` | directory with `uncertainty_measures.pkl` |
| `ID`, `OOD` | labelled jsonl files of the two question-answering corpora |
| `EARLY_LAYER` | layer for the optional group g, chosen from the Raw weekday scan |

### Run plan

Generated by `python scripts/run_plan.py --markdown --include-optional`. Do not edit by
hand; `tests/test_plots_plan.py` compares it with the generator.

<!-- plan-table:start -->
| name | group | layers | tokens | atoms (G x S, l0) | GPU-h (estimate) | command |
|---|---|---|---|---|---|---|
| a_noauxk | a | 23,30,35 | 50M | 32,768 (8,192 x 4, l0 8) | 3.9 | `python scripts/09_train_bsf.py --run-name a_noauxk --manifest results/manifests/a_noauxk.json --eval-every 500 --layers 23,30,35 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 42 --dead-track exact` |
| a_auxk | a | 23,30,35 | 50M | 32,768 (8,192 x 4, l0 8) | 5.1 | `python scripts/09_train_bsf.py --run-name a_auxk --manifest results/manifests/a_auxk.json --eval-every 500 --layers 23,30,35 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 42 --auxk --auxk-alpha 0.03125` |
| a_auxk_paper | a | 23,30,35 | 50M | 32,768 (8,192 x 4, l0 8) | 5.1 | `python scripts/09_train_bsf.py --run-name a_auxk_paper --manifest results/manifests/a_auxk_paper.json --eval-every 500 --layers 23,30,35 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 42 --auxk --auxk-alpha 0.03125 --recipe paper` |
| a_auxk_paper_b4096 (optional) | a | 23,30,35 | 50M | 32,768 (8,192 x 4, l0 8) | 5.1 | `python scripts/09_train_bsf.py --run-name a_auxk_paper_b4096 --manifest results/manifests/a_auxk_paper_b4096.json --eval-every 500 --layers 23,30,35 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 42 --auxk --auxk-alpha 0.03125 --recipe paper --batch-size 4096` |
| a_runnerup_paper (optional) | a | 23,30,35 | 50M | 32,768 (8,192 x 4, l0 8) | 5.1 | `python scripts/09_train_bsf.py --run-name a_runnerup_paper --manifest results/manifests/a_runnerup_paper.json --eval-every 500 --layers 23,30,35 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 42 --auxk --auxk-alpha 0.03125 --recipe paper --auxk-select runner_up` |
| b_topk_s1 | b | 23,30,35 | 100M | 131,072 (131,072 x 1, l0 32) | 41.0 | `python scripts/09_train_bsf.py --run-name b_topk_s1 --manifest results/manifests/b_topk_s1.json --eval-every 500 --layers 23,30,35 --tokens 1e8 --variant vanilla --n-groups 131072 --group-size 1 --l0 32 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1` |
| b_bsf_s4 | b | 23,30,35 | 100M | 131,072 (32,768 x 4, l0 8) | 41.0 | `python scripts/09_train_bsf.py --run-name b_bsf_s4 --manifest results/manifests/b_bsf_s4.json --eval-every 500 --layers 23,30,35 --tokens 1e8 --variant vanilla --n-groups 32768 --group-size 4 --l0 8 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1` |
| b_relu_s1 | b | 30 | 100M | 131,072 (131,072 x 1, l0 32) | 13.7 | `python scripts/09_train_bsf.py --run-name b_relu_s1 --manifest results/manifests/b_relu_s1.json --eval-every 500 --layers 30 --tokens 1e8 --variant relu_topk --n-groups 131072 --group-size 1 --l0 32 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1` |
| c_s2 | c | 30 | 100M | 131,072 (65,536 x 2, l0 16) | 13.7 | `python scripts/09_train_bsf.py --run-name c_s2 --manifest results/manifests/c_s2.json --eval-every 500 --layers 30 --tokens 1e8 --variant vanilla --n-groups 65536 --group-size 2 --l0 16 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1` |
| c_s8 | c | 30 | 100M | 131,072 (16,384 x 8, l0 4) | 13.7 | `python scripts/09_train_bsf.py --run-name c_s8 --manifest results/manifests/c_s8.json --eval-every 500 --layers 30 --tokens 1e8 --variant vanilla --n-groups 16384 --group-size 8 --l0 4 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1` |
| d_topk_seed0 | d | 30 | 50M | 32,768 (32,768 x 1, l0 32) | 1.7 | `python scripts/09_train_bsf.py --run-name d_topk_seed0 --manifest results/manifests/d_topk_seed0.json --eval-every 500 --layers 30 --tokens 5e7 --variant vanilla --n-groups 32768 --group-size 1 --l0 32 --seed 0 --auxk --auxk-alpha 0.03125` |
| d_topk_seed1 | d | 30 | 50M | 32,768 (32,768 x 1, l0 32) | 1.7 | `python scripts/09_train_bsf.py --run-name d_topk_seed1 --manifest results/manifests/d_topk_seed1.json --eval-every 500 --layers 30 --tokens 5e7 --variant vanilla --n-groups 32768 --group-size 1 --l0 32 --seed 1 --auxk --auxk-alpha 0.03125` |
| d_topk_seed2 | d | 30 | 50M | 32,768 (32,768 x 1, l0 32) | 1.7 | `python scripts/09_train_bsf.py --run-name d_topk_seed2 --manifest results/manifests/d_topk_seed2.json --eval-every 500 --layers 30 --tokens 5e7 --variant vanilla --n-groups 32768 --group-size 1 --l0 32 --seed 2 --auxk --auxk-alpha 0.03125` |
| d_bsf_seed0 | d | 30 | 50M | 32,768 (8,192 x 4, l0 8) | 1.7 | `python scripts/09_train_bsf.py --run-name d_bsf_seed0 --manifest results/manifests/d_bsf_seed0.json --eval-every 500 --layers 30 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 0 --auxk --auxk-alpha 0.03125` |
| d_bsf_seed1 | d | 30 | 50M | 32,768 (8,192 x 4, l0 8) | 1.7 | `python scripts/09_train_bsf.py --run-name d_bsf_seed1 --manifest results/manifests/d_bsf_seed1.json --eval-every 500 --layers 30 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 1 --auxk --auxk-alpha 0.03125` |
| d_bsf_seed2 | d | 30 | 50M | 32,768 (8,192 x 4, l0 8) | 1.7 | `python scripts/09_train_bsf.py --run-name d_bsf_seed2 --manifest results/manifests/d_bsf_seed2.json --eval-every 500 --layers 30 --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 2 --auxk --auxk-alpha 0.03125` |
| e_grass_s3 | e | 30 | 100M | 131,070 (43,690 x 3, l0 11) | 17.1 | `python scripts/09_train_bsf.py --run-name e_grass_s3 --manifest results/manifests/e_grass_s3.json --eval-every 500 --layers 30 --tokens 1e8 --variant grassmannian --n-groups 43690 --group-size 3 --l0 11 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1` |
| g_early_topk (optional) | g | ${EARLY_LAYER} | 50M | 32,768 (32,768 x 1, l0 32) | 1.7 | `python scripts/09_train_bsf.py --run-name g_early_topk --manifest results/manifests/g_early_topk.json --eval-every 500 --layers ${EARLY_LAYER} --tokens 5e7 --variant vanilla --n-groups 32768 --group-size 1 --l0 32 --seed 42 --auxk --auxk-alpha 0.03125` |
| g_early_bsf (optional) | g | ${EARLY_LAYER} | 50M | 32,768 (8,192 x 4, l0 8) | 1.7 | `python scripts/09_train_bsf.py --run-name g_early_bsf --manifest results/manifests/g_early_bsf.json --eval-every 500 --layers ${EARLY_LAYER} --tokens 5e7 --variant vanilla --n-groups 8192 --group-size 4 --l0 8 --seed 42 --auxk --auxk-alpha 0.03125` |
| f_toy_calibration | f |  |  |  | 0.0 | `python scripts/16_toy_calibration.py` |
| f_curves | f |  |  |  | 0.0 | `python scripts/15_plot_training.py --run a_noauxk=artifacts/bsf/a_noauxk --run a_auxk=artifacts/bsf/a_auxk --run a_auxk_paper=artifacts/bsf/a_auxk_paper --layers 23,30,35` |
| f_health_splice | f |  |  |  | 8.0 | `python scripts/10_eval_featurizers.py --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer bsf_v1:bsf:${OLD} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --layers 23,30,35 --health-tokens 1e7 --splice-tokens 2e5` |
| f_sweep_health | f |  |  |  | 3.5 | `python scripts/10_eval_featurizers.py --featurizer s1:bsf:results/manifests/b_topk_s1.json --featurizer s2:bsf:results/manifests/c_s2.json --featurizer s4:bsf:results/manifests/b_bsf_s4.json --featurizer s8:bsf:results/manifests/c_s8.json --featurizer grass3:bsf:results/manifests/e_grass_s3.json --featurizer relu:bsf:results/manifests/b_relu_s1.json --layers 30 --out results/eval_sweep` |
| f_seed_health | f |  |  |  | 1.5 | `python scripts/10_eval_featurizers.py --featurizer topk0:bsf:results/manifests/d_topk_seed0.json --featurizer topk1:bsf:results/manifests/d_topk_seed1.json --featurizer topk2:bsf:results/manifests/d_topk_seed2.json --featurizer bsf0:bsf:results/manifests/d_bsf_seed0.json --featurizer bsf1:bsf:results/manifests/d_bsf_seed1.json --featurizer bsf2:bsf:results/manifests/d_bsf_seed2.json --layers 30 --out results/eval_seeds` |
| f_block_rank | f |  |  |  | 1.5 | `python scripts/11_block_rank.py --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer bsf_v1:bsf:${OLD} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --layers 23,30,35 --tokens 1e6 --control-from topk` |
| f_block_rank_sweep | f |  |  |  | 0.8 | `python scripts/11_block_rank.py --featurizer s1:bsf:results/manifests/b_topk_s1.json --featurizer s2:bsf:results/manifests/c_s2.json --featurizer s4:bsf:results/manifests/b_bsf_s4.json --featurizer s8:bsf:results/manifests/c_s8.json --featurizer grass3:bsf:results/manifests/e_grass_s3.json --layers 30 --tokens 1e6 --control-from s1 --out results/block_rank_sweep` |
| f_block_rank_relu | f |  |  |  | 0.3 | `python scripts/11_block_rank.py --featurizer relu:bsf:results/manifests/b_relu_s1.json --featurizer s4:bsf:results/manifests/b_bsf_s4.json --layers 30 --tokens 1e6 --control-from relu --out results/block_rank_relu` |
| f_raw_scan | f |  |  |  | 0.1 | `python scripts/12_units.py --part weekday --source templates --featurizer raw:raw --layers all --out results/units_raw_scan` |
| f_units | f |  |  |  | 1.0 | `python scripts/12_units.py --part both --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer bsf_v1:bsf:${OLD} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --layers 23,30,35 --tokens 2e6` |
| f_units_early (optional) | f |  |  |  | 0.4 | `python scripts/12_units.py --part both --featurizer raw:raw --featurizer topk:bsf:results/manifests/g_early_topk.json --featurizer bsf4:bsf:results/manifests/g_early_bsf.json --layers ${EARLY_LAYER} --tokens 2e6 --out results/units_early` |
| f_downstream | f |  |  |  | 1.0 | `python scripts/13_downstream_kle.py --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer bsf_v1:bsf:${OLD} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --kle-out ${KLE_OUT} --kle-run ${KLE_RUN} --labels ${KLE_OUT}/labels_rejudged.json --variant last --layers 23,30,35 --also-per-layer --boot 20000` |
| f_downstream_L30 | f |  |  |  | 0.4 | `python scripts/13_downstream_kle.py --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --featurizer relu:bsf:results/manifests/b_relu_s1.json --kle-out ${KLE_OUT} --kle-run ${KLE_RUN} --labels ${KLE_OUT}/labels_rejudged.json --variant last --layers 30 --boot 20000 --out results/downstream_L30` |
| f_repro | f |  |  |  | 0.5 | `python scripts/13_downstream_kle.py --featurizer gscope:gemmascope:variants=${GS} --kle-out ${KLE_OUT} --kle-run ${KLE_RUN} --labels ${KLE_OUT}/labels_rejudged.json --layers 23-35 --tag repro` |
| f_probe | f |  |  |  | 0.5 | `python scripts/14_transfer_probe.py --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer bsf_v1:bsf:${OLD} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --id-data ${ID} --ood-data ${OOD} --layers 23,30,35 --n-inputs 100,400 --seeds 0,1,2,3,4` |
| f_probe_L30 | f |  |  |  | 0.3 | `python scripts/14_transfer_probe.py --featurizer raw:raw --featurizer gscope:gemmascope:variants=${GS} --featurizer topk:bsf:results/manifests/b_topk_s1.json --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --featurizer relu:bsf:results/manifests/b_relu_s1.json --id-data ${ID} --ood-data ${OOD} --layers 30 --n-inputs 100,400 --seeds 0,1,2,3,4 --out results/probe_L30` |

Totals (GPU-h, estimate): a 14.2, b 95.6, c 27.3, d 10.2, e 17.1, f 19.4; all 183.7.
Optional runs, in addition: a 10.2, f 0.4, g 3.4; all 14.1.
<!-- plan-table:end -->

### Cost model

`GPU-h = 21 x (atoms / 131,072) x (tokens / 200M) x layers x 1.3 (AuxK) x 1.25 (Grassmannian)`.

- 21 GPU-h per layer is the cost of the earlier run at 131,072 atoms and 200M tokens.
- 1.25 is the ratio measured on the earlier Grassmannian pilot.
- 1.3 for AuxK is an assumption. It has not been measured.
- The model is linear. `--layers-per-pass 1` adds Gemma forwards that it does not count.
- Evaluation figures (group f) are rough estimates. Script 10 encodes and decodes
  densely: about 37 GPU-minutes per sparse featurizer of 131,072 atoms and layer on 10M
  tokens, plus the Gemma forwards.
- Scripts 10 to 12 hold Gemma and every listed dictionary on one card: about 45 to 50 GB
  for `f_health_splice` as written, so an 80 GB card. On a smaller card, list fewer
  featurizers per call. The featurizers do not need to be loaded together: a call with
  one featurizer gives the same numbers as a call with all of them, provided every call
  gets the same explicit `--skip-rows`, `--health-tokens` and `--splice-tokens` (or
  `--tokens`) and its own `--out`. With `--skip-rows auto` the held-out rows depend on
  which runs are listed, so separate calls would read different text. Two rules when
  splitting: script 11 needs the `--control-from` featurizer in the same call as the
  block featurizers, and script 12 needs a block featurizer in the same call as a
  scalar one to report its `matched` sets. Scripts 13 and 14 load one dictionary at a
  time and do not load Gemma. The shared skip, without loading Gemma:

  ```bash
  python - <<'EOF' | tail -n 1
  import glob, os
  from bsf_text.bsf import load_manifest
  from bsf_text.config import load_config
  from bsf_text.evaltext import resolve_skip_rows
  cfg = load_config(None)
  paths = sorted(glob.glob("results/manifests/*.json")) + [p for p in [os.environ.get("OLD")] if p]
  ctx = int(cfg.eval.text.ctx or cfg.bsf.train.ctx)
  print(resolve_skip_rows("auto", [load_manifest(p) for p in paths], cfg, ctx)["skip_rows"])
  EOF
  ```
- A run can be trained one layer first and extended later: call script 09 with the
  preset's flags and `--layers 30`, then run the preset itself. With `--seed` the
  weights are the same as training all layers in one call.
- `--recipe paper` on `run_plan.py` reaches groups b to e and the optional group g.

### Training options (script 09)

| flag | meaning |
|---|---|
| `--seed N` | Changes the initialisation and the shuffle order. The text stream stays the same. With `--seed`, each layer's initialisation depends on (seed, layer) only, not on which layers share the run or on a resume. Without it the old behaviour is kept: the initialisation follows the order in which layers are built. |
| `--recipe paper` | lr 1e-4, cosine decay to 1e-5, 2000 warm-up steps, batch 8192. Applied first; single flags override it. |
| `--lr`, `--batch-size`, `--schedule onecycle\|cosine`, `--lr-end`, `--warmup-steps` | Single settings. |
| `--auxk` | Turn the auxiliary loss on. Forces exact dead tracking. |
| `--auxk-select dead\|runner_up` | Which blocks reconstruct the residual (see Definitions). |
| `--auxk-k N`, `--auxk-alpha X` | Number of aux blocks; weight of the aux loss. Every AuxK preset passes `--auxk-alpha 0.03125`. |
| `--dead-track sampled\|exact` | `sampled` is the old check every 10 steps. `exact` checks every step. |
| `--dead-window-tokens N` | A block is dead if it has not fired in this many tokens. |
| `--eval-every N` | Held-out nMSE in the log every N steps. Presets use 500. |
| `--variant relu_topk` | The ReLU-TopK SAE. Needs `--group-size 1`. |

Every preset has its own run name and its own manifest (`results/manifests/<name>.json`).
Do not use `--pilot` with block size 1: it sets 8,192 blocks, which is 8,192 atoms.
A checkpoint is refused if the options differ from the ones it was trained with.

### What each script writes

| script | needs | output directory | files |
|---|---|---|---|
| `09_train_bsf.py` | Gemma, GPU, text stream | `artifacts/bsf/<run>/` | weights, `train_log.jsonl`, `eval.json`, manifest |
| `15_plot_training.py` | logs only | `results/figures/` | `training_curves.png`, `.csv` |
| `10_eval_featurizers.py` | Gemma, GPU, text stream | `results/eval/` | `featurizer_eval.json`, `.csv`, `splice_rows_L<l>.npz`, two figures |
| `11_block_rank.py` | Gemma, GPU, text stream | `results/block_rank/` | `block_rank.json`, `.csv`, per-layer `.npz`, histogram |
| `12_units.py` | Gemma, GPU, text stream | `results/units/` | `topk_*.npz`, `contexts_*.jsonl`, `known_answer.json`, csv, figures |
| `13_downstream_kle.py` | weights, cached residuals | `results/downstream/` | `downstream.json`, `.csv`, `paired.csv`, figure |
| `14_transfer_probe.py` | weights, cached residuals | `results/probe/` | `transfer_probe.json` and three csv files |
| `16_toy_calibration.py` | CPU only | `results/toy_calibration/` | `toy_calibration.json`, `.csv`, `.png` |

Result files store repo-relative paths or file names only. `artifacts/` is not committed;
`run_config.json` there records the command line as typed.

## Definitions

**Normalisation.** `x_n = (x - mu) * s` with `s = sqrt(d / E||x - mu||^2)`, so
`E||x_n||^2 = d`. Codes are returned in raw units. The BSF paper [1], as we read it,
normalises `E||x|| = sqrt(d)`; we found no mean subtraction in it. We subtract the mean
because the BSF has no decoder bias. `eval.json` stores `xn_mean_norm_over_sqrt_d`, the
ratio between the two conventions.

**nMSE.** `sum ||x - x_hat||^2 / sum ||x - mean(x)||^2` on held-out tokens.

**Dead fraction.** There are three numbers. Always say which one you report.

| name | where | definition |
|---|---|---|
| `dead_frac` in the manifest and in `eval.json` | trainer | Blocks that never fire on the held-out slice of 65,536 tokens. |
| `dead_frac_train_window` in `eval.json`, `dead_frac` in the log | trainer | Blocks with no activation in the last `dead_window_tokens` (10M) training tokens. Checked every 10 steps (`sampled`) or every step (`exact`). Before the first window has passed, the logged value is the share of blocks that have never fired so far. It starts near 1 and is not comparable with later values. |
| `dead_frac`, `dead_curve` | script 10 | Units with no non-zero code in the held-out tokens examined: after 65,536, 262,144, 1,048,576 and 4,194,304 tokens, and at the end (10M by default). The same tokens for every featurizer. |

The first number is not comparable with the others. With 32,768 blocks and 8 active
blocks per token, an average block is expected to fire 16 times in 65,536 tokens. A rare
but living block looks dead on that slice. Dead-fraction figures from the earlier run
used this first definition. Use the script 10 curve to compare featurizers.

**AuxK.** `a` = codes before the TopK, `e` = the residual of the main reconstruction,
not differentiated. A second set of `k` blocks reconstructs `e`:
`aux = mean((e_hat - e)^2) / mean((e - mean_batch(e))^2)`, `loss = recon + alpha * aux`.
- `dead` (default): the `k` largest blocks among the dead ones (Gao et al. 2024 [2]).
- `runner_up`: the blocks ranked `l0+1` to `l0+k`, dead or not (our reading of the BSF
  paper [1]).
- Weight: the default is `alpha = 1 / (l0 * S)`, one over the number of active
  coordinates. At S=1 this is 1/32, the value of Gao et al. [2]. The BSF paper, as we read
  it, uses `1/l` with `l` counted in blocks. With that rule the S=4 BSF would get 1/8 and the S=1 baseline
  1/32, at the same 32 active coordinates, and the two arms would differ in more than
  the block size. So all arms use one value: every preset passes `--auxk-alpha 0.03125`.
  `--auxk-alpha 0.125` gives the paper's rule at `l0 = 8`.
- Budget: `k = max(l0, 512 // S)` blocks for `dead`, i.e. 512 coordinates, rounded down
  to whole blocks (510 at S=3); `k = l0` for `runner_up`.
- Nothing is dead before the first window has passed. With the default 10M-token
  window, AuxK does nothing in the first 10M tokens of a run.

**Cosine schedule.** `W = min(warmup_steps, T // 2)`. For step `s < W`:
`lr * (s + 1) / W`. After that: cosine from `lr` to `lr_end`, reached at the last step.

**ReLU-TopK.** `z = TopK(relu((x - b_dec) W_enc + b_enc))`, `x_hat = z W_dec + b_dec`.
A token has at most `l0` non-zero codes, and exactly `l0` when at least `l0`
pre-activations are positive.

**Held-out text.** Rows of the training stream that come after the rows the listed BSFs
read. The tokenised rows are cached in `artifacts/`, keyed by the skip and not by the
number of rows, so scripts 10, 11 and 12 with the same featurizers tokenise the stream
once. The rule (`--skip-rows auto`):
- A run made with this version records how many rows it read, across resumes
  (`rows_consumed` and `eval_rows`, in the manifest and in `eval.json`). The skip is the
  largest such count over all listed runs and layers, plus two forward batches.
- A resume matters: it refills the shuffle buffer from fresh rows, so an interrupted run
  reads further than its token budget says.
- An older run has no record. Then the skip is its token budget plus 64 shuffle buffers
  (`eval.text.resume_margin_buffers`), and a warning names the run. For old runs the
  bound is an estimate that covers about 64 resumes; if the run was resumed more often,
  set `--skip-rows` by hand. Skipping only tokenises, so the large margin is cheap.
- `--skip-rows INT` always overrides.
- Scripts 10, 11 and 12 write `skip_rows`, `skip_rows_estimated` and
  `skip_rows_estimated_for` (the run names) into their result files.

**Spliced-in loss.** Rows are `[BOS]` plus 1,023 tokens. At one layer, the block output
at every position except BOS is replaced, and the model's own logits give the next-token
cross-entropy `CE`: the mean of `-log p(token t+1)` over positions t = 1 to 1,022 of every
row. Position 0 (BOS, never replaced) and the last position (no next token) are not scored.
- `delta_ce = CE_spliced - CE_clean`
- `flr_zero = (CE_zero - CE_spliced) / (CE_zero - CE_clean)`, zero = replace by 0
- `flr_mean = (CE_mean - CE_spliced) / (CE_mean - CE_clean)`, mean = replace by the mean residual
- Intervals: bootstrap over rows.
- Self-check, before the long passes: on the first batch, at every layer, the residual
  is spliced back unchanged. The loss must not move by more than `--raw-tol` (default
  1e-6 nats per token; not 0, because two bf16 GPU forwards need not be bit-identical).
  A listed `raw` featurizer is checked again on all rows: nMSE 0, `delta_ce` 0 and both
  ratios 1, within the same tolerance.

**Block effective dimension.** For a block with atoms `D` and active codes `z`:
`L = (D D^T)^(1/2)`, `v = z L`, `M = mean(v^T v)` with eigenvalues `lam`.
- `pr_out = (sum lam)^2 / sum lam^2`, the participation ratio of what the block writes.
- `sr_out = sum lam / max lam`.
- `pr_code` is the same in code coordinates. It depends on the basis; it is shown for contrast.
- `line_index`: 0 if the directions are spread continuously, 1 if they are separate
  lines. A participation ratio of 2 cannot tell these apart. It is computed on whitened
  outputs, `w = v M^(-1/2)`, then normalised. Whitening maps separate lines to orthogonal
  lines at any angle, and any Gaussian cloud to a round one. Without it, two features
  that never fire together but have similar atoms would read as one continuous feature.
  Directions with less than 1e-3 of the top eigenvalue are dropped before whitening.
  The data is read twice, because `M` must be known first.
- Whitening also hides how little variance a direction carries. One feature with 4%
  noise across it has `pr_out` 1.003 and `line_index` 0, like a circle. So the index is
  read only for multi-dimensional blocks, `pr_out > 1.5` (`--multi-dim-threshold`).
  The summary gives `line_index` and `line_dim` (the whitened dimension) over those
  blocks only, and three shares of the blocks with enough samples:
  `frac_multi_dim` (`pr_out > 1.5`), `frac_continuous` (multi-dimensional and
  `line_index < 0.2`), `frac_bundled` (multi-dimensional and `line_index > 0.8`).
  The per-block `.npz` files keep every value, unfiltered.
- Blocks active on fewer than `--min-count` tokens are left out and counted.
- `presence` (needs the un-gated encoder output of a block): of the tokens on which the
  block's un-gated output norm is at least half its RMS norm over active tokens, the
  share on which the block is on. Near 1: the block is on whenever it reads something
  strong, as for a feature that is present or absent. Low: the block is on only for the
  top of a continuous range of read-outs. `frac_present_continuous` is the share of
  blocks that are continuous and have `presence > 0.5`.
- Controls, all through the same pipeline and in the same files:
  - `untrained_<name>`: a BSF of the same shape and initialisation, not trained, with the
    trained one's normalisation.
  - From the S=1 featurizer `--control-from`, per block size S: `random_sparse_S<S>` and
    `coactive_sparse_S<S>` (random groups of living units; greedy groups of units that
    fire together), with the gated codes. A member that did not fire is exactly 0, so
    these read "bundled" by construction.
  - `random_dense_S<S>` and `coactive_dense_S<S>`: the same groups with the un-gated
    encoder output of every member. This is the kind of code a real block has, so these
    are the like-for-like controls.
- **What script 11 can and cannot show.** It describes blocks. Alone it cannot show that
  a BSF found multi-dimensional features. `scripts/16_toy_calibration.py` trains an S=1
  featurizer and BSFs on synthetic data where the answer is known: a world with only
  one-dimensional features (`lines`), one with planted 2-D circles (`circles`), one with
  planted 2-spheres; with little superposition (`uncrowded`) and with much (`crowded`).
  The truth is the share of blocks whose atoms span a planted plane. With the defaults
  (seed 0; the script writes the full table):

  | regime, block size | statistic | trained, `lines` | trained, `circles` | truth, `circles` | largest error over BSF, untrained and dense controls |
  |---|---|---|---|---|---|
  | uncrowded, S=2 | `frac_continuous` | 0.00 | 0.32 | 0.25 | 0.57 (untrained BSF reads 0.57, holds no circle) |
  | uncrowded, S=2 | `frac_present_continuous` | 0.00 | 0.25 | 0.25 | 0.05 (precision 1.00, recall 1.00) |
  | uncrowded, S=4 | `frac_continuous` | 0.16 | 0.43 | 0.43 | 0.95 (untrained BSF) |
  | uncrowded, S=4 | `frac_present_continuous` | 0.00 | 0.00 | 0.43 | 0.43 (recall 0.00) |
  | crowded, S=2 and S=4 | `frac_continuous` | 0.99, 1.00 | 0.99, 1.00 | 0.00 | 0.99, 1.00 |
  | crowded, S=2 and S=4 | `frac_present_continuous` | 0.02, 0.00 | 0.00, 0.00 | 0.00 | 0.08, 0.12 |

  So: `frac_continuous` is wrong in every setting and is not evidence of anything. It is
  high for an untrained BSF and for the dense controls. `frac_present_continuous` is
  right in one setting only, block size 2 with little superposition. At block size 4 a
  block holds a circle together with other features and the statistic misses it. In the
  crowded regime no featurizer recovers the planted circles (neither the BSF nor the
  S=1 featurizer), and no statistic can tell. The co-active dense control holds planted
  circles too (0.22 of its pseudo-blocks at S=2, read correctly as 0.22): the S=1
  featurizer spans the same planes with pairs of units. Our main arm is block size 4 on
  a language model, so a claim about manifolds cannot rest on script 11. It has to rest
  on the comparison with the untrained and dense controls AND on the known-answer search
  (script 12). `block_rank.json` carries this note under `reading`.
- `tests/test_block_rank.py` and `tests/test_toy_calibration.py` hold small versions of
  these checks.

**Weekday and month search.** For a unit: precision = share of its firings that are on
class tokens; recall = share of class tokens it fires on. The selected units are the
block with the best F1 (BSF), every unit with precision >= 0.5 and >= 20 class firings
(SAE), or all dimensions (Raw). The class centroids of the selected units' output are
projected on their top two principal axes. `adjacent_correct` counts neighbours on the
circle that are also neighbours in the calendar; `perm_p` is its permutation p-value,
`(count + 1) / (permutations + 1)`. Precision counts firings on the same tokens the class
tokens come from: the scanned text, the templates, or both (`--source`).
There is no circle score in two cases, and the result says which: `missing_classes` (a
class has no token on which the selected units write anything; a set of units that covers
6 of 7 weekdays gets no score), and `collinear` (the centroids lie on one line, which is
what a single scalar unit gives; there the permutation p-value is not valid). `var_pc2`
is the share of the top-two centroid variance on the second axis: 0.5 for a circle, near
0 for a line. For the 7 weekdays `perm_p` cannot be much below 0.003: 14 of the 5,040
orders are perfect. One p-value is computed per featurizer, layer, set and selection
rule, with no adjustment for their number.

These selection rules are not equal: a BSF gets one block, an SAE gets every selective
unit. `known_answer.json` therefore also has `matched`: for each S=1 featurizer, the
best S' units by F1 against the best block of S' coordinates, and the best 3 S' units
against the best 3 blocks, for every block size S' in the run. Compare those.

**Energy.** `F` = feature matrix at one layer (Raw: the residual). Centroid rows are the
sampled generations judged correct. `E_i = ||F_i - mu_-q(i)||^2`, where `mu_-q` is the
centroid without the rows of generation i's own question. The row score is the plain
mean of `E` over the layer set. The question score is the mean over the question's
sampled generations.

**Downstream metrics.** One point per question. Label: the most-likely answer is wrong.
- `auroc_energy`, and `auroc_both` for a logistic regression on KLE and energy
  (5-fold, repeated, out-of-fold); `gain = auroc_both - auroc_kle`.
- `spearman_kle`, and the partial version given answer length and accuracy.
- `s0_auroc`, `s0_cohens_d`: wrong against correct, per sampled generation.

**Bootstrap.** 2,000 resamples of questions, drawn once and shared by all featurizers
and metrics. A per-generation metric uses all rows of the drawn questions. Intervals
are the 2.5 and 97.5 percentiles. For two featurizers, the difference is computed on
the same resample each time; `p_boot = min(1, 2 (min(#{d <= 0}, #{d >= 0}) + 1) / (B + 1))`.
A featurizer against itself gives exactly 0. `paired.csv` holds many such p-values
(featurizer pairs x layer sets x metrics); `p_boot` is unadjusted, `p_holm` is the
Holm adjustment over all rows of the file.
`p_boot` cannot be below `2 / (B + 1)`, so `p_holm` cannot be below
`rows x 2 / (B + 1)`. With the default 2,000 resamples and the 280 rows of
`f_downstream` (5 featurizers, 4 layer sets, 7 metrics) that floor would be 0.28: no
difference could pass 0.05 after adjustment, whatever the data. The plan therefore runs
`f_downstream` and `f_downstream_L30` with `--boot 20000` (floors 0.028 and 0.007).
Script 13 prints a warning and writes the floor to `paired_p_floor` in the JSON. The transfer-probe file `transfer_probe_paired.csv` has `p_boot`
only, with no adjustment for the number of rows.

**Transfer probe.** Candidates are all units of the chosen layers. Selection uses the
train split only: the absolute Cohen's d between the classes. `norm`: n units give n
inputs. `coords`: `n // S` units give `(n // S) * S` inputs. Raw uses `coords` only;
Gemma Scope and `relu_topk` use `norm` only. The probe is the pipeline's L1 logistic
regression, fitted once per seed, tested in distribution and on the second corpus
without refitting. `raw_full` is a reference row on all dimensions and is not matched.
All AUROCs are fractions (`id_auc`, `ood_auc`, also in `raw_full`); only the nested
`raw_full.id` and `raw_full.ood` blocks are the earlier pipeline's metrics, in percent.
The summary reports the AUROC of the first seed with its row-bootstrap interval
(`id_auc`, `id_ci_lo`, `id_ci_hi`, same for `ood`). The mean and sd over seeds are in
`id_seed_mean`, `id_seed_sd`. Features and data split are fixed, so a seed only changes
the cross-validation folds. The sd reflects the choice of C and nothing else.

## Limits

- **One model.** Gemma-2-9B only. Three layers (23, 30, 35) in the main comparison.
- **Seeds** change the initialisation and the shuffle order. They do not change the text.
  Probe seeds only re-pick C. With one seed, the S=1 and S=4 arms of equal atom count
  start from the identical decoder matrix (a paired initialisation). The seed spread is
  measured at pilot size only (group d, read by `f_seed_health`); the main arms have one
  seed each.
- **The S=1 baseline of the main comparison is not a standard TopK SAE.** It is the BSF
  code at block size 1: signed codes, no ReLU, no decoder bias. The standard ReLU-TopK
  SAE [2] is trained at layer 30 only (`b_relu_s1`) and enters the layer-30 evaluations.
- **Dead fractions change with the definition**, not only with training (see above).
- **"Paper recipe" means learning rate, schedule, batch size and AuxK only.** The paper
  also constrains each decoder block to Frobenius norm 1, uses a scaled encoder
  initialisation and re-orthogonalises Grassmannian frames every 20 steps. The vendored
  code has unit norm per atom, a plain tied initialisation and a QR on every forward.
  These are not changed here.
- **The paper recipe is a different regime at our budgets.** At 50M tokens and batch
  8192 a run has about 6,100 steps, so 2,000 warm-up steps are a third of it. The
  optional preset `a_auxk_paper_b4096` keeps the batch at 4096 to separate recipe from
  number of updates.
- **AuxK defaults are not tuned.** AuxK may help blocks less than scalar latents: in the
  unit-test toy, planted dead scalar latents come back, while for blocks of size 2 the
  test only asserts that the dead encoders grow. Report the dead fraction of both arms
  next to every result.
- **Block rank in code coordinates depends on the basis.** Use `pr_out`.
- **Script 11 does not test for manifolds.** On synthetic data with a known answer,
  `frac_continuous` is wrong in every setting and `frac_present_continuous` is right
  only at block size 2 with little superposition (see "Block effective dimension").
- **Downstream numbers will differ from the earlier analysis.** That analysis used the
  13 layers 23 to 35. The default here is 23, 30, 35. The plain mean over layers is
  dominated by the deepest layer; `--also-per-layer` writes each layer too. The preset
  `f_repro` (Gemma Scope, `--layers 23-35`) must reproduce the earlier analysis when it
  is given the same corpus, cached position and labels: AUROC of the energy 0.7076, of
  KLE 0.8666, of both 0.8750, Spearman 0.427. These four numbers come from the authors'
  earlier, unpublished analysis; they are targets for a reproduction, not results of
  this repository. If they are not reproduced, find out why first. KLE is Kernel
  Language Entropy (Nikitin et al. 2024 [5]).
- **Weekday and month.** The known result (Engels et al. 2024 [3]) comes from early and
  middle layers of other models. New BSFs exist only at layers 23, 30 and 35. Run the Raw scan over all layers
  first (`f_raw_scan`). If Raw shows no circle at these layers, the search can only say
  "not found at these layers". "May" is also a common word.
- **Spliced loss** replaces all positions of a 1,024-token row. Gemma Scope was trained
  elsewhere; its numbers here need not match published ones. Zero ablation gives a very
  large loss, so `flr_mean` is the more informative ratio.
- **Held-out text** is exact only for runs that recorded the rows they read. For older
  runs it is an estimate (see Definitions). For a run trained on another corpus, or
  with another buffer size and no record, set `--skip-rows` by hand.
- **Transfer probe selection** is not the HalluSAE C-DLA selection. Earlier probe numbers
  are not reproduced by it. `--select cdla` exists but was only tested with a random
  unembedding matrix.
- **ReLU-TopK** differs from Gao et al.: the decoder is renormalised after each step
  without gradient projection, and the pre-bias starts at the data mean.
- **Pickles.** Script 13 reads `uncertainty_measures.pkl`. Loading a pickle runs code.
  Use your own files only.
- **Old runs.** Checkpoints and manifests written under the package's earlier name load
  (`tests/test_backcompat.py`). A manifest of another repo root is resolved by walking up
  from the manifest file (at most 4 levels). Evaluate old runs; do not resume them from here.
- **GPU memory is estimated, not measured on a GPU.** Counting live tensors on a CPU
  gives about 48 to 50 GB at batch 4096 with AuxK at 131,072 atoms next to Gemma, and 64
  to 67 GB with `--recipe paper`. AuxK only starts after the dead window (10M tokens),
  so an out-of-memory error would appear 1 to 1.5 hours into a run. The steps under
  "Check first on the GPU machine" make it appear in minutes.
  One tensor of codes is batch x atoms x 4 bytes: 2.1 GB
  at batch 4096 and 131,072 atoms, 4.3 GB at batch 8192 (`--recipe paper`). A training
  step holds several of them, with their gradients, next to about 11 GB of weights and
  Adam state per dictionary. AuxK in `dead` mode copies the codes of the dead blocks:
  nothing when no block is dead, up to three more code-sized tensors when all are.
  Try `--recipe paper` at 131,072 atoms with `--max-steps 50` before a long run.
- **Grassmannian** encoding re-runs a QR of the whole decoder on every call. The
  evaluation scripts encode in chunks to limit this.

## Check first on the GPU machine

The tests cannot cover Gemma loading, the text stream, the Gemma Scope download or GPU
memory. These are the first GPU steps, in this order:

1. `python scripts/run_plan.py --group a,b,c,d,e --dry-run --execute`
   Every preset parses and prints its plan. Nothing is loaded.
2. `python scripts/00_smoke_test.py --part model`
   Gemma loads, generates and its activations are captured.
3. `python scripts/09_train_bsf.py --run-name mem_s1 --manifest results/manifests/mem_s1.json --layers 30 --tokens 1e8 --variant vanilla --n-groups 131072 --group-size 1 --l0 32 --seed 42 --auxk --auxk-alpha 0.03125 --layers-per-pass 1 --dead-window-tokens 200000 --max-steps 300`
   This line checks loading, speed and the resume, but NOT the AuxK memory: at the start
   of training almost every unit fires within 200,000 tokens, so nothing is dead and
   `n_aux` stays 0. For the AuxK memory, run it once more under a new name with
   `--dead-window-tokens -1 --max-steps 60`: every block then counts as dead on every
   step (`n_dead` equals the number of blocks in the train log), which is the upper bound
   of what AuxK can allocate. `--dead-window-tokens 0` marks the blocks that did not fire
   on the previous step, a lighter case. Check `n_aux` > 0 and the peak GPU memory. In a
   real run the cost follows `n_dead` at the moment AuxK starts (10M tokens in).
   Run the first line again to test the resume. Repeat with `--recipe paper` and new
   names if that recipe may be used.
   The trainer refuses to start unless GPU 0 has `bsf.train.min_free_gb` free. The default
   of 70 is sized for two full-size layers per pass. On a smaller card lower it in
   `configs/default.yaml` (`run_plan.py` does not forward `--config`); one 48 GB card ran
   131,072 atoms at one layer per pass with 44.
4. The same with `--variant grassmannian --n-groups 43690 --group-size 3 --l0 11 --max-steps 100`
   (and new names) for the seconds per step. Then delete the `mem_*` artifacts and manifests.

After these, before the evaluations:

5. `python scripts/00_smoke_test.py --part bsf --manifest results/manifests/<run>.json --data $ID`
   checks a finished run against the smoke gates without a config copy.
6. `python scripts/10_eval_featurizers.py --featurizer raw:raw --layers 30 --health-tokens 1e5 --splice-tokens 2e4 --skip-rows 0`.
   The Raw self-check runs first and must pass. If it fails by a tiny amount on the GPU,
   read the printed difference before raising `--raw-tol`.
7. `f_repro` must reproduce the earlier numbers before any new downstream number is read.

## The earlier pipeline (scripts 00 to 07)

The HalluSAE pipeline with BSFs is unchanged: Stage I energy zone (`03`), Stage II
contrastive logit attribution (`04`), Stage III L1 probe (`05`), dense control (`06`).

```bash
python scripts/00_smoke_test.py --part model          # Gemma load, generation, capture
python scripts/09_train_bsf.py                        # trains BSFs (config: bsf.train)
python scripts/00_smoke_test.py --part bsf --data $ID
python scripts/03_run_stage1.py --data $ID --bootstrap 200
python scripts/04_run_stage2.py --data $ID
python scripts/05_run_stage3.py --id-data $ID --ood-data $OOD
python scripts/06_dense_control.py --id-data $ID --ood-data $OOD --zone bsf
```

- `01_build_datasets.py`, `07_rejudge_labels.py` and `02_cache_activations.py` build the
  labelled data and the activation cache. They are needed only if the original run's
  files are not reused (`reuse:` in the config).
- Stage I needs every layer from 0 up for `stage1.zone_mode: localize`. With fewer
  layers use `original`, `paper` or `fixed`.
- The trainer streams `HuggingFaceFW/fineweb` (`sample-10BT`). Names of the evaluation
  corpora are refused by an assertion.
- All three stages work at block size 1. There, `coords` and `proj` probe features are
  the same up to sign, and `block_norm` is the absolute value.

## Licence

MIT. `LICENSE` at the root of this repository covers everything here except the vendored
code. `src/bsf_text/_vendor/bsf/` holds Goodfire's BSF code, also under the MIT licence
("Copyright (c) 2025 Goodfire"); its `LICENSE` travels with it:
- the upstream `LICENSE` is copied verbatim beside the code;
- `VENDORED.md` gives the upstream URL, the commit `219f121ea82d2b19200d1dac918396e6058d7eb9`,
  the sha256 of each file, and the deviations.

`base.py`, `vanilla.py`, `grassmannian.py`, `group_lasso.py`, `kernels.py` and
`train.py` are byte-identical to upstream. Only `__init__.py` is trimmed: it does
not import upstream's `data` (which loads a DINO `.npy` at import time) or `viz`
(matplotlib). `data.py` and `viz.py` are not vendored. `tests/test_repo_hygiene.py`
checks the hashes. AuxK, the schedules and the ReLU-TopK SAE live outside the vendored
directory. `gemma_scope.py` and `kle_io.py` are adapted from the authors' earlier analysis
code, with a note at the top of each file.

## References

1. Fel, Kowal and Byun, 2026. Goodfire block-sparse featurizers. arXiv:2606.25234. Blog
   post: "Uncovering Neural Geometry in Vision Models With Block-Sparse Featurizers".
   Code: https://github.com/goodfire-ai/block-sparse-featurizer
2. Gao et al., 2024. "Scaling and evaluating sparse autoencoders". arXiv:2406.04093.
3. Engels et al., 2024. "Not All Language Model Features Are Linear". arXiv:2405.14860.
4. Lieberum et al., 2024. "Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on
   Gemma 2". arXiv:2408.05147.
5. Nikitin et al., 2024. "Kernel Language Entropy: Fine-grained Uncertainty Quantification
   for LLMs from Semantic Similarities". arXiv:2405.20003.
