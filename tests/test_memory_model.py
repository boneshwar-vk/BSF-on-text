"""The tensor count behind bsf_text/memory.py.

A real training step (LayerTrainer on the CPU) runs under the PyTorch profiler, which
reports every allocation and every release of tensor memory. Adding them up in time
order gives the largest number of bytes that were alive at once. The weights, their
gradients and the two Adam moments are subtracted: what is left is the `step` part of
the estimate (and, with every block dead, `step` plus `auxk`).

The sizes are small, but the proportions are those of a full-size run: 32 atoms per
batch row and d / batch = 0.875 (131,072 atoms, d = 3584, batch 4096), or twice that for
batch 2048. Every term of the count is a multiple of batch x atoms or of atoms x d, so the
count in units of a code tensor does not depend on the scale.

This is a count on the CPU. A GPU has the same tensors but its own kernels and its own
allocator; scripts/run_plan.py --group m measures there.
"""
import warnings
from types import SimpleNamespace

import pytest
import torch

from bsf_text.bsf_train import LayerTrainer
from bsf_text.memory import step_bytes

TOL = 0.08          # the model reproduces the count this closely


def tensor_peak(fn) -> int:
    """Largest number of tensor bytes alive at once while fn() runs (CPU allocator).
    Everything fn allocates is allocated inside the profile, so every release is seen."""
    from torch.profiler import ProfilerActivity, profile
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            fn()
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
    if not events:
        pytest.skip("this PyTorch build reports no memory events to the profiler")
    cur = peak = 0
    for e in sorted(events, key=lambda e: e.start_ns()):
        cur += e.nbytes()
        peak = max(peak, cur)
    return peak


def counted_step(variant, G, S, N, d, frac=None) -> int:
    """Bytes of one training step above weights, gradients and Adam moments. frac None:
    AuxK on but nothing dead (the base step). Otherwise every block is dead and the aux
    term uses `frac` of the batch."""
    x = torch.randn(4 * N, d, generator=torch.Generator().manual_seed(0))
    box = {}

    def run():
        b = SimpleNamespace(variant=variant, n_groups=G, group_size=S, l0=max(1, 32 // S))
        ax = SimpleNamespace(enabled=True, k=max(b.l0, (G * S // 256) // S), alpha=0.03125,
                             select="dead", batch_frac=1.0 if frac is None else frac)
        t = SimpleNamespace(lr=1e-4, warmup=0.05, snr=0.0, batch_size=N, dead_track="exact", auxk=ax,
                            dead_window_tokens=10 ** 9 if frac is None else -1)
        torch.manual_seed(0)
        tr = LayerTrainer(0, b, t, d, total_steps=100, device="cpu")
        tr.set_norm(torch.zeros(d), 1.0)
        box["params"] = sum(p.numel() for p in tr.model.parameters()) * 4
        for i in range(3):                           # from the second step on Adam's moments exist
            info = tr.train_step(x[i * N:(i + 1) * N])
        box["n_dead"] = info["n_dead"]
    peak = tensor_peak(run)
    assert box["n_dead"] == (0 if frac is None else G)
    return peak - 4 * box["params"]                  # weights, gradients, two Adam moments


def modelled(variant, G, S, N, d, frac=None) -> float:
    st = step_bytes(variant, d, G, S, N, auxk=True, auxk_select="dead",
                    auxk_batch_frac=1.0 if frac is None else frac)
    return st["base"] if frac is None else st["worst"]


SHAPES = [("vanilla", 1), ("vanilla", 4), ("relu_topk", 1), ("grassmannian", 3)]
PROPORTIONS = {"batch 4096": (128, 112, 4096), "batch 2048": (64, 112, 4096)}


@pytest.mark.parametrize("variant,S", SHAPES)
@pytest.mark.parametrize("prop", list(PROPORTIONS))
def test_model_equals_the_tensor_count(variant, S, prop):
    """Base step, AuxK with every block dead at F = 1, and at F < 1: the model in
    memory.py is within TOL of the count, for block size 1 and 4 and the two other kinds."""
    N, d, atoms = PROPORTIONS[prop]
    G = atoms // S
    code = 4 * N * G * S
    seen = {}
    for frac in (None, 1.0, 0.75, 0.25):
        count, model = counted_step(variant, G, S, N, d, frac), modelled(variant, G, S, N, d, frac)
        seen[frac] = count / code
        assert model == pytest.approx(count, rel=TOL), (
            f"{variant} S={S} {prop} F={frac}: counted {count / code:.2f} code tensors, "
            f"model {model / code:.2f}")
    assert seen[1.0] > seen[None]                     # AuxK with every block dead costs memory


def test_a_small_batch_frac_does_not_make_auxk_free():
    """What the review found, as a count: at block size 4 the aux term on 25 %, 10 % and
    2 % of the batch needs the same memory, and more than the step without AuxK. F < 1
    is still far below F = 1, which gathers the dead blocks instead of masking them."""
    N, d, G, S = 128, 112, 1024, 4
    code = 4 * N * G * S
    base = counted_step("vanilla", G, S, N, d) / code
    full = counted_step("vanilla", G, S, N, d, 1.0) / code
    small = [counted_step("vanilla", G, S, N, d, f) / code for f in (0.25, 0.1, 0.02)]
    assert max(small) - min(small) < 0.02             # no longer falls with F
    assert 0.2 < small[0] - base < 0.7                # a floor above the base step
    assert full - counted_step("vanilla", G, S, N, d, 0.99) / code > 1.5
    # block size 1: the main phase is larger than the aux phases of a small F
    b1, s1 = (counted_step("vanilla", 4096, 1, N, d, f) / code for f in (None, 0.25))
    assert s1 == pytest.approx(b1, abs=0.02)


def test_model_in_gib_at_full_size():
    """The phases at full size, for the README: block size 1 and 4, batch 4096."""
    gib = lambda v, G, S, **kw: {k: round(x / 2 ** 30, 1) for k, x in
                                 step_bytes(v, 3584, G, S, 4096, **kw).items() if k in ("base", "worst")}
    assert gib("vanilla", 131072, 1) == {"base": 10.8, "worst": 10.8}
    assert gib("vanilla", 131072, 1, auxk=True) == {"base": 10.8, "worst": 16.2}
    assert gib("vanilla", 131072, 1, auxk=True, auxk_batch_frac=0.25) == {"base": 10.8, "worst": 10.8}
    assert gib("vanilla", 32768, 4, auxk=True) == {"base": 5.9, "worst": 11.7}
    assert gib("vanilla", 32768, 4, auxk=True, auxk_batch_frac=0.25) == {"base": 5.9, "worst": 6.6}
