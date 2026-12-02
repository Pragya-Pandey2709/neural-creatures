import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nca.export import export
from nca.fixture import random_model, reference_run, start_state
from nca.model import FILTERS, NCA, hash_fire_mask, pcg_hash, seed_state
from nca.targets import padded_target


def pcg_ref(v: int) -> int:
    """Plain-int PCG hash, written out like the WGSL to cross-check numpy."""
    m = 0xFFFFFFFF
    s = (v * 747796405 + 2891336453) & m
    word = (((s >> ((s >> 28) + 4)) ^ s) * 277803737) & m
    return ((word >> 22) ^ word) & m


def test_pcg_matches_plain_int_reference():
    vals = [0, 1, 2, 12345, 2**31, 2**32 - 1]
    assert [int(pcg_hash(v)) for v in vals] == [pcg_ref(v) for v in vals]


def test_fire_mask_rate_and_determinism():
    a = hash_fire_mask(64, 64, step=3, seed=7)
    b = hash_fire_mask(64, 64, step=3, seed=7)
    c = hash_fire_mask(64, 64, step=4, seed=7)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert 0.45 < a.mean().item() < 0.55


def test_zero_initialised_rule_does_nothing():
    m = NCA()
    x = seed_state(1, 16)
    assert torch.equal(m(x), x)


def test_alive_masking_clears_isolated_cells():
    m = NCA()
    x = torch.zeros(1, 16, 8, 8)
    x[0, :, 2, 2] = 0.05  # too faint to count as alive
    x[0, 3, 5, 5] = 1.0
    x[0, 5, 5, 5] = 0.7
    y = m(x)
    assert y[0, :, 2, 2].abs().sum() == 0
    assert y[0, 5, 5, 5].item() == pytest.approx(0.7)


def test_perception_matches_manual_filters():
    m = NCA()
    x = torch.randn(1, 16, 6, 6)
    p = m.perceive(x)
    for c in (0, 3, 15):
        for f in range(4):
            k = torch.from_numpy(FILTERS[f])[None, None]
            ref = F.conv2d(x[:, c : c + 1], k, padding=1)
            assert torch.allclose(p[:, c * 4 + f : c * 4 + f + 1], ref, atol=1e-6)


def shader_step_numpy(w1, b1, w2, x_hwc, step, seed, fire_rate=0.5):
    """NumPy transcription of web/nca.wgsl + web/life.wgsl (same indexing)."""
    h, w, ch = x_hwc.shape
    pad = np.pad(x_hwc, ((1, 1), (1, 1), (0, 0)))
    nb = lambda dy, dx: pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    a, b, d = nb(-1, -1), nb(-1, 0), nb(-1, 1)
    e, f, g = nb(0, -1), nb(0, 0), nb(0, 1)
    hh, i, j = nb(1, -1), nb(1, 0), nb(1, 1)
    p = np.stack(
        [f, ((d + 2 * g + j) - (a + 2 * e + hh)) / 8, ((hh + 2 * i + j) - (a + 2 * b + d)) / 8,
         ((a + d + hh + j) + 2 * (b + e + g + i) - 12 * f) / 16],
        axis=-1,
    ).reshape(h, w, ch * 4)  # index c*NF + f
    dx = np.maximum(p @ w1.T + b1, 0) @ w2.T
    fire = hash_fire_mask(h, w, step, seed, fire_rate)[0, 0].numpy()[..., None]
    nxt = x_hwc + dx * fire

    def alive(z):
        za = np.pad(z[..., 3], 1)
        return np.max([za[1 + dy : 1 + dy + h, 1 + dx_ : 1 + dx_ + w] for dy in (-1, 0, 1) for dx_ in (-1, 0, 1)],
                      axis=0) > 0.1

    return nxt * (alive(x_hwc) & alive(nxt))[..., None]


def test_numpy_shader_transcription_matches_torch(tmp_path):
    """Checks the shader's memory layout (via the exported .bin) and maths."""
    model = random_model()
    export(model, tmp_path, "m", 24)
    meta = json.loads((tmp_path / "m.json").read_text())
    wts = np.frombuffer((tmp_path / "m.bin").read_bytes(), dtype="<f4")
    o = meta["offsets"]
    w1 = wts[o["w1"][0] : o["w1"][1]].reshape(meta["hidden"], -1)
    b1 = wts[o["b1"][0] : o["b1"][1]]
    w2 = wts[o["w2"][0] : o["w2"][1]].reshape(meta["channels"], meta["hidden"])

    x = start_state(24)
    xn = x[0].permute(1, 2, 0).numpy().astype(np.float64)
    for s in range(5):
        xn = shader_step_numpy(w1, b1, w2, xn, s, 99)
    xt = reference_run(model, x, 5, 99)[0].permute(1, 2, 0).numpy()
    assert np.abs(xn - xt).max() < 1e-4


def test_target_shapes_and_premultiplied():
    t = padded_target("axolotl", 48, 32)
    assert t.shape == (4, 48, 48)
    assert (t[:3] <= t[3:4] + 1e-6).all()  # premultiplied colour never exceeds alpha
    assert t[3].max() > 0.99 and t[3, 0, 0] == 0


def test_genome_changes_behaviour_and_matches_shader_layout(tmp_path):
    """The genome is appended after the 64 perception inputs (shader order)."""
    model = random_model(1, genome_dim=8)
    x = start_state(16)
    g1, g2 = torch.zeros(1, 8), torch.ones(1, 8)
    a = reference_run(model, x, 3, 7, genome=g1)
    b = reference_run(model, x, 3, 7, genome=g2)
    assert not torch.allclose(a, b)

    export(model, tmp_path, "m", 16)
    meta = json.loads((tmp_path / "m.json").read_text())
    assert meta["genome_dim"] == 8
    wts = np.frombuffer((tmp_path / "m.bin").read_bytes(), dtype="<f4")
    w1 = wts[meta["offsets"]["w1"][0] : meta["offsets"]["w1"][1]].reshape(meta["hidden"], 16 * 4 + 8)
    assert np.allclose(w1[:, 64:], model.w1.weight.detach().numpy()[:, 64:])
