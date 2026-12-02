import torch

from nca.fixture import start_state
from nca.model import hash_fire_mask
from nca.plastic import PlasticNCA, param_count


def _model(plastic: bool) -> PlasticNCA:
    torch.manual_seed(0)
    m = PlasticNCA(plastic=plastic)
    torch.nn.init.normal_(m.w2.weight, std=0.05)
    with torch.no_grad():
        m.abcd.normal_(0, 0.5)
    return m


def test_plastic_and_static_share_weights_and_size():
    a, b = _model(True), _model(False)
    assert param_count(a) == param_count(b)  # control differs only in the switch
    x = start_state(16)
    mask = hash_fire_mask(16, 16, 0, 1)
    xa, pa = a(x, mask)
    xb, pb = b(x, mask)
    # With P = 0 the first step is identical; only the plastic one has learned.
    assert torch.allclose(xa, xb)
    assert pb.abs().sum() == 0 and pa.abs().sum() > 0


def test_plastic_synapses_change_with_activity_and_stay_bounded():
    m = _model(True)
    x, p = start_state(16), None
    for s in range(20):
        x, p = m(x, hash_fire_mask(16, 16, s, 3), p=p)
    assert p.abs().max() <= 1.0
    assert p.abs().mean() > 0


def test_plastic_state_dies_with_the_cell():
    m = _model(True)
    x, p = start_state(16), None
    x, p = m(x, hash_fire_mask(16, 16, 0, 3), p=p)
    dead = (m.alive(x)[:, 0] == 0)  # cells outside the living region
    assert dead.any()
    assert p[dead].abs().sum() == 0


def test_non_fired_cells_do_not_learn():
    m = _model(True)
    x = start_state(16)
    none_fire = torch.zeros(1, 1, 16, 16)
    _, p = m(x, none_fire)
    assert p.abs().sum() == 0
