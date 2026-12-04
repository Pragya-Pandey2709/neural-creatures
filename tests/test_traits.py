"""The browser's trait scores (web/js/traits.js) must equal nca/evolve.py's."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from nca.evolve import TRAITS, trait
from nca.fixture import start_state

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node") or str(Path.home() / ".local/bin/node")


@pytest.mark.skipif(not Path(NODE).exists(), reason="node not installed")
def test_js_and_python_traits_agree(tmp_path):
    x = start_state(24, seed=3)
    x[:, :3] = x[:, :3].abs() * x[:, 3:4].clamp(0, 1)  # plausible premultiplied colour
    hwc = x[0].permute(1, 2, 0).contiguous().numpy().astype("<f4")
    (tmp_path / "s.bin").write_bytes(hwc.tobytes())
    script = f"""
      import {{ readFileSync }} from 'node:fs';
      import {{ scoreTrait }} from '{(ROOT / "web/js/traits.js").as_uri()}';
      const b = readFileSync('{tmp_path / "s.bin"}');
      const s = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
      console.log(JSON.stringify(Object.fromEntries({json.dumps(list(TRAITS))}.map((t) => [t, scoreTrait(s, 24, 24, 16, t)]))));
    """
    (tmp_path / "t.mjs").write_text(script)
    js = json.loads(subprocess.run([NODE, str(tmp_path / "t.mjs")], capture_output=True, text=True, check=True).stdout)
    for t in TRAITS:
        py = float(trait(x, t)[0])
        assert np.isclose(js[t], py, rtol=1e-4, atol=1e-5), (t, js[t], py)


def test_size_and_elongation_on_a_known_shape():
    x = torch.zeros(1, 16, 10, 10)
    x[0, 3, 2:8, 4:6] = 1.0  # 6 tall x 2 wide block
    assert float(trait(x, "size")[0]) == 12
    assert float(trait(x, "elongation")[0]) == 3.0
    assert float(trait(x, "symmetry")[0]) == pytest.approx(1.0)
