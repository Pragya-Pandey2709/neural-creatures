# Neural Creatures

Creatures made of **neural cellular automata** that grow from a single cell and heal when you cut them. They run live on your GPU in the browser.

Every cell runs the same ~10,000-parameter neural network and sees only its immediate neighbours. No cell stores a picture of the creature: the body is an emergent property of local decisions, like an embryo. Everything on screen is that network computing in real time with WebGPU compute shaders, not an animation.

> Status: **milestone 1** (growth plus regeneration) is complete, with measured results below. Code is in place but **not yet trained** for genome-conditioned species (milestone 2) and Hebbian-plastic cells (milestone 3); they need a larger GPU run. The morphogen view already works with the milestone 1 model. Evolution (milestone 4) has not been started. See [DESIGN.md](DESIGN.md).

![growth](results/axolotl/growth.png)

## Measured results (milestone 1: axolotl)

All numbers come from `make eval` (`nca/evaluate.py`, deterministic seeds; raw output in [results/axolotl/metrics.json](results/axolotl/metrics.json)). The model has 10,368 parameters and was trained for 3,000 iterations (about 48 minutes wall-clock on an M1 whose GPU was shared with other jobs). **Relative error** is RGBA MSE divided by the MSE of an empty canvas: 0 is perfect, 1 is nothing there.

**Growth from one cell, then persistence** (64 seeds, 2,000 steps each)

| step | 25 | 50 | 100 | 200 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| relative error, median | 0.437 | 0.034 | 0.0039 | 0.0015 | 0.0015 | 0.0016 | 0.0019 |
| relative error, worst of 64 | 0.529 | 0.052 | 0.0125 | 0.0028 | 0.0021 | 0.0021 | 0.0021 |

- At step 2,000, the median creature has exactly as many living cells as the target (322 vs 322).
- 57 of 64 (89%) never drift above 1.5× their own step-200 error. The other 7 drift slightly, but even the worst stays at 0.21% relative error after 2,000 steps.

**Regeneration** (64 grown creatures per wound type, 300 steps to heal)

| wound | seen in training? | wounds counted* | median cells removed | healed (pixel criterion) | healed (allowing ≤4-cell shift)** | median steps to 90% healed |
|---|---|---|---|---|---|---|
| random circle | yes | 38 | 25% | 74% | 92% | 35 |
| half amputation (left/right/top/bottom) | **no** | 64 | 54% | **91%** | 91% | 52 |
| straight slash at a random angle | **no** | 53 | 17% | **100%** | 100% | 20 |

\* Wounds that removed under 10% of living cells (they missed the body) are excluded.
\** Secondary metric, added after inspecting failures. Most "failed" circle wounds actually regrew a complete axolotl displaced by about one cell; the strict pixel metric counts that as a failure. The half-amputation failures are genuine shape failures (zero shift).

"Healed" is paired per creature: the creature must undo ≥90% of the error its wound caused, measured against the same creature left unwounded for the same 300 steps. See DESIGN.md for why this criterion replaced an earlier, more lenient one.

![regeneration after losing the lower half](results/axolotl/regen_half.png)

**In the browser** (WebGPU, M1, measured in the Claude desktop app's Chromium pane while other ML jobs used the GPU)
- **Shader parity:** after 64 steps from the same state with the same hashed update schedule, the WGSL engine matches PyTorch to a max abs error of 7.3e-6 with the trained weights (tolerance 1e-3). It also passes for genome-conditioned, Hebbian-plastic and static-control random models.
- **Speed:** about 2,760 NCA steps per second on the 48×48 grid, about 46 steps of headroom per 60 fps frame. The page runs 2 steps per frame by default so you can watch growth happen.
- **Live wound test:** a mouse slash across the body left 239 of 322 cells. After 300 steps the creature was back to 320 cells:

| cut with the mouse | 300 steps later |
|---|---|
| ![cut](results/axolotl/browser_cut.png) | ![healed](results/axolotl/browser_healed.png) |

## How it works (short version)

| Biology | Here |
|---|---|
| A zygote | One seed cell with all hidden channels set to 1 |
| The genetic program every cell runs | A shared MLP, 64 → 128 → 16 |
| Morphogens (Turing 1952) | 12 hidden channels per cell, sensed through gradient (Sobel) and diffusion (Laplacian) filters |
| No global clock | Each step, a random 50% of cells update |
| Tissue grows only from tissue | Alive masking: cells with no living neighbour are cleared |
| Regeneration | Trained on a pool of grown creatures, some of them wounded |

Full reasoning for every choice, plus a literature check and what's novel: [DESIGN.md](DESIGN.md).

## Run it

```bash
make setup     # uv-managed Python 3.12 env (torch, numpy, pillow, pytest, ruff)
make test      # unit tests, including a NumPy transcription of the WGSL vs PyTorch
make serve     # http://localhost:8790  (WebGPU browser: Chrome/Edge, Safari 26+)
```

The shader parity test runs the real WGSL on your GPU: open `http://localhost:8790/test/parity.html` while `make serve` is running.

Retrain and re-measure:

```bash
make train     # resumable; ~50 min on an M1 (longer if the GPU is busy)
make export    # -> web/models/axolotl.{json,bin}
make eval      # -> results/axolotl/metrics.json and filmstrips
make fixture   # regenerate the parity fixtures after changing the model
```

## Layout

```
nca/        model, procedural targets, training, export, evaluation, parity fixtures
tests/      pytest suite
web/        the static site: WGSL shaders, engine.js (WebGPU), app.js (UI)
web/test/   in-browser shader-vs-PyTorch parity test and its fixtures
kaggle/     builds a self-contained Kaggle notebook for larger training runs
results/    measured metrics and filmstrips (generated by nca/evaluate.py)
```

## References

- A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata.* Distill, 2020.
- A. M. Turing. *The Chemical Basis of Morphogenesis.* Phil. Trans. R. Soc. B, 1952.
- E. Najarro, S. Risi. *Meta-Learning through Hebbian Plasticity in Random Networks.* NeurIPS 2020.
- S. Sudhakaran et al. *Goal-Guided Neural Cellular Automata.* 2022.
- L. Hartl et al. *Neural cellular automata: applications to biology and beyond classical AI.* arXiv 2509.11131, 2025.

MIT licence.
