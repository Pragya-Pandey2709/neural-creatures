# Neural Creatures

Creatures made of **neural cellular automata** that grow from a single cell and heal when you cut them. They run live on your GPU in the browser.

Every cell runs the same ~10,000-parameter neural network and sees only its immediate neighbours. No cell stores a picture of the creature: the body is an emergent property of local decisions, like an embryo. Everything on screen is that network computing in real time with WebGPU compute shaders, not an animation.

> Status:
> - **Milestone 1** (grow and regenerate) is complete.
> - **Milestone 2** (one network, four genome-coded species, plus a live morphogen view) is complete, with weaker persistence; see its results.
> - **Milestone 3** (Hebbian-plastic cells vs a static control, plus one homeostatic-decay fix) is complete, with an honest negative result: plasticity did not improve healing of unseen wounds; see its results.
> - **Milestone 4** (breeding, family tree, auto-evolution) is complete, with measured selection results.
> - **Polish:** toxin and growth-factor brushes, cell inspector, rewind and a WebGL2 fallback.
>
> See [DESIGN.md](DESIGN.md).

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

## Measured results (milestone 2: one network, four species)

One shared rule (11,392 parameters) plus one learned 8-number **genome** per species: axolotl, sea star, planarian and hydra, all famous regenerators. It was trained for 5,000 iterations (about 2.5 h wall-clock on the shared M1) with genome noise σ = 0.05, so that nearby genomes stay viable. Numbers come from `nca/species_eval.py` and `nca/evaluate.py --target <species>` ([results/creatures/](results/creatures)).

![four species from one network](results/creatures/species.png)

**Each genome grows its own body.** Median relative error after 300 steps (n = 32 per species); the diagonal is the creature's own target:

| grown with genome of ↓ / compared to → | axolotl | starfish | planarian | hydra |
|---|---|---|---|---|
| axolotl | **0.018** | 1.05 | 0.77 | 1.32 |
| starfish | 0.79 | **0.018** | 1.02 | 1.60 |
| planarian | 0.38 | 0.67 | **0.014** | 0.59 |
| hydra | 0.53 | 0.85 | 0.47 | **0.035** |

**Genome space is continuous.** These are creatures grown from genomes interpolated between two species. Nothing here was in the training data; the in-between bodies are the rule's own extrapolation:

![planarian to hydra](results/creatures/interp_planarian_hydra.png)
![axolotl to starfish](results/creatures/interp_axolotl_starfish.png)

**Growth, persistence and healing per species** (same protocol as milestone 1: 64 creatures per test):

| species | rel. error step 100 | step 200 | step 500 | step 2,000 (median / worst) | living cells at 2,000 (target) | healed: circle | half amputation | slash |
|---|---|---|---|---|---|---|---|---|
| axolotl | 0.018 | 0.016 | 0.027 | 0.081 / 0.116 | 344 (322) | 47% (n=38) | 25% (n=64) | 81% (n=52) |
| starfish | 0.023 | 0.017 | 0.023 | 0.049 / 0.092 | 312 (298) | 78% (n=41) | 22% (n=64) | 84% (n=63) |
| planarian | 0.014 | 0.014 | 0.015 | 0.036 / 0.058 | 241 (218) | 97% (n=34) | 28% (n=64) | 100% (n=61) |
| hydra | 0.044 | 0.030 | 0.052 | 0.313 / 0.709 | 293 (200) | 66% (n=35) | 20% (n=64) | 84% (n=45) |

**Honest reading:** sharing one small rule across four bodies costs a lot of quality compared with the single-species axolotl.
- At step 200 the error is about 10× higher.
- Creatures slowly drift after about 500 steps; the hydra overgrows its stalk.
- Healing after half amputation drops from 91% to 20–28%. Visually most of these do regrow the missing half (see below), but not precisely enough for the 90% criterion.

The likely causes are capacity (the same 128 hidden units) and training budget (about 1,250 iterations' worth per species, against 3,000 for the axolotl alone). A longer run on a free Kaggle GPU (`kaggle/build.py`) is the planned fix. The site keeps the single-species axolotl at `?model=axolotl`.

![hydra regrowing after losing its lower half](results/creatures/hydra/regen_half.png)

## Measured results (milestone 3: Hebbian-plastic cells vs a static control)

Every cell gets a 16×16 matrix of **lifetime-plastic synapses**, updated by a learned per-synapse Hebbian rule (Najarro & Risi 2020's "ABCD" rule) as the cell lives. The control is the *identical* network with plasticity switched off. Both have the same 11,904-parameter architecture (the static control leaves the 1,280 plasticity coefficients unused) and were trained on the axolotl with the same recipe, seed and pool (3,000 iterations each on a free Kaggle T4). Both were evaluated with the milestone 1 protocol on the same GPU ([results/m3/](results/m3)). Watch them side by side, with mirrored wounds, at `/compare.html`.

| wound | seen in training? | plastic: healed | static: healed | plastic: median steps to 90% | static |
|---|---|---|---|---|---|
| circle | yes | 70% (n=37) | 73% (n=37) | 45 | 40 |
| half amputation | **no** | 56% (n=64) | **81%** (n=64) | **60** | 88 |
| slash | **no** | 98% (n=52) | 98% (n=52) | 35 | 25 |

| growth: median relative error at step | 100 | 200 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|
| plastic | 0.028 | 0.013 | 0.013 | 0.019 | 0.374 |
| static | 0.030 | 0.015 | 0.012 | 0.029 | 0.169 |

**Result: in this first version, plasticity did not help.** The hypothesis was that lifetime-plastic cells would recover better from damage they never saw in training. The data says otherwise:
- On unseen half amputations the plastic creature healed **less often** (56% vs 81%), though faster when it did (60 vs 88 steps).
- Slashes and the trained circle wounds are a tie.
- Both models drift over 2,000 steps. Neither uses the 1,024-creature pool from milestone 1 (256 here, for memory), and the plastic one collapses harder.

**Why (measured, 4 creatures):** the plastic synapses never settle. They keep strengthening until they hit the ±1 clip:

| step | 100 | 200 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|
| mean \|synapse\| | 0.323 | 0.533 | 0.773 | 0.881 | 0.902 |
| synapses at the clip | 9% | 27% | 56% | 79% | 84% |
| relative error | 0.0281 | 0.0143 | 0.0156 | 0.0209 | 0.4203 |

Training rollouts last at most 72 steps, so the learned rule was never asked to stay stable once synapses saturate; the body degrades soon after about 80% of them do. This echoes Medvid et al. (2026), who found anti-Hebbian (weakening) rules outperform Hebbian ones in grown networks.

**One principled fix, tried once: homeostatic decay.** Each synapse also relaxes toward zero at a *learned* per-synapse rate λ: P ← clip((1−λ)·P + η·Hebb). It was trained once with the identical recipe on a Kaggle T4 and not tuned afterwards; the learned λ came out at a median of 0.0075 per firing.

| | static control | Hebbian (above) | **Hebbian + decay** |
|---|---|---|---|
| healed: circle (trained) | 73% | 70% | **92%** |
| healed: half amputation (unseen) | **81%** | 56% | 61% (fastest: 45 steps to 90%) |
| healed: slash (unseen) | **98%** | **98%** | 94% |
| growth error at step 200 / 500 | 0.015 / 0.012 | 0.013 / 0.013 | **0.002 / 0.003** |
| growth error at step 2,000 | **0.17** | 0.37 | 514 (state explodes) |
| synapses at the clip, step 500 / 2,000 | n/a | 56% / 84% | 28% / 25% |

- **What the decay fixed:** synapses stop saturating, and the creature grows about 7× more accurately up to step 500. It also heals the trained wound type far more reliably (92% vs 73%).
- **What it didn't fix:** it still heals unseen half amputations less often than the static network (61% vs 81%).
- **A new failure:** after about 1,000 steps the cell state itself diverges (relative error 4.4 at step 1,500), so long-run stability is still missing.

**Verdict:** across two plastic variants, lifetime Hebbian plasticity did not beat a matched static network on damage it never saw. Both arms were trained and tested on short horizons, and the failures are all long-horizon. Training with longer rollouts is the obvious next step, rather than more tuning of the rule.

## Measured results (milestone 4: evolution)

Genomes are 8 numbers, so breeding is simple: a child takes each gene from one parent at random (**uniform crossover**) and then gets Gaussian **mutation** (σ = 0.15 per gene by default). On `/evolve.html` six dishes grow side by side. You pick two parents to breed (or one to mutate), and a **family tree** records every creature with its body colour and parents. **Auto-evolution** runs truncation selection for a trait you choose: grow each creature for 200 steps, score it, keep the best two, breed four children.

`nca/evolve.py` runs the same algorithm offline. It uses the same trait code; `tests/test_traits.py` runs the browser's JavaScript in Node and checks it matches Python. It compares selection on the trait against a control that picks parents at random. Setup: 6 individuals, 20 generations, 3 seeds, starting from the 4 trained species plus 2 hybrids ([results/evolution.json](results/evolution.json)):

![evolution: selection vs random parents](results/evolution.svg)

| trait | gen 0 (best) | gen 20, selection (mean of 3 seeds) | gen 20, random parents |
|---|---|---|---|
| size (living cells) | 332 | **1,902** | 1,055 |
| redness | 0.57 | **0.85** | 0.27 |
| elongation (height / width) | 2.81 | **4.26** | 1.81 |
| left-right symmetry | 0.93 | **0.93** (kept) | 0.63 (lost) |

- **Selection works on every trait.** Symmetry can't improve much from 0.93, but without selection it decays: mutations mostly break symmetry.
- **Selecting for size grows tumours.** The fastest way to get "more living cells" is to lose growth control, and creatures turn into blobs that fill most of the dish (1,902 of 2,304 cells). Mutation alone drifts that way too (1,055 with random parents), so overgrowth is the rule's natural failure mode. Selecting for a body plan, not raw size, is the obvious next fitness function.
- Fitness here is measured once, at step 200. Long-run stability is not selected for, and many evolved bodies drift afterwards, like the milestone 2 species.

## Also in the browser
- **Tools:** cut, **toxin** (pushes the hidden morphogen channels of living cells down) and **growth factor** (pushes them up). Whether the body copes is up to the learned rule; nothing is scripted.
- **Cell inspector:** click a cell to see its 16 channels, its 128 hidden-unit activations and the change it proposes. These are recomputed on the CPU from a GPU readback and checked against the GPU's own next step: max error 2e-7 over 133 cells.
- **Rewind:** the last 600 steps are kept in a ring buffer on the GPU. Scrub back, then press Play to branch from there.
- **WebGL2 fallback:** browsers without WebGPU run the same model through fragment shaders (`js/gl-engine.js`, forced with `?gl`). The parity page also checks this engine against PyTorch: 4.8e-6 after 64 steps for the trained axolotl. It runs at about 414 steps/s on the M1. The plastic-cell comparison page still needs WebGPU.
- **Accessibility:**
  - every control is a real button, radio or slider with a label;
  - keyboard shortcuts (Space, `.`, R, V);
  - `prefers-reduced-motion` lowers the default speed;
  - phone layout tested at 375 px.

## How it works (short version)

| Biology | Here |
|---|---|
| A zygote | One seed cell with all hidden channels set to 1 |
| The genetic program every cell runs | A shared MLP, (64 sensed + 8 genome) → 128 → 16 |
| DNA, identical in every cell | An 8-number genome per species, appended to every cell's input |
| Morphogens (Turing 1952) | 12 hidden channels per cell, sensed through gradient (Sobel) and diffusion (Laplacian) filters |
| No global clock | Each step, a random 50% of cells update |
| Tissue grows only from tissue | Alive masking: cells with no living neighbour are cleared |
| Regeneration | Trained on a pool of grown creatures, some of them wounded |
| Synaptic plasticity (Hebb 1949) | Optional per-cell 16×16 synapses updated during life by a learned ABCD Hebbian rule |

Full reasoning for every choice, plus a literature check and what's novel: [DESIGN.md](DESIGN.md).

## Run it

```bash
make setup     # uv-managed Python 3.12 env (torch, numpy, pillow, pytest, ruff)
make test      # unit tests, including a NumPy transcription of the WGSL vs PyTorch
make serve     # http://localhost:8790  (WebGPU, or WebGL2 fallback); ?model=axolotl for milestone 1; /evolve.html; /compare.html
```

The shader parity test runs the real WGSL on your GPU: open `http://localhost:8790/test/parity.html` while `make serve` is running.

Retrain and re-measure:

```bash
make train     # resumable; ~50 min on an M1 (longer if the GPU is busy)
make export    # -> web/models/axolotl.{json,bin}
make eval      # -> results/axolotl/metrics.json and filmstrips
make fixture   # regenerate the parity fixtures after changing the model
python -m nca.evolve && python -m nca.evo_plot   # evolution results + chart (~15 min on the M1)
```

Milestone 3 (Kaggle GPU; needs a phone-verified Kaggle account and `kaggle` auth):

```bash
python kaggle/build.py --user <you> --run m3-plastic --name axolotl_plastic -- --arch plastic --pool 256 --iters 3000
kaggle kernels push -p kaggle/out/m3-plastic --accelerator NvidiaTeslaT4   # likewise --arch static
(cd kaggle && python build_eval.py --user <you> --run m3-eval plastic=<ckpt>:plastic static=<ckpt>:static)
python -m nca.m3_report   # README table + web/data/m3_recovery.json for /compare.html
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
