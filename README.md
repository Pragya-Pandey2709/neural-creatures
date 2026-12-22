# Neural Creatures

Creatures made of **neural cellular automata** that grow from a single cell and heal when you cut them. They run live on your GPU in the browser.

**Live demo: https://pragya-pandey2709.github.io/neural-creatures/** (WebGPU, with a WebGL2 fallback)

![four species growing from one cell, losing half their body, and regrowing it](results/demo.gif)

*Rendered by the trained network itself (`nca/demo_gif.py`): one model, four genomes, each grows from a single cell, loses half its body at step 160 and regrows it.*

Every cell runs the same small neural network (10,000–17,000 parameters) and sees only its immediate neighbours. No cell stores a picture of the creature: the body is an emergent property of local decisions, like an embryo. Everything on screen is that network computing in real time with WebGPU compute shaders, not an animation.

## Try it

```bash
make setup && make serve        # then open http://localhost:8790
```

| Page | What to do |
|---|---|
| **`/` Creatures** | Watch one of four animals grow from a single cell. Drag across it to cut it and watch it heal. You can also drip toxin or growth factor, click a cell to inspect its network, switch to the *Morphogens* view to see the hidden chemical signals, or rewind time. |
| **`/evolve.html` Breed** | Pick two parents to breed (crossover and mutation of their 8-number genomes), follow the family tree, or let auto-evolution select for size, symmetry, redness or elongation. |
| **`/compare.html` Plastic vs static** | Two axolotls receive the same wound: one with cells whose synapses rewire during life, one without. The measured recovery curves sit underneath. |

It needs a WebGPU browser (Chrome/Edge 113+, Safari 26+); other browsers fall back to WebGL2. `?model=axolotl` shows the single-species model from milestone 1.

## Headline results (all measured; details below)

| | Result |
|---|---|
| Growth and persistence (axolotl) | Grows from one cell to **0.15% relative error by step 200**, and is still at 0.19% after 2,000 steps (64 seeds). |
| Healing wounds it never trained on | **91%** of half-body amputations and **100%** of slashes healed within 300 steps. |
| One network, four species | Each 8-number genome grows its own body: own-target error 0.0003–0.0006 vs ≥ 0.40 against the other species. All four are stable for 2,000 steps and heal 64–100% of unseen half amputations (v1: 20–28%). |
| Plastic vs static cells | **Negative result.** Lifetime Hebbian plasticity healed unseen amputations *less* often (56%; 61% with learned decay) than the identical static network (81%). The failure mechanism was measured: synapses saturate. |
| Evolution | Selection beat random-parent controls on all four traits. Selecting for size breeds tumour-like overgrowth. |
| Browser = PyTorch | WebGPU and WebGL2 engines match PyTorch within 1.4e-5 after 64 steps on the same hashed update schedule (all 36 parity checks under the 1e-3 tolerance). |
| GPU kernels | A fused, vec4 WGSL update kernel runs the 4-species model at **2,389 steps/s on the 48×48 dish** (40 steps per 60 fps frame) and 6.4 million cell updates/s at 512×512 on an M1. That is **8.5–10.6× faster** than one kernel per layer and 1.75–1.96× faster than the scalar kernel it replaced ([docs/ENGINEERING.md](docs/ENGINEERING.md)). |

**What's new here, to our knowledge:** we found no prior work that puts lifetime Hebbian-plastic synapses *inside* a neural cellular automaton's per-cell update rule and measures recovery from unseen damage against a matched static control. It is combined with a crossable genome and live in-browser breeding. (Short literature check in [DESIGN.md](DESIGN.md); this is a portfolio project, not a peer-reviewed claim.)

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
- **Shader parity:** after 64 steps from the same state with the same hashed update schedule, the WGSL engine matches PyTorch to a max abs error of 4.2e-6 with the trained weights (7.3e-6 with the original scalar kernel; tolerance 1e-3). It also passes for genome-conditioned, Hebbian-plastic and static-control random models.
- **Speed:** about 2,760 NCA steps per second on the 48×48 grid with the original scalar kernel, about 46 steps of headroom per 60 fps frame (current kernels: [docs/ENGINEERING.md](docs/ENGINEERING.md)). The page runs 2 steps per frame by default so you can watch growth happen.
- **Live wound test:** a mouse slash across the body left 239 of 322 cells. After 300 steps the creature was back to 320 cells:

| cut with the mouse | 300 steps later |
|---|---|
| ![cut](results/axolotl/browser_cut.png) | ![healed](results/axolotl/browser_healed.png) |

## Measured results (milestone 2: one network, four species)

One shared rule plus one learned 8-number **genome** per species. The species are axolotl, sea star, planarian and hydra, all famous regenerators. The genome is appended to every cell's input, the way every cell carries the same DNA. Genome noise (σ = 0.05) during training keeps nearby genomes viable, which milestone 4 relies on.

![four species from one network](results/creatures_v2/species.png)

### v1, then v2: closing the healing gap

The first version (v1) was 128 hidden units, 5,000 iterations at batch 8 on the shared M1. It grew four distinct species but healed poorly and drifted. v2 changed three things, all principled rather than tuned:
- **stratified batches**, so every batch holds equal samples from each species (v1 sampled at random, so each species got about a quarter of the signal, with high variance);
- **4× the training** (12,000 iterations at batch 16 on a Kaggle T4, pool 2,048 with 512 per species);
- **192 hidden units** instead of 128.

**Ablation: capacity vs training recipe.** v2a applies the same stratified batches and 4× training but keeps 128 hidden units ([results/creatures_v2a/](results/creatures_v2a)). Unseen half amputations healed (64 creatures per species):

| | axolotl | starfish | planarian | hydra | stable for 2,000 steps |
|---|---|---|---|---|---|
| v1 (128 hidden, 5k iters, unstratified) | 20–28% across species | | | | drifted |
| v2a (128 hidden, v2 recipe) | 66% | 80% | 53% | 61% | 3 of 4 species (planarian 38%) |
| v2b (192 hidden, v2 recipe) | 92% | 100% | 64% | 88% | all 4 (100%) |

Most of the healing gain came from the training recipe (v1 → v2a). The extra capacity then added roughly another 10–30 points and fixed the planarian's long-run drift (step-2,000 error 0.063 at 128 hidden vs 0.0006 at 192). Each was a single run, so treat the per-species gaps as indicative, not exact.

**v2 per species** (11,392 → 17,088 parameters; same evaluation protocol as milestone 1, 64 creatures per test, on the T4; [results/creatures_v2/](results/creatures_v2)):

| species | rel. error step 200 | step 2,000 (median / worst) | stable to 2,000 | living cells at 2,000 (target) | healed: circle | half amputation | slash |
|---|---|---|---|---|---|---|---|
| axolotl | 0.0003 | 0.0003 / 0.0003 | 100% | 319 (322) | 100% (n=38) | 92% (n=64) | 100% (n=53) |
| starfish | 0.0005 | 0.0005 / 0.0066 | 100% | 298 (298) | 88% (n=41) | 100% (n=64) | 100% (n=63) |
| planarian | 0.0006 | 0.0006 / 0.0006 | 100% | 218 (218) | 100% (n=34) | 64% (n=64) | 100% (n=61) |
| hydra | 0.0005 | 0.0005 / 0.0008 | 100% | 199 (200) | 94% (n=36) | 88% (n=64) | 100% (n=49) |

**v1 for comparison** (same protocol):

| species | rel. error step 200 | step 2,000 (median / worst) | stable to 2,000 | healed: circle | half amputation | slash |
|---|---|---|---|---|---|---|
| axolotl | 0.016 | 0.081 / 0.116 | 0% | 47% | 25% | 81% |
| starfish | 0.017 | 0.049 / 0.092 | 2% | 78% | 22% | 84% |
| planarian | 0.014 | 0.036 / 0.058 | 0% | 97% | 28% | 100% |
| hydra | 0.030 | 0.313 / 0.709 | 0% | 66% | 20% | 84% |

- **Persistence fixed:** every v2 creature is stable for 2,000 steps, with a median error 30–600× lower than v1. Each one is also *more accurate than the single-species axolotl of milestone 1* (0.0003–0.0006 vs 0.0015).
- **Healing gap closed:** healing of unseen half amputations went from 20–28% to 64–100%. The planarian (64%) is the weakest: its thin tail half carries little shape information to regrow from.
- **The genome still separates species:** each genome's own-target error after 300 steps is 0.0003–0.0006, versus ≥ 0.40 against any other species. Interpolated genomes still grow coherent in-between bodies:

![planarian to hydra](results/creatures_v2/interp_planarian_hydra.png)
![axolotl to starfish](results/creatures_v2/interp_axolotl_starfish.png)

![hydra regrowing after losing its lower half](results/creatures_v2/hydra/regen_half.png)

The site uses v2 (`?model=creatures_v1` loads v1).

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

`nca/evolve.py` runs the same algorithm offline. It uses the same trait code; `tests/test_traits.py` runs the browser's JavaScript in Node and checks it matches Python. It compares selection on the trait against a control that picks parents at random. Setup: 6 individuals, 20 generations, 3 seeds, starting from the 4 trained species plus 2 hybrids.

**With the shipped v2 model** ([results/evolution_v2.json](results/evolution_v2.json)):

![evolution with the v2 model: selection vs random parents](results/evolution_v2.svg)

| trait | gen 0 (best) | gen 20, selection (mean of 3 seeds) | gen 20, random parents | same test on the v1 model (selection / random) |
|---|---|---|---|---|
| size (living cells) | 351 | **2,259** | 925 | 1,902 / 1,055 |
| redness | 0.57 | **0.67** | 0.11 | 0.85 / 0.27 |
| elongation (height / width) | 2.80 | **2.97** | 2.12 | 4.26 / 1.81 |
| left-right symmetry | 0.99 | **0.99** (kept) | 0.64 (lost) | 0.93 / 0.63 |

- **Selection beats random parents on every trait, with both models.** Symmetry can't improve from 0.99, but without selection mutations destroy it.
- **The v2 genome space is stiffer.** Redness and elongation move far less under selection than with v1 (elongation +6% vs +52%). v2's creatures are much more stable and accurate (milestone 2), and the same robustness that makes them hold their shape resists being pushed into new shapes. Raw size is the exception.
- **Selecting for size grows tumours.** The fastest way to get "more living cells" is to lose growth control. Creatures turn into blobs that fill nearly the whole dish (2,259 of 2,304 cells). Mutation alone drifts that way too (925 with random parents), so overgrowth is the rule's natural failure mode.
- Fitness here is measured once, at step 200, so long-run stability is not selected for.
- The v2 run ran on a Kaggle CPU notebook because the shared Mac was swapping (`kaggle/build_eval.py --evolve --no-gpu`). The v1 run ([chart](results/evolution.svg)) ran on the Mac.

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

## GPU engineering

![architecture](docs/architecture.svg)

Each step runs two WGSL compute dispatches over a GPU-resident `[H][W][16]` state buffer:

- **update:** a fused kernel that does 3×3 perception, a 72→192→16 MLP in vec4 arithmetic, and the hashed stochastic update;
- **life:** alive masking, which needs a grid-wide barrier.

The render shader reads the same buffer, so the state never round-trips to the CPU. Measured on an M1 with [`web/bench.html`](web/bench.html), every variant first checked to give the same cells:

| Grid | Shipped (vec4 fused) | Scalar fused (before) | Naive, one kernel per layer | WebGL2 fallback |
|---|---|---|---|---|
| 48² (the site) | 2,389 steps/s | 1,351 | 281 | 528 |
| 128² | 350 | 190 | 37 | 130 |
| 512² | 24 | 12 | 2.3 | 7.7 |

- **Fusion pays most:** the naive hidden-layer kernel alone takes 13× longer than the whole fused update, because it streams intermediates through memory with uncoalesced loads.
- **vec4 was worth another 1.75–1.96×.**
- **Parity:** the browser engines are tested against PyTorch on a shared, bit-identical random update schedule.

Throughput curves, GPU timestamps per kernel, workgroup and batching experiments, the parity method and the trade-offs: **[docs/ENGINEERING.md](docs/ENGINEERING.md)**.

## How it works (short version)

| Biology | Here |
|---|---|
| A zygote | One seed cell with all hidden channels set to 1 |
| The genetic program every cell runs | A shared MLP, (64 sensed + 8 genome) → 192 → 16 (128 hidden in milestone 1) |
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
web/        the static site: index / evolve / compare pages, WGSL shaders
web/js/     engine.js (WebGPU), gl-engine.js (WebGL2), renderer, inspector, traits, page scripts
web/test/   in-browser shader-vs-PyTorch parity test and its fixtures
web/bench/  kernel benchmark (bench.html): naive and scalar reference kernels
docs/       ENGINEERING.md (GPU write-up), architecture and throughput diagrams
kaggle/     builds a self-contained Kaggle notebook for larger training runs
results/    measured metrics and filmstrips (generated by nca/evaluate.py; demo.gif by nca/demo_gif.py)
```

## Limitations

- **Small worlds:** a 48×48 grid and 32-cell creatures, sized for a Mac GPU shared with other jobs. Training time and capacity limit how many body plans one rule can hold (milestone 2).
- **Short training horizons:** every model was trained on rollouts of 72 steps or fewer, plus pool carry-over. All the long-run failures we measured (multi-species drift, plastic saturation, homeostatic divergence) appear after hundreds of steps.
- **Simple targets:** each creature is one 2-D RGBA target image drawn procedurally. There is no 3-D, no physics and no behaviour.
- **Simple fitness:** evolution selects on traits measured at step 200, so long-run stability isn't selected for.
- **Short literature check:** the "novel to our knowledge" statement rests on a short search, not a systematic review.

## References

- A. Mordvintsev, E. Randazzo, E. Niklasson, M. Levin. *Growing Neural Cellular Automata.* Distill, 2020.
- A. M. Turing. *The Chemical Basis of Morphogenesis.* Phil. Trans. R. Soc. B, 1952.
- E. Najarro, S. Risi. *Meta-Learning through Hebbian Plasticity in Random Networks.* NeurIPS 2020.
- S. Sudhakaran et al. *Goal-Guided Neural Cellular Automata.* 2022.
- L. Hartl et al. *Neural cellular automata: applications to biology and beyond classical AI.* arXiv 2509.11131, 2025.
- L. Pio-Lopez et al. *BraiNCA: brain-inspired neural cellular automata and applications to morphogenesis and motor control.* arXiv 2604.01932, 2026.
- Medvid et al. *Activity-Dependent Plasticity in Morphogenetically-Grown Recurrent Networks.* GECCO 2026 Companion, arXiv 2604.03386.
- D. O. Hebb. *The Organization of Behavior.* 1949.

MIT licence.
