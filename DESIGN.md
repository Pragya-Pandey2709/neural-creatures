# Neural Creatures: design notes

This file explains every design choice in plain language, so each one can be defended in an interview. It is updated as each milestone lands.

## Contents
1. [What the project is](#what-the-project-is)
2. [Literature check and what is new](#literature-check-2026-12-02-and-what-is-new-here)
3. [Milestone 1: growth and regeneration](#milestone-1-decisions)
4. [Milestone 2: genome and morphogens](#milestone-2-genome-and-morphogens)
5. [Milestone 3: Hebbian plasticity](#milestone-3-hebbian-plasticity-inside-each-cell)
6. [Milestone 4: evolution](#milestone-4-evolution)
7. [Polish: tools, inspector, rewind, WebGL2](#polish)
8. [Compute log](#compute-log)
9. [Limitations and next steps](#limitations-and-next-steps)

## What the project is

Every creature on screen is a **neural cellular automaton (NCA)**: a grid of cells that all run the same small neural network. Each cell sees only its 3×3 neighbourhood. Nothing stores a picture of the creature. The shape exists only because each cell keeps making local decisions, the way an embryo builds a body. Everything you see in the browser is that network running live on the GPU. There are no videos or pre-recorded animations.

Milestones:
1. **Grow and regenerate:** a single NCA grows an axolotl from one cell and heals cuts. It is trained on the Mac and runs in the browser with WebGPU.
2. **Genome and morphogens:** one network grows several creatures, conditioned on a learned "genome" vector. The hidden channels can be viewed as chemical fields.
3. **Hebbian plasticity:** per-cell plastic weights, with measured recovery from unseen damage, plastic vs non-plastic.
4. **Evolution:** crossover and mutation of genomes, plus auto-selection.
5. **Polish:** toxins and growth factors, a cell inspector, time scrubbing, a WebGL2 fallback.

All five are done. The README has the measured results; this file explains every choice behind them.

## Literature check (2026-12-02) and what is new here

| Work | What it did | How we use it |
|---|---|---|
| Mordvintsev et al., *Growing Neural Cellular Automata*, Distill 2020 | One seed grows into a target emoji. Ingredients: 16 channels, Sobel perception, a shared ~8k-parameter MLP, stochastic updates, alive masking, sample-pool training, damage during training. | The direct base for milestone 1. |
| Sudhakaran et al., *Goal-Guided NCA*, 2022 (arXiv 2205.06806) | A goal encoder perturbs each cell's hidden state, so one NCA can make different shapes. | Prior art for milestone 2's genome conditioning. Our genome is a continuous learned vector, so it can be crossed over and mutated. |
| Najarro & Risi, *Meta-Learning through Hebbian Plasticity in Random Networks*, NeurIPS 2020 (arXiv 2007.02686) | Evolved Hebbian rules self-organise random weights during an agent's lifetime and adapt to unseen body damage. Applied to RL agents, not NCA. | The mechanism for milestone 3. |
| Pio-Lopez et al., *BraiNCA*, arXiv 2604.01932 (2026) | NCA with attention, long-range links and brain-like topology. Faster learning and better damage recovery than standard NCA. | Recent NCA damage-recovery benchmark. It has no Hebbian or lifetime-plastic weights. |
| Medvid et al., *Activity-Dependent Plasticity in Morphogenetically-Grown Recurrent Networks*, GECCO 2026 companion (arXiv 2604.03386) | Grows controllers with reaction-diffusion (MorphoNAS, not an NCA), then applies Hebbian or anti-Hebbian plasticity *after* development. Anti-Hebbian wins for competent networks. | The closest "growth plus plasticity" work. There, plasticity lives in the grown controller, not inside the developmental update rule. |
| Hartl et al., *NCA: applications to biology and beyond classical AI*, arXiv 2509.11131 (2025) | Review of NCA as models of development, regeneration and morphogenesis. | Framing and citations for the "About the science" panel. |
| Turing, *The Chemical Basis of Morphogenesis*, 1952 | Reaction-diffusion: two diffusing chemicals can spontaneously form patterns. | Why our perception includes a Laplacian (the diffusion operator). See below. |

Related but different: MeshNCA (NCA textures on meshes, SIGGRAPH 2024), DiffLogic CA (logic-gate NCA, 2025), and hobby WebGPU NCA demos that grow and erase a single pattern.

**What is novel, to our knowledge** (from a short search, not a systematic review): we found no published work that puts *lifetime Hebbian-plastic weights inside the NCA per-cell update rule* and measures plastic vs non-plastic recovery from damage unseen in training. The closest work (2604.03386) applies plasticity after growth, in a non-NCA network. Combining that with a crossable genome and live in-browser breeding also seems uncommon. Claim it as "novel to our knowledge", never "first".

## Milestone 1: decisions

### The cell
- **16 channels per cell:** RGBA (visible) plus 12 hidden channels. This matches the Distill paper. The hidden channels act like morphogens: signals that neighbours can read but that are invisible in the final picture.
- **Alpha means alive:** a cell counts as alive if any cell in its 3×3 block has alpha > 0.1. A cell that was not alive before the update, or is not alive after it, is zeroed. This "alive masking" stops empty space from computing anything, which mirrors how tissue only grows from existing tissue.

### Perception: four fixed filters
Each cell sees each channel through **identity, Sobel-x, Sobel-y and a Laplacian**, giving 16 × 4 = 64 inputs.
- Sobel filters give the *gradient*: which direction a chemical increases in. This is how a cell can tell head from tail.
- The **Laplacian** is our addition (the Distill paper used only identity and Sobel). It measures "how different am I from my neighbours", which is the diffusion term in Turing's reaction-diffusion equations. With it, the learned rule can implement diffusion directly. That makes the Turing lineage literal and gives milestone 2's morphogen view something real to show. It costs 16 extra inputs.
- The filters are **fixed**, not learned, so the only learned part is the per-cell "genetic program" (the MLP). This keeps the model small and the biology analogy clean.

### The update network
- **MLP 64 → 128 (ReLU) → 16**, with no bias on the output layer. That is 10,368 parameters (41 KB as float32), small enough to evaluate for every cell, every step, at 60 fps on a phone GPU.
- **Output layer starts at zero**, so at initialisation the rule does nothing. Training starts from a stable "do nothing" rule rather than from chaos.
- **Residual update:** `state += update`. The cell nudges its state rather than overwriting it, which makes long rollouts stable.
- In PyTorch the per-cell MLP is written as `nn.Linear` on channels-last tensors instead of 1×1 convolutions. The maths is identical, but backpropagation was about 2× faster on Apple MPS in our profiling.

### Stochastic updates
Each step, each cell fires with probability 0.5. Real cells have no global clock, and this randomness forces the rule to be robust to timing.
- **Training** uses `torch.rand` for the fire mask.
- **The browser** uses a hash: `pcg(seed + pcg(step + pcg(cell_index)))`, compared to an integer threshold. The same hash is implemented bit-for-bit in Python (`hash_fire_mask`). That is what makes an exact shader-vs-PyTorch parity test possible even though updates are random. The comparison is integer-only, so floating-point rounding can't flip a cell.

### Boundary
Out-of-grid neighbours read as zero (a bounded petri dish). Many PyTorch ports wrap around instead; zero padding means a creature can't leak across the edge, which reads better on screen.

### Training recipe (Distill's, with smaller sizes)
- **Target:** a top-down axolotl, *drawn procedurally* with PIL in `nca/targets.py` (no image licences to worry about), supersampled 8× for anti-aliased edges, premultiplied alpha. The axolotl is the classic regeneration organism.
- **Loss:** MSE between the cell RGBA (unclamped, so gradients flow everywhere) and the target.
- **Sample pool (1,024 states):** after each update, the grown states go back into the pool. Later batches start from partly or fully grown creatures, so the rule learns *persistence* (stay an axolotl for thousands of steps), not just "look right at step 60".
- **Each batch of 8:** sort by loss; the worst sample is replaced by a fresh seed, so growth from scratch is never forgotten. The 3 best get a random circular wound (radius 10 to 40% of the canvas), which teaches *regeneration*.
- **Rollout length:** 48 to 72 steps, chosen at random each iteration. That is enough for information to travel from the seed to the tail. A random length stops the rule from timing a pose to one exact step.
- **Per-parameter gradient normalisation:** each parameter tensor's gradient is divided by its norm. This is Distill's trick against exploding gradients through long unrolls.
- **Adam, lr 2e-3, dropping 10× after a third of training.** 3,000 iterations.

### Why the grid is 48×48 and the creature 32 cells
Compute. The M1 GPU is shared with two other projects' local LLM jobs, and PyTorch measured about 2.5 s per training iteration even at this size (the Distill setup, 72 grid with a 40-cell target and 8,000 iterations, would have taken about 20 hours here). A 32-cell axolotl keeps the gills and legs readable. Larger, multi-creature models (milestone 2) will be trained on a free Kaggle GPU from a prepared notebook.

### Browser engine (WebGPU)
- **State lives on the GPU** in a storage buffer laid out `[y][x][channel]`. Each step is two compute passes:
  1. `update` (nca.wgsl): perceive, MLP, stochastic residual update. It writes the new state to a second buffer and records each cell's "alive before" flag.
  2. `life` (life.wgsl): reads the new alphas and the flags, applies alive masking, and writes back to the main buffer.

  Two passes are needed because the post-update alive check looks at *neighbours'* new alphas. In one pass, a cell would read a mix of old and new neighbours (a race condition).
- **One thread per cell, 8×8 workgroups.** The weights (41 KB) are read from a storage buffer; GPU caches make shared-memory tiling unnecessary at this size.
- **Rendering reads the state buffer directly** in a fragment shader: bilinear-sampled premultiplied colour over a dark dish, a "bioluminescent" halo from a 12-tap blur of the creature's own colour, and faint cell membranes. Nothing is pre-rendered.
- **Wounds:** a brush compute shader zeroes every channel in a disc, hidden ones included, so the tissue is truly gone. Pointer drags are split into overlapping discs so fast slashes leave no gaps.
- **Constants (grid size, channels) are substituted into the WGSL before compiling**, so loops have fixed bounds the compiler can unroll.

### Testing
- `tests/test_model.py` (pytest):
  - The PCG hash matches a plain-integer reference.
  - The fire mask is deterministic, at about a 50% rate.
  - A zero-initialised rule does nothing.
  - Alive masking clears isolated cells.
  - The perception filters are correct.
  - A **NumPy transcription of the WGSL shader**, reading weights back from the exported `.bin`, matches PyTorch. This checks the shader's memory layout and maths on the CPU.
- `web/test/parity.html` runs the **real WGSL shaders** on the GPU from a fixture state that PyTorch generated (`make fixture`), with the same hashed update mask, and compares after 1, 8, 32 and 64 steps. Result on the M1 (Chromium WebGPU): max abs error 4.3e-6 after 64 steps with random weights and 7.3e-6 with the trained axolotl, against a tolerance of 1e-3.
  - It runs in a browser page rather than Node because the Node WebGPU package (Dawn bindings) is a 137 MB install. Moving it to a headless Node test is a possible later improvement.

### How results are measured (nca/evaluate.py)
- **Relative error** = RGBA MSE ÷ the MSE of an empty canvas. 0 means perfect; 1 means nothing there. This makes numbers comparable across creatures.
- **Growth and persistence:** 64 seeds are grown for 2,000 steps. We report relative error at checkpoints (median and worst). A creature counts as **stable** if its error never rises above 1.5× its own step-200 error, meaning no decay, explosion or death over the long run.
- **Regeneration:** 64 creatures, grown for 300 steps, are wounded and given 300 steps to recover. Wound types:
  - a circle: the training distribution;
  - half amputation (left, right, top or bottom half removed): never seen in training;
  - a straight 3-cell slash at a random angle: never seen in training.

  Recovery is **paired per creature**: r(t) = (error just after wounding − error at t) ÷ (error just after wounding − error of the *same creature left unwounded* for t steps). Success means r ≥ 0.9 at the end: 90% of the damage the wound caused has been undone. Comparing against the unwounded twin means an intact creature's slow drift isn't counted against healing. Wounds that removed less than 10% of the living cells (e.g. a slash that missed) are excluded and counted.
- **Translation-tolerant secondary metric:** the best match within ±4 cells of shift. It was added after inspecting failures on the final model: most "failed" circle wounds had regrown a complete axolotl about one cell off position. A circle through the trunk can split the creature into fragments, and regrowth re-centres on a surviving fragment. Both numbers are reported, and the strict one stays the headline.
- **Why not a global threshold?** The first version called a creature healed once its error dropped below 2× the intact creatures' error. Tested on a half-trained checkpoint, that rule reported barely visible wounds as "healed in 5 steps", so it was replaced *before* evaluating the final model. Thresholds should be tied to the damage actually done.

## Milestone 2: genome and morphogens

### The genome is an input to every cell
- Each species gets a learned vector of 8 numbers, its **genome**, trained jointly with the shared rule. The genome is appended to *every* cell's 64 perception inputs, so the MLP sees 72 numbers.
- Why this design: every cell in a real body carries the *same* DNA, and cells differ only in what they read from it given their surroundings. Here, every cell gets the same genome and differs only in what it perceives.
- Compared with Goal-Guided NCA (which adds a goal encoding to the hidden state each step), a plain input vector is simpler to implement in the shader (8 more weights per hidden unit). It also makes **crossover and mutation trivially well defined** (milestone 4): mix or perturb 8 numbers.
- **Genome noise during training** (optional `--genome-noise`): small Gaussian noise is added to each genome every iteration, so nearby genomes also grow viable creatures. Without it, a mutation could land somewhere the rule never saw and produce a blob.
- Pool slots are assigned to species round-robin, and each slot keeps its species, so every species gets equal training without any extra randomness. With one species and `--genome-dim 0`, the code path and RNG use are identical to milestone 1.
- New target creatures, all real regenerators and all drawn procedurally: **starfish** (regrows arms), **planarian** (a fragment regrows the whole worm), **hydra** (regrows its head).

### The morphogen view
- The *Morphogens* view renders three hidden channels at a time as magenta, cyan and yellow fields, with iso-concentration contours. This is a direct look at the signals the network invented.
- Each channel is normalised by its 90th-percentile magnitude over living cells. This is computed from the periodic GPU readback, because raw hidden values range over orders of magnitude between channels.
- Colour is hue = the mix of the three chemicals and brightness = their total (tone-mapped). Additive colour clipped to white wherever all three were strong.

### Training compute and what the results say
- The run: 4 species, 5,000 iterations, batch 8, genome noise 0.05, trained locally on the M1. It took about 2.5 h because the GPU was shared with local LLM jobs.
- **The genome works:** each species' own error is 20 to 70× lower than its error against any other species' target. Interpolated genomes grow coherent in-between bodies, which is exactly what crossover in milestone 4 needs.
- **The cost of sharing:** persistence and healing are much worse than the single-species model (README table). Two explanations are consistent with what we see:
  1. capacity, since the same 128 hidden units now encode four body plans;
  2. budget, since each species saw about 1,250 iterations' worth of updates against 3,000 for the axolotl alone.

  We haven't yet separated the two. The next experiments are a longer run, then hidden = 192.
- `kaggle/build.py` bundles the training code into a self-contained private Kaggle notebook (free T4 GPU), so those runs needn't use the shared M1.
- Grown and regenerated filmstrips look better than the strict numbers suggest: most half-amputated creatures regrow the missing half, just not to within 90% of their own pre-wound error. The README reports the strict numbers.

### v2: what changed and why
The v1 numbers pointed at two suspects, capacity and training signal per species. v2 addresses both, plus one sampling flaw:
- **Stratified batches** (`--stratify`): each batch draws batch/4 samples from each species' share of the pool. In v1 the species mix of a batch of 8 was random, so a species could go several iterations with no gradient signal, and the seed-reset and damage slots were spread unevenly. This is a pure sampling fix; the objective is unchanged.
- **More training:** 12,000 iterations at batch 16 is 4.8× v1's sample budget per species. The pool is 2,048 (512 per species), and 6 of 16 samples per batch are damaged (v1: 3 of 8). That ran in about 42 minutes on a free Kaggle T4 (0.21 s/iteration).
- **Capacity:** 192 hidden units instead of 128 (17,088 parameters). The browser engines read the hidden size from the model file, and the parity fixtures include the shipped v2 model on WebGPU (1.2e-5) and WebGL2 (1.1e-5).
- **Evaluation** runs inside the same Kaggle notebook straight after training (`kaggle/build.py --eval-targets`), with the same protocol and code as every other number in the README.
- **Ablation (v2a, 128 hidden, same recipe):** unseen half-amputation healing 66 / 80 / 53 / 61% (axolotl / starfish / planarian / hydra), against v1's 20–28% and v2b's 92 / 100 / 64 / 88%. So the stratified, longer training did most of the work, and capacity added the rest, including long-run stability: at 128 hidden the planarian drifts (stable in 38% of runs, step-2,000 error 0.063), while at 192 all four species are stable. Single runs each, so the per-species differences are indicative.

## Milestone 3: Hebbian plasticity inside each cell

### Where the plasticity lives
Each cell's update network gets a small **plastic layer**:

```
h   = relu(W1 · [perception, genome] + b1)    fixed, 128 units
pre = tanh(Wz · h)                            fixed, K = 16 units
dx  = (W2 + P_cell) · pre                     P_cell: 16 × 16 plastic synapses, one matrix per cell
P_cell += eta ⊙ (A ⊙ post·preᵀ + B ⊙ pre + C ⊙ post + D),   post = tanh(dx),   clipped to [-1, 1]
```

- **The ABCD rule** is the generalised Hebbian rule from Najarro & Risi (2020). Every synapse has its own learned coefficients: A for correlation ("fire together, wire together"), B and C for pre-only and post-only terms, D for drift, and a learning rate eta. Training learns *how to learn*, not just the weights.
- **P is cell state, not a parameter.** It starts at 0 in a newborn cell, changes only with that cell's own activity, and is erased when the cell dies or is cut away. A healing wound is regrown by naive cells that must adapt in place.
- **Why only the last layer is plastic:** 16×16 = 256 numbers per cell is affordable. A 48×48 grid holds 590k plastic synapses, 2.4 MB on the GPU, and backpropagation through time on 8 creatures × ~60 steps still fits in memory with gradient checkpointing. Making the 72→128 layer plastic would be 36× larger.
- **Only cells that fire learn** in a given step. Plasticity runs on the same stochastic clock as the state update.
- **The non-plastic control is the identical network with the Hebbian update switched off** (`--arch static`): same layers, same parameter count, P stays 0. The comparison isolates plasticity, not network size. (The A, B, C, D and eta parameters exist but get no gradient in the control.)
- **The pool stores each creature's P** (fp16, so 256 creatures ≈ 300 MB). Plasticity must keep the creature stable over thousands of steps, just as the weights must.

### Browser
- `nca_plastic.wgsl` / `life_plastic.wgsl` mirror `PlasticNCA`. All weights are packed into one storage buffer, because WebGPU guarantees only 8 storage buffers per shader stage and the plastic step needs 7. Offsets are substituted as constants.
- The erase brush also wipes the plastic synapses. It reuses the same brush shader, compiled with a per-cell stride of 16×16.
- `tanh` is computed as `tanh(clamp(x, -15, 15))`. On the M1's driver, plain WGSL `tanh` returned NaN for large inputs (the parity test caught this at step 64). Clamping changes nothing in float32, since tanh(15) rounds to 1.
- Parity fixtures now cover four cases: plain, genome, plastic and static. The plastic case also compares the 256 synapses of every cell after the last snapshot, on a 24×24 grid to keep fixtures small (about 0.8 MB each). Current result: max abs error 4.8e-4 at step 64 for the random plastic rule (its state grows to values above 100), and ≤ 7.3e-6 for the other cases. Its random rule is deliberately mild: with very strong random plasticity the rollout becomes chaotic and amplifies float32 rounding about 10× every 10 steps, so no two correct implementations agree at step 64.

### Training (Kaggle T4)
- Both models were trained on a free Kaggle T4 from notebooks generated by `kaggle/build.py`. Each ran 3,000 iterations, batch 8, pool 256, with the same seed and recipe as milestone 1; the only difference is `--arch plastic` vs `--arch static`.
  - Plastic: 0.45 s/iteration, final loss 0.0014.
  - Static: 0.10 s/iteration, final loss 0.0017.
  - Total GPU quota used: about 0.5 h.
- **Why the pool is 256, not 1,024:** each pooled plastic creature carries 590k synapses. The static control uses the same pool size so the comparison stays matched.
- Kaggle gotcha: a notebook pushed without `--accelerator NvidiaTeslaT4` runs on CPU, and the docker image picked by the first push stays pinned to later versions. The first account we tried could not get GPUs at all (presumably not phone-verified), so a GPU-check notebook (`nvidia-smi` plus `torch.cuda.is_available()`) now runs before any training push.

### The comparison page (`web/compare.html`)
- Both creatures run live side by side. They use the same hashed update schedule (same seed), and every mouse cut or preset wound is applied to both.
- The presets (lower-half amputation, diagonal slash, head removal) are wound shapes neither model saw in training; training used only random circles.
- Under the live view sit the **measured** median recovery curves from `nca/evaluate.py`, generated by `nca/m3_report.py` into `web/data/m3_recovery.json`. The page labels them as measured, not live.
- A live readout shows the mean |change| of plastic synapses per second, so a viewer can see the plastic creature's synapses rewiring after a wound.

### Result and what it means
- **Evaluation:** both models were evaluated on the same Kaggle T4 by `kaggle/build_eval.py`, which embeds the checkpoints in a notebook. The local GPU was saturated by another project's LLM server, and evaluating the two models on different devices would have given them different random streams.
- **Healing:** plasticity did **not** improve healing from unseen wounds.
  - Half amputation: plastic 56% vs static 81%. The plastic creature is faster when it succeeds (60 vs 88 steps).
  - Slash: 98% vs 98%.
  - Trained circle wounds: 70% vs 73%.
- **Mechanism, measured** (`results/m3/plastic_synapse_drift.json`): mean |P| climbs from 0.32 at step 100 to 0.90 at step 2,000, and the fraction of synapses at the ±1 clip goes from 9% to 84%. The body holds until about step 1,000, when roughly 80% are saturated, then degrades.
- **Interpretation:** the rule was meta-learned on short rollouts (≤72 steps, plus pool carry-over). Nothing ever penalised runaway potentiation, so the learned rule potentiates indefinitely. Real nervous systems balance Hebbian growth with homeostatic scaling and depression, and Medvid et al. 2026 found anti-Hebbian rules work better in grown networks.
- **Next experiments, in order:**
  1. A decay term P ← (1−λ)P with learned λ (homeostasis).
  2. Longer training rollouts, or occasional 500-step "lifetime" rollouts without gradients, used to filter the pool.
  3. A pool of 1,024 for both arms.
- **Why we report it anyway:** the comparison was designed so a negative result is still informative. It is matched architecture, matched training, the same device for evaluation, and a paired metric. The README says so plainly rather than tuning until plasticity "wins".

### Follow-up: homeostatic decay (one run, not tuned)
- **Change:** P ← clip((1 − λ)·P + η·Hebb), with λ = sigmoid(learned), per synapse, initialised at about 0.007 and applied only when the cell fires. Everything else in the recipe is identical: Kaggle T4, 3,000 iterations, pool 256, the same seed. Evaluated on a T4 with the same protocol.
- **Learned values:** λ median 0.0075 (range 0.004–0.017); η median 0.05.
- **Synapse drift:** synapses plateau instead of saturating. At the clip: 28% at step 500 and 25% at step 2,000, versus 56% and 84% without decay.
- **Healing and growth (vs plain Hebbian and static):**
  - growth error at step 200: 0.002 vs 0.013 and 0.015;
  - trained circle wounds: 92% vs 70% and 73%;
  - unseen half amputation: 61% vs 56% and 81%;
  - unseen slash: 94% vs 98% and 98%.
- **New failure:** after about 1,000 steps the cell state diverges (relative error 4.4375 at step 1,500). Decay bounds the synapses but not the state they drive.
- **Interpretation:** every failure is long-horizon, and every model was trained on horizons of 72 steps or fewer. The next principled step is training with longer rollouts, e.g. occasional 500-step gradient-free rollouts that filter the pool. Further tuning of the plasticity rule against the evaluation would amount to tuning until it wins, so we stopped here as instructed.
- On `/compare.html?variant=homeostatic` the left creature is this model, so the late divergence is visible live.

## Milestone 4: evolution

- **Why the genome makes breeding easy:** the genome is a plain 8-number input (milestone 2), so any 8 numbers are a valid creature. Uniform crossover takes each gene from one parent with probability ½; mutation adds N(0, σ²) per gene. Species sit about 1.4–2.1 apart in genome space, so σ = 0.15 per gene (≈ 0.4 in total) is a small step, and the slider goes to 0.6.
- **Genome noise during training** (σ = 0.05) is what makes nearby genomes viable at all. Interpolated genomes grow coherent in-between bodies (milestone 2 results), so offspring are usually creatures, not noise.
- **Selection scheme:** truncation selection with elitism. With 6 dishes, the best 2 are kept and regrown from a seed alongside 4 children. It is the simplest scheme that can't lose its best individual, and it is easy to explain on screen.
- **Fitness is measured, not predicted:** every individual is grown from one cell for 200 steps by the real rule, and the trait is computed from the grown state (`traits.js` / `evolve.py`). The browser and the offline script share the definitions, and a Node-based test keeps them identical. A first version un-premultiplied colour *before* clipping, so faint edge cells could score redness above 1. Selection exploited that immediately; it was fixed before reporting.
- **Control:** the same loop with parents chosen at random. This separates "selection did something" from "mutation drifts".
- **v1 vs v2 model:** the same experiment on the two multi-species models shows a trade-off. v2 is far more stable and accurate, but its genome space responds less to selection on shape traits (elongation +6% vs +52%). Robust development canalises variation, which echoes Waddington's *canalisation* in biology. The more robust the developmental program, the less a mutation changes the body.
- **Family tree:** every individual (kept parents included) is a node with its body colour and links to its parents, drawn as an SVG with one row per generation.

## Polish

- **Toxin / growth factor** change only the hidden channels (4–15) of living cells, with a quadratic falloff from the brush centre. Visible colour and alpha are left alone, so any visible effect comes from how the rule responds to the perturbed signals.
- **Cell inspector:** the browser recomputes one cell's forward pass on the CPU, with the same filters and weight layout as the shader. It is verified against the GPU's actual update (2e-7), so it shows exactly what that cell's copy of the network computed.
- **Rewind** stores a snapshot every 10 steps in a 60-slot GPU buffer (copyBufferToBuffer, no CPU round trip). Resuming after a rewind truncates the newer snapshots, so history branches like an undo stack.
- **WebGL2 fallback:**
  - 16 channels as four RGBA32F textures, and an update pass writing 4 render targets (MRT);
  - a life pass, with three texture sets rotated so no pass reads its own output;
  - weights in a float texture, read 4 at a time;
  - the same PCG hash in GLSL `uint` arithmetic, so it is checked against the same PyTorch fixtures as the WGSL.

  It is limited to non-plastic models: the plastic step would need another 256 floats per cell.
- **GPU kernels:** the update kernel was rewritten with vec4 arithmetic after benchmarking (1.75–1.96× more steps/s, same parity error profile). The scalar original and a naive one-kernel-per-layer version are kept in `web/bench/` as references. `docs/ENGINEERING.md` has the measurements, the parity method and the kernel trade-offs.
- **Hosting:** the site is fully static (HTML, ES modules, WGSL, weights as `.bin` + `.json`), so GitHub Pages serves it as is. `make pages` publishes the committed `web/` tree as the `gh-pages` branch (a commit whose tree *is* `web/`), so the gitignored dev models never ship and there is no build step to go stale. It needs no Actions workflow, so it works even when CI is unavailable. All paths are relative, so the same files work under `localhost:8790/` and `/neural-creatures/`.
- **Demo GIF:** `nca/demo_gif.py` steps the trained PyTorch model (the same weights the site loads) and writes the frames, so the README animation is real output, not a screen recording that could drift from the model.
- **Testability:** pages split their frame work into `tick()`, because `requestAnimationFrame` stops in hidden tabs. Automated checks drive `tick()` directly.

## Compute log

| Run | Where | Time | Notes |
|---|---|---|---|
| M1 axolotl, 3,000 iterations | M1 MPS (shared) | ~48 min | ~1 s/iteration with other jobs on the GPU |
| M2 v1, 4 species, 5,000 iterations | M1 MPS (shared) | ~2.5 h | GPU contended by a local LLM server |
| M3 plastic / static, 3,000 iterations each | Kaggle T4 | 0.45 / 0.10 s/iteration | ~0.5 GPU-h in total |
| M3 homeostatic, 3,000 iterations + evaluation | Kaggle T4 | ~0.5 GPU-h | |
| M2 v2b, 12,000 iterations + evaluation | Kaggle T4 | ~0.8 GPU-h | 0.21 s/iteration |
| M2 v2a (128 hidden), 12,000 iterations + evaluation | Kaggle T4 | ~0.6 GPU-h | 0.15 s/iteration; ablation |
| Evolution, v1 model | M1 MPS | ~15 min | |
| Evolution, v2 model | Kaggle CPU notebook | ~35 min | the shared Mac was swapping heavily; no GPU quota used |

Kaggle runs use private notebooks generated by `kaggle/build.py` / `kaggle/build_eval.py`, which embed the source (and, for evaluation, the checkpoints). Only weights and result JSON/PNG files are downloaded. The Kaggle account and GPU slots are shared with other projects through `~/code/ml-portfolio/RESOURCES.md`.

## Limitations and next steps

- **Training horizon is the common thread** in the failures that remain: plastic-synapse saturation and homeostatic divergence after about 1,000 steps. All models trained on rollouts of 72 steps or fewer. Next: occasional long gradient-free rollouts that filter the pool, then a plastic model trained that way.
- **Weakest healing:** the planarian heals only 64% of half amputations in v2. A thin tail half carries little positional information. Training on half-amputation damage would likely help, but then that damage would no longer be "unseen", so it would need a new held-out test wound.
- **Scale:** a 48×48 grid with 32-cell creatures. The engines handle larger grids (it's a constant substitution), but training cost grows with area.
- **Evolution fitness** is measured once at step 200. A fitness that also rewards stability and healing would breed sturdier creatures; selecting on raw size breeds overgrowth, which we report.
- **Literature claim:** "novel to our knowledge" rests on a short search (documented above), not a systematic review.
