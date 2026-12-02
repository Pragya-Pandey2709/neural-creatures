# Neural Creatures: design notes

This file explains every design choice in plain language, so each one can be defended in an interview. It is updated as each milestone lands.

## What the project is

Every creature on screen is a **neural cellular automaton (NCA)**: a grid of cells that all run the same small neural network. Each cell sees only its 3×3 neighbourhood. Nothing stores a picture of the creature. The shape exists only because each cell keeps making local decisions, the way an embryo builds a body. Everything you see in the browser is that network running live on the GPU. There are no videos or pre-recorded animations.

Milestones:
1. **Grow and regenerate (done):** a single NCA grows an axolotl from one cell and heals cuts. It is trained on the Mac and runs in the browser with WebGPU.
2. **Genome and morphogens:** one network grows several creatures, conditioned on a learned "genome" vector. The hidden channels can be viewed as chemical fields.
3. **Hebbian plasticity:** per-cell plastic weights, with measured recovery from unseen damage, plastic vs non-plastic.
4. **Evolution:** crossover and mutation of genomes, plus auto-selection.
5. **Polish:** toxins and growth factors, a cell inspector, time scrubbing, a WebGL2 fallback.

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
- `web/test/parity.html` runs the **real WGSL shaders** on the GPU from a fixture state that PyTorch generated (`make fixture`), with the same hashed update mask, and compares after 1, 8, 32 and 64 steps. Result on the M1 (Chrome WebGPU): max abs error 4.3e-6 after 64 steps, against a tolerance of 1e-3.
  - It runs in a browser page rather than Node because the Node WebGPU package (Dawn bindings) is a 137 MB install. Moving it to a headless Node test is a possible later improvement.

### How results are measured (nca/evaluate.py)
- **Success threshold TAU** = 2 × the 95th-percentile MSE of *intact* creatures at step 200. This rule is fixed in code before looking at any damage results, so it can't be tuned to flatter regeneration.
- **Growth stability:** 64 seeds are grown for 2,000 steps. We report median and maximum MSE at checkpoints, plus the fraction still under TAU at every checkpoint after step 200.
- **Regeneration:** 64 creatures grown for 300 steps are wounded and given 300 steps to recover. Wound types:
  - circle: the training distribution;
  - half amputation (left, right, top or bottom half removed): never seen in training;
  - a straight 3-cell slash at a random angle: never seen in training.

  We report the success rate and the median number of steps to recover.
