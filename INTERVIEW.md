# Neural Creatures: interview notes

A 2-minute pitch, a 10-minute technical walkthrough, and the hard questions with honest answers. Every number here is measured and comes from the README, [DESIGN.md](DESIGN.md) or [docs/ENGINEERING.md](docs/ENGINEERING.md).

## The 2-minute pitch

> Neural Creatures is a set of animals that grow from a single cell and heal when you cut them. They are computed live on your GPU in the browser.
>
> Every cell runs the same tiny neural network (17,000 parameters) and only sees its 8 neighbours. No cell knows what the body should look like. The axolotl, starfish, planarian and hydra emerge from local decisions, the way an embryo does. This is a neural cellular automaton, after Mordvintsev et al.'s Growing NCA (Distill 2020).
>
> I built three things on top of that.
>
> - **A genome.** One network grows four species, each selected by 8 learned numbers that every cell reads. Because the genome is a continuous vector, you can breed creatures: cross two genomes, mutate them, or let selection evolve a trait.
> - **An experiment.** I put lifetime Hebbian-plastic synapses inside each cell, so cells rewire while they live, and compared against an identical static network on wounds neither saw in training. Plasticity *lost*: 56% vs 81% of half-body amputations healed. I measured why (the synapses saturate) and report it as a negative result.
> - **The engineering.** WGSL compute kernels run the network at 2,389 steps per second on the site's dish. That's 40 steps per 60 fps frame on an M1, with a WebGL2 fallback. A parity suite checks both browser engines against the PyTorch model to within 1.4e-5. Benchmarking showed the first kernel used a small fraction of the GPU, so I rewrote it in vec4 arithmetic for a 1.75–1.96× speed-up, re-verified parity, and shipped it.
>
> The single network heals 64–100% of unseen half-body amputations across the four species, and the whole thing ran for $0 on a laptop and free Kaggle GPUs.

**Demo, if there's a screen (60 seconds):**

1. Open the live site and let a creature grow.
2. Drag across it to cut it, and watch it heal.
3. Switch to the *Morphogens* view to show the hidden chemical signals the network invented.
4. Click a cell with *Inspect* to see its 192 hidden units firing.
5. Open *Breed* and cross two species.

## The 10-minute technical walkthrough

### 1. NCA and training (about 3 minutes)

**The cell.**

- Each cell holds 16 float channels: RGBA plus 12 hidden channels it shares with its neighbours.
- Each step it **perceives** with four fixed 3×3 filters per channel: identity, Sobel-x, Sobel-y and a Laplacian. I added the Laplacian to the original recipe because it is the diffusion term in Turing's reaction-diffusion equations, so the hidden channels can behave like diffusing morphogens.
- The 64 perception values plus the 8-number genome feed an MLP: 72 → 192 (ReLU) → 16. The last layer is zero-initialised, so the untrained rule does nothing.
- The output is a **residual update**, applied only to cells whose **fire mask** bit is set (half the cells per step), because real cells have no global clock.
- After the update, **alive masking** clears any cell with no living neighbour (alpha > 0.1) both before and after the update.

**Training** follows the Distill recipe, made smaller to fit a shared M1:

- A **sample pool** of creatures at every stage of growth. Each batch, the worst sample is reset to a seed and the best few get circular wounds. The rule therefore learns to *reach* the shape, *keep* it, and *repair* it.
- 48–72 steps of backpropagation through time per sample.
- Per-parameter gradient normalisation; Adam at 2e-3 with a 10× drop after a third of training.
- The axolotl (10k parameters) trained in 3,000 iterations, about 48 minutes on the M1.

**Multi-species.**

- Each species is a learned 8-number genome, appended to every cell's input.
- v1 healed poorly: 20–28% of half amputations. v2 changed three things:
  - stratified batches, so every species is in every batch;
  - 4× the training (12,000 iterations on a Kaggle T4);
  - 192 hidden units instead of 128.
- An ablation (v2a: the same recipe at 128 hidden units) showed most of the gain comes from the recipe; the extra capacity adds 10–30 points and fixes long-run drift.

**Evaluation.**

- Relative error: MSE divided by the MSE of an empty canvas.
- A wound counts as healed when the creature recovers 90% of the way back to an unwounded twin that runs on the same random schedule. A wound only counts if it removed at least 10% of living cells.
- Training only ever used circular wounds; half-body amputations and slashes are held out.

### 2. The WGSL kernels (about 2 minutes)

- **State** lives in one GPU storage buffer, `[H][W][16]` float32, channels-last. That is the PyTorch layout, so parity is a flat compare. The render shader reads the buffer directly, so state never comes back to the CPU during play.
- **One step is two compute dispatches:**
  - **update**, a single fused kernel: perceive, MLP, residual update, and a "was alive before" flag;
  - **life**: alive masking.

  The split exists because alive masking needs the *new* alpha of all 8 neighbours. WebGPU has no grid-wide barrier inside a dispatch, so the step has to be cut where cells depend on each other's new values. The life pass costs about 9% of the step.
- **Compile-time constants:** channel count, hidden size and grid size are substituted into the WGSL before compiling. Loop bounds and array sizes are then constants the compiler can unroll and keep in registers.
- **Randomness is a hash, not an RNG state:** `fire = pcg(seed + pcg(step + pcg(cell))) < threshold`. It is stateless, so there is no RNG buffer, and it produces identical bits in Python, WGSL and GLSL. That is what makes exact parity testing possible.
- **Rewind** is a 60-slot snapshot ring filled with GPU-to-GPU copies.
- **Fallback:** a WebGL2 engine does the same maths in fragment shaders. The 16 channels live in four RGBA32F textures written through 4 render targets, and three texture sets rotate so no pass reads its own output.

### 3. Parity with PyTorch (about 1.5 minutes)

- The browser engines are re-implementations, so they're tested against the model that was trained, not against themselves.
- `nca/fixture.py` saves an exported model, a start state, and the PyTorch states after 1, 8, 32 and 64 steps. There are six cases: plain, genome, the shipped 4-species model, and three Hebbian variants whose per-cell synapses are compared too.
- `web/test/parity.html` runs each case on the GPU with the same hashed schedule and takes the max absolute difference over every cell and channel. The tolerance is 1e-3.
- Result: all 36 checks pass. The worst error is 1.4e-5 for the shipped model and 4.8e-4 for the plastic model, whose synapses integrate every activation.
- **Story worth telling:** parity caught a real driver bug. On the M1, WGSL `tanh` returned NaN for large inputs; the plastic case failed at step 64. The fix is `tanh(clamp(x, -15, 15))`, which is exact in float32 because tanh(15) rounds to 1.

### 4. The optimisation story (about 2.5 minutes)

1. **Built a benchmark page** (`web/bench.html`). It measures steps per second from 32² to 512² for every engine variant, with GPU timestamps per kernel. Every variant is first checked to produce the same cells.
2. **First lesson: measurement hygiene.** The first numbers were 2.5–6× too slow because another project's local LLM was using the GPU. I negotiated a 25-minute exclusive window with the other sessions, verified the GPU was idle, and ran the benchmark three times. Runs agree within 5%.
3. **Fused vs naive.**
   - The naive version is one kernel per layer, the obvious port of the PyTorch module. It writes 72 inputs and 192 hidden activations per cell to memory.
   - The fused kernel is **8.5–10.6× faster**.
   - Timestamps show where the time goes. At 256², the naive hidden-layer kernel alone takes 102 ms against 7.7 ms for the whole fused update. Each thread re-reads its input row from global memory 192 times, with uncoalesced addresses.
4. **Roofline sanity check.** The kernel is compute-bound from 48² up: cell-updates per second stay flat while steps per second fall as 1/cells. But the original scalar kernel achieved only about 110 GFLOP/s, roughly 4% of the M1's ~2.6 TFLOP/s.
5. **vec4 rewrite.**
   - Perception naturally produces 4 numbers per channel (identity, Sobel-x, Sobel-y, Laplacian), in the order layer 1 consumes them. So the 72 inputs become 18 `vec4`s and each hidden unit is 18 `dot()` calls with 16-byte loads.
   - I transposed W2 on upload so layer 2 is 4 `vec4` multiply-adds per hidden unit.
   - I reused perception's alpha loads for the alive test.
   - Result: **1.75–1.96× faster** at every grid size. Re-verified by the equivalence check and the full parity suite, then shipped.
6. **Small findings.**
   - Batching steps into one command buffer only helps below 64², because a submit costs about 50–80 µs.
   - An 8×8 workgroup is best. 4×4 loses 29%, because Apple GPUs run 32-thread SIMD groups and a 16-thread workgroup leaves half idle.
   - WebGL2 is 3–4.5× slower.
7. **Where it stands:** about 220 GFLOP/s, roughly 8% of peak. The next steps would be f16 or a tiled-GEMM formulation, with the trade-offs in ENGINEERING.md.

### 5. Close (30 seconds)

The plasticity result: matched architecture, matched training, same evaluation device, paired metric, and plasticity lost. The synapses saturate: 84% sit at their clip by step 2,000, and the body degrades after about step 1,000.

One principled fix, a learned homeostatic decay, bounded the synapses but let the cell state diverge. Every failure is long-horizon, and every model trained on rollouts of 72 steps or fewer. That points at the next experiment rather than at more tuning.

## Tough questions, honest answers

**1. What's actually novel here? What isn't?**

Most of it isn't novel:

- Growing and regenerating NCAs are Mordvintsev et al. (Distill 2020).
- Conditioning one NCA on a goal vector is Sudhakaran et al.'s Goal-Guided NCA (2022).
- The ABCD Hebbian rule is Najarro & Risi (NeurIPS 2020).
- WebGPU NCA demos exist.
- Kernel fusion and vec4 vectorisation are standard GPU practice.

What I couldn't find in a short search (not a systematic review) is lifetime Hebbian synapses placed *inside* the NCA's per-cell update rule and measured against a matched static control on unseen damage. The closest is Medvid et al. (GECCO 2026), which applies plasticity *after* growth, in a non-NCA network. I'd call it "novel to my knowledge", never "first", and the result was negative. The genome-as-breedable-vector with live in-browser evolution is an uncommon combination, not a new idea.

**2. Why didn't Hebbian plasticity help?**

Because the learned rule only ever potentiates.

- Mean |P| rose from 0.32 at step 100 to 0.90 at step 2,000, and the fraction of synapses at the ±1 clip went from 9% to 84%. The body held until about step 1,000, when roughly 80% were saturated, then degraded.
- The rule was meta-learned on rollouts of 72 steps or fewer, plus pool carry-over, so nothing ever penalised runaway potentiation over a lifetime.
- Saturated synapses also carry no information, so a regrowing wound region (naive cells, P = 0) has to adapt next to cells whose plasticity has stopped being useful.
- When it did heal, the plastic creature was faster (60 vs 88 steps), but it healed half amputations less often: 56% vs 81%.

**3. Isn't that just under-training? Did you give up too early?**

It might be under-training on the right horizon; that's my main hypothesis.

- I deliberately tried one principled fix, not many: a learned per-synapse homeostatic decay. It worked on its own terms (synapses at the clip fell to about 25%; trained-wound healing rose to 92%). But it didn't beat static on unseen amputations (61% vs 81%), and the state diverged after about 1,000 steps.
- Tuning the plasticity rule against the evaluation until it wins would be overfitting the test.
- The experiment that would actually test the hypothesis is training with occasional long gradient-free rollouts (say 500 steps) that filter the pool. I haven't run it.

**4. How "unseen" is the unseen damage? Did you pick metrics after seeing results?**

- Training only ever used random circular wounds. Half-body amputations and straight slashes are held out.
- The success criterion (90% recovery relative to an unwounded twin on the same random schedule, wounds removing at least 10% of cells) replaced an earlier threshold that I judged too lenient.
- I also report a shift-tolerant secondary metric (it allows ±4 cells of displacement) for the axolotl's circle wounds: 74% pixel-exact vs 92% shift-tolerant. That metric was added *after* looking at failures, and the README says so. Headline numbers use the strict metric.

**5. How statistically solid are these numbers?**

Each evaluation uses 64 creatures per wound type with deterministic seeds, so the per-model rates are reasonably tight. But every model is **one training run**: one seed for M1, v2, plastic, static and homeostatic. So differences between models of a few points (e.g. 88% vs 94% on circles) aren't meaningful; 56% vs 81% probably is, but I'd want 3 seeds to claim it properly. Evolution used 3 seeds per arm. The v2a ablation is also a single run, and I say so.

**6. Multi-species healing jumped from 20–28% to 64–100%. Didn't you just train longer?**

Partly, and I measured how much.

- The v2a ablation keeps v2's recipe (stratified batches, 4× training) but v1's 128 hidden units. It heals 53–80% of half amputations, so the recipe accounts for most of the jump.
- 192 hidden units add another 10–30 points per species and fix long-run stability: at 128 units the planarian drifts, stable in only 38% of runs.
- The planarian is still the weakest at 64%. Its thin tail half carries little positional information.

**7. How do you know the browser matches PyTorch, and why isn't the error zero?**

- **How:** a shared, bit-identical random schedule (the PCG hash), golden fixtures from PyTorch, and a max-absolute-difference compare over every cell and channel at 1, 8, 32 and 64 steps, for six model types on both engines.
- **Why not zero:** float32 reassociation. GPUs fuse multiply-adds, and the vec4 kernel sums in a different order from PyTorch. The error is about 1e-7 after one step and grows through the nonlinear dynamics, because a cell near the alive threshold can tip and change what its neighbours see.
- **Size:** the worst case (plastic) is half the 1e-3 tolerance. If the error ever jumped by orders of magnitude, that would be a bug, which is how the `tanh` NaN was found.

**8. You're at 8% of GPU peak. Why not fix that?**

Because the site doesn't need it: the 48² dish already fits 40 steps per frame and the UI uses at most 16. The remaining gap has known causes:

- each thread runs a 72×192 matrix-vector product with no data reuse beyond the cache;
- ReLU sparsity makes layer 2 diverge within SIMD groups;
- everything is float32.

Closing it means a tiled-GEMM formulation (groups of cells times tiles of W1, which is 55 KB and over the 32 KB workgroup-memory limit, so it needs tiling) or f16. f16 would blow up the parity error and isn't universally available in WebGPU. I'd do the GEMM version if the goal were large grids.

**9. Isn't the naive baseline a strawman?**

It's the obvious layer-by-layer port of the PyTorch module (one kernel per layer, one thread per cell, cell-major intermediates), not a tuned GEMM. A feature-major layout with tiling would close much of the gap, and ENGINEERING.md says so. The comparison shows how much a per-cell MLP this small gains from keeping intermediates out of memory. Fusion gets that with less code than tiling. The scalar-vs-vec4 comparison is not a strawman: both are fused, and vec4 is what shipped.

**10. Why is vec4 faster, and how do you know you didn't break anything?**

- **Why:** a quarter of the load instructions (16-byte loads of weights, inputs and state), `dot()` chains, and an 18-element input array that's easier to keep in registers than a dynamically indexed 72-float one. I didn't have profiler counters, so the split between those causes is a hypothesis. The measured fact is 1.75–1.96× more steps per second and 2.5× less update-kernel GPU time at 256².
- **Not broken:** the benchmark checks the vec4 kernel against the scalar one (max |diff| 1.2e-6 after 100 steps), and the full PyTorch parity suite passes with the same error profile as before. I also checked all three site pages by hand.

**11. Is the evolution part real, or a toy?**

It's a small but controlled experiment:

- Selection on a trait is compared against a control that picks parents at random: 6 individuals, 20 generations, 3 seeds.
- Selection beat the control on all four traits, e.g. size 2,259 vs 925 living cells with the v2 model.
- With v2 some traits moved less than with v1, which I read as the better-trained genome space being more canalised (stiffer). That's an interpretation, not a test.
- The honest caveat is the fitness: it's measured once at step 200. Selecting for raw size breeds tumour-like overgrowth, and a fitness that also rewarded stability and healing would breed sturdier creatures.

**12. What went wrong along the way, and what would you do next?**

What went wrong:

- the M1 driver's `tanh` NaN (caught by parity);
- Kaggle notebooks silently running on CPU without an explicit accelerator flag;
- a local evaluation starved by another project's LLM, so both plasticity arms were evaluated on the same Kaggle T4 for matched random streams;
- the first benchmark numbers being 2.5–6× off because of GPU contention.

Next, in order:

1. long gradient-free rollouts that filter the pool, then retrain the plastic model that way, to test the long-horizon hypothesis;
2. 3 training seeds for the plastic/static comparison;
3. vectorise the WebGL2 fallback the way the WGSL kernel was;
4. a fitness for evolution that rewards stability and healing, not just a snapshot.
