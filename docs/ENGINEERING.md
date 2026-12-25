# GPU engineering: the NCA step kernels

This is how the creatures run at interactive speed in a browser: what the WGSL compute kernels do, how fast they are on an Apple M1, what a fused kernel buys over a layer-by-layer one, how the browser engines are kept numerically identical to PyTorch, and which trade-offs were made. Every number below was measured with [`web/bench.html`](../web/bench.html) or [`web/test/parity.html`](../web/test/parity.html); the raw results are in [`results/bench/`](../results/bench).

![architecture](architecture.svg)

## The workload

One NCA step updates every cell of an H×W grid in parallel. For the shipped 4-species model (17,088 parameters), each cell:

1. **perceives** its 3×3 neighbourhood: for each of 16 channels, identity, Sobel-x, Sobel-y and Laplacian (64 numbers), plus the 8-number genome → 72 inputs;
2. runs a **2-layer MLP**: 72 → 192 (ReLU) → 16;
3. adds the result to its state only if its **fire mask** bit is set (a hash of cell index and step, so about half the cells update each step);
4. survives only if a living cell (alpha > 0.1) was in its 3×3 neighbourhood **both before and after** the update (alive masking).

That is about **34,900 FLOPs per cell per step**, almost all in the MLP: 2·192·72 for layer 1 and at most 2·192·16 for layer 2. Unlike convolution-heavy vision models, the weights are tiny (68 KB) and identical for every cell; the work is a small GEMV repeated for every cell, every step.

## Engine design

| Piece | Choice | Why |
|---|---|---|
| State | One storage buffer, `[H][W][16]` float32, channels-last | Same layout as the PyTorch tensor, so parity checks are a flat compare; the render shader reads it directly (no copy into a texture). |
| Step | Two compute dispatches: **update** (perceive + MLP + fire mask, writes `next` and a `pre` alive flag) then **life** (alive masking, writes `state`) | Alive masking needs the *updated* alpha of all 8 neighbours. WebGPU has no grid-wide barrier inside a dispatch, so the step must be split where a cell depends on its neighbours' new values. The life pass costs 0.79 ms of 8.5 ms GPU time at 256² (about 9%). |
| Fusion | Perception, both MLP layers, the residual update and the `pre` flag are one kernel; all intermediates (72 inputs, 192 hidden activations) stay in registers | Measured below: 8.5–10.6× faster than one kernel per layer. |
| Arithmetic | vec4: the 72 inputs are 18 `vec4`s (perception already yields 4 numbers per channel), layer 1 is 18 `dot()`s per hidden unit, W2 is transposed to `[HID][CH]` so layer 2 is 4 `vec4` multiply-adds per hidden unit | Measured below: 1.75–1.96× faster than the scalar kernel it replaced. |
| Constants | `CH`, `HID`, `NF`, `GD`, `W`, `H` are substituted into the WGSL source before compilation | Loop bounds and private array sizes are compile-time constants, so the compiler can unroll and keep arrays in registers. One pipeline per model and grid size. |
| Randomness | `fire = pcg(seed + pcg(step + pcg(cell))) < threshold`, integer compare | Stateless, so no RNG buffer; and bit-identical in Python, WGSL and GLSL, which is what makes exact parity testing possible. Three hashes per cell per step are negligible next to the MLP. |
| Submission | One command buffer per step; the step index goes in a 16-byte uniform via `queue.writeBuffer` | Simple to interleave with brush strokes and rewind snapshots. Batching many steps per submit was measured and only matters below 64² (see below). |
| Workgroups | 8×8 | Measured best (below). |
| Residency | State never leaves the GPU during play. The rewind history is a 60-slot ring filled with `copyBufferToBuffer`; the cell inspector reads back one state on demand | No per-frame CPU round trip. |
| Fallback | WebGL2 fragment passes: 16 channels as four RGBA32F textures written with 4 render targets, weights in a float texture, three texture sets rotated so no pass reads its own output | Runs where WebGPU isn't available. Same maths and the same hash; non-plastic models only. |

## Throughput against grid size

The benchmark seeds every grid with copies of a fully grown creature (tiled from the 48×48 training grid), so the kernels run on realistic tissue rather than an empty dish. Each point is the median of 3 timed runs of at least 400 ms, after a warm-up, timed from submit to `queue.onSubmittedWorkDone()` (WebGL2: to a blocking 1-texel `readPixels`).

![steps per second against grid size](throughput.svg)

Steps per second, Apple M1 (16 GB), Chrome 152 / Metal, [`results/bench/m1_run3_vec4_production.json`](../results/bench/m1_run3_vec4_production.json):

| Grid | Cells | WebGPU vec4 (shipped) | WebGPU scalar (before) | WebGL2 fallback | WebGPU naive | Shipped steps per 60 fps frame |
|---|---|---|---|---|---|---|
| 32² | 1,024 | 3,291 | 1,880 | 832 | 669 | 55 |
| **48²** (site) | 2,304 | **2,389** | 1,351 | 528 | 281 | **40** |
| 64² | 4,096 | 1,344 | 729 | 361 | 149 | 22 |
| 96² | 9,216 | 621 | 341 | 194 | 64 | 10 |
| 128² | 16,384 | 350 | 190 | 130 | 37 | 5.8 |
| 192² | 36,864 | 166 | 91 | 55 | 17 | 2.8 |
| 256² | 65,536 | 96 | 49 | 32 | 9.3 | 1.6 |
| 384² | 147,456 | 42 | 23 | 14 | 4.2 | 0.7 |
| 512² | 262,144 | 24 | 12 | 7.7 | 2.3 | 0.4 |

The last column is compute time only (steps/s ÷ 60); drawing a frame is one full-screen triangle.

What the curve says:

- **The kernel is compute-bound from 48² up.** Cell-steps per second are flat at 5.5–6.4 million from 48² to 512² (steps/s falls exactly as 1/cells), which is 190–220 GFLOP/s of useful work. Below about 2,000 cells the GPU isn't full and fixed per-step costs dominate.
- **The site has headroom.** At 48² the shipped kernel fits 40 steps into a 60 fps frame. The speed slider tops out at 16 steps per frame and defaults to 2, so a frame spends 0.8 ms (default) to 6.7 ms (maximum) on compute.
- **Large dishes are possible but not real-time-fast**: 128² still runs 5.8 steps per frame; 512² (a quarter of a million cells, each running its own MLP) runs 24 steps/s.
- **It is still far from the hardware's limit.** 220 GFLOP/s is roughly 8% of the M1 GPU's ~2.6 TFLOP/s FP32 peak. Each thread does a 72×192 GEMV with no data reuse between threads beyond the cache, and the ReLU branch in layer 2 diverges within SIMD groups. Ideas that weren't tried are listed at the end.

Runs 1 and 2 (before the vec4 kernel shipped, [`m1_run1.json`](../results/bench/m1_run1.json), [`m1_run2.json`](../results/bench/m1_run2.json)) measured the same scalar and naive kernels within ±5% of run 3. Before every run, GPU utilisation was checked to be idle (`ioreg` Device Utilization ≤ 1%); the other local jobs that use the GPU were paused for the window. A first attempt while a local LLM was serving requests measured the same kernels 2.5–6× slower, so contention matters a lot for numbers like these.

## Fused vs naive

The naive version ([`web/bench/naive.wgsl`](../web/bench/naive.wgsl)) is the obvious port of the PyTorch module, one kernel per layer, one thread per cell:

1. `perceive`: state → `percept[cells][72]` in global memory;
2. `hidden_layer`: `percept` → `hidden[cells][192]` (W1, bias, ReLU);
3. `output_layer`: `hidden` → `next` (W2, fire mask);
4. the same life pass.

It produces the same cells as the shipped kernel (max |difference| 9.5e-7 after 100 steps on 128²). The shipped fused kernel is **8.5–10.6× faster** from 48² up (4.9× at 32²); the old scalar fused kernel was about 5× faster (4.8–5.9× across runs).

GPU time per kernel, from WebGPU timestamp queries (median of 50; Chrome quantises timestamps to 65.5 µs, so only the 256² row is meaningful for the small kernels):

| Kernel | 48² (µs) | 256² (µs) |
|---|---|---|
| **update, fused vec4 (shipped)** | 328 | **7,668** |
| update, fused scalar | 524 | 19,399 |
| life | < 66 | 786 |
| naive: perceive | 66 | 3,670 |
| naive: hidden layer | 3,015 | **101,908** |
| naive: output layer | 197 | 4,325 |

The naive pipeline spends 92% of its time in the hidden layer, 13× longer than the *entire* fused update. It isn't doing more arithmetic. The difference is memory access: each thread re-reads its 72-float input row from global memory for every one of the 192 hidden units, and neighbouring threads read addresses 288 bytes apart, so loads don't coalesce. It also writes and re-reads 264 floats per cell per step (about 2 KB, against 64 bytes of actual state). The fused kernel loads the 3×3 neighbourhood once and does everything else in registers.

The point is not that a layer-by-layer design is inherently 10× slower: a tiled GEMM over a feature-major layout (what PyTorch does on the training side) would close much of the gap. The point is that for a per-cell MLP this small, keeping the intermediates out of memory is the single biggest win, and fusion does it with less code than tiling would.

## Scalar → vec4

The first shipped kernel ([`web/bench/fused_scalar.wgsl`](../web/bench/fused_scalar.wgsl)) did the MLP one float at a time. The rewrite in [`web/nca.wgsl`](../web/nca.wgsl):

- stores perception as `vec4(identity, sobel-x, sobel-y, laplacian)` per channel, which is exactly the order layer 1 expects, so the 72 inputs are 18 `vec4`s and each hidden unit is 18 `dot()` calls with 16-byte weight loads;
- packs W2 transposed (`[HID][CH]`) in `engine.js`, so each active hidden unit adds 4 `vec4`s to the 16 channel updates;
- reads the state as `vec4`s (4 loads per neighbour instead of 16), and computes the pre-update alive flag from the alpha values perception already loaded instead of 9 extra loads.

Measured: **1.75–1.96× more steps/s** at every grid size, and 2.5× less GPU time for the update kernel at 256² (7.7 vs 19.4 ms). The likely reasons are a quarter of the load instructions, and an 18-register input array that the compiler can keep in registers more easily than a dynamically indexed 72-float one. There were no profiler counters to confirm which one matters most.

It changes floating-point summation order, so it was checked like any engine change: the benchmark's equivalence test (max |diff| 1.2e-6 vs the scalar kernel after 100 steps on 128²) and the full PyTorch parity suite (below), which passes with the same error profile as before.

## Other measurements

- **Batching steps into one command buffer** (per-step uniforms in one buffer at 256-byte strides, selected with dynamic offsets) is bit-identical to per-step submission. It is 34% faster at 32², 12% at 48², 10% at 64², 5% at 96²–128², and makes no difference from 192² up: about 50–80 µs of fixed cost per submit. The site kept per-step submission for simplicity. Batching is a cheap +12% for the 48² dish if it's ever needed.
- **Workgroup size** (shipped kernel, 256²): 8×8 96 steps/s, 64×1 95, 32×2 92, 16×16 92, 4×4 68. Anything with ≥ 64 threads is within 4%: the kernel is arithmetic-bound, so 2D locality for the neighbour loads barely matters. 4×4 loses 29% because Apple GPUs execute SIMD groups of 32 threads and a 16-thread workgroup leaves half of each one idle.
- **WebGL2 fallback**: 2.0–2.1 million cell-steps/s from 128² up, 3.1× slower than the shipped WebGPU kernel at 512² and 4.5× slower at 48². It is still the scalar formulation, and it fetches each weight with a separate `texelFetch` of a whole RGBA texel (4× redundant), through fragment passes with 4 render targets. It agrees with the WebGPU engine to 3.5e-6 after 100 steps. Vectorising it the same way is the obvious next step.
- **Rendering cost** wasn't isolated reliably: the same 720×720 draw measured 0.1 ms or 5–6 ms depending on whether the compositor was presenting frames, so no number is claimed for it.

## Parity with PyTorch: methodology

The browser engines are re-implementations, so they are tested against the PyTorch model that was trained, not against themselves.

1. **Shared schedule.** The only randomness in a step is which cells fire. Python (`nca/model.py: hash_fire_mask`), WGSL and GLSL all compute `pcg(seed + pcg(step + pcg(cell index))) < floor(fire_rate · 2³²)` in uint32 arithmetic, so all three update exactly the same cells at every step. `tests/test_model.py` checks the vectorised Python hash against a plain-integer transcription of the WGSL function.
2. **Golden fixtures.** `nca/fixture.py` (`make fixture`) writes, for each case, the exported model, a starting state, and the PyTorch states after 1, 8, 32 and 64 steps:
   - **plain**: no genome;
   - **genome**: random 8-number genome;
   - **creatures**: the shipped 4-species model;
   - **plastic**, **static**, **homeostatic**: the Hebbian models on a 24×24 grid. Their per-cell synapses are stored for the last snapshot and compared too.
3. **Compare.** [`web/test/parity.html`](../web/test/parity.html) loads each fixture into the WebGPU engine (and the non-plastic ones into the WebGL2 engine), steps to each snapshot, reads the state back and takes the **maximum absolute difference over every cell and channel**. The tolerance is 1e-3.

Results with the shipped vec4 kernel (max |GPU − PyTorch| after 64 steps; all 36 checks pass):

| Case | WebGPU | WebGL2 |
|---|---|---|
| plain | 4.2e-6 | 4.8e-6 |
| genome | 2.9e-6 | 2.9e-6 |
| creatures (shipped model) | 1.4e-5 | 1.1e-5 |
| static | 8.3e-7 | n/a |
| homeostatic | 1.3e-5 | n/a |
| plastic | 4.8e-4 | n/a |

The error is float32 reassociation: GPUs fuse multiply-adds and the vec4 kernel sums in a different order from PyTorch. It is about 1e-7 after one step and grows through the nonlinear dynamics, because a tiny difference in a cell near the alive threshold changes what its neighbours see. The plastic model grows the fastest because its synapses integrate every activation, so differences accumulate in 256 extra numbers per cell. Even so, the largest error is half the tolerance.

Two more checks sit on top of this. The benchmark re-verifies every kernel variant against the shipped one before timing it, and the CPU cell inspector is checked against the GPU update for the same cell (2e-7).

## Hebbian-plastic cells: the math on the GPU

The *Plastic vs static* page runs a second model family in which every cell carries its own small matrix of synapses that adapt live while the cell lives. Everything above (perception, fire mask, life pass) is shared; the difference is the update rule ([`web/nca_plastic.wgsl`](../web/nca_plastic.wgsl), mirroring [`nca/plastic.py`](../nca/plastic.py)).

```mermaid
flowchart LR
  P["perception p<br/>(64 + genome)"] --> H["h = relu(W1·p + b1)<br/>128 units, fixed"]
  H --> Z["z = tanh(Wz·h)<br/>K = 16, fixed"]
  Z --> DX["dx = (W2 + P_cell)·z<br/>16 channel updates"]
  PC[("P_cell<br/>16×16 per cell<br/>cell state")] --> DX
  DX --> POST["post = tanh(dx)"]
  POST --> HEBB["P += η ⊙ (A⊙post·zᵀ + B⊙z + C⊙post + D)<br/>only if the cell fired, clipped to ±1"]
  Z --> HEBB
  HEBB --> PC
```

In words:

- **Fixed part:** `h = relu(W1·p + b1)` and `z = tanh(Wz·h)` are ordinary trained weights, the same in every cell.
- **Plastic part:** the output layer is `W2 + P_cell`, where `P_cell` is a 16×16 matrix that belongs to that cell. It starts at 0 when the cell is born, changes only with that cell's own activity, and is erased when the cell dies or is cut away.
- **Learning rule (ABCD, Najarro & Risi 2020):** after each step a fired cell updates every synapse by `η ⊙ (A ⊙ post·zᵀ + B ⊙ z + C ⊙ post + D)`, clipped to ±1. A is the classic Hebbian "fire together, wire together" term; B and C are pre-only and post-only terms; D is drift. A, B, C, D and η are **per-synapse learned parameters**: training learns *how to learn*, not just weights.
- **Homeostatic variant:** adds a learned per-synapse decay, `P ← (1 − λ·fire)·P`, before the Hebbian add.
- **Static control:** the identical network with the Hebbian update switched off, so `P` stays 0. Same layers and parameter count; only plasticity differs.

GPU-side consequences:

| | Plain / genome model | Plastic model |
|---|---|---|
| Per-cell state | 16 floats | 16 + 256 floats (state + `P_cell`) |
| 48² grid | 147 KB | 2.5 MB (590k synapses) |
| Buffers per update pass | 8 (state, next, w1, b1, w2, params, pre, genome) | 8: all weights packed into **one** buffer with substituted offsets, because WebGPU only guarantees 8 storage buffers per shader stage and the plastic pass needs state, next, weights, params, pre, genome, P and next-P |
| Life pass | clears dead cells | also clears their synapses |
| Brush (cut) | erases 16 channels | also erases the 256 synapses, by recompiling the same brush shader with a 256-float stride |
| `tanh` | not used | `tanh(clamp(x, −15, 15))`: the M1 driver's `tanh` returned NaN for large inputs, caught by the parity test |
| Training cost (Kaggle T4) | 0.10 s/iteration (static control) | 0.45 s/iteration |

The plastic kernel is still the scalar formulation; the vec4 rewrite above was only applied to the plain/genome kernel that the main page runs. Its browser throughput was not benchmarked.

The result is reported in the README: on unseen half-body amputations the static control healed 81%, plastic 56%, plastic with learned decay 61%. The measured mechanism is synapse saturation: the share of synapses at the ±1 clip grows from 9% at step 100 to 84% at step 2,000.

## The cell inspector

Clicking a cell with *Inspect cell* shows its 16 channels, the activation of each hidden unit, and the change its copy of the network is proposing. It works without touching the GPU pipeline:

```mermaid
sequenceDiagram
  participant UI as page (app.js)
  participant GPU as WebGPU engine
  participant CPU as inspect.js
  UI->>GPU: readState() — one copy of the state buffer (on demand, not per frame)
  GPU-->>UI: [H][W][16] float32
  UI->>CPU: inspectCell(state, x, y)
  CPU->>CPU: 3×3 perception → 72 inputs → W1, ReLU → W2
  CPU-->>UI: channels, hidden[192], proposed update[16]
```

- [`web/js/inspect.js`](../web/js/inspect.js) recomputes the one cell's forward pass in JavaScript from the read-back state and the same exported weights, with the same filters as the shader.
- It was checked against the GPU's actual update for the same cell: they agree to **2e-7**, so the bars show exactly what that cell's network computed, not an approximation.
- One cell is 35k FLOPs, trivial on the CPU; the readback is the only cost, and it happens only while inspecting.
- The hidden-unit strip is sized from the model, so the 4-species model shows all 192 units. (An earlier version was hard-coded to 128 and silently clipped the rest; fixed.)
- Plastic models show channels only: their proposed update also depends on the cell's 256 synapses, which the inspector doesn't read back.

## Trade-offs and what wasn't done

- **Float32 throughout.** f16 would roughly double ALU throughput on Apple GPUs and halve register pressure. But the `shader-f16` feature isn't universally available, and the parity error would grow by orders of magnitude. Untested.
- **Weights in workgroup memory.** W1 is 55 KB, over the 32 KB workgroup-memory limit, so it would need tiling over hidden units with a barrier per tile. Every thread reads the same weight at the same time, so the cache already broadcasts it; the gain is uncertain. Untested.
- **Treating the MLP as a GEMM.** Grouping cells and multiplying tiles of cells by tiles of W1 (or using subgroup/cooperative-matrix operations as they reach WebGPU) is the route to a large fraction of peak. It is a much bigger kernel than this demo needs at 48².
- **One pass per step.** Fusing the life pass into the next step's update would save a dispatch. But the update would then have to recompute the post-update alive mask of a 5×5 neighbourhood, and the life pass is only about 9% of the step.
- **Per-step submission** costs 50–80 µs per step on small grids (see batching above). It was kept because brush strokes and rewind snapshots interleave with steps at arbitrary points.

## Reproducing

```bash
make serve                                   # then open http://localhost:8790/bench.html
```

Keep the tab in the foreground and the GPU otherwise idle. The page prints a log and the full JSON. Save the JSON under `results/bench/`, then:

```bash
.venv/bin/python -m nca.bench_plot --inp results/bench/<file>.json --out docs/throughput.svg
```

Parity: open `http://localhost:8790/test/parity.html`; regenerate fixtures with `make fixture`.
