// Shader-vs-PyTorch parity: run the WGSL engine from the fixture's start state
// with the same hash-based update mask, and compare to the PyTorch snapshots.
// `load(path)` returns an ArrayBuffer or parsed JSON for paths under web/.
import { NCAEngine } from '../js/engine.js';

export const TOL = 1e-3;

export async function runParity(device, load) {
  const meta = await load('test/fixture/model.json', 'json');
  const weights = new Float32Array(await load('test/fixture/model.bin', 'bin'));
  const fx = await load('test/fixture/fixture.json', 'json');
  const frames = new Float32Array(await load('test/fixture/fixture.bin', 'bin'));
  const shaders = {
    update: await load('nca.wgsl', 'text'),
    life: await load('life.wgsl', 'text'),
    brush: await load('brush.wgsl', 'text'),
  };
  const eng = new NCAEngine(device, { meta, weights }, shaders, { seed: fx.seed });
  const n = fx.grid * fx.grid * meta.channels;
  eng.setState(frames.subarray(0, n));
  const results = [];
  let done = 0;
  for (let k = 0; k < fx.snapshots.length; k++) {
    eng.step(fx.snapshots[k] - done);
    done = fx.snapshots[k];
    const got = await eng.readState();
    const want = frames.subarray((k + 1) * n, (k + 2) * n);
    let maxErr = 0, alive = 0;
    for (let i = 0; i < n; i++) {
      maxErr = Math.max(maxErr, Math.abs(got[i] - want[i]));
      if (i % meta.channels === 3 && want[i] > 0.1) alive++;
    }
    results.push({ steps: done, maxErr, alive, pass: maxErr < TOL });
  }
  return results;
}
