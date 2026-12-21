// Shader-vs-PyTorch parity: run the WGSL engine from the fixture's start state
// with the same hash-based update mask, and compare to the PyTorch snapshots
// (and, for plastic models, the plastic synapses too).
// `load(path, kind)` returns an ArrayBuffer, text or parsed JSON for paths under web/.
import { NCAEngine } from '../js/engine.js';
import { GLEngine } from '../js/gl-engine.js';

export const TOL = 1e-3;
export const CASES = ['plain', 'genome', 'creatures', 'plastic', 'static', 'homeostatic'];
export const GL_CASES = ['plain', 'genome', 'creatures']; // the WebGL2 fallback runs non-plastic models only

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

/** device = a GPUDevice, or the string 'webgl2' to test the fallback engine. */
export async function runParity(device, load, name) {
  const dir = `test/fixture/${name}`;
  const meta = await load(`${dir}/model.json`, 'json');
  const weights = new Float32Array(await load(`${dir}/model.bin`, 'bin'));
  const fx = await load(`${dir}/fixture.json`, 'json');
  const frames = new Float32Array(await load(`${dir}/fixture.bin`, 'bin'));
  const shaders = {
    update: await load('nca.wgsl', 'text'),
    life: await load('life.wgsl', 'text'),
    brush: await load('brush.wgsl', 'text'),
    updatePlastic: await load('nca_plastic.wgsl', 'text'),
    lifePlastic: await load('life_plastic.wgsl', 'text'),
  };
  const eng = device === 'webgl2'
    ? new GLEngine(document.createElement('canvas').getContext('webgl2'), { meta, weights }, { seed: fx.seed })
    : new NCAEngine(device, { meta, weights }, shaders, { seed: fx.seed });
  if (meta.test_genome) eng.setGenome(meta.test_genome);
  const n = fx.grid * fx.grid * meta.channels;
  const np = eng.plastic ? n * eng.K : 0;
  eng.setState(frames.subarray(0, n));
  const results = [];
  let done = 0, off = n;
  for (const snap of fx.snapshots) {
    eng.step(snap - done);
    done = snap;
    const got = await eng.readState();
    const want = frames.subarray(off, off + n);
    off += n;
    let maxErr = maxAbsDiff(got, want);
    if (eng.plastic && snap === fx.snapshots.at(-1)) {  // synapses are stored for the last snapshot only
      maxErr = Math.max(maxErr, maxAbsDiff(await eng.readState(eng.plastBuf), frames.subarray(off, off + np)));
    }
    let alive = 0;
    for (let i = 3; i < n; i += meta.channels) if (want[i] > 0.1) alive++;
    results.push({ case: device === 'webgl2' ? `${name} (WebGL2)` : name, steps: done, maxErr, alive, pass: maxErr < TOL });
  }
  return results;
}
