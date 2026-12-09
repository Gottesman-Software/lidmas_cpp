// Bridge to the LiDMaS+ engine compiled to WebAssembly (engine/lidmas_engine.js, built by
// engine/build.sh from engine/lidmas_wasm.cpp).

export async function loadEngine() {
  const { default: create } = await import('./engine/lidmas_engine.js');
  return create();
}

// One freshly sampled shot, in the same shape as the recorded shots in data/shots.json.
export function liveShot(E, d, sigma, seed) {
  const n = E._lg_modes(d), m = E._lg_checks(d), len = 5 * n + m + 2;
  const base = E._lg_shot(d, sigma, seed) >> 3;
  const sector = (s) => {
    const o = Array.from(E.HEAPF64.subarray(base + s * len, base + (s + 1) * len));
    return {
      k: o.slice(0, n), res: o.slice(n, 2 * n), p: o.slice(2 * n, 3 * n),
      hard: o.slice(3 * n, 4 * n), analog: o.slice(4 * n, 5 * n), syn: o.slice(5 * n, 5 * n + m),
      fail_hard: o[5 * n + m], fail_analog: o[5 * n + m + 1],
    };
  };
  const x = sector(0), z = sector(1);
  const differs = (x.fail_hard || z.fail_hard) !== (x.fail_analog || z.fail_analog);
  return { seed, live: true, picked: false, differs, x, z };
}

// One block of 1024 shots per sector (2048 trials) with each decoder, on the same samples.
export function liveTrials(E, d, sigma, seed, block) {
  const count = (analog) => {
    const p = E._lg_stats(d, sigma, seed, block, 1, analog) >> 3;
    return E.HEAPF64[p] + E.HEAPF64[p + 1];
  };
  return { hard: count(0), analog: count(1), trials: 2048 };
}
