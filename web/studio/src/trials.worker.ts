// Runs live trials off the main thread, one engine block at a time, and reports after each block.
import { loadEngine, trialBlock, type Engine } from "./engine";

export interface TrialsRequest { url: string; id: number; d: number; sigma: number; seed: number; blocks: number }
export interface TrialsProgress { id: number; hard: number; analog: number; trials: number; done: boolean; seconds: number; error?: string }

let engine: Promise<Engine> | null = null;
let current = 0;

self.onmessage = async (e: MessageEvent<TrialsRequest>) => {
  const { url, id, d, sigma, seed, blocks } = e.data;
  current = id;
  try {
    const E = await (engine ??= loadEngine(url));
    const t0 = performance.now();
    let hard = 0, analog = 0, trials = 0;
    for (let b = 0; b < blocks; b++) {
      if (current !== id) return;                      // a newer request replaced this one
      const c = trialBlock(E, d, sigma, seed, b);
      hard += c.hard; analog += c.analog; trials += c.trials;
      const msg: TrialsProgress = { id, hard, analog, trials, done: b === blocks - 1, seconds: (performance.now() - t0) / 1000 };
      postMessage(msg);
      await new Promise((r) => setTimeout(r, 0));      // let a newer request in
    }
  } catch (err) {
    postMessage({ id, hard: 0, analog: 0, trials: 0, done: true, seconds: 0, error: (err as Error).message } satisfies TrialsProgress);
  }
};
