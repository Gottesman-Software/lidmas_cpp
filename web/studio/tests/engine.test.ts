// The lattice the Studio draws (src/layout.ts) must be the engine's: syndromes computed from the
// drawn checks equal the engine's, every correction clears every check, and the reported outcome is
// the parity of what is left on the drawn logical.
import { describe, expect, it } from "vitest";
import { planarLayout } from "../src/layout";
import { odd, takeShot, type Engine } from "../src/engine";
// @ts-expect-error the Emscripten module has no type declarations
import createEngine from "../public/engine/lidmas_engine.js";

describe("WebAssembly engine against the drawn lattice", async () => {
  const E = (await createEngine()) as Engine;
  for (const d of [3, 5, 9, 21]) {
    it(`d = ${d}`, () => {
      const L = planarLayout(d);
      expect(E._lg_modes(d)).toBe(L.n);
      expect(E._lg_checks(d)).toBe(L.m);
      for (const sigma of [0.3, 0.5, 0.6]) for (let seed = 1; seed <= (d > 9 ? 6 : 60); seed++) {
        const shot = takeShot(E, d, sigma, seed);
        for (const s of ["x", "z"] as const) {
          const sec = shot[s], flip = sec.k.map(odd);
          L.checks[s].forEach((c, i) => {
            const parity = (a: number[]) => c.support.reduce((t, q) => t ^ a[q], 0);
            expect(parity(flip)).toBe(sec.syn[i]);
            expect(parity(sec.hard)).toBe(sec.syn[i]);
            expect(parity(sec.analog)).toBe(sec.syn[i]);
          });
          for (const dec of ["hard", "analog"] as const) {
            const left = L.logical[s].reduce((t, q) => t ^ flip[q] ^ sec[dec][q], 0);
            expect(left).toBe(sec[`fail_${dec}`]);
          }
        }
      }
    });
  }
});
