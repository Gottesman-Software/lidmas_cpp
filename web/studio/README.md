# LiDMaS+ Studio (web)

A browser app that shows a planar surface-GKP code decoding one shot at a time, at code
distances 3 to 21, with hard and analog MWPM side by side. Every shot and every trial is sampled
and decoded in the browser by the LiDMaS+ engine (`src/gkp_engine`) compiled to WebAssembly.

The layout and styling follow SchroSIM Studio (`web/studio` in the SchroSIM repository).

## Develop

```bash
npm ci
npm run dev        # http://127.0.0.1:5181
npm test           # engine output checked against the lattice, d = 3 to 21
npm run build      # dist/
```

## Deploy

The `docs` workflow builds this app with `STUDIO_BASE=/lidmas_cpp/studio/` and publishes it beside
the documentation, at `https://gottesman-software.github.io/lidmas_cpp/studio/`. The Gottesman
Studio website frames that address.

## Engine

`engine/lidmas_wasm.cpp` wraps the engine; `engine/build.sh` compiles it with Emscripten into
`public/engine/` (the built files are committed, so the app builds without Emscripten).
`engine/check.mjs` compares the browser engine with the native `lidmas_gkp`.

## Reference data

`npm run data` regenerates `src/data/rates.json` (20,480 trials per decoder for every distance and
noise level, run on the WebAssembly engine) and `src/data/examples.json`.
