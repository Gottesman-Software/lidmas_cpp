# LiDMaS+ Studio (web)

A static page that shows a planar surface-GKP code decoding one shot at a time, at code distances
3 to 21, with hard and analog MWPM on one board or side by side. Every shot and every trial is
sampled and decoded in the browser by the LiDMaS+ engine (`src/gkp_engine`) compiled to
WebAssembly. There is no build step.

## Run

```bash
python3 -m http.server 8791
```

Then open `http://127.0.0.1:8791/`. A deep link sets the view: `?d=9&sigma=0.5&dec=both&seed=2&t=5`.

## Deploy

The `docs` workflow copies this page into the documentation site, at
`https://gottesman-software.github.io/lidmas_cpp/studio/`. The Gottesman Studio website frames
that address. three.js is loaded from jsDelivr.

## Files

- `index.html`, `style.css`, `app.js`: the page and the 3D view.
- `view2d.js`: the flat 2D view of the same shot.
- `analysis.js`: the analysis report (printable to PDF).
- `layout.js`: the lattice, indexed as `buildPlanarCode()` in `src/gkp_engine/gkp_planar.h`.
- `live.js`, `engine/`: the engine bridge, the wrapper source, `build.sh` (Emscripten) and the
  built `lidmas_engine.js` / `.wasm`. `engine/check.mjs` compares it with the native `lidmas_gkp`.
- `data/rates.json`: reference error rates, 20,480 trials per decoder for every distance and noise
  level, run on the WebAssembly engine.

## What the page can run

- **Code capacity** (shot by shot): any odd distance 3 to 21, any noise level, hard and analog
  matching side by side, in 3D or 2D. "Draw errors" lets you place flips yourself and see the
  hard decoder's answer. Live trials can use union-find, belief propagation or BP + matching
  in place of exact matching.
- **Phenomenological and circuit-level noise** (statistics): pick the model in the top bar. These
  decode a stack of measurement rounds, so the page runs trials and reports rates, with the native
  command for each run. The code for this is `lab.js`.
- **Analysis report**: rates against noise, all distances on one threshold plot, the shot's detail,
  and any runs of the other noise models made in the session.
- **Share link**: copies a link that reopens the page on the same run.

## How the engine is kept honest

`engine/lidmas_wasm.cpp` includes the native sources (`src/gkp_engine/*.cpp`) and calls their own
functions, one block of shots at a time, so the browser runs the native code and not a copy of it.
`engine/check.mjs` compares failure counts with a native `lidmas_gkp` build for every noise model
and algorithm; the `studio-engine` workflow runs it on each change. The native build must use
libc++ (as on macOS), because the random-number distributions of libstdc++ differ.
