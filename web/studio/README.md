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
