// LiDMaS+ Studio (web). The shell follows SchroSIM Studio: top bar, left rail, WorkSpace, inspector,
// bottom panes. Everything shown is sampled and decoded in the browser by the LiDMaS+ engine.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { DISTANCES, dbFromSigma, planarLayout } from "./layout";
import { count, disagree, engineUrl, failed, failedSectors, loadEngine, odd, pct, takeShot, wilson, TRIALS_PER_BLOCK, type DecoderName, type Engine, type Shot } from "./engine";
import { createScene, type StudioScene, type ViewOptions } from "./scene";
import { buildReport, nearestSigma, rateRow, RATE_TRIALS, type LiveTrials } from "./report";
import type { TrialsProgress, TrialsRequest } from "./trials.worker";
import examples from "./data/examples.json";

type Mode = DecoderName | "both";
const STEPS = ["Encoded", "Noise", "GKP rounding", "Syndrome", "Decoding", "Verdict"];
const randomSeed = () => 1 + Math.floor(Math.random() * 999_999_999);
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

function stepText(i: number, mode: Mode, shot: Shot | null): string {
  if (i === 0) return "Every pad is one optical mode holding a GKP qubit; the squares between them are the checks. Press Run to send one shot of noise through the code.";
  if (i === 1) return "Each mode is displaced by a random Gaussian shift in position q and momentum p. The white bead shows where the shift lands inside the mode's cell.";
  if (i === 2) return "Each mode is moved back to the nearest grid point. A shift of more than half a cell comes back one point off: a flip (orange for X, blue for Z).";
  if (i === 3) return "The checks are measured. A check next to an odd number of flips fires and rises. The flips themselves are hidden from the decoder.";
  if (i === 4) {
    if (mode === "both") return "Both decoders get exactly the same fired checks. Hard (first board) treats every mode as equally reliable. Analog (second board) also knows how close each bead sat to the cell edge, and routes its correction through the modes it trusts least (gold pads).";
    return mode === "analog"
      ? "Matching pairs up the fired checks. The analog decoder also knows how close each bead sat to the cell edge, so it routes the correction through the modes it trusts least (gold pads)."
      : "Matching pairs up the fired checks along the shortest paths. The hard decoder treats every mode as equally reliable.";
  }
  if (!shot) return "";
  if (mode === "both") {
    const fh = failed(shot, "hard"), fa = failed(shot, "analog");
    return fh && fa ? "Same noise, same syndrome: both corrections completed an error chain across the code (red). This shot was too noisy for either decoder."
      : !fh && !fa ? "Same noise, same syndrome: both decoders recovered the logical qubit, though their corrections may differ."
      : `Same noise, same syndrome, different outcome. The ${fh ? "hard" : "analog"} decoder completed an error chain across the code (red); the ${fh ? "analog" : "hard"} decoder recovered.`;
  }
  return failed(shot, mode)
    ? "Correction and error together form a chain across the code (red). The logical qubit was flipped."
    : "Every flip is either undone or closed into a harmless loop. All checks are quiet again.";
}

function Rate({ label, k, n, max }: { label: string; k: number; n: number; max: number }) {
  const [lo, hi] = wilson(k, n);
  return (
    <div className="rate">
      <div className="head"><span>{label}</span><b>{k ? pct(k / n) : `< ${pct(hi)}`}</b></div>
      <div className="track"><div className="fill" style={{ width: `${Math.max(1, (100 * (k / n)) / max)}%` }} /></div>
      <div className="ci">{k ? `${pct(lo)} – ${pct(hi)} · ${k.toLocaleString()} failures` : "no failures seen"}</div>
    </div>
  );
}

export function App() {
  const query = useMemo(() => new URLSearchParams(location.search), []);
  const num = (key: string, fallback: number) => (query.has(key) && Number.isFinite(Number(query.get(key))) ? Number(query.get(key)) : fallback);
  const [theme, setTheme] = useState<"black" | "white">("black");
  const [engine, setEngine] = useState<Engine | null | false>(null);
  const [d, setD] = useState(() => (DISTANCES.includes(num("d", 5)) ? num("d", 5) : 5));
  const [sigma, setSigma] = useState(() => clamp(num("sigma", 0.5), 0.2, 0.7));
  const [mode, setMode] = useState<Mode>(() => (["hard", "analog", "both"].includes(query.get("dec") ?? "") ? (query.get("dec") as Mode) : "both"));
  const [seed, setSeed] = useState(() => num("seed", 6));
  const [t, setT] = useState(() => clamp(num("t", 0), 0, 5));
  const [playing, setPlaying] = useState(false);
  const [live, setLive] = useState(false);
  const [options, setOptions] = useState<ViewOptions>({ labels: true, beads: true, links: true });
  const [view, setView] = useState<"3d" | "top">("3d");
  const [selected, setSelected] = useState<number | null>(null);
  const [tab, setTab] = useState<"shot" | "rates" | "legend">("shot");
  const [bottomTab, setBottomTab] = useState<"output" | "audit">("output");
  const [output, setOutput] = useState<string[]>([]);
  const [audit, setAudit] = useState<string[]>([]);
  const [trials, setTrials] = useState<LiveTrials | null>(null);
  const [trialBlocks, setTrialBlocks] = useState(10);
  const [report, setReport] = useState<string | null>(null);
  const [example, setExample] = useState("");
  const [searching, setSearching] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null), hostRef = useRef<HTMLDivElement>(null);
  const scene = useRef<StudioScene | null>(null);
  const worker = useRef<Worker | null>(null), trialId = useRef(0);
  const autoplay = useRef(false);
  const layout = useMemo(() => planarLayout(d), [d]);
  const decoders = useMemo<DecoderName[]>(() => (mode === "both" ? ["hard", "analog"] : [mode]), [mode]);
  const log = useCallback((line: string) => setAudit((a) => [...a.slice(-199), `${new Date().toLocaleTimeString()}  ${line}`]), []);
  const notify = useCallback((text: string) => { setToast(text); setTimeout(() => setToast(null), 2600); }, []);

  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => {
    loadEngine(engineUrl()).then(setEngine).catch((err) => { setEngine(false); setOutput((o) => [...o, `engine failed to load: ${(err as Error).message}`]); });
  }, []);

  // The shot on screen: a pure function of (d, sigma, seed).
  const shot = useMemo(() => (engine ? takeShot(engine, d, sigma, seed) : null), [engine, d, sigma, seed]);
  useEffect(() => {
    if (!shot) return;
    const line = (dec: DecoderName) => `${dec} ${failed(shot, dec) ? `logical ${failedSectors(shot, dec)} error` : "recovered"}`;
    setOutput((o) => [...o.slice(-199), `shot  d=${shot.d}  σ=${shot.sigma.toFixed(2)}  seed=${shot.seed}  X flips=${count(shot.x.k)}  Z flips=${count(shot.z.k)}  →  ${line("hard")}, ${line("analog")}`]);
    setSelected(null);
    if (autoplay.current) { setT(0); setPlaying(true); autoplay.current = false; }
  }, [shot]);

  // 3D view
  useEffect(() => {
    if (!canvasRef.current || !hostRef.current) return;
    const s = createScene(canvasRef.current, hostRef.current, setSelected);
    scene.current = s;
    return () => { s.dispose(); scene.current = null; };
  }, []);
  useEffect(() => { scene.current?.setBoards(d, decoders); scene.current?.setShot(shot); }, [d, decoders, shot]);
  useEffect(() => { scene.current?.setTime(t); }, [t, shot, decoders]);
  useEffect(() => { scene.current?.setOptions(options); }, [options]);
  useEffect(() => { scene.current?.select(selected); }, [selected, shot, decoders]);

  // Playback, and in Live mode a new shot after each verdict.
  useEffect(() => {
    if (!playing) return;
    let raf = 0, last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      setT((v) => { const next = Math.min(5, v + dt * 0.45); if (next >= 5) setPlaying(false); return next; });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);
  const newShot = useCallback((next = randomSeed()) => { autoplay.current = true; setExample(""); setSeed(next); log(`shot.new seed=${next}`); }, [log]);
  useEffect(() => {
    if (!live || playing || t < 5 || !engine) return;
    const id = setTimeout(() => newShot(), 1400);
    return () => clearTimeout(id);
  }, [live, playing, t, engine, newShot]);

  const run = () => {
    if (!engine) return;
    if (t > 0 && t < 5) { setPlaying(true); return; }
    newShot();
  };
  const replay = () => { setT(0); setPlaying(true); };

  // Next seed on which the two decoders disagree.
  const findDisagreement = () => {
    if (!engine || searching) return;
    setSearching(true);
    let s = seed + 1;
    const limit = s + 20000, chunk = d > 13 ? 4 : d > 7 ? 15 : 60;
    const step = () => {
      for (let i = 0; i < chunk && s < limit; i++, s++) {
        if (disagree(takeShot(engine, d, sigma, s))) { setSearching(false); newShot(s); return; }
      }
      if (s >= limit) { setSearching(false); notify("No disagreement found in the next 20,000 seeds at this setting."); return; }
      setTimeout(step, 0);
    };
    step();
  };

  // Live trials in a worker.
  useEffect(() => () => worker.current?.terminate(), []);
  useEffect(() => { setTrials((r) => (r && (r.d !== d || Math.abs(r.sigma - sigma) > 1e-9) ? null : r)); }, [d, sigma]);
  const runTrials = () => {
    if (!worker.current) {
      worker.current = new Worker(new URL("./trials.worker.ts", import.meta.url), { type: "module" });
      worker.current.onmessage = (e: MessageEvent<TrialsProgress>) => {
        const m = e.data;
        if (m.id !== trialId.current) return;
        if (m.error) { setOutput((o) => [...o, `trials failed: ${m.error}`]); return; }
        setTrials((r) => (r ? { ...r, hard: m.hard, analog: m.analog, trials: m.trials, done: m.done, seconds: m.seconds } : r));
        if (m.done) setOutput((o) => [...o.slice(-199), `trials  ${m.trials.toLocaleString()} per decoder in ${m.seconds.toFixed(1)} s  →  hard ${pct(m.hard / m.trials)}, analog ${pct(m.analog / m.trials)}`]);
      };
    }
    const tseed = randomSeed(), id = ++trialId.current;
    setTrials({ d, sigma, seed: tseed, hard: 0, analog: 0, trials: 0, done: false, seconds: 0 });
    worker.current.postMessage({ url: engineUrl(), id, d, sigma, seed: tseed, blocks: trialBlocks } satisfies TrialsRequest);
    log(`trials.run d=${d} sigma=${sigma.toFixed(2)} seed=${tseed} trials=${trialBlocks * TRIALS_PER_BLOCK}`);
    setTab("rates");
  };

  const step = Math.min(5, Math.ceil(t - 1e-9));
  const openReport = useCallback(() => {
    if (!shot || !scene.current) return;
    setPlaying(false);
    setReport(buildReport(shot, scene.current.snapshot(), STEPS[Math.min(5, Math.ceil(t - 1e-9))], trials));
    log("analysis.open");
  }, [shot, t, trials, log]);
  useEffect(() => {
    document.body.classList.toggle("report-open", report !== null);
    if (report === null) return;
    const title = document.title;
    document.title = `LiDMaS-analysis_d${d}_sigma${sigma.toFixed(2)}_seed${seed}`;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setReport(null); };
    addEventListener("keydown", onKey);
    return () => { document.title = title; removeEventListener("keydown", onKey); };
  }, [report, d, sigma, seed]);
  const wanted = useRef({ analysis: query.has("analysis"), trials: query.has("trials") });
  useEffect(() => {
    if (!shot) return;
    if (wanted.current.trials) { wanted.current.trials = false; runTrials(); }
    if (wanted.current.analysis) { wanted.current.analysis = false; setTimeout(openReport, 50); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shot]);

  const saveImage = async (copy: boolean) => {
    if (!scene.current) return;
    const blob = await (await fetch(scene.current.snapshot())).blob();
    if (copy) {
      try {
        const png = await new Promise<Blob>((res, rej) => {
          const img = new Image();
          img.onload = () => { const c = document.createElement("canvas"); c.width = img.width; c.height = img.height; c.getContext("2d")!.drawImage(img, 0, 0); c.toBlob((b) => (b ? res(b) : rej(new Error("no image"))), "image/png"); };
          img.onerror = () => rej(new Error("no image"));
          img.src = URL.createObjectURL(blob);
        });
        await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
        notify("Image copied.");
      } catch { notify("This browser did not allow copying the image; use Save instead."); }
      return;
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `lidmas_d${d}_sigma${sigma.toFixed(2)}_seed${seed}.jpg`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const loadExample = (name: string) => {
    const ex = examples.find((x) => x.name === name);
    if (!ex) return;
    autoplay.current = true;
    setD(ex.d); setSigma(ex.sigma); setMode(ex.dec as Mode); setSeed(ex.seed);
    setExample(name);
    log(`example.load ${name}`);
  };

  const phase = engine === null ? { label: "Loading engine", color: "var(--orange)" }
    : engine === false ? { label: "Engine unavailable", color: "var(--red)" }
    : playing || searching || (trials && !trials.done) ? { label: "Running", color: "var(--green)" }
    : { label: "Standby", color: "var(--gray)" };
  const shown = shot !== null && t >= 4.5;
  const ref = rateRow(d, nearestSigma(sigma));
  const refMax = ref ? Math.max(ref.hard, ref.analog, 1) / RATE_TRIALS : 1;
  const sel = selected !== null && shot && selected < layout.n ? selected : null;
  const outcome = (dec: DecoderName) => !shot || !shown ? <b className="t-wait">after the verdict</b>
    : failed(shot, dec) ? <b className="t-bad">Logical {failedSectors(shot, dec)} error</b> : <b className="t-ok">Recovered</b>;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-text">
            <span className="brand-name">LiDMaS+ <span className="pill" title="The LiDMaS+ C++ engine compiled to WebAssembly, running in your browser">web</span></span>
            <span className="brand-tag">Surface-GKP Code <i>|</i> Decoder &amp; Simulator</span>
          </div>
        </div>
        <div className="topbar-doc">
          <select className="select" value={example} aria-label="Example shots" title="Load an example shot" onChange={(e) => loadExample(e.target.value)} style={{ width: 280 }}>
            {example === "" && <option value="">Examples…</option>}
            {examples.map((x) => <option key={x.name} value={x.name}>{x.name}</option>)}
          </select>
        </div>
        <div className="spacer" />
        <span className={`phase${phase.label === "Running" ? " flash" : ""}`} style={{ color: phase.color, borderColor: `color-mix(in srgb, ${phase.color} 55%, transparent)`, background: `color-mix(in srgb, ${phase.color} 12%, transparent)` }}>
          <i style={{ background: phase.color }} />{phase.label}
        </span>
        <label className="check" title="Keep drawing new shots, one after another" style={{ fontSize: 12 }}>
          <input type="checkbox" checked={live} onChange={(e) => { setLive(e.target.checked); log(`live ${e.target.checked ? "on" : "off"}`); }} /> Live
        </label>
        <button className="btn prominent" onClick={run} disabled={!engine || playing}>▶ Run</button>
        <button className="btn" onClick={openReport} disabled={!shot}>Analysis</button>
        <span className="topbar-sep" />
        <button className="btn icon" aria-label={theme === "black" ? "Switch to the white theme" : "Switch to the black theme"} title={theme === "black" ? "Switch to the white theme" : "Switch to the black theme"}
          onClick={() => setTheme(theme === "black" ? "white" : "black")}>{theme === "black" ? "☾" : "☀"}</button>
      </header>

      <div className="main">
        <aside className="card left-rail scroll">
          <div className="sub bordered group">
            <div className="group-head"><span>Code</span><span className="pill">[[{layout.n}, 1, {d}]]</span></div>
            <label className="labeled"><span>Family</span>
              <select className="select" aria-label="Code family"><option>Planar surface code</option></select>
            </label>
            <label className="labeled"><span>Distance</span>
              <select className="select" value={d} aria-label="Code distance" onChange={(e) => { setExample(""); setD(Number(e.target.value)); setT(0); setPlaying(false); log(`code.distance ${e.target.value}`); }}>
                {DISTANCES.map((x) => <option key={x} value={x}>d = {x} · {x * x + (x - 1) * (x - 1)} modes</option>)}
              </select>
            </label>
            <div className="kv"><span>Checks</span><span>{layout.m} Z + {layout.m} X</span></div>
          </div>

          <div className="sub bordered group">
            <div className="group-head"><span>Noise</span><span className="pill">{dbFromSigma(sigma).toFixed(1)} dB</span></div>
            <label className="labeled"><span>Model</span>
              <select className="select" aria-label="Noise model" title="The other models run in the native engine; they are not in the browser build yet">
                <option>Code capacity</option><option disabled>Phenomenological (native engine only)</option><option disabled>Circuit level (native engine only)</option>
              </select>
            </label>
            <label className="labeled"><span>GKP noise σ</span>
              <div className="row">
                <input type="range" min={0.2} max={0.7} step={0.01} value={sigma} aria-label="GKP noise sigma" onChange={(e) => { setExample(""); setSigma(Number(e.target.value)); setT(0); setPlaying(false); }} />
                <input className="field-input mono" style={{ flex: "none", width: 62 }} type="number" min={0.2} max={0.7} step={0.01} value={sigma} aria-label="GKP noise sigma value"
                  onChange={(e) => { const v = Number(e.target.value); if (Number.isFinite(v)) { setExample(""); setSigma(clamp(v, 0.2, 0.7)); setT(0); } }} />
              </div>
            </label>
          </div>

          <div className="sub bordered group">
            <div className="group-head"><span>Decoder</span><span className="pill">MWPM</span></div>
            <div className="seg full" role="tablist" aria-label="Decoder">
              {(["hard", "analog", "both"] as Mode[]).map((m) => <button key={m} className={mode === m ? "on" : ""} onClick={() => { setMode(m); log(`decoder ${m}`); }}>{m === "both" ? "Side by side" : m[0].toUpperCase() + m.slice(1)}</button>)}
            </div>
            <span className="caption secondary">{mode === "both" ? "The same shot on two boards: hard, then analog." : mode === "analog" ? "Uses how far each shift sat from the grid." : "Treats every mode as equally reliable."}</span>
          </div>

          <div className="sub bordered group">
            <div className="group-head"><span>Shot</span></div>
            <label className="labeled"><span>Seed</span>
              <input className="field-input mono" type="number" min={1} value={seed} aria-label="Shot seed" onChange={(e) => { const v = Math.floor(Number(e.target.value)); if (v >= 1) { setExample(""); setSeed(v); setT(0); setPlaying(false); } }} />
            </label>
            <div className="row">
              <button className="btn" onClick={() => newShot()} disabled={!engine}>New shot</button>
              <button className="btn" onClick={findDisagreement} disabled={!engine || searching} title="Next seed on which hard and analog decoding give different outcomes">{searching ? "Searching…" : "Find disagreement"}</button>
            </div>
          </div>

          <div className="sub bordered group">
            <div className="group-head"><span>Live trials</span></div>
            <div className="row">
              <select className="select" value={trialBlocks} aria-label="Number of trials" onChange={(e) => setTrialBlocks(Number(e.target.value))}>
                {[10, 50, 200].map((b) => <option key={b} value={b}>{(b * TRIALS_PER_BLOCK).toLocaleString()} trials</option>)}
              </select>
              <button className="btn" onClick={runTrials} disabled={!engine || Boolean(trials && !trials.done)}>{trials && !trials.done ? "Running…" : "Run trials"}</button>
            </div>
            <span className="caption secondary">Samples and decodes fresh shots at this setting, in this browser.</span>
          </div>
        </aside>

        <section className="card">
          <div className="ws-toolbar">
            <span className="title3">WorkSpace</span>
            <span className="caption secondary">Click a mode to inspect it · drag to turn · scroll to zoom</span>
          </div>
          <div className="viewport chip3d-viewport">
            <div className="lattice" ref={hostRef}>
              <canvas ref={canvasRef} />
              <div className="chip3d-bar">
                <div className="seg">
                  <button className={view === "3d" ? "on" : ""} onClick={() => { setView("3d"); scene.current?.setView("3d"); }}>3D</button>
                  <button className={view === "top" ? "on" : ""} onClick={() => { setView("top"); scene.current?.setView("top"); }}>Top</button>
                </div>
                <button className="btn small" aria-label="Zoom out" onClick={() => scene.current?.zoom(1.2)}>−</button>
                <button className="btn small" aria-label="Zoom in" onClick={() => scene.current?.zoom(1 / 1.2)}>+</button>
                {(["links", "beads", "labels"] as const).map((key) => (
                  <label className="check" key={key}><input type="checkbox" checked={options[key]} onChange={(e) => setOptions({ ...options, [key]: e.target.checked })} /> {key === "links" ? "Lattice" : key === "beads" ? "Shifts" : "Labels"}</label>
                ))}
                <button className="btn small" onClick={() => saveImage(true)}>Copy image</button>
                <button className="btn small" onClick={() => saveImage(false)}>Save image</button>
              </div>
              {mode !== "both" && shown && shot && (
                <div className={`verdict-chip ${failed(shot, mode) ? "bad" : "ok"}`}>{failed(shot, mode) ? `Logical ${failedSectors(shot, mode)} error` : "Recovered"}</div>
              )}
              <div className="chip3d-info" style={{ right: 10 }}>
                <b>Planar surface code d = {d}</b> · {layout.n} GKP modes · {layout.m} + {layout.m} checks · σ = {sigma.toFixed(2)} ({dbFromSigma(sigma).toFixed(1)} dB) · seed {seed}
                {engine === null && <div>Loading the engine…</div>}
                {engine === false && <div style={{ color: "#fca5a5" }}>The engine could not be loaded in this browser.</div>}
              </div>
            </div>
          </div>
          <div className="transport">
            <div className="buttons">
              <button className="btn" title="Back to the start" onClick={() => { setPlaying(false); setT(0); }}>⏮</button>
              <button className="btn" title="Previous step" onClick={() => { setPlaying(false); setT(Math.max(0, Math.ceil(t - 1e-9) - 1)); }}>◀</button>
              <button className="btn prominent" style={{ minWidth: 64 }} disabled={!shot} onClick={() => (playing ? setPlaying(false) : t >= 5 ? replay() : setPlaying(true))}>{playing ? "Pause" : t >= 5 ? "Replay" : "Play"}</button>
              <button className="btn" title="Next step" onClick={() => { setPlaying(false); setT(Math.min(5, Math.floor(t + 1e-9) + 1)); }}>▶</button>
            </div>
            <div className="seg" role="tablist" aria-label="Steps of the shot">
              {STEPS.slice(1).map((name, k) => <button key={name} className={k + 1 === step ? "on" : k + 1 < step ? "done" : ""} title={name} onClick={() => { setPlaying(false); setT(k + 1); }}>{k + 1}. {name === "GKP rounding" ? "Rounding" : name}</button>)}
            </div>
            <input type="range" min={0} max={5} step={0.01} value={t} aria-label="Timeline" onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }} />
          </div>
        </section>

        <aside className="card scroll">
          <div className="seg full" role="tablist" aria-label="Inspector">
            {([["shot", "Shot"], ["rates", "Error rates"], ["legend", "Legend"]] as const).map(([key, label]) => <button key={key} className={tab === key ? "on" : ""} onClick={() => setTab(key)}>{label}</button>)}
          </div>

          {tab === "shot" && <>
            <div className="sub panel-box">
              <span className="headline">Selection Panel</span>
              {sel === null || !shot ? <span className="caption secondary">No selection. Click a mode on the lattice.</span> : <>
                <div className="kv"><span>Mode</span><span>{sel} · grid ({layout.data[sel][0]}, {layout.data[sel][1]})</span></div>
                {(["x", "z"] as const).map((s) => (
                  <div key={s} style={{ display: "contents" }}>
                    <div className="kv"><span>{s === "x" ? "q" : "p"} shift</span><span>{(shot[s].k[sel] * Math.sqrt(Math.PI) + shot[s].res[sel]).toFixed(3)} → residual {shot[s].res[sel].toFixed(3)}</span></div>
                    <div className="kv"><span>{s.toUpperCase()} flip</span><span>{odd(shot[s].k[sel]) ? "yes" : "no"} · analog flip probability {(100 * shot[s].p[sel]).toFixed(1)} %</span></div>
                    <div className="kv"><span>{s.toUpperCase()} corrected by</span><span>{[shot[s].hard[sel] ? "hard" : "", shot[s].analog[sel] ? "analog" : ""].filter(Boolean).join(", ") || "neither"}</span></div>
                  </div>
                ))}
              </>}
            </div>
            <div className="sub panel-box">
              <span className="headline">This shot</span>
              {shot ? <>
                <div className="kv"><span>X flips (q shifts)</span><span>{count(shot.x.k)}</span></div>
                <div className="kv"><span>Z flips (p shifts)</span><span>{count(shot.z.k)}</span></div>
                <div className="kv"><span>Z checks fired</span><span>{count(shot.x.syn)}</span></div>
                <div className="kv"><span>X checks fired</span><span>{count(shot.z.syn)}</span></div>
                <div className="outcomes">
                  <div className="sub bordered outcome"><small>Hard decoder</small>{outcome("hard")}</div>
                  <div className="sub bordered outcome"><small>Analog decoder</small>{outcome("analog")}</div>
                </div>
              </> : <span className="caption secondary">Waiting for the engine.</span>}
            </div>
            <div className="sub panel-box">
              <span className="headline">Provenance Inspector</span>
              <div className="kv"><span>Runtime engine</span><span>lidmas_gkp · WebAssembly</span></div>
              <div className="kv"><span>Matching</span><span>PyMatching 2.2.2 sparse blossom</span></div>
              <div className="kv"><span>Noise model</span><span>code capacity</span></div>
              <div className="kv"><span>Modes</span><span>{layout.n}</span></div>
              <div className="kv"><span>Seed</span><span>{seed}</span></div>
              <div className="kv"><span>Native parity</span><span className="pill" style={{ color: "var(--green)" }} title="For the same seed, the browser engine's failure counts equal the native lidmas_gkp engine's">counts equal</span></div>
            </div>
          </>}

          {tab === "rates" && <>
            <div className="sub panel-box">
              <span className="headline">Reference rates</span>
              <span className="caption secondary">d = {d}, σ = {nearestSigma(sigma).toFixed(2)}{Math.abs(nearestSigma(sigma) - sigma) > 1e-9 ? " (nearest reference level)" : ""} · {RATE_TRIALS.toLocaleString()} trials per decoder, 95% interval</span>
              {ref && <>
                <Rate label="MWPM, hard" k={ref.hard} n={RATE_TRIALS} max={refMax} />
                <Rate label="MWPM, analog" k={ref.analog} n={RATE_TRIALS} max={refMax} />
                <span className="caption">{ref.hard && ref.analog ? `Analog decoding makes ${(ref.hard / ref.analog).toFixed(1)}× fewer logical errors here.` : ref.hard ? "Analog decoding saw no logical error in this run." : "Neither decoder saw a logical error in this run."}</span>
              </>}
            </div>
            <div className="sub panel-box">
              <span className="headline">Live trials</span>
              {trials ? <>
                <span className="caption secondary">σ = {trials.sigma.toFixed(2)} · {trials.trials.toLocaleString()} trials per decoder{trials.done ? ` in ${trials.seconds.toFixed(1)} s` : " so far…"} · seed {trials.seed}</span>
                {trials.trials > 0 && <>
                  <Rate label="MWPM, hard" k={trials.hard} n={trials.trials} max={Math.max(trials.hard, trials.analog, 1) / trials.trials} />
                  <Rate label="MWPM, analog" k={trials.analog} n={trials.trials} max={Math.max(trials.hard, trials.analog, 1) / trials.trials} />
                </>}
              </> : <span className="caption secondary">Not run at this setting yet. Use Run trials in the left panel.</span>}
            </div>
          </>}

          {tab === "legend" && (
            <div className="sub panel-box">
              <span className="headline">Legend</span>
              <ul className="legend-list">
                <li><span className="sw" style={{ background: "#152238", border: "1px solid #55627a" }} />Data mode: one GKP cell. The white bead is its shift in (q, p).</li>
                <li><span className="sw round" style={{ background: "#e76624" }} />X flip <span className="sw round" style={{ background: "#338ced", marginLeft: 8 }} />Z flip: a shift that came back one grid point off.</li>
                <li><span className="sw" style={{ background: "#e76624" }} />Z check <span className="sw" style={{ background: "#338ced", marginLeft: 8 }} />X check. Raised and bright: the check fired.</li>
                <li><span className="sw line" style={{ background: "#ffa36b" }} /><span className="sw line" style={{ background: "#86c1ff" }} />The decoder's correction.</li>
                <li><span className="sw" style={{ background: "#e5b64f" }} />Analog only: modes the decoder trusts least.</li>
                <li><span className="sw round" style={{ background: "#ff453a" }} />What is left of a failed correction: a chain across the code.</li>
              </ul>
            </div>
          )}
        </aside>
      </div>

      <footer className="bottom">
        <div className="bottom-pane">
          <div className="term-head">
            <div className="seg">
              <button className={bottomTab === "output" ? "on" : ""} onClick={() => setBottomTab("output")}>Run Output</button>
              <button className={bottomTab === "audit" ? "on" : ""} onClick={() => setBottomTab("audit")}>Audit Trail</button>
            </div>
            <span className="caption secondary">{bottomTab === "output" ? `${output.length} line${output.length === 1 ? "" : "s"}` : `${audit.length} action${audit.length === 1 ? "" : "s"}`}</span>
          </div>
          <div className="sub bordered console log">{(bottomTab === "output" ? output : audit).slice().reverse().join("\n") || "Nothing yet."}</div>
        </div>
        <div className="bottom-pane">
          <div className="term-head"><span className="headline">Step</span><span className="caption secondary">what the lattice is showing</span></div>
          <div className="sub bordered console step-text"><b>{step ? `${step}. ` : ""}{STEPS[step]}</b>{stepText(step, mode, shot)}</div>
        </div>
      </footer>

      {toast && <div className="toast">{toast}</div>}
      {report !== null && <ReportOverlay html={report} onClose={() => setReport(null)} />}
    </div>
  );
}

function ReportOverlay({ html, onClose }: { html: string; onClose: () => void }) {
  const [tip, setTip] = useState<{ text: string; x: number; y: number } | null>(null);
  // On the body, outside #root, so that printing can hide the app and keep the report.
  return createPortal(
    <div className="report-overlay" onMouseMove={(e) => {
      const el = (e.target as Element).closest?.("[data-tip]") as HTMLElement | null;
      setTip(el ? { text: el.dataset.tip ?? "", x: Math.min(e.clientX + 14, innerWidth - 310), y: e.clientY + 16 } : null);
    }}>
      <div className="report-bar no-print">
        <span className="headline">Analysis report</span>
        <span className="spacer" />
        <button className="btn prominent" onClick={() => window.print()}>Export PDF</button>
        <button className="btn" onClick={onClose}>Close</button>
      </div>
      <article className="report" dangerouslySetInnerHTML={{ __html: html }} />
      {tip && <div className="rp-tip no-print" style={{ transform: `translate(${tip.x}px, ${tip.y}px)` }}>{tip.text}</div>}
    </div>,
    document.body,
  );
}
