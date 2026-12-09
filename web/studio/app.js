// LiDMaS+ live decoder: plays shots sampled and decoded in the browser by the LiDMaS+ engine.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { buildAnalysis, wireTooltips } from './analysis.js';
import { thresholds, thresholdNote, showThreshold } from './threshold.js';
import { createTour } from './tour.js';
import { compareDecoder, loadEngine, liveShot, liveTrials, decodeDrawn, ALGOS } from './live.js';
import { createLab, MODELS, nativeLabCmd, labSetting, wilson } from './lab.js';
import { DISTANCES, planarLayout } from './layout.js';
import { draw2d, modeAt } from './view2d.js';
import { structureChecks, decoderPatterns } from './verify.js';
import { theme, themeName, setTheme, onTheme } from './theme.js';

const $ = (id) => document.getElementById(id);
const ENGINE_RELEASE = '1.3.0';                      // the LiDMaS+ release the engine was compiled from
$('engine-version').textContent = ENGINE_RELEASE;
const COL = { x: 0xff6a1a, z: 0x2f7dff, glow: 0xffe9a8, bad: 0xff3048 };
const CELL = 0.74;
const STEPS = [
  ['Encoded', 'Every grey tile is one optical mode holding a GKP qubit. Press Play to send one shot of noise through the code.'],
  ['Noise', 'Each mode is displaced by a random Gaussian shift in position q and momentum p. The bead shows where the shift lands.'],
  ['GKP rounding', 'Each mode is moved back to the nearest grid point. A shift of more than half a cell comes back one point off: a flip.'],
  ['Syndrome', 'The checks are measured. A check next to an odd number of flips fires. The flips themselves are hidden from the decoder.'],
  ['Decoding', ''],
  ['Verdict', ''],
];

// ------------------------------------------------------------------------------- state
let DOC, set, shot, layout;
const state = { d: 5, sigma: 0.5, dec: 'analog', shot: 0, t: 0, playing: false, view: '3d', zoom2d: 1, pan2d: [0, 0], noise: 'code_capacity', algo: 'mwpm' };

// ------------------------------------------------------------------------------- three
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
scene.background = new THREE.Color(theme().scene);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 900);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
let moved = false;                                  // the user has taken the camera
controls.addEventListener('start', () => { moved = true; });
scene.add(new THREE.HemisphereLight(0xbfd0ff, 0x101319, 0.9));
const key = new THREE.DirectionalLight(0xffffff, 2.2);
key.position.set(-6, 12, 9);
scene.add(key);
const rim = new THREE.DirectionalLight(0x8fb4ff, 1.1);
rim.position.set(9, 6, -10);
scene.add(rim);

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.6, 0.82);
composer.addPass(bloom);
composer.addPass(new OutputPass());

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  camera.aspect = w / h;
  camera.fov = w < h ? Math.min(75, 38 * (h / w) * 0.9) : 38;   // keep the whole code in view on tall screens
  camera.updateProjectionMatrix();
}
new ResizeObserver(() => { resize(); if (boards.length) placeBoards(!moved); }).observe(canvas);

const G = { box: new THREE.BoxGeometry(1, 1, 1), sph: new THREE.SphereGeometry(1, 32, 16), cyl: new THREE.CylinderGeometry(1, 1, 1, 20) };
const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.1, ...o });
const lit = (color, k = 1) => new THREE.MeshStandardMaterial({ color: 0x000000, emissive: color, emissiveIntensity: k });
const MAT = {
  slab: std(theme().slab, { roughness: 0.45, metalness: 0.3 }),
  line: std(theme().line, { roughness: 0.6 }),
  tile: std(theme().tile, { roughness: 0.25, metalness: 0.3 }),
  plate: { x: std(theme().plateX, { roughness: 0.5 }), z: std(theme().plateZ, { roughness: 0.5 }) },
  bead: lit(theme().bead, 1.6),
  flip: { x: lit(COL.x, 1.5), z: lit(COL.z, 1.9) },
  bad: lit(COL.bad, 2.2),
  tube: { x: lit(COL.x, 2.0), z: lit(COL.z, 2.5) },
};

// One board per decoder on show: one normally, two (hard, analog) in the side-by-side view.
let boards = [], C = 0, N = 0, vertical = false;
const P = (g, y = 0) => new THREE.Vector3(g[0] - C, y, g[1] - C);
const decs = () => (state.dec === 'both' ? ['hard', 'analog'] : [state.dec]);
const CHECKS = (s) => (s === 'x' ? layout.z_checks : layout.x_checks);
const PLATE = { x: theme().plateX, z: theme().plateZ };

const dummy = new THREE.Object3D();
function instanced(group, geo, mat, items) {              // items: [position, [sx, sy, sz]]
  const mesh = new THREE.InstancedMesh(geo, mat, items.length);
  items.forEach(([pos, scale], i) => {
    dummy.position.copy(pos);
    dummy.scale.set(...scale);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
  });
  mesh.frustumCulled = false;
  group.add(mesh);
  return mesh;
}

// The static parts of a board (slab, tiles, cell marks, idle checks) are instanced, so that
// d = 21 (841 modes per board) stays smooth. What a shot lights up is built per shot.
function buildBoard(dec) {
  const group = new THREE.Group();
  scene.add(group);
  const slab = new THREE.Mesh(G.box, MAT.slab);
  slab.position.set(0, -0.17, 0);
  slab.scale.set(N + 1.3, 0.22, N + 1.3);
  group.add(slab);
  instanced(group, G.box, MAT.tile, layout.data.map((g) => [P(g, 0), [CELL, 0.1, CELL]]));
  instanced(group, G.box, MAT.line, layout.data.flatMap((g) => [[P(g, 0.052), [CELL * 0.9, 0.004, 0.012]], [P(g, 0.052), [0.012, 0.004, CELL * 0.9]]]));
  const beads = instanced(group, G.sph, MAT.bead, layout.data.map((g) => [P(g, 0.09), [0.05, 0.05, 0.05]]));
  // Z checks detect X flips (sector x); X checks detect Z flips (sector z).
  for (const s of ['x', 'z']) instanced(group, G.box, MAT.plate[s], CHECKS(s).map((c) => [P(c.g, 0), [0.5, 0.06, 0.5]]));
  const tag = document.createElement('div');
  tag.className = 'tag';
  canvas.parentElement.appendChild(tag);
  return { dec, group, beads, marks: null, tag };
}

function buildBoards(refit = true) {
  boards.forEach((b) => { clearMarks(b); scene.remove(b.group); b.tag.remove(); b.group.traverse((o) => { if (o.isInstancedMesh) o.dispose(); }); });
  N = 2 * state.d - 1;
  C = (N - 1) / 2;
  boards = decs().map(buildBoard);
  placeBoards(refit);
}

// Two boards sit left and right on a wide stage, back and front on a tall one.
function placeBoards(refit) {
  const two = boards.length > 1;
  const tall = two && canvas.clientWidth < canvas.clientHeight;
  if (!refit && tall === vertical) return;
  moved = false;
  vertical = tall;
  const step = N + (tall ? 4.2 : 2.6);
  boards.forEach((b, k) => {
    const off = two ? (k - 0.5) * step : 0;
    b.group.position.set(vertical ? 0 : off, 0, vertical ? off : 0);
  });
  const r = N * 1.12;
  if (!two) {
    controls.target.set(0, 0, N * 0.1);
    camera.position.set(-r * 0.55, r * 1.1, r * 1.2 + N * 0.1);
  } else if (!vertical) {
    const aspect = Math.max(1, canvas.clientWidth / Math.max(1, canvas.clientHeight));
    const half = Math.atan(Math.tan((38 * Math.PI) / 360) * aspect);
    const dist = Math.max(r * 1.9, ((step + N + 1.3) / 2 / Math.tan(half)) * 1.5);
    controls.target.set(0, 0, N * 0.12);
    camera.position.set(0, dist * 0.66, dist * 0.75 + N * 0.12);
  } else {
    controls.target.set(0, 0, N * 0.25);
    camera.position.set(0, r * 3.1, r * 2.2);
  }
  controls.minDistance = N * 0.6;
  controls.maxDistance = N * (two ? 7 : 4);
  controls.update();
  if (renderStep.ready) renderStep();
}

function clearMarks(b) {
  if (!b.marks) return;
  b.marks.group.traverse((o) => { if (o.isMesh && o.userData.own) o.material.dispose(); });
  b.group.remove(b.marks.group);
  b.marks = null;
}

// Everything one shot lights up on a board: glowing tiles, flips, fired checks, and the
// correction. A correction on a data mode joins the two checks of the detecting type that share
// it; on a boundary there is only one and the chain runs off the edge of the code.
function buildMarks() {
  const up = new THREE.Vector3(0, 1, 0);
  const odd = (k) => Math.abs(k) % 2;
  const touching = { x: layout.data.map(() => []), z: layout.data.map(() => []) };
  for (const s of ['x', 'z']) CHECKS(s).forEach((c) => c.support.forEach((q) => touching[s][q].push(c)));
  for (const b of boards) {
    clearMarks(b);
    const group = new THREE.Group();
    b.group.add(group);
    const add = (geo, mat, pos, scale, own = true) => {
      const m = new THREE.Mesh(geo, mat);
      m.position.copy(pos);
      if (scale) m.scale.set(...scale);
      m.userData.own = own;
      group.add(m);
      return m;
    };
    const marks = (b.marks = { group, glow: [], flips: [], checks: [], tubes: [] });
    layout.data.forEach((g, i) => {
      // Flip probability the analog decoder assigns to this mode; only clearly doubtful modes glow.
      const doubt = b.dec === 'analog' ? clamp01((2 * Math.max(shot.x.p[i], shot.z.p[i]) - 0.3) / 0.7) : 0;
      if (doubt > 0) marks.glow.push({ doubt, m: add(G.box, std(theme().tile, { roughness: 0.25, metalness: 0.3, emissive: COL.glow, emissiveIntensity: 0 }), P(g, 0.001), [CELL * 1.002, 0.1, CELL * 1.002]) });
      const both = ['x', 'z'].every((s) => odd(shot[s].k[i]) || shot[s][b.dec][i]);
      for (const s of ['x', 'z']) {
        const flip = odd(shot[s].k[i]), left = flip ^ shot[s][b.dec][i];   // left: still wrong after the correction
        if (!flip && !left) continue;
        const pos = P(g, 0.42);
        pos.x += both ? (s === 'x' ? -0.13 : 0.13) : 0;
        marks.flips.push({ s, flip, left, m: add(G.sph, MAT.flip[s].clone(), pos, [0, 0, 0]) });
      }
    });
    for (const [s, y] of [['x', 0.24], ['z', 0.30]]) {
      CHECKS(s).forEach((c, n) => {
        if (!shot[s].syn[n]) return;
        const plate = add(G.box, std(PLATE[s], { roughness: 0.5, emissive: COL[s], emissiveIntensity: 0 }), P(c.g, 0), [0.502, 0.06, 0.502]);
        const beam = add(G.cyl, new THREE.MeshBasicMaterial({ color: COL[s], transparent: true, opacity: 0, depthWrite: false }), P(c.g, 0), [0.04, 0.001, 0.04]);
        marks.checks.push({ plate, beam });
      });
      shot[s][b.dec].forEach((on, i) => {
        if (!on) return;
        const here = P(layout.data[i], y);
        const ends = touching[s][i].map((c) => P(c.g, y));
        if (ends.length === 1) ends.push(here.clone().multiplyScalar(2).sub(ends[0]));
        const v = ends[1].clone().sub(ends[0]);
        const m = add(G.cyl, MAT.tube[s], ends[0].clone().addScaledVector(v, 0.5), null, false);
        m.quaternion.setFromUnitVectors(up, v.clone().normalize());
        m.userData.len = v.length();
        marks.tubes.push(m);
      });
    }
  }
}

// --------------------------------------------------------------------------- animation
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const ease = (v) => { v = clamp01(v); return v * v * (3 - 2 * v); };
const lerp = (a, b, k) => a + (b - a) * k;

function apply({ dec, beads, marks }) {
  if (!marks) return;
  const t = state.t;
  const e = [0, 1, 2, 3, 4].map((k) => ease(t - k));
  const scale = CELL / DOC.sqrt_pi, sp = DOC.sqrt_pi;
  const pulse = 0.75 + 0.25 * Math.sin(performance.now() / 180);
  dummy.scale.setScalar(0.05);
  layout.data.forEach((g, i) => {
    const q = lerp(lerp(0, shot.x.k[i] * sp + shot.x.res[i], e[0]), shot.x.res[i], e[1]) * scale;
    const p = lerp(lerp(0, shot.z.k[i] * sp + shot.z.res[i], e[0]), shot.z.res[i], e[1]) * scale;
    dummy.position.set(g[0] - C + q, 0.09, g[1] - C + p);
    dummy.updateMatrix();
    beads.setMatrixAt(i, dummy.matrix);
  });
  beads.instanceMatrix.needsUpdate = true;
  for (const f of marks.flips) {
    f.m.scale.setScalar(lerp(f.flip * e[1], f.left, e[4]) * 0.16);
    const failed = shot[f.s]['fail_' + dec] && f.left && e[4] > 0.5;
    f.m.material.emissive.setHex(failed ? COL.bad : COL[f.s]);
    f.m.material.emissiveIntensity = failed ? 2.4 * pulse : (f.s === 'x' ? 1.5 : 1.9);
  }
  for (const g of marks.glow) g.m.material.emissiveIntensity = g.doubt * 0.85 * e[3] * (1 - 0.6 * e[4]);
  const on = e[2] * (1 - e[4]);                       // the correction clears every defect
  for (const c of marks.checks) {
    c.plate.material.emissiveIntensity = on * 2.2;
    c.plate.position.y = on * 0.05;
    c.plate.scale.y = 0.06 + on * 0.1;
    c.beam.scale.y = Math.max(0.001, on * 1.8);
    c.beam.position.y = on * 0.9;
    c.beam.material.opacity = on * 0.55;
  }
  for (const m of marks.tubes) {
    m.scale.set(0.035, Math.max(0.001, m.userData.len * e[3]), 0.035);
    m.visible = e[3] > 0.001;
  }
}

// -------------------------------------------------------------------------------- UI
const pct = (v) => (v >= 0.1 ? (100 * v).toFixed(1) : v >= 0.01 ? (100 * v).toFixed(2) : (100 * v).toPrecision(2)) + ' %';
const count = (a) => a.reduce((n, v) => n + (Math.abs(v) % 2), 0);
const failed = (dec) => shot.x['fail_' + dec] || shot.z['fail_' + dec];

// ---------------------------------------------------------------- reproduce and download
// The native engine draws the same samples for the same seed: one shot is the first shot of a
// run, and a block of trials is the same run with more shots (1024 shots per sector per block).
const nativeCmd = (d, sigma, shots, seed, dec, algo = 'mwpm') => `lidmas_gkp --d=${d} --sigma=${sigma} --shots=${shots} --decoder=${dec}${algo === 'mwpm' ? '' : ` --algo=${algo}`} --seed=${seed} --out=run.csv`;
const bothDecs = (make) => decs().map(make).join('\n');
function save(name, type, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function copyFrom(id, btn) {
  const done = (ok) => { const t = btn.textContent; btn.textContent = ok ? 'Copied' : 'Select and copy'; setTimeout(() => { btn.textContent = t; }, 1400); };
  navigator.clipboard.writeText($(id).textContent).then(() => done(true), () => done(false));
}
function renderReproduce() {
  $('cmd-shot').textContent = shot.drawn ? 'A drawn pattern is not sampled from a seed, so there is no native command for it. It can be downloaded as JSON.' : bothDecs((dec) => nativeCmd(set.d, set.sigma, 1, shot.seed, dec));
  $('cmd-ref').textContent = bothDecs((dec) => nativeCmd(set.d, set.sigma, set.stats.hard.trials / 2, DOC.stat_seed, dec));
}
$('btn-copy-shot').onclick = (e) => copyFrom('cmd-shot', e.target);
$('btn-copy-ref').onclick = (e) => copyFrom('cmd-ref', e.target);
$('btn-json').onclick = () => {
  const { x, z, seed } = cmp ? cmp.base : shot;
  save(`lidmas_shot_d${set.d}_sigma${set.sigma.toFixed(set.custom ? 3 : 2)}_seed${seed}.json`, 'application/json', JSON.stringify({
    engine: DOC.engine, release: ENGINE_RELEASE, code: `planar surface code, d = ${set.d}`, noise_model: 'code_capacity', sigma: set.sigma, seed,
    fields: 'per sector: k = grid points the shift was rounded by (odd = flip), res = residual shift, p = analog flip probability, syn = fired checks, hard / analog = corrected modes, fail_* = logical error',
    x_sector: x, z_sector: z,
  }));
};
$('btn-csv').onclick = () => {
  const rows = ['source,d,sigma,decoder,shots_per_sector,trials,seed,failures,rate,ci95_lo,ci95_hi'];
  const line = (src, q, dec, st, seed) => rows.push([src, q.d, q.sigma, dec, st.trials / 2, st.trials, seed, st.failures, st.rate, st.lo, st.hi].join(','));
  for (const q of DOC.sets) for (const dec of ['hard', 'analog']) line(q.custom ? 'browser' : 'reference', q, dec, q.stats[dec], DOC.stat_seed);
  for (const [key, r] of Object.entries(live)) {
    if (!r.done) continue;
    const [d, sigma] = key.split('|').map(Number), algo = key.split('|')[2];
    for (const dec of ['hard', 'analog']) { const [lo, hi] = wilson(r[dec], r.trials); line(algo === 'mwpm' ? 'live' : 'live_' + algo, { d, sigma }, dec, { trials: r.trials, failures: r[dec], rate: r[dec] / r.trials, lo, hi }, r.seed); }
  }
  if (lab) for (const r of lab.results) {
    if (!r.done) continue;
    const n = 2 * r.shots, k = r.fx + r.fz, [lo, hi] = wilson(k, n);
    rows.push([`"${r.model} (${labSetting(r).replace(/"/g, '')}; ${r.algo})"`, r.d, r.a, r.decoder, r.shots, n, r.seed, k, k / n, lo, hi].join(','));
  }
  save('lidmas_rates.csv', 'text/csv', rows.join('\n') + '\n');
};

function renderShotPanel() {
  const rows = [
    ['X flips (q shifts)', count(shot.x.k)], ['Z flips (p shifts)', count(shot.z.k)],
    ['Z checks fired', count(shot.x.syn)], ['X checks fired', count(shot.z.syn)],
    ['Modes', layout.data.length], ['Seed', shot.seed],
  ];
  $('shot-kv').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
  renderReproduce();
}

function renderOutcomes() {
  const shown = state.t >= 4.5 || !!draw;
  $('outcomes').innerHTML = ['hard', 'analog'].map((dec) => {
    const res = draw && dec === 'analog' ? '<b class="wait">needs measured shifts</b>' : !shown ? '<b class="wait">after the verdict</b>' : failed(dec) ? '<b class="bad">Logical error</b>' : '<b class="ok">Recovered</b>';
    return `<div class="outcome ${decs().includes(dec) ? 'sel' : ''}"><small>${shot.algo && dec === shot.algoDec ? algoName(shot.algo) + ', ' + dec : dec + ' decoder'}</small>${res}</div>`;
  }).join('');
  const two = boards.length > 1;
  for (const b of boards) {
    const where = [shot.x['fail_' + b.dec] && 'X', shot.z['fail_' + b.dec] && 'Z'].filter(Boolean).join(' and ');
    const res = !shown ? '' : where ? `<b class="bad">Logical ${where} error</b>` : '<b class="ok">Recovered</b>';
    b.tag.hidden = !two;
    b.tag.className = 'tag' + (shown ? (where ? ' bad' : ' ok') : '');
    b.tag.innerHTML = `<small>${shot.algo && b.dec === shot.algoDec ? algoName(shot.algo) : 'MWPM'}, ${b.dec}</small>${res}`;
  }
}

function renderStats() {
  const st = set.stats, max = Math.max(st.hard.hi, st.analog.hi, 1e-9);
  $('stat-note').textContent = `d = ${set.d}, σ = ${set.sigma.toFixed(set.custom ? 3 : 2)} (${set.squeezing_db.toFixed(1)} dB). ${st.hard.trials.toLocaleString()} trials per decoder, 95% interval.${set.custom ? ' Computed in this page for your custom noise level, with the reference seed.' : ''}`;
  const row = (dec) => {
    const s = st[dec];
    const val = s.failures ? pct(s.rate) : `< ${pct(s.hi)}`;
    const ci = s.failures ? `${pct(s.lo)} – ${pct(s.hi)}` : 'no failures seen';
    return `<div class="stat ${decs().includes(dec) ? 'sel' : ''}"><div class="row"><span>MWPM, ${dec}</span><span class="val">${val}</span></div>
      <div class="track"><div class="fill" style="width:${Math.max(1, 100 * s.rate / max)}%"></div></div><div class="ci">${ci}</div></div>`;
  };
  let ratio = '';
  if (st.analog.failures && st.hard.failures) ratio = `Analog decoding makes ${(st.hard.rate / st.analog.rate).toFixed(1)}× fewer logical errors here.`;
  else if (st.hard.failures) ratio = 'Analog decoding saw no logical error in this run.';
  $('stats').innerHTML = row('hard') + row('analog') + `<div class="ratio">${ratio}</div>`;
  $('thr-note').innerHTML = decs().map((dec) => (THR['code_capacity|' + dec] ? `MWPM, ${dec}. ${thresholdNote(THR['code_capacity|' + dec])}` : '')).filter(Boolean).join('<br><br>');
}

function renderStep() {
  const i = Math.min(5, Math.ceil(state.t - 1e-9));
  let [title, text] = STEPS[i];
  const two = state.dec === 'both', [sideH, sideA] = vertical ? ['back', 'front'] : ['left', 'right'];
  if (i === 4 && two) {
    text = `Both decoders get exactly the same fired checks. Hard (${sideH}) treats every mode as equally reliable. Analog (${sideA}) also knows how close each bead sat to the cell edge and routes its correction through the modes it trusts least (glowing tiles).`;
  } else if (i === 4) {
    text = state.dec === 'analog'
      ? 'Matching pairs up the fired checks. The analog decoder also knows how close each bead sat to the cell edge, so it routes the correction through the modes it trusts least (glowing tiles).'
      : 'Matching pairs up the fired checks along the shortest paths. The hard decoder treats every mode as equally reliable.';
  }
  if (i === 5 && two) {
    const fh = failed('hard'), fa = failed('analog');
    text = fh && fa ? 'Same noise, same syndrome: both corrections completed an error chain across the code (red). This shot was too noisy for either decoder.'
      : !fh && !fa ? 'Same noise, same syndrome: both decoders recovered the logical qubit, though their corrections may differ.'
      : `Same noise, same syndrome, different outcome. The ${fh ? 'hard' : 'analog'} decoder (${fh ? sideH : sideA}) completed an error chain across the code (red); the ${fh ? 'analog' : 'hard'} decoder recovered.`;
  } else if (i === 5) {
    text = failed(state.dec)
      ? 'Correction and error together form a chain across the code (red). The logical qubit was flipped.'
      : 'Every flip is either undone or closed into a harmless loop. All checks are quiet again.';
  }
  if (draw) {
    const where = ['x', 'z'].filter((s) => shot[s].fail_hard).map((s) => s.toUpperCase()).join(' and ');
    const n = count(shot.x.k) + count(shot.z.k);
    title = 'Your error pattern';
    text = !n ? 'Click a data mode in the 2D view to place or remove a flip. The hard decoder (exact matching) answers at once.'
      : where ? `${n} flip${n > 1 ? 's' : ''} placed. The decoder's correction (lines) completes a chain across the code with them: a logical ${where} error.`
      : `${n} flip${n > 1 ? 's' : ''} placed. The decoder's correction (lines) undoes them or closes them into harmless loops: recovered.`;
    if (n) { const c = count(shot.x.hard) + count(shot.z.hard); text += ` The correction uses ${c} mode${c === 1 ? '' : 's'}; minimum-weight matching guarantees no lighter one fits these fired checks.`; }
  }
  $('caption').innerHTML = `<b>${i && !draw ? i + '. ' : ''}${title}</b><span>${text}</span>`;
  [...$('steps').children].forEach((li, k) => { li.className = k + 1 === i ? 'on' : k + 1 < i ? 'done' : ''; });
  $('scrub').value = state.t;
  $('btn-play').textContent = state.playing ? 'Pause' : state.t >= 5 ? 'Replay' : 'Play';
  renderOutcomes();
}
renderStep.ready = false;

function fillSelect(el, items, value) {
  el.innerHTML = items.map(([v, label]) => `<option value="${v}">${label}</option>`).join('');
  el.value = value;
}

const dB = (s) => -10 * Math.log10(2 * s * s);
const findSet = (d, sigma) => DOC.sets.find((s) => s.d === d && s.sigma === sigma);
function loadSet(resetShot = true) {
  if (!findSet(state.d, state.sigma)) state.sigma = 0.5;        // a custom noise level belongs to one distance
  set = findSet(state.d, state.sigma);
  fillSelect($('sel-sigma'), DOC.sets.filter((s) => s.d === state.d).map((s) => [s.sigma, `σ = ${s.sigma.toFixed(s.custom ? 3 : 2)}  (${dB(s.sigma).toFixed(1)} dB)${s.custom ? ' · custom' : ''}`]), state.sigma);
  firstShots(set);
  if (resetShot) state.shot = 0;
  fillSelect($('sel-shot'), set.shots.map((s, i) => [i, `${s.live ? 'Live shot' : 'Shot ' + (i + 1)} · seed ${s.seed}${s.differs ? ' · decoders disagree' : ''}`]), state.shot);
  renderStats();
  renderLive();
  loadShot();
}

function loadShot() {
  shot = set.shots[state.shot];
  resetCompare();
  state.t = 0;
  state.playing = false;
  buildMarks();
  renderShotPanel();
  renderStep.ready = true;
  renderStep();
}

// ------------------------------------------------------------- custom run
// Any odd distance, any noise level and any seed. A noise level outside the reference table gets
// its rates computed here first, with the reference seed, so it equals the native run shown under
// "Reproduce natively".
const dlg = $('custom');
const cField = (id) => $('c-' + id);
function customValues() {
  const d = +cField('d').value, sigma = Math.round(+cField('sigma').value * 1000) / 1000, seed = +cField('seed').value;
  if (!DISTANCES.includes(d)) return { error: 'The distance must be an odd number from 3 to 21.' };
  if (!(sigma >= 0.1 && sigma <= 1)) return { error: 'The noise σ must be between 0.1 and 1.' };
  if (!Number.isInteger(seed) || seed < 1 || seed > 999999999) return { error: 'The seed must be a whole number from 1 to 999,999,999.' };
  return { d, sigma, seed, dec: cField('dec').value };
}
function customInfo() {
  const v = customValues(), s = +cField('sigma').value;
  cField('db').textContent = s > 0 ? `Between 0.1 and 1. This value is ${dB(s).toFixed(1)} dB of squeezing.` : 'Between 0.1 and 1.';
  cField('error').hidden = true;
  cField('info').textContent = v.error ? '' : findSet(v.d, v.sigma)
    ? 'Rates for this distance and noise level are already available.'
    : `This noise level is not in the reference table, so the page first runs ${(20480).toLocaleString()} trials per decoder to get its error rates. At large distances this can take a while.`;
}
function openCustom() {
  cField('d').value = state.d; cField('sigma').value = state.sigma; cField('dec').value = state.dec;
  cField('seed').value = shot ? shot.seed : 1;
  cField('run').disabled = false; cField('run').textContent = 'Run';
  customInfo();
  dlg.showModal();
}
function applyCustom(v) {
  exitDraw(false);
  if (v.d !== state.d) resetVerify();
  const sameBoard = v.d === state.d && v.dec === state.dec;
  state.d = v.d; state.sigma = v.sigma; state.dec = v.dec;
  $('sel-d').value = v.d; $('sel-dec').value = v.dec;
  layout = DOC.codes[v.d];
  const target = findSet(v.d, v.sigma);
  firstShots(target);
  let k = target.shots.findIndex((q) => q.seed === v.seed);
  if (k < 0) k = target.shots.push(liveShot(engine, v.d, v.sigma, v.seed)) - 1;
  state.shot = k;
  if (!sameBoard) { shot = null; renderStep.ready = false; buildBoards(); }
  loadSet(false);
  state.playing = true;
  renderStep();
  if (applyCustom.then) { applyCustom.then(); applyCustom.then = null; }
}
let customJob = null;
$('custom-form').onsubmit = (e) => {
  e.preventDefault();
  const v = customValues();
  if (v.error) { cField('error').textContent = v.error; cField('error').hidden = false; return; }
  if (findSet(v.d, v.sigma)) { dlg.close(); applyCustom(v); return; }
  const job = (customJob = {}), c = { hard: 0, analog: 0, trials: 0 };
  let block = 0;
  cField('run').disabled = true;
  const step = () => {
    if (customJob !== job) return;                  // cancelled
    const r = liveTrials(engine, v.d, v.sigma, DOC.stat_seed, block++);
    c.hard += r.hard; c.analog += r.analog; c.trials += r.trials;
    cField('run').textContent = `Computing rates… ${block * 10}%`;
    if (block < 10) { setTimeout(step, 0); return; }
    DOC.sets.push({ d: v.d, sigma: v.sigma, squeezing_db: dB(v.sigma), shots: [], custom: true,
      stats: { hard: wilsonStat(c.hard, c.trials), analog: wilsonStat(c.analog, c.trials) } });
    DOC.sets.sort((a, b) => a.d - b.d || a.sigma - b.sigma);
    customJob = null;
    dlg.close();
    applyCustom(v);
  };
  cField('run').textContent = 'Computing rates… 0%';
  setTimeout(step, 30);
};
dlg.addEventListener('close', () => { customJob = null; });
for (const id of ['d', 'sigma', 'seed']) cField(id).addEventListener('input', customInfo);
cField('random').onclick = () => { cField('seed').value = 1 + Math.floor(Math.random() * 999999999); };
cField('cancel').onclick = () => dlg.close();
dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
$('btn-custom').onclick = openCustom;

// ------------------------------------------------------------- draw your own errors
// The user places flips on the 2D board; the engine decodes that pattern (exact matching, uniform
// weights). The timeline is held at the decoding step, where flips, fired checks and the
// correction are all on show.
let draw = null, geom2d = null;
function redraw() {
  shot = decodeDrawn(engine, state.d, draw.x, draw.z);
  resetCompare();
  state.t = 4; state.playing = false;
  buildMarks();
  renderShotPanel();
  renderStep.ready = true;
  renderStep();
}
function enterDraw() {
  if (draw) return;
  const n = layout.data.length, was = state.dec;
  draw = { x: new Float64Array(n), z: new Float64Array(n), brush: 'x', was };
  if (was !== 'hard') { state.dec = 'hard'; $('sel-dec').value = 'hard'; buildBoards(was === 'both'); }
  for (const id of ['sel-sigma', 'sel-dec', 'sel-shot']) $(id).disabled = true;
  document.body.classList.add('drawing');
  $('drawbar').hidden = false;
  $('btn-draw').classList.add('on');
  setView('2d');
  redraw();
}
function exitDraw(reload = true) {
  if (!draw) return;
  const was = draw.was;
  draw = null;
  document.body.classList.remove('drawing');
  $('drawbar').hidden = true;
  $('btn-draw').classList.remove('on');
  for (const id of ['sel-sigma', 'sel-dec', 'sel-shot']) $(id).disabled = false;
  if (was !== 'hard') { state.dec = was; $('sel-dec').value = was; buildBoards(was === 'both'); }
  if (reload) loadSet(false);
}
$('btn-draw').onclick = () => (draw ? exitDraw() : enterDraw());
$('btn-draw-done').onclick = () => exitDraw();
$('btn-draw-clear').onclick = () => { draw.x.fill(0); draw.z.fill(0); redraw(); };
for (const b of ['x', 'z']) $('btn-brush-' + b).onclick = () => { draw.brush = b; $('btn-brush-x').classList.toggle('on', b === 'x'); $('btn-brush-z').classList.toggle('on', b === 'z'); };

// ------------------------------------------------------------- theme
function paintTheme(p, name) {
  scene.background.set(p.scene);
  MAT.slab.color.set(p.slab); MAT.line.color.set(p.line); MAT.tile.color.set(p.tile);
  MAT.plate.x.color.set(p.plateX); MAT.plate.z.color.set(p.plateZ); MAT.bead.emissive.set(p.bead);
  PLATE.x = p.plateX; PLATE.z = p.plateZ;
  bloom.enabled = p.bloom;                         // a glow pass washes out a light background
  const next = name === 'light' ? 'dark' : 'light';
  $('btn-theme').setAttribute('aria-label', `Switch to the ${next} theme`);
  renderer.toneMapping = p.bloom ? THREE.ACESFilmicToneMapping : THREE.NoToneMapping;   // filmic mapping greys a white page
  if (boards.length) { buildBoards(false); if (shot) { buildMarks(); renderStep(); } }
}
onTheme(paintTheme);
paintTheme(theme(), themeName());
$('btn-theme').onclick = () => setTheme(themeName() === 'light' ? 'dark' : 'light');

// ------------------------------------------------------------- verify this code
let verifyJob = null;
const vrow = (r) => `<div class="vrow ${r.ok === null ? 'wait' : r.ok ? 'ok' : 'bad'}"><i>${r.ok === null ? '…' : r.ok ? '✓' : '✗'}</i><b>${r.title}</b><span>${r.text}</span></div>`;
function resetVerify() { verifyJob = null; $('verify').innerHTML = ''; $('btn-verify').disabled = false; $('btn-verify').textContent = 'Run the checks'; }
function runVerify() {
  const d = state.d, n = layout.data.length, t = (d - 1) / 2;
  const rows = structureChecks(layout);
  const { patterns, total, exhaustive } = decoderPatterns(n, t);
  const dec = { ok: null, title: 'The decoder corrects every light error', text: 'Running…' };
  const job = (verifyJob = {});
  let i = 0, failures = 0;
  const paint = () => { $('verify').innerHTML = [...rows, dec].map(vrow).join('') + '<p class="note">The distance search is exact for this code, because each data mode touches at most two checks of a kind. These checks cover the lattice and decoder on this page, not the noise model.</p>'; };
  const flips = new Float64Array(n);
  const step = () => {
    if (verifyJob !== job) return;
    const t0 = performance.now();
    while (i < patterns.length && performance.now() - t0 < 30) {
      flips.fill(0);
      for (const q of patterns[i]) flips[q] = 1;
      const r = decodeDrawn(engine, d, flips, flips);
      if (r.x.fail_hard || r.z.fail_hard) failures++;
      i++;
    }
    const what = exhaustive ? `all ${total.toLocaleString()} error patterns of weight up to ${t}` : `${patterns.length.toLocaleString()} random patterns of weight ${t} (of ${Math.round(total).toLocaleString()} up to that weight)`;
    if (i < patterns.length) { dec.text = `${i.toLocaleString()} of ${patterns.length.toLocaleString()} patterns…`; paint(); setTimeout(step, 0); return; }
    dec.ok = failures === 0;
    dec.text = `A distance-${d} code must correct any ${t} flip${t > 1 ? 's' : ''}. The hard decoder was given ${what}, as X flips and as Z flips: ${failures ? `${failures} left a logical error` : 'every one was corrected'}.`;
    paint();
    $('btn-verify').disabled = false;
    $('btn-verify').textContent = 'Run again';
  };
  $('btn-verify').disabled = true;
  paint();
  setTimeout(step, 20);
}
$('btn-verify').onclick = runVerify;

// ------------------------------------------------------------- decoder comparison
// The four algorithms of the engine on the shot on screen: same fired checks, same weights.
// Picking a row puts that decoder's correction on the board in place of exact matching's.
const CMP_NAME = { mwpm: 'MWPM', uf: 'Union-find', bp: 'Belief propagation', bpm: 'BP + matching' };
let cmp = null;                                     // { base, dec, rows: [{ algo, x, z, differ }], shown, busy }
const cmpDec = () => (draw || state.dec === 'hard' ? 'hard' : 'analog');
function resetCompare() {
  if (cmp && cmp.shown && shot && shot.algo) shot = cmp.base;
  cmp = null;
  renderCompare();
}
function renderCompare() {
  const box = $('compare'), dec = cmpDec();
  $('compare-note').textContent = `The same fired checks, decoded by each algorithm in the engine with ${dec} weights${state.dec === 'both' ? ' (the analog board)' : ''}.`;
  $('btn-compare').disabled = !!(cmp && cmp.busy);
  $('btn-compare').textContent = cmp && cmp.busy ? 'Decoding…' : cmp ? 'Compare again' : 'Compare the four decoders';
  if (!cmp) { box.innerHTML = ''; return; }
  const verdict = (r, s) => (r[s].fail ? '<b class="bad">error</b>' : '<b class="ok">ok</b>');
  box.innerHTML = `<div class="cmp head"><span>Decoder</span><span>X</span><span>Z</span><span>vs MWPM</span></div>` + cmp.rows.map((r) => `
    <button class="cmp ${cmp.shown === r.algo || (!cmp.shown && r.algo === 'mwpm') ? 'sel' : ''}" data-algo="${r.algo}" title="Show this decoder's correction on the board">
      <span>${CMP_NAME[r.algo]}${r.x.nonconv || r.z.nonconv ? ' <small>BP did not converge</small>' : ''}</span><span>${verdict(r, 'x')}</span><span>${verdict(r, 'z')}</span><span>${r.algo === 'mwpm' ? '–' : r.differ ? `${r.differ} mode${r.differ === 1 ? '' : 's'}` : 'same correction'}</span>
    </button>`).join('') + (cmp.busy ? '' : `<p class="note">${cmp.shown ? `The board shows the correction of ${algoName(cmp.shown).toLowerCase()}.` : 'Click a row to see that decoder’s correction on the board.'} A decoder can choose different modes and still recover, when its correction differs from exact matching’s only by harmless loops.</p>`);
  box.querySelectorAll('button.cmp').forEach((b) => { b.onclick = () => showCompare(b.dataset.algo === 'mwpm' ? null : b.dataset.algo); });
}
function showCompare(algo) {
  if (!cmp || cmp.busy) return;
  cmp.shown = algo;
  const r = algo && cmp.rows.find((q) => q.algo === algo), k = cmp.dec;
  shot = !r ? cmp.base : { ...cmp.base, algo, algoDec: k, x: { ...cmp.base.x, [k]: r.x.corr, ['fail_' + k]: r.x.fail }, z: { ...cmp.base.z, [k]: r.z.corr, ['fail_' + k]: r.z.fail } };
  buildMarks();
  if (state.t < 4) state.t = 4;
  state.playing = false;
  renderStep();
  renderCompare();
}
function runCompare(then) {
  if (cmp && cmp.busy) return;
  if (cmp && cmp.shown) showCompare(null);
  const base = shot, dec = cmpDec(), mine = (cmp = { base, dec, rows: [], shown: null, busy: true });
  renderCompare();
  const todo = ALGOS.map(([a]) => a);
  const step = () => {
    if (cmp !== mine) return;                        // the shot changed meanwhile
    const algo = todo.shift(), r = compareDecoder(engine, state.d, base, algo, dec === 'analog', set.sigma);
    const differ = ['x', 'z'].reduce((n, s) => n + r[s].corr.filter((v, i) => v !== base[s][dec][i]).length, 0);
    mine.rows.push({ algo, ...r, differ });
    if (!todo.length) mine.busy = false;
    renderCompare();
    if (todo.length) setTimeout(step, 0); else if (typeof then === 'function') then();
  };
  setTimeout(step, 20);
}
$('btn-compare').onclick = () => runCompare();

// ------------------------------------------------------------- noise models
// Code capacity is played shot by shot. The other two decode a stack of measurement rounds and
// are run for their statistics (lab.js).
let lab = null, THR = {};                          // THR: fitted thresholds per 'model|decoder' (threshold.js)
function setNoise(noise, seed = 0) {
  exitDraw();
  state.noise = noise;
  const on = noise !== 'code_capacity';
  document.body.classList.toggle('lab-mode', on);
  $('lab').hidden = $('lab-side').hidden = !on;
  for (const id of ['sel-d', 'sel-sigma', 'sel-dec', 'sel-shot']) $(id).disabled = on;
  $('sel-noise').value = noise;
  state.playing = false;
  if (on) lab.show(noise, seed); else { lab.stop(); resize(); }
}
$('sel-noise').onchange = (e) => setNoise(e.target.value);
$('sel-algo').onchange = (e) => { state.algo = e.target.value; renderLive(); };

// ------------------------------------------------------------- guided tour
// Each step sets the page up itself, so the tour can be entered at any step and walked both ways.
let tour = null;
function tourSteps() {
  const pick = (id, v) => { const el = $(id); if (String(el.value) !== String(v)) { el.value = v; el.onchange({ target: el }); } };
  const board = (dec, t) => {                        // code capacity, d = 5, σ = 0.5, at timeline step t
    if (state.noise !== 'code_capacity') setNoise('code_capacity');
    exitDraw();
    pick('sel-d', 5); pick('sel-sigma', 0.5); pick('sel-dec', dec);
    if (cmp && cmp.shown) showCompare(null);
    state.playing = false;
    setT(t);
  };
  const th = (dec) => (THR['code_capacity|' + dec] ? THR['code_capacity|' + dec].sth.toFixed(3) : dec === 'hard' ? '0.54' : '0.60');
  return [
    { title: 'A code made of light', run: () => board('analog', 1), focus: 'sec-shot',
      text: 'Each tile is one GKP mode: a mode of light whose position q and momentum p are kept on a grid. Noise shifts every mode a little. The white bead on a tile shows its shift; σ sets how large the shifts are.' },
    { title: 'Rounding turns shifts into flips', run: () => board('analog', 2),
      text: 'Reading a mode rounds its shift to the nearest grid point. A shift of more than half a cell is rounded the wrong way and leaves a flip behind: orange for X (a q shift), blue for Z (a p shift). Most modes stay clean.' },
    { title: 'Checks fire next to flips', run: () => board('analog', 3),
      text: 'The surface code measures checks, each on up to four neighbouring modes. A check fires when an odd number of its modes flipped. The fired checks are all the decoder gets to see; the flips themselves are hidden from it.' },
    { title: 'The decoder pairs the checks up', run: () => board('both', 4),
      text: 'Minimum-weight matching joins the fired checks in pairs, or to the edge, with the lightest set of flips that explains them. The hard decoder counts every mode the same. The analog decoder also knows how close each shift sat to the cell edge, and prefers the modes it trusts least.' },
    { title: 'Recovered, or a logical error', run: () => board('both', 5), focus: 'sec-shot',
      text: 'The correction and the real flips together form closed loops, which do nothing, or a chain from one edge of the code to the other, which flips the stored bit: a logical error. The two boards show the same shot under both decoders.' },
    { title: 'Many shots: the threshold', run: () => board('both', 5), focus: 'sec-rates',
      text: () => `Repeating this many times gives the logical error rate. Below a noise level called the threshold, larger codes fail less often; above it, more. For this model the fitted threshold is σ = ${th('hard')} with hard decoding and ${th('analog')} with analog. “Analysis” in the top bar plots every distance.` },
    { title: 'Other decoders, same shot', run: () => { board('analog', 4); if (!cmp) runCompare(); }, focus: 'sec-compare',
      text: 'The engine has four algorithms: exact matching, union-find, belief propagation, and belief propagation followed by matching. Here all four decode the shot on screen. Click a row to put that decoder’s correction on the board.' },
    { title: 'When measurements are noisy too', run: () => { if (state.noise !== 'phenomenological') setNoise('phenomenological', 3); lab.setRest(false); lab.replay(); }, focus: 'lab-side',
      text: 'Real check outcomes can be wrong, so the checks are measured again and again. Each plane is one round; a check lights up when its outcome changes. The decoder now matches through space and time. “Leftover only” shows what remains after the correction, and “Slice” looks inside a tall stack.' },
    { title: 'Check it yourself', run: () => { board('analog', 5); if (!$('verify').children.length) runVerify(); }, focus: 'sec-verify',
      text: 'Nothing here is a recording. Every shot runs in this page on the LiDMaS+ C++ engine, and “Verify this code” checks the lattice and the decoder in your browser. “Reproduce natively” gives the command that repeats any shot or rate in the native engine with the same seed.' },
  ];
}
$('btn-tour').onclick = () => { if (!tour) tour = createTour({ rail: document.querySelector('.rail'), steps: tourSteps(), onClose: () => $('btn-tour').classList.remove('on') }); if (tour.step >= 0) tour.close(); else { $('btn-tour').classList.add('on'); tour.start(0); } };

// ------------------------------------------------------------- share link
// A link that reopens the page on exactly what is on screen.
function shareLink() {
  const q = new URLSearchParams();
  if (themeName() === 'light') q.set('theme', 'light');
  if (state.noise !== 'code_capacity') { q.set('noise', state.noise); if (state.noise === 'phenomenological' && lab.view.shot) { q.set('pseed', lab.view.shot.seed); q.set('pt', Math.round(lab.view.t * 100) / 100); if (lab.view.rest) q.set('rest', 1); if (lab.sliceAt() !== null) q.set('slice', lab.sliceAt()); } }
  else {
    q.set('d', state.d);
    q.set('dec', draw ? draw.was : state.dec);
    if (draw) {
      const on = (a) => [...a].map((v, i) => (v ? i : -1)).filter((i) => i >= 0).join(',');
      q.set('draw', `x:${on(draw.x)};z:${on(draw.z)}`);
    } else {
      if (set.custom) { q.set('custom', 1); q.set('csigma', set.sigma); q.set('go', 1); } else q.set('sigma', set.sigma);
      q.set('seed', shot.seed);
      q.set('t', Math.round(state.t * 100) / 100);
    }
    if (state.view === '2d') q.set('view', '2d');
    if (state.algo !== 'mwpm') q.set('algo', state.algo);
  }
  return `${location.origin}${location.pathname}?${q}`;
}
$('btn-share').onclick = (e) => {
  const b = e.currentTarget, done = (ok) => { b.textContent = ok ? 'Link copied' : 'Copy failed'; setTimeout(() => { b.textContent = 'Share link'; }, 1400); };
  navigator.clipboard.writeText(shareLink()).then(() => done(true), () => done(false));
};

function setT(t) { state.t = Math.min(5, Math.max(0, t)); renderStep(); }

$('sel-d').onchange = (e) => { exitDraw(false); resetVerify(); state.d = +e.target.value; layout = DOC.codes[state.d]; shot = null; renderStep.ready = false; buildBoards(); loadSet(); };
$('sel-sigma').onchange = (e) => { state.sigma = +e.target.value; loadSet(); };
$('sel-dec').onchange = (e) => {
  resetCompare();
  const before = boards.length;
  state.dec = e.target.value;
  buildBoards(decs().length !== before);
  buildMarks(); renderStats(); renderReproduce(); renderStep();
};
$('sel-shot').onchange = (e) => { state.shot = +e.target.value; loadShot(); };
$('btn-play').onclick = () => { if (state.t >= 5) state.t = 0; state.playing = !state.playing; renderStep(); };
$('btn-restart').onclick = () => { state.playing = false; setT(0); };
$('btn-prev').onclick = () => { state.playing = false; setT(Math.ceil(state.t - 1e-9) - 1); };
$('btn-next').onclick = () => { state.playing = false; setT(Math.floor(state.t + 1e-9) + 1); };
$('btn-shot').onclick = () => {
  newLiveShot();
};
$('scrub').oninput = (e) => { state.playing = false; setT(+e.target.value); };
[...$('steps').children].forEach((li, k) => { li.onclick = () => { state.playing = false; setT(k + 1); }; });

// 3D or 2D: the same shot and timeline, drawn in perspective or flat.
const canvas2d = $('view2d');
function setView(view) {
  state.view = view;
  canvas2d.hidden = view !== '2d';
  canvas.style.visibility = view === '2d' ? 'hidden' : '';
  $('btn-3d').className = view === '3d' ? 'on' : '';
  $('btn-2d').className = view === '2d' ? 'on' : '';
  $('hint').textContent = view === '2d' ? 'Drag to move · scroll to zoom' : 'Drag to rotate · scroll to zoom';
}

// Zoom: the buttons and the wheel do the same thing. In 3D the camera moves along its line of
// sight; in 2D the drawing scales about the middle of the stage and can be dragged.
function zoomBy(factor) {
  if (state.view === '2d') {
    const z = Math.min(8, Math.max(0.5, state.zoom2d * factor)), k = z / state.zoom2d;
    state.pan2d = z <= 1 ? [0, 0] : [state.pan2d[0] * k, state.pan2d[1] * k];
    state.zoom2d = z;
    return;
  }
  const offset = camera.position.clone().sub(controls.target);
  offset.setLength(Math.min(controls.maxDistance, Math.max(controls.minDistance, offset.length() / factor)));
  camera.position.copy(controls.target).add(offset);
  moved = true;
  controls.update();
}
$('btn-zoom-in').onclick = () => zoomBy(1.25);
$('btn-zoom-out').onclick = () => zoomBy(1 / 1.25);
canvas2d.addEventListener('wheel', (e) => { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.1 : 1 / 1.1); }, { passive: false });
let drag2d = null;
let down2d = null;
canvas2d.addEventListener('pointerdown', (e) => { down2d = [e.clientX, e.clientY]; drag2d = [e.clientX - state.pan2d[0], e.clientY - state.pan2d[1]]; canvas2d.setPointerCapture(e.pointerId); });
canvas2d.addEventListener('pointermove', (e) => { if (drag2d) state.pan2d = [e.clientX - drag2d[0], e.clientY - drag2d[1]]; });
canvas2d.addEventListener('pointerup', (e) => {
  drag2d = null;
  if (!draw || !down2d || Math.hypot(e.clientX - down2d[0], e.clientY - down2d[1]) > 4) return;      // a drag, not a click
  const box = canvas2d.getBoundingClientRect();
  const i = modeAt(layout, geom2d, e.clientX - box.left, e.clientY - box.top);
  if (i < 0) return;
  draw[draw.brush][i] = draw[draw.brush][i] ? 0 : 1;
  redraw();
});
canvas2d.addEventListener('dblclick', () => { if (!draw) { state.zoom2d = 1; state.pan2d = [0, 0]; } });
$('btn-3d').onclick = () => setView('3d');
$('btn-2d').onclick = () => setView('2d');

// Each board's name tag follows the back edge of its board on screen.
const tagPos = new THREE.Vector3();
function placeTags() {
  if (boards.length < 2) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  for (const b of boards) {
    tagPos.set(b.group.position.x, 0.3, b.group.position.z - N / 2 - 0.9).project(camera);
    b.tag.style.transform = `translate(-50%, -100%) translate(${((tagPos.x + 1) / 2) * w}px, ${((1 - tagPos.y) / 2) * h}px)`;
  }
}

// ------------------------------------------------------------------------- analysis report
const report = $('analysis'), reportBody = $('analysis-body');
wireTooltips(report);
function openAnalysis() {
  showCompare(null);                                 // the report describes the exact-matching shot
  boards.forEach(apply);
  composer.render();
  const stepName = STEPS[Math.min(5, Math.ceil(state.t - 1e-9))][0];
  const labRows = lab.results.filter((r) => r.done).map((r) => { const [lo, hi] = wilson(r.fx + r.fz, 2 * r.shots); return { ...r, lo, hi, name: MODELS[r.model].name, setting: labSetting(r) }; });
  const models = {
    thr: THR, trials: { phenomenological: lab.refTrials('phenomenological'), circuit_level: lab.refTrials('circuit_level') },
    figures: [['phenomenological', 'hard'], ['circuit_level', 'hard'], ['circuit_level', 'analog']].map(([m, dec]) => ({ m, dec, name: MODELS[m].name, svg: lab.refFigure(m, dec) })).filter((f) => f.svg),
    rounds: state.noise === 'phenomenological' && lab.shot() ? { shot: lab.shot(), chains: lab.chains(), image: lab.snapshot() } : null,
  };
  reportBody.innerHTML = buildAnalysis({ DOC, set, shot, shotIndex: state.shot, labRows, models, snapshot: (state.view === '2d' ? canvas2d : canvas).toDataURL('image/jpeg', 0.9), stepName });
  report.hidden = false;
  document.body.classList.add('reporting');
  report.scrollTop = 0;
  syncScrollButton();
  state.playing = false;
  renderStep();
  $('a-close').onclick = closeAnalysis;
  $('a-pdf').onclick = () => {
    // The browser's print dialog writes the PDF; the page title becomes the suggested file name.
    const title = document.title;
    document.title = `LiDMaS-analysis_d${set.d}_sigma${set.sigma.toFixed(set.custom ? 3 : 2)}_shot${state.shot + 1}`;
    window.print();
    document.title = title;
  };
  $('a-close').focus();
}
// The round button steps down the report one screen at a time and, at the end, goes back to the top.
const scrollBtn = $('a-scroll');
const atEnd = () => report.scrollTop + report.clientHeight >= report.scrollHeight - 24;
function syncScrollButton() {
  scrollBtn.hidden = report.scrollHeight <= report.clientHeight + 24;
  scrollBtn.textContent = atEnd() ? '↑' : '↓';
  scrollBtn.setAttribute('aria-label', atEnd() ? 'Back to the top' : 'Scroll down');
  scrollBtn.title = atEnd() ? 'Back to the top' : 'Scroll down';
}
scrollBtn.onclick = (e) => {
  e.stopPropagation();
  report.scrollTo({ top: atEnd() ? 0 : report.scrollTop + report.clientHeight * 0.85, behavior: 'smooth' });
};
report.addEventListener('scroll', syncScrollButton, { passive: true });
addEventListener('resize', () => { if (!report.hidden) syncScrollButton(); });

function closeAnalysis() { report.hidden = true; document.body.classList.remove('reporting'); }
$('btn-analysis').onclick = openAnalysis;
report.onclick = (e) => { if (e.target === report) closeAnalysis(); };
addEventListener('keydown', (e) => { if (e.key === 'Escape' && !report.hidden) closeAnalysis(); });

// ------------------------------------------------------------- live engine (WebAssembly)
let engine = null, run = null;
// The first shots of a setting: seeds 1 to 4, led by the first seed on which the two decoders
// disagree, if one turns up within a short search.
function firstShots(s) {
  if (s.shots.length) return;
  for (let seed = 1; seed <= 4; seed++) s.shots.push({ ...liveShot(engine, s.d, s.sigma, seed), live: false });
  const t0 = performance.now();
  for (let seed = 5; !s.shots.some((q) => q.differs) && performance.now() - t0 < 250; seed++) {
    const q = liveShot(engine, s.d, s.sigma, seed);
    if (q.differs) s.shots.unshift({ ...q, live: false });
  }
  const k = s.shots.findIndex((q) => q.differs);
  if (k > 0) s.shots.unshift(...s.shots.splice(k, 1));
}
function wilsonStat(failures, trials) { const [lo, hi] = wilson(failures, trials); return { failures, trials, rate: failures / trials, lo, hi }; }
const liveKey = () => set.d + '|' + set.sigma + '|' + state.algo;
const algoName = (a) => ALGOS.find(([k]) => k === a)[1];
const live = {};                                    // live trial results per "d|sigma"
function renderLive() {
  const box = $('live');
  const r = live[liveKey()];
  let html = '';
  if (r) {
    const row = (dec) => {
      const k = r[dec], [lo, hi] = wilson(k, r.trials);
      return `<div class="stat sel"><div class="row"><span>${state.algo === 'mwpm' ? 'MWPM' : algoName(state.algo)}, ${dec}</span><span class="val">${k ? pct(k / r.trials) : '< ' + pct(hi)}</span></div><div class="ci">${k ? pct(lo) + ' – ' + pct(hi) : 'no failures seen'} · ${k.toLocaleString()} failures</div></div>`;
    };
    html = `<p class="note">${r.trials.toLocaleString()} trials per decoder${r.done ? `, ${r.seconds.toFixed(1)} s${r.seconds > 0.05 ? `, ${Math.round((2 * r.trials) / r.seconds).toLocaleString()} decodes per second` : ''}` : ' so far…'} (seed ${r.seed})</p>${row('hard')}${row('analog')}${r.done ? `<pre class="cmd" style="margin-top:8px">${['hard', 'analog'].map((dec) => nativeCmd(set.d, set.sigma, r.trials / 2, r.seed, dec, state.algo)).join('\n')}</pre>` : ''}`;
  } else {
    html = `<p class="note">Sample and decode fresh trials at this setting, here in the browser${state.algo === 'mwpm' ? '' : `, with ${algoName(state.algo).toLowerCase()} in place of exact matching`}.</p>`;
  }
  const busy = run && !run.done;
  box.innerHTML = html + `<div class="live-actions"><button id="btn-trials" ${busy ? 'disabled' : ''}>${busy ? 'Running…' : r ? 'Run again' : 'Run 20,480 live trials'}</button></div>`;
  $('btn-trials').onclick = startTrials;
}
function startTrials() {
  const seed = Math.floor(Math.random() * 1e9), key = liveKey(), algo = state.algo;
  const r = (live[key] = { hard: 0, analog: 0, trials: 0, seed, done: false, seconds: 0 });
  const mine = (run = { done: false }), d = set.d, sigma = set.sigma, t0 = performance.now();
  let block = 0;
  const step = () => {
    if (run !== mine) return;                       // superseded by a newer run
    const c = liveTrials(engine, d, sigma, seed, block++, algo);
    r.hard += c.hard; r.analog += c.analog; r.trials += c.trials;
    r.seconds = (performance.now() - t0) / 1000;
    if (block >= 10) { r.done = mine.done = true; }
    if (liveKey() === key) renderLive();
    if (!mine.done) setTimeout(step, 0);
  };
  renderLive();
  setTimeout(step, 0);
}
function newLiveShot() {
  exitDraw(false);
  const seed = Math.floor(Math.random() * 1e9);
  set.shots.push(liveShot(engine, set.d, set.sigma, seed));
  state.shot = set.shots.length - 1;
  loadSet(false);
  state.playing = true;
  renderStep();
}

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.playing) {
    state.t = Math.min(5, state.t + dt * 0.42);
    if (state.t >= 5) state.playing = false;
    renderStep();
  }
  if (state.view === '2d') {
    const at = draw2d(canvas2d, { layout, shot, decs: decs(), t: state.t, sqrtPi: DOC.sqrt_pi, zoom: state.zoom2d, pan: state.pan2d });
    geom2d = at.geom;
    boards.forEach((b, k) => { b.tag.style.transform = `translate(-50%, -100%) translate(${at[k].x}px, ${at[k].y}px)`; });
  } else {
    if (shot) boards.forEach(apply);
    controls.update();
    composer.render();
    placeTags();
  }
  requestAnimationFrame(frame);
}


Promise.all([fetch('data/rates.json').then((r) => r.json()), loadEngine(), fetch('data/rates_models.json').then((r) => (r.ok ? r.json() : null)).catch(() => null), fetch('data/thresholds.json').then((r) => (r.ok ? r.json() : null)).catch(() => null)]).then(([rates, e, modelRefs, thrDoc]) => {
  THR = thrDoc ? thresholds(thrDoc) : {};
  engine = e;
  const sigmas = [...new Set(rates.rows.map((r) => r.sigma))].sort((a, b) => a - b);
  const db = (s) => -10 * Math.log10(2 * s * s);
  DOC = {
    sqrt_pi: Math.sqrt(Math.PI), engine: rates.engine, stat_seed: rates.seed,
    codes: Object.fromEntries(DISTANCES.map((d) => [d, planarLayout(d)])),
    sets: rates.rows.map((r) => ({ d: r.d, sigma: r.sigma, squeezing_db: db(r.sigma), shots: [],
      stats: { hard: wilsonStat(r.hard, rates.trials), analog: wilsonStat(r.analog, rates.trials) } })),
  };
  fillSelect($('sel-d'), DISTANCES.map((d) => [d, `Planar surface code, d = ${d}`]), state.d);
  // Optional deep link: ?d=5&sigma=0.5&dec=hard&seed=7&t=4
  const q = new URLSearchParams(location.search);
  if (DISTANCES.includes(+q.get('d'))) state.d = +q.get('d');
  if (sigmas.includes(+q.get('sigma'))) state.sigma = +q.get('sigma');
  if (['hard', 'analog', 'both'].includes(q.get('dec'))) state.dec = q.get('dec');
  $('sel-d').value = state.d; $('sel-dec').value = state.dec;
  layout = DOC.codes[state.d];
  resize();
  buildBoards();
  if (+q.get('seed') >= 1) {
    const here = DOC.sets.find((s) => s.d === state.d && s.sigma === state.sigma);
    firstShots(here);
    here.shots.push(liveShot(engine, state.d, state.sigma, Math.floor(+q.get('seed'))));
    state.shot = here.shots.length - 1;
  }
  loadSet(false);
  if (q.has('t')) setT(+q.get('t'));
  if (q.get('view') === '2d') setView('2d');
  if (+q.get('zoom') > 0) zoomBy(+q.get('zoom'));
  resize();
  $('loading').remove();
  lab = createLab({ engine, distances: DISTANCES, root: $('lab'), side: $('lab-side'), layoutOf: (d) => DOC.codes[d], refs: modelRefs, thr: THR });
  fillSelect($('sel-algo'), ALGOS, state.algo);
  if (ALGOS.some(([k]) => k === q.get('algo'))) { state.algo = q.get('algo'); $('sel-algo').value = state.algo; renderLive(); }
  if (MODELS[q.get('noise')]) { setNoise(q.get('noise'), +q.get('pseed') || 0); if (q.has('pt')) lab.setT(+q.get('pt')); if (q.has('rest')) lab.setRest(true); if (q.has('slice')) lab.setSlice(Math.max(0, Math.floor(+q.get('slice')))); if (q.has('labrun')) lab.run(); }
  if (q.has('verify')) runVerify();
  if (q.has('draw')) {                               // ?draw=x:3,7;z:12  (mode indices), for scripted checks and shared links
    enterDraw();
    for (const part of q.get('draw').split(';')) { const [s, list] = part.split(':'); if (draw[s] && list) list.split(',').forEach((i) => { if (+i >= 0 && +i < draw[s].length) draw[s][+i] = 1; }); }
    redraw();
  }
  if (q.has('tour')) { $('btn-tour').click(); if (+q.get('tour') > 1) tour.start(Math.floor(+q.get('tour')) - 1); }
  if (q.has('trials')) startTrials();
  if (q.has('compare')) runCompare(() => { if (ALGOS.some(([k]) => k === q.get('compare'))) showCompare(q.get('compare')); });
  if (q.has('analysis') && !q.has('go')) openAnalysis();
  if (q.has('go')) applyCustom.then = () => { if (q.has('t')) setT(+q.get('t')); if (q.has('analysis')) openAnalysis(); };
  if (q.has('custom')) { openCustom(); if (+q.get('seed') >= 1) cField('seed').value = Math.floor(+q.get('seed')); if (+q.get('csigma') > 0) { cField('sigma').value = q.get('csigma'); customInfo(); if (q.has('go')) $('custom-form').requestSubmit(); } }
  window.__lidmas = { state, setT, openAnalysis, newLiveShot, startTrials, shareLink, runCompare, showCompare, compare: () => cmp };          // for scripted checks
  requestAnimationFrame(frame);
}).catch((err) => { $('loading').textContent = 'Could not start the engine: ' + err.message; });
