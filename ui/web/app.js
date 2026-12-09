// LiDMaS+ live decoder prototype: plays back shots recorded with the reference engine.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { buildAnalysis, wireTooltips } from './analysis.js';
import { loadEngine, liveShot, liveTrials } from './live.js';

const $ = (id) => document.getElementById(id);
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
const state = { d: 5, sigma: 0.5, dec: 'analog', shot: 0, t: 0, playing: false };

// ------------------------------------------------------------------------------- three
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070a0f);
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;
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
new ResizeObserver(() => { resize(); if (boards.length) placeBoards(false); }).observe(canvas);

const G = { box: new THREE.BoxGeometry(1, 1, 1), sph: new THREE.SphereGeometry(1, 32, 16), cyl: new THREE.CylinderGeometry(1, 1, 1, 20) };
const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.1, ...o });
const lit = (color, k = 1) => new THREE.MeshStandardMaterial({ color: 0x000000, emissive: color, emissiveIntensity: k });
const MAT = {
  slab: std(0x161c27, { roughness: 0.45, metalness: 0.3 }),
  line: std(0x6c7789, { roughness: 0.6 }),
  bead: lit(0xffffff, 1.6),
  flip: { x: lit(COL.x, 1.5), z: lit(COL.z, 1.9) },
  bad: lit(COL.bad, 2.2),
  tube: { x: lit(COL.x, 2.0), z: lit(COL.z, 2.5) },
};

// One board per decoder on show: one normally, two (hard, analog) in the side-by-side view.
let boards = [], C = 0, N = 0, vertical = false;
const P = (g, y = 0) => new THREE.Vector3(g[0] - C, y, g[1] - C);
const decs = () => (state.dec === 'both' ? ['hard', 'analog'] : [state.dec]);

function buildBoard(dec) {
  const group = new THREE.Group();
  scene.add(group);
  const add = (geo, mat, pos, scale) => {
    const m = new THREE.Mesh(geo, mat);
    m.position.copy(pos);
    if (scale) m.scale.set(...scale);
    group.add(m);
    return m;
  };
  add(G.box, MAT.slab, new THREE.Vector3(0, -0.17, 0), [N + 1.3, 0.22, N + 1.3]);
  const obj = { tiles: [], beads: [], flips: { x: [], z: [] }, checks: { x: [], z: [] } };
  layout.data.forEach((g) => {
    const tile = add(G.box, std(0x3a4454, { roughness: 0.25, metalness: 0.3, emissive: COL.glow, emissiveIntensity: 0 }), P(g, 0), [CELL, 0.1, CELL]);
    add(G.box, MAT.line, P(g, 0.052), [CELL * 0.9, 0.004, 0.012]);
    add(G.box, MAT.line, P(g, 0.052), [0.012, 0.004, CELL * 0.9]);
    obj.tiles.push(tile);
    obj.beads.push(add(G.sph, MAT.bead, P(g, 0.09), [0.05, 0.05, 0.05]));
    for (const s of ['x', 'z']) obj.flips[s].push(add(G.sph, MAT.flip[s].clone(), P(g, 0.42), [0, 0, 0]));
  });
  // Z checks detect X flips (sector x); X checks detect Z flips (sector z).
  for (const [s, list, base] of [['x', layout.z_checks, 0x6b3214], ['z', layout.x_checks, 0x16337a]]) {
    list.forEach((c) => {
      const plate = add(G.box, std(base, { roughness: 0.5, emissive: COL[s], emissiveIntensity: 0 }), P(c.g, 0), [0.5, 0.06, 0.5]);
      const beam = add(G.cyl, new THREE.MeshBasicMaterial({ color: COL[s], transparent: true, opacity: 0, depthWrite: false }), P(c.g, 0), [0.04, 0.001, 0.04]);
      obj.checks[s].push({ plate, beam });
    });
  }
  const tag = document.createElement('div');
  tag.className = 'tag';
  canvas.parentElement.appendChild(tag);
  return { dec, group, obj, tubes: null, tag };
}

function buildBoards(refit = true) {
  boards.forEach((b) => { scene.remove(b.group); b.tag.remove(); });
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

// A correction on a data mode joins the two checks of the detecting type that share it; on a
// boundary there is only one and the chain runs off the edge of the code.
function buildTubes() {
  const up = new THREE.Vector3(0, 1, 0);
  for (const b of boards) {
    if (b.tubes) b.group.remove(b.tubes);
    b.tubes = new THREE.Group();
    b.group.add(b.tubes);
    for (const [s, list, y] of [['x', layout.z_checks, 0.24], ['z', layout.x_checks, 0.30]]) {
      shot[s][b.dec].forEach((on, i) => {
        if (!on) return;
        const here = P(layout.data[i], y);
        const ends = list.filter((c) => c.support.includes(i)).map((c) => P(c.g, y));
        if (ends.length === 1) ends.push(here.clone().multiplyScalar(2).sub(ends[0]));
        const v = ends[1].clone().sub(ends[0]);
        const m = new THREE.Mesh(G.cyl, MAT.tube[s]);
        m.position.copy(ends[0]).addScaledVector(v, 0.5);
        m.quaternion.setFromUnitVectors(up, v.clone().normalize());
        m.userData.len = v.length();
        b.tubes.add(m);
      });
    }
  }
}

// --------------------------------------------------------------------------- animation
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const ease = (v) => { v = clamp01(v); return v * v * (3 - 2 * v); };
const lerp = (a, b, k) => a + (b - a) * k;

function apply({ dec, obj, tubes }) {
  const t = state.t;
  const e = [0, 1, 2, 3, 4].map((k) => ease(t - k));
  const scale = CELL / DOC.sqrt_pi, sp = DOC.sqrt_pi;
  const pulse = 0.75 + 0.25 * Math.sin(performance.now() / 180);
  layout.data.forEach((g, i) => {
    const raw = [shot.x.k[i] * sp + shot.x.res[i], shot.z.k[i] * sp + shot.z.res[i]];
    const res = [shot.x.res[i], shot.z.res[i]];
    const q = lerp(lerp(0, raw[0], e[0]), res[0], e[1]) * scale;
    const p = lerp(lerp(0, raw[1], e[0]), res[1], e[1]) * scale;
    obj.beads[i].position.set(g[0] - C + q, 0.09, g[1] - C + p);
    const both = ['x', 'z'].every((s) => (Math.abs(shot[s].k[i]) % 2) || shot[s][dec][i]);
    for (const s of ['x', 'z']) {
      const flip = Math.abs(shot[s].k[i]) % 2, corr = shot[s][dec][i];
      const left = flip ^ corr;                       // what is still wrong after the correction
      const size = lerp(flip * e[1], left, e[4]) * 0.16;
      const m = obj.flips[s][i];
      m.scale.setScalar(size);
      m.position.x = g[0] - C + (both ? (s === 'x' ? -0.13 : 0.13) : 0);
      const failed = shot[s]['fail_' + dec] && left;
      m.material.emissive.setHex(failed && e[4] > 0.5 ? COL.bad : COL[s]);
      m.material.emissiveIntensity = failed && e[4] > 0.5 ? 2.4 * pulse : (s === 'x' ? 1.5 : 1.9);
    }
    // Flip probability the analog decoder assigns to this mode; only clearly doubtful modes glow.
    const doubt = dec === 'analog' ? clamp01((2 * Math.max(shot.x.p[i], shot.z.p[i]) - 0.3) / 0.7) : 0;
    obj.tiles[i].material.emissiveIntensity = doubt * 0.85 * e[3] * (1 - 0.6 * e[4]);
  });
  for (const s of ['x', 'z']) {
    obj.checks[s].forEach((c, n) => {
      const on = shot[s].syn[n] * e[2] * (1 - e[4]);   // the correction clears every defect
      c.plate.material.emissiveIntensity = on * 2.2;
      c.plate.position.y = on * 0.05;
      c.plate.scale.y = 0.06 + on * 0.1;
      c.beam.scale.y = Math.max(0.001, on * 1.8);
      c.beam.position.y = on * 0.9;
      c.beam.material.opacity = on * 0.55;
    });
  }
  tubes.children.forEach((m) => {
    const k = e[3];
    m.scale.set(0.035, Math.max(0.001, m.userData.len * k), 0.035);
    m.visible = k > 0.001;
  });
}

// -------------------------------------------------------------------------------- UI
const pct = (v) => (v >= 0.1 ? (100 * v).toFixed(1) : v >= 0.01 ? (100 * v).toFixed(2) : (100 * v).toPrecision(2)) + ' %';
const count = (a) => a.reduce((n, v) => n + (Math.abs(v) % 2), 0);
const failed = (dec) => shot.x['fail_' + dec] || shot.z['fail_' + dec];

function renderShotPanel() {
  const rows = [
    ['X flips (q shifts)', count(shot.x.k)], ['Z flips (p shifts)', count(shot.z.k)],
    ['Z checks fired', count(shot.x.syn)], ['X checks fired', count(shot.z.syn)],
    ['Modes', layout.data.length], ['Seed', shot.seed],
  ];
  $('shot-kv').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

function renderOutcomes() {
  const shown = state.t >= 4.5;
  $('outcomes').innerHTML = ['hard', 'analog'].map((dec) => {
    const res = !shown ? '<b class="wait">after the verdict</b>' : failed(dec) ? '<b class="bad">Logical error</b>' : '<b class="ok">Recovered</b>';
    return `<div class="outcome ${decs().includes(dec) ? 'sel' : ''}"><small>${dec} decoder</small>${res}</div>`;
  }).join('');
  $('btn-analysis2').hidden = !shown;
  const v = $('verdict');
  const two = boards.length > 1;
  v.hidden = !shown || two;
  if (shown && !two) {
    const bad = failed(state.dec);
    const where = [shot.x['fail_' + state.dec] && 'X', shot.z['fail_' + state.dec] && 'Z'].filter(Boolean).join(' and ');
    v.className = 'verdict ' + (bad ? 'bad' : 'ok');
    v.textContent = bad ? `Logical ${where} error: the correction completed an error chain across the code` : 'Recovered: the logical qubit is intact';
  }
  for (const b of boards) {
    const where = [shot.x['fail_' + b.dec] && 'X', shot.z['fail_' + b.dec] && 'Z'].filter(Boolean).join(' and ');
    const res = !shown ? '' : where ? `<b class="bad">Logical ${where} error</b>` : '<b class="ok">Recovered</b>';
    b.tag.hidden = !two;
    b.tag.className = 'tag' + (shown ? (where ? ' bad' : ' ok') : '');
    b.tag.innerHTML = `<small>MWPM, ${b.dec}</small>${res}`;
  }
}

function renderStats() {
  const st = set.stats, max = Math.max(st.hard.hi, st.analog.hi, 1e-9);
  $('stat-note').textContent = `d = ${set.d}, σ = ${set.sigma.toFixed(2)} (${set.squeezing_db.toFixed(1)} dB). ${st.hard.trials.toLocaleString()} trials per decoder, 95% interval.`;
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
  $('caption').innerHTML = `<b>${i ? i + '. ' : ''}${title}</b><span>${text}</span>`;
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

function loadSet(resetShot = true) {
  set = DOC.sets.find((s) => s.d === state.d && s.sigma === state.sigma);
  if (resetShot) state.shot = 0;
  fillSelect($('sel-shot'), set.shots.map((s, i) => [i, s.live ? `Live shot · seed ${s.seed}${s.differs ? ' · decoders disagree' : ''}` : `Shot ${i + 1}${s.picked ? ' · decoders disagree' : ''}`]), state.shot);
  renderStats();
  renderLive();
  loadShot();
}

function loadShot() {
  shot = set.shots[state.shot];
  state.t = 0;
  state.playing = false;
  buildTubes();
  renderShotPanel();
  renderStep.ready = true;
  renderStep();
}

function setT(t) { state.t = Math.min(5, Math.max(0, t)); renderStep(); }

$('sel-d').onchange = (e) => { state.d = +e.target.value; layout = DOC.codes[state.d]; buildBoards(); loadSet(); };
$('sel-sigma').onchange = (e) => { state.sigma = +e.target.value; loadSet(); };
$('sel-dec').onchange = (e) => {
  const before = boards.length;
  state.dec = e.target.value;
  buildBoards(decs().length !== before);
  buildTubes(); renderStats(); renderStep();
};
$('sel-shot').onchange = (e) => { state.shot = +e.target.value; loadShot(); };
$('btn-play').onclick = () => { if (state.t >= 5) state.t = 0; state.playing = !state.playing; renderStep(); };
$('btn-restart').onclick = () => { state.playing = false; setT(0); };
$('btn-prev').onclick = () => { state.playing = false; setT(Math.ceil(state.t - 1e-9) - 1); };
$('btn-next').onclick = () => { state.playing = false; setT(Math.floor(state.t + 1e-9) + 1); };
$('btn-shot').onclick = () => {
  if (engine) return newLiveShot();
  state.shot = (state.shot + 1) % set.shots.length; $('sel-shot').value = state.shot; loadShot(); state.playing = true; renderStep();
};
$('scrub').oninput = (e) => { state.playing = false; setT(+e.target.value); };
[...$('steps').children].forEach((li, k) => { li.onclick = () => { state.playing = false; setT(k + 1); }; });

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
  boards.forEach(apply);
  composer.render();
  const stepName = STEPS[Math.min(5, Math.ceil(state.t - 1e-9))][0];
  reportBody.innerHTML = buildAnalysis({ DOC, set, shot, shotIndex: state.shot, snapshot: canvas.toDataURL('image/jpeg', 0.9), stepName });
  report.hidden = false;
  document.body.classList.add('reporting');
  report.scrollTop = 0;
  state.playing = false;
  renderStep();
  $('a-close').onclick = closeAnalysis;
  $('a-pdf').onclick = () => {
    // The browser's print dialog writes the PDF; the page title becomes the suggested file name.
    const title = document.title;
    document.title = `LiDMaS-analysis_d${set.d}_sigma${set.sigma.toFixed(2)}_shot${state.shot + 1}`;
    window.print();
    document.title = title;
  };
  $('a-close').focus();
}
function closeAnalysis() { report.hidden = true; document.body.classList.remove('reporting'); }
$('btn-analysis').onclick = openAnalysis;
$('btn-analysis2').onclick = openAnalysis;
report.onclick = (e) => { if (e.target === report) closeAnalysis(); };
addEventListener('keydown', (e) => { if (e.key === 'Escape' && !report.hidden) closeAnalysis(); });

// ------------------------------------------------------------- live engine (WebAssembly)
let engine = null, run = null;
const live = {};                                    // live trial results per "d|sigma"
const wilson = (k, n) => {
  const z = 1.959963984540054, p = k / n, den = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / den, hw = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / den;
  return [Math.max(0, c - hw), Math.min(1, c + hw)];
};
function renderLive() {
  const box = $('live');
  if (!engine) { box.innerHTML = `<p class="note">${engine === null ? 'Loading the engine…' : 'The in-browser engine could not be loaded; recorded shots still work.'}</p>`; return; }
  const r = live[set.d + '|' + set.sigma];
  let html = '';
  if (r) {
    const row = (dec) => {
      const k = r[dec], [lo, hi] = wilson(k, r.trials);
      return `<div class="stat sel"><div class="row"><span>MWPM, ${dec}</span><span class="val">${k ? pct(k / r.trials) : '< ' + pct(hi)}</span></div><div class="ci">${k ? pct(lo) + ' – ' + pct(hi) : 'no failures seen'} · ${k.toLocaleString()} failures</div></div>`;
    };
    html = `<p class="note">${r.trials.toLocaleString()} trials per decoder${r.done ? `, ${r.seconds.toFixed(1)} s` : ' so far…'} (seed ${r.seed})</p>${row('hard')}${row('analog')}`;
  } else {
    html = '<p class="note">Sample and decode fresh trials at this setting, here in the browser.</p>';
  }
  const busy = run && !run.done;
  box.innerHTML = html + `<div class="live-actions"><button id="btn-trials" ${busy ? 'disabled' : ''}>${busy ? 'Running…' : r ? 'Run again' : 'Run 20,480 live trials'}</button></div>`;
  $('btn-trials').onclick = startTrials;
}
function startTrials() {
  const seed = Math.floor(Math.random() * 1e9), key = set.d + '|' + set.sigma;
  const r = (live[key] = { hard: 0, analog: 0, trials: 0, seed, done: false, seconds: 0 });
  const mine = (run = { done: false }), d = set.d, sigma = set.sigma, t0 = performance.now();
  let block = 0;
  const step = () => {
    if (run !== mine) return;                       // superseded by a newer run
    const c = liveTrials(engine, d, sigma, seed, block++);
    r.hard += c.hard; r.analog += c.analog; r.trials += c.trials;
    r.seconds = (performance.now() - t0) / 1000;
    if (block >= 10) { r.done = mine.done = true; }
    if (set.d === d && set.sigma === sigma) renderLive();
    if (!mine.done) setTimeout(step, 0);
  };
  renderLive();
  setTimeout(step, 0);
}
function newLiveShot() {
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
  if (shot) boards.forEach(apply);
  controls.update();
  composer.render();
  placeTags();
  requestAnimationFrame(frame);
}

fetch('data/shots.json').then((r) => r.json()).then((doc) => {
  DOC = doc;
  const ds = Object.keys(doc.codes).map(Number);
  const sigmas = [...new Set(doc.sets.map((s) => s.sigma))];
  fillSelect($('sel-d'), ds.map((d) => [d, `Planar surface code, d = ${d}`]), state.d);
  fillSelect($('sel-sigma'), sigmas.map((s) => {
    const db = doc.sets.find((x) => x.sigma === s).squeezing_db;
    return [s, `σ = ${s.toFixed(2)}  (${db.toFixed(1)} dB)`];
  }), state.sigma);
  // Optional deep link: ?d=5&sigma=0.5&dec=hard&shot=7&t=4
  const q = new URLSearchParams(location.search);
  if (ds.includes(+q.get('d'))) state.d = +q.get('d');
  if (sigmas.includes(+q.get('sigma'))) state.sigma = +q.get('sigma');
  if (['hard', 'analog', 'both'].includes(q.get('dec'))) state.dec = q.get('dec');
  $('sel-d').value = state.d; $('sel-sigma').value = state.sigma; $('sel-dec').value = state.dec;
  layout = doc.codes[state.d];
  resize();
  buildBoards();
  state.shot = Math.min(+q.get('shot') || 0, doc.sets.find((s) => s.d === state.d && s.sigma === state.sigma).shots.length - 1);
  loadSet(false);
  if (q.has('t')) setT(+q.get('t'));
  resize();
  $('loading').remove();
  loadEngine().then((e) => {
    engine = e;
    $('btn-shot').textContent = 'New live shot';
    $('btn-shot').classList.add('live');
    $('engine-note').textContent = 'Live shots and live trials run in this browser on the LiDMaS+ C++ engine compiled to WebAssembly. Recorded shots and the recorded error rates come from the reference engine';
    renderLive();
    if (q.has('live')) { newLiveShot(); state.playing = false; setT(q.has('t') ? +q.get('t') : 5); startTrials(); }
  }).catch((err) => { engine = false; console.warn('engine', err); renderLive(); });
  if (q.has('analysis')) openAnalysis();
  window.__lidmas = { state, setT, openAnalysis, newLiveShot, startTrials };          // for scripted checks
  requestAnimationFrame(frame);
}).catch((err) => { $('loading').textContent = 'Could not load the recorded shots: ' + err.message; });
