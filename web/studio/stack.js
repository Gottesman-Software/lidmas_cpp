// The rounds view: one phenomenological shot drawn as a stack of measurement rounds, with the
// matching running through space and time. Read-only: everything shown comes from the engine
// (live.js: phenomShot), on the lattice of layout.js.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { theme } from './theme.js';
import { leftover } from './chains.js';

const BASE = { x: 0xff6a1a, z: 0x2f7dff, bad: 0xff3048 };
const UP = new THREE.Vector3(0, 1, 0);

export function createStack(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(theme().stack.bg);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 2000);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xcfdcff, 0x10141c, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-5, 14, 8);
  scene.add(sun);

  let root = null, layers = [], matchL = [], restL = [], hidden = [], events = [], state = null, drawn = null;
  const show = { x: true, z: true, errors: true, leftover: false };
  const slice = { on: false, at: 0 };                // show only the rounds next to `at`

  function dispose() {
    if (!root) return;
    root.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
    scene.remove(root);
    root = null;
  }

  // An instanced set of meshes; items are matrices.
  function inst(parent, geo, mat, mats, tag) {
    if (!mats.length) return null;
    const mesh = new THREE.InstancedMesh(geo, mat, mats.length);
    mats.forEach((m, i) => mesh.setMatrixAt(i, m));
    mesh.userData.tag = tag;
    parent.add(mesh);
    return mesh;
  }
  const at = (p, s = 1) => new THREE.Matrix4().compose(p, new THREE.Quaternion(), new THREE.Vector3(s, s, s));
  function rod(a, b, r) {
    const dir = b.clone().sub(a), len = dir.length();
    return new THREE.Matrix4().compose(a.clone().add(b).multiplyScalar(0.5), new THREE.Quaternion().setFromUnitVectors(UP, dir.normalize()), new THREE.Vector3(r, len, r));
  }

  function build(layout, shot) {
    dispose();
    drawn = { layout, shot };
    const COL = { ...BASE, ...theme().stack };
    scene.background.set(theme().stack.bg);
    root = new THREE.Group();
    scene.add(root);
    const N = 2 * layout.d - 1, C = (N - 1) / 2, L = shot.layers, H = Math.max(1, (1.15 * N) / Math.max(1, L - 1));   // the stack is about as tall as it is wide
    const P = (g, l, dy = 0) => new THREE.Vector3(g[0] - C, l * H + dy, g[1] - C);
    const checks = { x: layout.z_checks, z: layout.x_checks };
    const touch = { x: layout.data.map(() => []), z: layout.data.map(() => []) };
    for (const s of ['x', 'z']) checks[s].forEach((c) => c.support.forEach((q) => touch[s][q].push(c.g)));
    // the two ends of a data mode's edge: its two checks, or its check and a point off the board
    const ends = (s, q) => { const t = touch[s][q], g = layout.data[q]; return [t[0], t.length > 1 ? t[1] : [2 * g[0] - t[0][0], 2 * g[1] - t[0][1]]]; };

    const box = new THREE.BoxGeometry(1, 1, 1), ball = new THREE.SphereGeometry(1, 16, 12), cyl = new THREE.CylinderGeometry(1, 1, 1, 10), disc = new THREE.CylinderGeometry(1, 1, 0.06, 20);
    layers = [];
    hidden = [];
    events = [];
    for (let l = 0; l < L; l++) {
      const g = new THREE.Group();
      root.add(g);
      layers.push(g);
      const slab = new THREE.Mesh(new THREE.BoxGeometry(N + 1.2, 0.04, N + 1.2), new THREE.MeshBasicMaterial({ color: COL.slab, transparent: true, opacity: COL.slabOpacity, depthWrite: false }));
      slab.position.set(0, l * H - 0.06, 0);
      g.add(slab);
      for (const s of ['x', 'z']) {
        const S = shot[s];
        // quiet checks (small, dim) and detection events (bright)
        inst(g, box, new THREE.MeshBasicMaterial({ color: COL[s + 'Idle'] }), checks[s].filter((_, k) => !S.det[l][k]).map((c) => new THREE.Matrix4().compose(P(c.g, l), new THREE.Quaternion(), new THREE.Vector3(0.34, 0.05, 0.34))), s);
        const ev = inst(g, ball, new THREE.MeshBasicMaterial({ color: COL[s] }), checks[s].filter((_, k) => S.det[l][k]).map((c) => at(P(c.g, l), 0.3)), s);
        if (ev) events.push(ev);
        // what really happened (hidden from the decoder): data flips, and wrong outcomes
        const off = s === 'x' ? -0.2 : 0.2;
        const f = inst(g, disc, new THREE.MeshBasicMaterial({ color: COL[s], transparent: true, opacity: 0.55 }), layout.data.map((d, q) => (S.flip[l][q] ? at(P([d[0] + off, d[1]], l, 0.02), 0.22) : null)).filter(Boolean), s);
        if (f) hidden.push(f);
        if (l < shot.rounds) {
          const w = inst(g, cyl, new THREE.MeshBasicMaterial({ color: COL.meas, transparent: true, opacity: 0.5 }), checks[s].map((c, k) => (S.meas[l][k] ? rod(P(c.g, l), P(c.g, l + 1), 0.035) : null)).filter(Boolean), s);
          if (w) hidden.push(w);
        }
      }
    }
    // the matching, round by round: data edges inside a round, time edges up to the next round
    const matchRoot = new THREE.Group(), restRoot = new THREE.Group();
    root.add(matchRoot, restRoot);
    matchL = []; restL = [];
    const chains = {};
    for (let l = 0; l < L; l++) { matchL.push(new THREE.Group()); restL.push(new THREE.Group()); matchRoot.add(matchL[l]); restRoot.add(restL[l]); }
    for (const s of ['x', 'z']) {
      const S = shot[s], rest = (chains[s] = leftover(layout, shot, s));
      const path = new THREE.MeshStandardMaterial({ color: S.fail ? COL.bad : COL[s + 'Path'], emissive: S.fail ? COL.bad : COL[s + 'Path'], emissiveIntensity: 0.35, roughness: 0.5 });
      // what is left after the correction: harmless pieces faint, pieces that cross the code red
      const loop = new THREE.MeshBasicMaterial({ color: COL[s + 'Path'], transparent: true, opacity: 0.8 }), cross = new THREE.MeshStandardMaterial({ color: COL.bad, emissive: COL.bad, emissiveIntensity: 0.35, roughness: 0.5 });
      for (let l = 0; l < L; l++) {
        const mats = [], kept = [[], [], []];
        layout.data.forEach((_, q) => {
          if (!S.cdat[l][q] && !rest.dat[l][q]) return;
          const [a, b] = ends(s, q);
          if (S.cdat[l][q]) mats.push(rod(P(a, l), P(b, l), 0.085));
          if (rest.dat[l][q]) kept[rest.dat[l][q]].push(rod(P(a, l), P(b, l), rest.dat[l][q] === 2 ? 0.11 : 0.06));
        });
        if (l < shot.rounds) checks[s].forEach((c, k) => {
          if (S.cmeas[l][k]) mats.push(rod(P(c.g, l), P(c.g, l + 1), 0.085));
          if (rest.meas[l][k]) kept[rest.meas[l][k]].push(rod(P(c.g, l), P(c.g, l + 1), rest.meas[l][k] === 2 ? 0.11 : 0.06));
        });
        inst(matchL[l], cyl, path, mats, s);
        inst(restL[l], cyl, loop, kept[1], s);
        inst(restL[l], cyl, cross, kept[2], s);
      }
    }
    slice.at = Math.min(slice.at, L - 1);
    state = { H, N, L, shot, chains };
    const top = (L - 1) * H, reach = Math.max(N, top);
    controls.target.set(0, top / 2, 0);
    const k = 1.9 * Math.max(1, 0.75 / Math.max(0.3, canvas.clientWidth / Math.max(1, canvas.clientHeight)));   // further back in a narrow pane
    camera.position.set(reach * 1.05 * k, top / 2 + reach * 0.6 * k, reach * 1.55 * k);
    camera.far = reach * 30;
    camera.updateProjectionMatrix();
    controls.minDistance = reach * 0.4;
    controls.maxDistance = reach * 12;
    controls.update();
  }

  // t runs 0 .. layers (rounds appear one by one), then to layers + 1 (the matching), then verdict.
  function render(t) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w && h && (canvas.width !== Math.round(w * renderer.getPixelRatio()) || canvas.height !== Math.round(h * renderer.getPixelRatio()))) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    if (!state || !w || !h) return;
    const decoded = slice.on || t >= state.L;
    layers.forEach((g, l) => {
      g.visible = slice.on ? Math.abs(l - slice.at) <= 1 : t > l - 0.001;
      matchL[l].visible = g.visible && decoded && !show.leftover;
      restL[l].visible = g.visible && decoded && show.leftover;
    });
    root.traverse((o) => { if (o.userData.tag) o.visible = show[o.userData.tag] && (!hidden.includes(o) || (show.errors && !show.leftover)) && !(show.leftover && events.includes(o)); });
    controls.update();
    renderer.render(scene, camera);
  }

  return {
    build, render,
    // redraw in the colours of the current theme, keeping the camera where the reader left it
    retheme() { if (!drawn) { scene.background.set(theme().stack.bg); return; } const p = camera.position.clone(), q = controls.target.clone(); build(drawn.layout, drawn.shot); camera.position.copy(p); controls.target.copy(q); controls.update(); },
    setShow(k, v) { show[k] = v; },
    setSlice(on, at) { slice.on = on; if (at !== undefined) slice.at = at; },
    chains: () => (state ? state.chains : null),
    zoom(f) { const o = camera.position.clone().sub(controls.target); o.setLength(Math.min(controls.maxDistance, Math.max(controls.minDistance, o.length() / f))); camera.position.copy(controls.target).add(o); },
    snapshot(t) { render(t); return canvas.toDataURL('image/jpeg', 0.9); },
  };
}
