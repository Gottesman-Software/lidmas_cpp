// The rounds view: one phenomenological shot drawn as a stack of measurement rounds, with the
// matching running through space and time. Read-only: everything shown comes from the engine
// (live.js: phenomShot), on the lattice of layout.js.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { theme } from './theme.js';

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

  let root = null, layers = [], match = null, hidden = [], state = null, drawn = null;
  const show = { x: true, z: true, errors: true };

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
        inst(g, ball, new THREE.MeshBasicMaterial({ color: COL[s] }), checks[s].filter((_, k) => S.det[l][k]).map((c) => at(P(c.g, l), 0.3)), s);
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
    // the matching: data edges inside a round, time edges between rounds
    match = new THREE.Group();
    root.add(match);
    for (const s of ['x', 'z']) {
      const S = shot[s], mats = [];
      for (let l = 0; l < L; l++) {
        layout.data.forEach((_, q) => { if (S.cdat[l][q]) { const [a, b] = ends(s, q); mats.push(rod(P(a, l), P(b, l), 0.085)); } });
        if (l < shot.rounds) checks[s].forEach((c, k) => { if (S.cmeas[l][k]) mats.push(rod(P(c.g, l), P(c.g, l + 1), 0.085)); });
      }
      inst(match, cyl, new THREE.MeshStandardMaterial({ color: S.fail ? COL.bad : COL[s + 'Path'], emissive: S.fail ? COL.bad : COL[s + 'Path'], emissiveIntensity: 0.35, roughness: 0.5 }), mats, s);
    }
    state = { H, N, L, shot };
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
    layers.forEach((g, l) => { g.visible = t > l - 0.001; });
    match.visible = t >= state.L;
    root.traverse((o) => { if (o.userData.tag) o.visible = show[o.userData.tag] && (!hidden.includes(o) || show.errors); });
    controls.update();
    renderer.render(scene, camera);
  }

  return {
    build, render,
    // redraw in the colours of the current theme, keeping the camera where the reader left it
    retheme() { if (!drawn) { scene.background.set(theme().stack.bg); return; } const p = camera.position.clone(), q = controls.target.clone(); build(drawn.layout, drawn.shot); camera.position.copy(p); controls.target.copy(q); controls.update(); },
    setShow(k, v) { show[k] = v; },
    zoom(f) { const o = camera.position.clone().sub(controls.target); o.setLength(Math.min(controls.maxDistance, Math.max(controls.minDistance, o.length() / f))); camera.position.copy(controls.target).add(o); },
    snapshot(t) { render(t); return canvas.toDataURL('image/jpeg', 0.9); },
  };
}
