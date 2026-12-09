"""Build the surface-GKP scene in Blender from a shot exported by export_shot.py.

Inside Blender:      blender --python ui/blender/build_scene.py -- shot.json
Headless (bpy):      python ui/blender/build_scene.py shot.json --render out.png --blend out.blend

What is drawn
  data modes     square glass tile = one GKP unit cell (side sqrt(pi)); the white bead is the
                 residual displacement (q, p) left after GKP rounding
  X / Z flips    orange / blue sphere above a data mode whose shift crossed the cell boundary
  checks         small plates: Z checks (plaquettes) warm, X checks (stars) cool
  defects        a check that fired: bright plate with a light column
  correction     glowing tubes: the decoder's matching, orange for the X sector, blue for Z
  inset          Wigner function of a finite-energy GKP |0> state as a height field
"""
import json
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
shot_path = next((a for a in argv if a.endswith(".json")), "shot.json")
render_path = argv[argv.index("--render") + 1] if "--render" in argv else None
blend_path = argv[argv.index("--blend") + 1] if "--blend" in argv else None
samples = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else 96

with open(shot_path) as fh:
    S = json.load(fh)
D = S["d"]
SQRT_PI = S["sqrt_pi"]
N = 2 * D - 1                    # sites per side
C = (N - 1) / 2.0                # centre of the lattice in grid units

ORANGE = (1.0, 0.33, 0.05)       # X sector: X flips, Z-check defects
BLUE = (0.08, 0.38, 1.0)         # Z sector: Z flips, X-check defects

# ----------------------------------------------------------------------------- helpers
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
coll = scene.collection


def material(name, color, rough=0.4, metal=0.0, emit=0.0, emit_color=None, alpha=1.0, transmission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Transmission Weight"].default_value = transmission
    if emit > 0:
        b.inputs["Emission Color"].default_value = (*(emit_color or color), 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


def smooth(obj):
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))


def box(name, loc, size, mat, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 4
        smooth(o)
    o.data.materials.append(mat)
    return o


def sphere(name, loc, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=32, ring_count=16)
    o = bpy.context.object
    o.name = name
    smooth(o)
    o.data.materials.append(mat)
    return o


def cylinder(name, loc, r, h, mat, verts=32):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=loc, vertices=verts)
    o = bpy.context.object
    o.name = name
    smooth(o)
    o.data.materials.append(mat)
    return o


def tube(name, a, b, r, mat):
    a, b = Vector(a), Vector(b)
    v = b - a
    o = cylinder(name, (a + b) / 2, r, v.length, mat, verts=16)
    o.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    return o


def pos(gx, gy, z=0.0):
    return (gx - C, gy - C, z)


# --------------------------------------------------------------------------- materials
M = {
    "slab": material("slab", (0.012, 0.014, 0.02), rough=0.35, metal=0.6),
    "cell": material("gkp_cell", (0.10, 0.12, 0.16), rough=0.15, metal=0.2),
    "cell_line": material("cell_line", (0.3, 0.34, 0.42), rough=0.4, emit=0.25),
    "bead": material("bead", (1, 1, 1), emit=3.0),
    "zc": material("z_check", (0.20, 0.09, 0.04), rough=0.5),
    "xc": material("x_check", (0.04, 0.09, 0.22), rough=0.5),
    "zc_on": material("z_defect", ORANGE, emit=3.5),
    "xc_on": material("x_defect", BLUE, emit=4.5),
    "zc_beam": material("z_beam", ORANGE, emit=1.6, alpha=0.5),
    "xc_beam": material("x_beam", BLUE, emit=2.0, alpha=0.5),
    "flip_x": material("flip_x", ORANGE, rough=0.25, emit=1.8),
    "flip_z": material("flip_z", BLUE, rough=0.25, emit=2.4),
    "corr_x": material("corr_x", (1.0, 0.45, 0.12), emit=3.0),
    "corr_z": material("corr_z", (0.15, 0.45, 1.0), emit=3.8),
    "text": material("text", (0.85, 0.88, 0.95), emit=1.2),
}

# -------------------------------------------------------------------------------- slab
box("slab", (0, 0, -0.16), (N + 1.3, N + 1.3, 0.22), M["slab"], bevel=0.08)

# -------------------------------------------------------------------------- data modes
CELL = 0.74                       # tile side = sqrt(pi) in phase space
scale = CELL / SQRT_PI
by_index = {}
for q in S["data"]:
    x, y, _ = pos(q["gx"], q["gy"])
    by_index[q["i"]] = q
    box(f"cell_{q['i']}", (x, y, 0.0), (CELL, CELL, 0.10), M["cell"], bevel=0.03)
    box(f"cell_q_{q['i']}", (x, y, 0.052), (CELL * 0.9, 0.012, 0.004), M["cell_line"])
    box(f"cell_p_{q['i']}", (x, y, 0.052), (0.012, CELL * 0.9, 0.004), M["cell_line"])
    sphere(f"bead_{q['i']}", (x + q["res_q"] * scale, y + q["res_p"] * scale, 0.085), 0.05, M["bead"])
    fx, fz = q["flip_x"], q["flip_z"]
    if fx and fz:
        sphere(f"flipx_{q['i']}", (x - 0.1, y, 0.42), 0.15, M["flip_x"])
        sphere(f"flipz_{q['i']}", (x + 0.1, y, 0.42), 0.15, M["flip_z"])
    elif fx or fz:
        sphere(f"flip_{q['i']}", (x, y, 0.42), 0.17, M["flip_x" if fx else "flip_z"])

# ------------------------------------------------------------------------------ checks
for kind, checks in (("z", S["z_checks"]), ("x", S["x_checks"])):
    for n, c in enumerate(checks):
        x, y, _ = pos(c["gx"], c["gy"])
        if c["defect"]:
            box(f"{kind}check_{n}", (x, y, 0.04), (0.5, 0.5, 0.16), M[kind + "c_on"], bevel=0.04)
            cylinder(f"{kind}beam_{n}", (x, y, 1.0), 0.045, 1.8, M[kind + "c_beam"])
        else:
            box(f"{kind}check_{n}", (x, y, -0.01), (0.5, 0.5, 0.06), M[kind + "c"], bevel=0.02)

# -------------------------------------------------------------- correction (matching)
# A correction on a data mode joins the two checks of the detecting type that share it;
# on the rough/smooth boundary there is only one, and the chain runs off the edge.
for kind, checks, key, z in (("x", S["z_checks"], "corr_x", 0.24), ("z", S["x_checks"], "corr_z", 0.30)):
    for q in S["data"]:
        if not q[key]:
            continue
        here = Vector(pos(q["gx"], q["gy"], z))
        ends = [Vector(pos(c["gx"], c["gy"], z)) for c in checks if q["i"] in c["support"]]
        if len(ends) == 1:
            ends.append(here + (here - ends[0]))
        tube(f"{key}_{q['i']}", ends[0], ends[1], 0.035, M[key])

# ------------------------------------------------------------ GKP Wigner-function inset
def wigner_panel(center, size=4.6, n=180, delta=0.32, height=0.9):
    import numpy as np
    L = 3.4
    q = np.linspace(-L, L, n)
    Q, P = np.meshgrid(q, q)
    W = np.zeros_like(Q)
    for a in range(-4, 5):
        for b in range(-8, 9):
            q0, p0 = a * SQRT_PI, b * SQRT_PI / 2
            env = math.exp(-0.5 * delta ** 2 * (q0 ** 2 + p0 ** 2))
            if env < 1e-3:
                continue
            sign = -1.0 if (a * b) % 2 else 1.0
            W += sign * env * np.exp(-((Q - q0) ** 2 + (P - p0) ** 2) / (2 * (delta * 0.75) ** 2))
    W /= np.abs(W).max()
    verts = [(center[0] + (Q[i, j] / L) * size / 2, center[1] + (P[i, j] / L) * size / 2,
              center[2] + W[i, j] * height) for i in range(n) for j in range(n)]
    faces = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j)
             for i in range(n - 1) for j in range(n - 1)]
    mesh = bpy.data.meshes.new("gkp_wigner")
    mesh.from_pydata(verts, [], faces)
    col = mesh.color_attributes.new("W", "FLOAT_COLOR", "POINT")
    flat = W.ravel()
    for k, w in enumerate(flat):
        base = ORANGE if w > 0 else BLUE
        t = min(1.0, abs(w)) ** 0.6
        col.data[k].color = (0.02 + base[0] * t, 0.02 + base[1] * t, 0.03 + base[2] * t, 1)
    o = bpy.data.objects.new("gkp_wigner", mesh)
    coll.objects.link(o)
    smooth(o)
    m = bpy.data.materials.new("wigner")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "W"
    nt.links.new(attr.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(attr.outputs["Color"], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = 0.55
    b.inputs["Roughness"].default_value = 0.3
    o.data.materials.append(m)
    box("wigner_base", (center[0], center[1], center[2] - 0.62), (size + 0.4, size + 0.4, 0.22), M["slab"], bevel=0.08)
    return o


WX = C + 5.2
wigner_panel((WX, 0.4, 0.55))


def label(text, loc, size=0.32, rot=(0, 0, 0)):
    cu = bpy.data.curves.new(text, "FONT")
    cu.body = text
    cu.size = size
    cu.align_x = "CENTER"
    o = bpy.data.objects.new("label_" + text[:12], cu)
    o.location = loc
    o.rotation_euler = rot
    coll.objects.link(o)
    o.data.materials.append(M["text"])
    return o


front = -(C + 1.35)
label(f"Surface code  d = {D}   |   GKP shift noise  sigma = {S['sigma']}   |   seed {S['seed']}",
      (0, front, -0.04), 0.3)
label("GKP |0>  Wigner function", (WX, 0.4 - 3.05, -0.04), 0.3)

# ----------------------------------------------------------------- camera, light, world
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 42
cam = bpy.data.objects.new("cam", cam_data)
coll.objects.link(cam)
target = Vector((2.9, -0.3, 0.0))
cam.location = (2.9 - 7.5, -20.5, 15.0)
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam


def area(name, loc, energy, size, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    o = bpy.data.objects.new(name, ld)
    o.location = loc
    o.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    coll.objects.link(o)


area("key", (-6, -9, 12), 1800, 9)
area("rim", (12, 9, 7), 1500, 7, (0.6, 0.75, 1.0))
area("fill", (9, -11, 5), 500, 8, (1.0, 0.85, 0.7))

world = bpy.data.worlds.new("world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.005, 0.008, 1)
scene.world = world

# ground to catch light
box("floor", (2.3, 0, -0.5), (80, 80, 0.1), material("floor", (0.01, 0.011, 0.014), rough=0.6))

scene.render.engine = "CYCLES"
scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass

if blend_path:
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
if render_path:
    scene.render.filepath = render_path
    bpy.ops.render.render(write_still=True)
    print("rendered", render_path)
