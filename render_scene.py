#!/usr/bin/env python3
"""
Turn the simulator's logs into a photorealistic (path-traced) 3D video.

Every run re-reads the files in the log folder, so re-running the simulation
and then this script always gives a video of the newest flight:

    UAV<N>.txt     t x y az    (any number of UAVs)
    SimCmds.txt    t uav x y dir through    -> targets on the ground
    SimParams.ini  Z0 -> flight altitude (the logs hold no altitude)

Setup (Python 3.13):   pip install -r requirements-render.txt
Usage:
    python render_scene.py                    full video -> uav_scene.mp4
    python render_scene.py --still 4.2        one PNG at simulation time 4.2 s
    python render_scene.py --quality draft    quick, noisy preview
    python render_scene.py --help             everything else

What is invented for the picture, because the logs do not contain it:
  * UAVs are stacked --separation metres apart (they all start at one point).
  * Bank angle comes from the logged turn rate, limited to 62 degrees.
  * Terrain, base and target vehicles are scenery. Target POSITIONS are real.
"""
import argparse
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

G = 9.81
UAV_COLORS = [(124, 255, 155), (255, 184, 77), (111, 216, 255), (255, 128, 160),
              (214, 160, 255), (255, 240, 120)]


# ═════════════════════════════ 1. LOG FILES ═════════════════════════════

def read_rows(path, ncols):
    """Whitespace separated rows; skips comments and half-written lines."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < ncols or parts[0].startswith("#"):
            continue
        rows.append(parts)
    return rows


def smooth(a, sigma):
    """Gaussian smoothing along axis 0; sigma in samples, ends are extended."""
    if sigma < 0.3:
        return a.copy()
    r = int(sigma * 3) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    flat = a.reshape(len(a), -1)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = np.convolve(np.pad(flat[:, c], r, mode="edge"), k, "valid")
    return out.reshape(a.shape)


class Mission:
    """Everything known about the flight, resampled onto one 100 Hz clock."""
    DT = 0.01

    def __init__(self, folder, altitude=None, separation=6.0):
        folder = Path(folder)
        self.params = {}
        ini = folder / "SimParams.ini"
        if ini.exists():
            for line in ini.read_text().splitlines():
                m = re.match(r"\s*(\w+)\s*=\s*([-+.\deE]+)", line)
                if m:
                    self.params[m[1]] = float(m[2])
        self.altitude = altitude if altitude is not None else self.params.get("Z0", 200.0)

        logs = sorted((int(m[1]), p) for p in folder.glob("UAV*.txt")
                      if (m := re.fullmatch(r"UAV(\d+)\.txt", p.name)))
        raw = []
        for uid, p in logs:
            try:
                a = np.array([[float(v) for v in r[:4]] for r in read_rows(p, 4)])
            except ValueError as e:
                sys.exit(f"{p}: not a UAV log ({e})")
            if len(a) >= 2:
                raw.append((uid, a))
                print(f"  {p.name}: {len(a)} points, {a[0, 0]:g}-{a[-1, 0]:g} s")
            else:
                print(f"  {p.name}: empty, skipped")
        if not raw:
            sys.exit(f"No usable UAV<N>.txt logs in {folder.resolve()}")

        self.ids = [uid for uid, _ in raw]
        self.t0 = min(a[0, 0] for _, a in raw)
        self.t1 = max(a[-1, 0] for _, a in raw)
        self.t = np.arange(self.t0, self.t1 + self.DT / 2, self.DT)
        self.pos, self.az, self.bank, self.speed = [], [], [], []
        for k, (_, a) in enumerate(raw):
            xy = np.column_stack([np.interp(self.t, a[:, 0], a[:, c]) for c in (1, 2)])
            az = np.interp(self.t, a[:, 0], np.unwrap(a[:, 3]))
            xy, az = smooth(xy, 2), smooth(az, 5)          # logs are rounded to 0.01
            z = np.full(len(self.t), self.altitude + (len(raw) - 1 - k) * separation)
            v = np.linalg.norm(np.gradient(xy, self.DT, axis=0), axis=1)
            bank = np.arctan(v * np.gradient(az, self.DT) / G)
            bank = np.clip(bank, -math.radians(62), math.radians(62))
            self.pos.append(np.column_stack([xy, z]))
            self.az.append(az)
            self.bank.append(smooth(bank, 14))
            self.speed.append(v)

        self.cmds = []
        cmds = folder / "SimCmds.txt"
        if cmds.exists():
            for r in read_rows(cmds, 4):
                try:
                    c = dict(t=float(r[0]), uav=int(r[1]), x=float(r[2]), y=float(r[3]))
                except ValueError:
                    continue
                if c["uav"] in self.ids:
                    self.cmds.append(c)
        self.cmds.sort(key=lambda c: (c["t"], c["uav"]))
        # Commands that share a coordinate are one target on the ground.
        self.targets = []
        for c in self.cmds:
            for k, p in enumerate(self.targets):
                if math.hypot(p[0] - c["x"], p[1] - c["y"]) < 0.05:
                    c["tgt"] = k
                    break
            else:
                c["tgt"] = len(self.targets)
                self.targets.append((c["x"], c["y"]))
        print(f"  SimCmds.txt: {len(self.cmds)} commands, {len(self.targets)} targets")

        pts = np.vstack([p[::20, :2] for p in self.pos] + [np.array(self.targets).reshape(-1, 2)])
        self.center = (pts.min(0) + pts.max(0)) / 2
        self.radius = max(30.0, float(np.linalg.norm(pts - self.center, axis=1).max()))

    def index(self, t):
        return int(np.clip(round((t - self.t0) / self.DT), 0, len(self.t) - 1))

    def at(self, arr, t):
        f = np.clip((t - self.t0) / self.DT, 0, len(self.t) - 1)
        i = min(int(f), len(self.t) - 2)
        return arr[i] + (arr[i + 1] - arr[i]) * (f - i)

    def active_command(self, uid, t):
        cur = None
        for c in self.cmds:
            if c["uav"] == uid and c["t"] <= t:
                cur = c
        return cur


# ═════════════════════════════ 2. NOISE / TERRAIN ═══════════════════════

def perlin(x, y, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(256)
    ang = rng.uniform(0, 2 * np.pi, 256)
    gx, gy = np.cos(ang), np.sin(ang)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    xf, yf = x - xi, y - yi
    u, v = (f * f * f * (f * (f * 6 - 15) + 10) for f in (xf, yf))

    def corner(ox, oy):
        h = perm[(perm[(xi + ox) & 255] + yi + oy) & 255]
        return gx[h] * (xf - ox) + gy[h] * (yf - oy)
    a = corner(0, 0) * (1 - u) + corner(1, 0) * u
    b = corner(0, 1) * (1 - u) + corner(1, 1) * u
    return (a * (1 - v) + b * v) * 1.5


def fbm(x, y, octaves=5, seed=0, ridged=False):
    out, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        n = perlin(x * 2 ** o + 17.3 * o, y * 2 ** o - 9.1 * o, seed + o)
        out = out + amp * ((1 - 2 * np.abs(n)) if ridged else n)
        tot += amp
        amp *= 0.5
    return out / tot


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ═════════════════════════════ 3. BLENDER SCENE ═════════════════════════

class MeshBuilder:
    """Collects simple solids, then turns them into one Blender object."""

    def __init__(self):
        self.v, self.f, self.m, self.s = [], [], [], []

    def add(self, verts, faces, mat, smooth_shade=False, M=None):
        n = len(self.v)
        verts = np.asarray(verts, float)
        if M is not None:
            verts = verts @ M[:3, :3].T + M[:3, 3]
        self.v.extend(map(tuple, verts))
        self.f.extend(tuple(i + n for i in f) for f in faces)
        self.m.extend([mat] * len(faces))
        self.s.extend([smooth_shade] * len(faces))

    def hexa(self, c, bottom, top, h, mat, shift=(0, 0), M=None):
        """Tapered box standing on point c; bottom/top are (length, width)."""
        x, y, z = c
        bl, bw, tl, tw = bottom[0] / 2, bottom[1] / 2, top[0] / 2, top[1] / 2
        sx, sy = shift
        v = [(x - bl, y - bw, z), (x + bl, y - bw, z), (x + bl, y + bw, z), (x - bl, y + bw, z),
             (x + sx - tl, y + sy - tw, z + h), (x + sx + tl, y + sy - tw, z + h),
             (x + sx + tl, y + sy + tw, z + h), (x + sx - tl, y + sy + tw, z + h)]
        self.add(v, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                     (2, 3, 7, 6), (3, 0, 4, 7)], mat, M=M)

    def box(self, c, size, mat, M=None):
        self.hexa((c[0], c[1], c[2] - size[2] / 2), size[:2], size[:2], size[2], mat, M=M)

    def cyl(self, a, b, r0, mat, r1=None, seg=20, M=None):
        """Cylinder / cone from point a to point b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        r1 = r0 if r1 is None else r1
        d = (b - a) / np.linalg.norm(b - a)
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * w
        v = np.vstack([a + ring * r0, b + ring * r1])
        side = [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)]
        self.add(v, side, mat, True, M)
        self.add(v, [tuple(range(seg))[::-1], tuple(range(seg, 2 * seg))], mat, False, M)

    def loft(self, rings, mat, smooth_shade=True, M=None):
        """Skin a list of equally sized vertex rings, capped at both ends."""
        n = len(rings[0])
        f = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i)
             for k in range(len(rings) - 1) for i in range(n)]
        v = np.vstack(rings)
        self.add(v, f, mat, smooth_shade, M)
        last = (len(rings) - 1) * n
        self.add(v, [tuple(range(n))[::-1], tuple(range(last, last + n))], mat, False, M)

    def ball(self, c, r, mat, seg=24, rings=14, M=None):
        c, r = np.asarray(c, float), np.broadcast_to(np.asarray(r, float), 3)
        ph = np.linspace(0.02, np.pi - 0.02, rings)
        th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        self.loft([c + r * np.column_stack([np.sin(p) * np.cos(th), np.sin(p) * np.sin(th),
                                            np.full(seg, -np.cos(p))]) for p in ph], mat, M=M)

    def build(self, name, materials, bevel=0.0):
        import bpy
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in materials:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        me.polygons.foreach_set("use_smooth", self.s)
        me.update()
        # Consistent outward normals whatever order the rings were made in.
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        if bevel:
            b = ob.modifiers.new("bevel", "BEVEL")
            b.width, b.segments, b.limit_method = bevel, 2, "ANGLE"
            b.angle_limit = math.radians(40)
        return ob


def xform(loc=(0, 0, 0), yaw=0.0, pitch=0.0, roll=0.0):
    cy, sy, cp, sp, cr, sr = (f(a) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    R = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
         @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
         @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, loc
    return M


class Scene:
    SUN_AZ, SUN_EL = math.radians(215), math.radians(27)
    HAZE = (0.50, 0.58, 0.70)

    def __init__(self, mission, args):
        import bpy
        self.bpy, self.ms, self.args = bpy, mission, args
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
        self.sc = bpy.context.scene
        self.rng = np.random.default_rng(11)
        self.cx, self.cy = mission.center
        self.R = mission.radius
        self._materials()
        self._sky()
        self.keepout = [(x, y, 7.0) for x, y in mission.targets]
        self._layout()
        self._ground()
        self._targets()
        self._base()
        self._scatter()
        self.uavs = [self._uav(k) for k in range(len(mission.ids))]
        self._render_settings()

    # ---------- materials
    def _haze_group(self):
        """Aerial perspective: fades every surface to the horizon colour."""
        g = self.bpy.data.node_groups.new("Haze", "ShaderNodeTree")
        g.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
        g.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
        N, L = g.nodes.new, g.links.new
        i, o = N("NodeGroupInput"), N("NodeGroupOutput")
        cam, lp, em, mix = (N("ShaderNodeCameraData"), N("ShaderNodeLightPath"),
                            N("ShaderNodeEmission"), N("ShaderNodeMixShader"))
        em.inputs[0].default_value = (*self.HAZE, 1)
        em.inputs[1].default_value = 0.42
        ex, sub, mul, div = (N("ShaderNodeMath") for _ in range(4))
        div.operation, ex.operation, sub.operation, mul.operation = (
            "DIVIDE", "EXPONENT", "SUBTRACT", "MULTIPLY")
        div.inputs[1].default_value = -9500
        sub.inputs[0].default_value = 1
        L(cam.outputs["View Distance"], div.inputs[0])
        L(div.outputs[0], ex.inputs[0])
        L(ex.outputs[0], sub.inputs[1])
        L(sub.outputs[0], mul.inputs[0])
        L(lp.outputs["Is Camera Ray"], mul.inputs[1])
        L(mul.outputs[0], mix.inputs[0])
        L(i.outputs[0], mix.inputs[1])
        L(em.outputs[0], mix.inputs[2])
        L(mix.outputs[0], o.inputs[0])
        return g

    def _new_mat(self, name):
        m = self.bpy.data.materials.new(name)
        m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        b = t.nodes.new("ShaderNodeBsdfPrincipled")
        h = t.nodes.new("ShaderNodeGroup")
        h.node_tree = self.haze
        o = t.nodes.new("ShaderNodeOutputMaterial")
        t.links.new(b.outputs[0], h.inputs[0])
        t.links.new(h.outputs[0], o.inputs[0])
        return m, t, b

    def paint(self, name, color, rough=0.6, metal=0.0, wear=0.35, scale=2.0,
              dust=(0.36, 0.27, 0.18), dusty=0.0, camo=None):
        """Painted / weathered surface with noise-driven dirt."""
        m, t, b = self._new_mat(name)
        N, L = t.nodes.new, t.links.new
        tc, n = N("ShaderNodeTexCoord"), N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = 6
        n.inputs["Roughness"].default_value = 0.65
        L(tc.outputs["Object"], n.inputs["Vector"])
        r = N("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.35, 0.7
        dark = tuple(c * (1 - wear) for c in color)
        r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*dark, 1), (*color, 1)
        L(n.outputs[0], r.inputs[0])
        col = r.outputs[0]
        if camo:
            n2, st, mx = N("ShaderNodeTexNoise"), N("ShaderNodeMath"), N("ShaderNodeMix")
            n2.inputs["Scale"].default_value = 0.55
            n2.inputs["Detail"].default_value = 1
            L(tc.outputs["Object"], n2.inputs["Vector"])
            st.operation = "GREATER_THAN"
            st.inputs[1].default_value = 0.52
            L(n2.outputs[0], st.inputs[0])
            mx.data_type = "RGBA"
            mx.inputs[7].default_value = (*camo, 1)
            L(st.outputs[0], mx.inputs[0])
            L(col, mx.inputs[6])
            col = mx.outputs[2]
        if dusty:
            geo, sep, mp, mx = (N("ShaderNodeNewGeometry"), N("ShaderNodeSeparateXYZ"),
                                N("ShaderNodeMath"), N("ShaderNodeMix"))
            L(geo.outputs["Normal"], sep.inputs[0])
            mp.operation = "MULTIPLY_ADD"
            mp.use_clamp = True
            mp.inputs[1].default_value, mp.inputs[2].default_value = dusty * 0.7, dusty * 0.3
            L(sep.outputs[2], mp.inputs[0])
            mx.data_type = "RGBA"
            mx.inputs[7].default_value = (*dust, 1)
            L(mp.outputs[0], mx.inputs[0])
            L(col, mx.inputs[6])
            col = mx.outputs[2]
        L(col, b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        return m

    def glow(self, name, color, strength):
        m, t, b = self._new_mat(name)
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = strength
        return m

    def _materials(self):
        self.haze = self._haze_group()
        p = self.paint
        self.M = dict(
            grey=p("uav grey", (0.20, 0.20, 0.195), 0.42, wear=0.14, scale=3),
            dgrey=p("uav dark", (0.10, 0.11, 0.12), 0.5, wear=0.25),
            black=p("rubber", (0.018, 0.018, 0.02), 0.75),
            metal=p("metal", (0.35, 0.34, 0.33), 0.35, 0.9, scale=6),
            olive=p("olive", (0.105, 0.115, 0.055), 0.6, dusty=0.4, camo=(0.055, 0.045, 0.03)),
            tan=p("tan", (0.33, 0.25, 0.15), 0.65, dusty=0.3, camo=(0.12, 0.12, 0.065)),
            canvas=p("canvas", (0.17, 0.165, 0.10), 0.95, scale=1.2, dusty=0.25),
            hesco=p("hesco", (0.36, 0.28, 0.19), 0.95, scale=4),
            wall=p("adobe", (0.47, 0.38, 0.27), 0.95, scale=0.8, wear=0.25),
            concrete=p("concrete", (0.40, 0.38, 0.35), 0.9, scale=1.5, dusty=0.25),
            rust=p("container a", (0.23, 0.07, 0.04), 0.7, scale=1.5, dusty=0.3),
            blue=p("container b", (0.05, 0.11, 0.15), 0.7, scale=1.5, dusty=0.3),
            rock=p("rock", (0.30, 0.23, 0.16), 0.95, scale=3),
            bush=p("bush", (0.115, 0.115, 0.05), 1.0, scale=5, wear=0.6),
            red=self.glow("nav red", (1, 0.02, 0.01), 25),
            green=self.glow("nav green", (0.02, 1, 0.12), 25),
        )
        m, t, b = self._new_mat("lens")
        b.inputs["Base Color"].default_value = (0.02, 0.025, 0.05, 1)
        b.inputs["Roughness"].default_value = 0.04
        self.M["glass"] = m
        m, t, b = self._new_mat("prop disc")
        b.inputs["Base Color"].default_value = (0.03, 0.03, 0.03, 1)
        b.inputs["Alpha"].default_value = 0.13
        self.M["disc"] = m

    # ---------- light
    def _sky(self):
        w = self.bpy.data.worlds.new("sky")
        self.sc.world = w
        w.use_nodes = True
        t = w.node_tree
        t.nodes.clear()
        N, L = t.nodes.new, t.links.new
        sky, bg, out = N("ShaderNodeTexSky"), N("ShaderNodeBackground"), N("ShaderNodeOutputWorld")
        sky.sky_type = "MULTIPLE_SCATTERING"
        sky.sun_disc = False
        sky.sun_elevation = self.SUN_EL
        sky.sun_rotation = math.pi / 2 - self.SUN_AZ
        sky.altitude, sky.air_density, sky.aerosol_density = 600, 1.0, 1.6
        # Thin cirrus: noise on the view direction projected to a flat layer.
        tc, sep, mz = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath")
        mz.operation = "MAXIMUM"
        mz.inputs[1].default_value = 0.04
        dv, no, rp, fd, mu, mx = (N("ShaderNodeVectorMath"), N("ShaderNodeTexNoise"),
                                  N("ShaderNodeValToRGB"), N("ShaderNodeMapRange"),
                                  N("ShaderNodeMath"), N("ShaderNodeMix"))
        L(tc.outputs["Generated"], sep.inputs[0])
        L(sep.outputs[2], mz.inputs[0])
        cmb = N("ShaderNodeCombineXYZ")
        for i in range(3):
            L(mz.outputs[0], cmb.inputs[i])
        dv.operation = "DIVIDE"
        L(tc.outputs["Generated"], dv.inputs[0])
        L(cmb.outputs[0], dv.inputs[1])
        no.inputs["Scale"].default_value = 0.55
        no.inputs["Detail"].default_value = 9
        no.inputs["Distortion"].default_value = 0.9
        L(dv.outputs[0], no.inputs["Vector"])
        rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = 0.5, 0.78
        L(no.outputs[0], rp.inputs[0])
        fd.inputs[1].default_value, fd.inputs[2].default_value = 0.03, 0.25
        L(sep.outputs[2], fd.inputs[0])
        mu.operation = "MULTIPLY"
        L(rp.outputs[0], mu.inputs[0])
        L(fd.outputs[0], mu.inputs[1])
        mx.data_type = "RGBA"
        mx.inputs[7].default_value = (6.5, 6.0, 5.6, 1)
        L(mu.outputs[0], mx.inputs[0])
        L(sky.outputs[0], mx.inputs[6])
        L(mx.outputs[2], bg.inputs[0])
        bg.inputs[1].default_value = 0.11
        L(bg.outputs[0], out.inputs[0])

        li = self.bpy.data.lights.new("sun", "SUN")
        li.energy, li.angle, li.color = 4.6, math.radians(0.6), (1.0, 0.83, 0.64)
        ob = self.bpy.data.objects.new("sun", li)
        ob.rotation_euler = (math.pi / 2 - self.SUN_EL, 0, self.SUN_AZ + math.pi / 2)
        self.sc.collection.objects.link(ob)

    # ---------- ground
    def height(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        r = np.hypot(x - self.cx, y - self.cy)
        flat = self.R * 1.8 + 30
        h = 0.18 * fbm(x / 22, y / 22, 3, 3)
        h = h + smoothstep(flat, flat * 5, r) * 9 * (fbm(x / 260, y / 260, 5, 5) + 0.1)
        ridges = np.clip(fbm(x / 3400, y / 3400, 7, 8, True) - 0.25, 0, None)
        return h + smoothstep(2200, 8000, r) * ridges * 1500

    def _layout(self):
        """Where the base goes: a perimeter around the targets plus a road."""
        T = np.array(self.ms.targets).reshape(-1, 2)
        if len(T) == 0:
            T = np.array([[self.cx, self.cy]])
        lo, hi = T.min(0) - 26, T.max(0) + 26
        self.fence = (lo[0], lo[1], hi[0], hi[1])
        self.road_x = lo[0] + 11
        self.pad = (hi[0] + 28, (lo[1] + hi[1]) / 2)
        self.keepout.append((*self.pad, 13))

    def _paint_map(self):
        """Roads (R), wheel tracks (G) and white paint (B), as a texture."""
        n = 4096
        size = 2 * (self.R * 2.2 + 90)
        ax = (np.arange(n) + 0.5) / n * size - size / 2
        X, Y = np.meshgrid(ax + self.cx, ax + self.cy)
        X, Y = X.astype(np.float32), Y.astype(np.float32)
        road, track, white = (np.zeros((n, n), np.float32) for _ in range(3))
        noise = np.asarray(fbm(X / 5, Y / 5, 4, 21), np.float32)

        def strip(d, w, soft, dst, k=1.0):
            np.maximum(dst, k * (1 - smoothstep(w - soft, w + soft, np.abs(d) + noise * 1.2)), out=dst)

        dr = X - (self.road_x + 2.5 * np.sin(Y / 47))
        strip(dr, 3.6, 0.9, road)
        gate_y = self.pad[1]
        dg = Y - (gate_y + 2 * np.sin(X / 33))
        strip(np.where(X > self.road_x, dg, 99), 3.0, 0.9, road)
        for d in (dr, np.where(X > self.road_x, dg, 99)):
            for s in (-1.5, -0.9, 0.9, 1.5):
                strip(d - s, 0.17, 0.12, track, 0.8)
        rng = np.random.default_rng(5)
        for x, y in self.ms.targets:                 # vehicles drove in from the road
            u = np.clip((X - self.road_x) / (x - self.road_x + 1e-3), 0, 1)
            y0 = y + rng.uniform(-14, 14)
            path = y0 + (y - y0) * smoothstep(0, 1, u)
            d = np.where((X > min(self.road_x, x)) & (X < max(self.road_x, x)), Y - path, 99)
            for s in (-1.1, 1.1):
                strip(d - s, 0.2, 0.14, track, 0.65)
        for _ in range(9):                           # old wandering tracks
            a, off, k = rng.uniform(0, np.pi), rng.uniform(-1, 1) * self.R * 1.6, rng.uniform(30, 80)
            U = (X - self.cx) * np.cos(a) + (Y - self.cy) * np.sin(a)
            V = -(X - self.cx) * np.sin(a) + (Y - self.cy) * np.cos(a) - off + 7 * np.sin(U / k)
            for s in (-1, 1):
                strip(V - s, 0.16, 0.14, track, 0.4)
        worn = np.clip(0.95 - 1.0 * np.clip(noise + 0.15, 0, 1), 0, 1)
        for (x, y), big in zip(self.ms.targets, self.big):
            r = np.hypot(X - x, Y - y)
            rad = 4.0 if big else 1.05
            wd = 0.22 if big else 0.10
            np.maximum(white, (np.abs(r - rad) < wd) * worn, out=white)
            if big:
                cross = ((np.abs(X - x) < wd * .7) | (np.abs(Y - y) < wd * .7)) & (r > 4) & (r < 5.0)
                np.maximum(white, cross * worn, out=white)
        px, py = self.pad
        r = np.hypot(X - px, Y - py)
        np.maximum(road, 1 - smoothstep(9.5, 10.5, r), out=road)
        H = ((np.abs(np.abs(X - px) - 1.9) < 0.35) & (np.abs(Y - py) < 3)) | \
            ((np.abs(Y - py) < 0.35) & (np.abs(X - px) < 1.9))
        np.maximum(white, ((np.abs(r - 8) < 0.3) | H) * worn, out=white)

        r = np.hypot(X - self.cx, Y - self.cy) + noise * 25           # wind-blown sand hides the ends
        fade = 1 - smoothstep(size * .30, size * .46, r)
        road *= fade
        track *= fade

        img = self.bpy.data.images.new("ground paint", n, n, alpha=False, float_buffer=False, is_data=True)
        rgba = np.stack([road, track, white, np.ones_like(road)], -1).astype(np.float32)
        img.pixels.foreach_set(rgba.ravel())
        img.update()
        img.pack()
        return img, size

    def _ground(self):
        T = np.array(self.ms.targets).reshape(-1, 2)
        # A vehicle needs elbow room; targets closer than 7 m become crate stacks.
        self.big = [all(j == i or np.hypot(*(T[i] - T[j])) > 7 for j in range(len(T)))
                    for i in range(len(T))]
        n, a, Lm = 900, 6.5, 14000
        u = np.linspace(-1, 1, n)
        s = np.sinh(a * u) / np.sinh(a) * Lm
        X, Y = np.meshgrid(s + self.cx, s + self.cy)
        co = np.stack([X, Y, self.height(X, Y)], -1).reshape(-1, 3).astype(np.float32)
        i = np.arange(n * n).reshape(n, n)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        me = self.bpy.data.meshes.new("ground")
        me.vertices.add(len(co))
        me.vertices.foreach_set("co", co.ravel())
        me.loops.add(q.size)
        me.loops.foreach_set("vertex_index", q.ravel().astype(np.int32))
        me.polygons.add(len(q))
        me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32))
        me.update(calc_edges=True)
        me.polygons.foreach_set("use_smooth", np.ones(len(q), bool))
        ob = self.bpy.data.objects.new("ground", me)
        self.sc.collection.objects.link(ob)

        img, size = self._paint_map()
        m, t, b = self._new_mat("ground")
        N, L = t.nodes.new, t.links.new
        geo = N("ShaderNodeNewGeometry")

        def noise(scale, detail, rough=0.6):
            k = N("ShaderNodeTexNoise")
            k.inputs["Scale"].default_value = scale
            k.inputs["Detail"].default_value = detail
            k.inputs["Roughness"].default_value = rough
            L(geo.outputs["Position"], k.inputs["Vector"])
            return k.outputs[0]

        def ramp(src, *stops):
            r = N("ShaderNodeValToRGB")
            e = r.color_ramp.elements
            while len(e) < len(stops):
                e.new(0.5)
            for el, (p, c) in zip(e, stops):
                el.position, el.color = p, (*c, 1) if len(c) == 3 else c
            L(src, r.inputs[0])
            return r.outputs[0]

        def mix(fac, a_, b_, mode="MIX"):
            k = N("ShaderNodeMix")
            k.data_type, k.blend_type = "RGBA", mode
            for sock, val in ((0, fac), (6, a_), (7, b_)):
                if hasattr(val, "links"):
                    L(val, k.inputs[sock])
                else:
                    k.inputs[sock].default_value = (*val, 1) if isinstance(val, tuple) else val
            return k.outputs[2]

        broad = ramp(noise(0.022, 5), (0.36, (0.215, 0.145, 0.088)), (0.5, (0.335, 0.235, 0.145)),
                     (0.64, (0.43, 0.325, 0.215)))
        mid = ramp(noise(0.33, 5, 0.7), (0.32, (0.56, 0.54, 0.52)), (0.68, (1.18, 1.16, 1.13)))
        fine = ramp(noise(5.5, 3, 0.75), (0.36, (0.52, 0.50, 0.48)), (0.55, (1.08, 1.08, 1.08)))
        col = mix(0.85, mix(0.9, broad, mid, "MULTIPLY"), fine, "MULTIPLY")
        # steep mountain sides turn to bare rock
        sep, inv = N("ShaderNodeSeparateXYZ"), N("ShaderNodeMapRange")
        L(geo.outputs["Normal"], sep.inputs[0])
        inv.inputs[1].default_value, inv.inputs[2].default_value = 0.97, 0.80
        L(sep.outputs[2], inv.inputs[0])
        col = mix(inv.outputs[0], col, (0.17, 0.125, 0.095))

        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1 / size, 1 / size, 1)
        mp.inputs["Location"].default_value = (0.5 - self.cx / size, 0.5 - self.cy / size, 0)
        tex, rgb = N("ShaderNodeTexImage"), N("ShaderNodeSeparateColor")
        tex.image, tex.extension = img, "CLIP"
        L(geo.outputs["Position"], mp.inputs[0])
        L(mp.outputs[0], tex.inputs[0])
        L(tex.outputs[0], rgb.inputs[0])

        def scaled(src, k):
            q_ = N("ShaderNodeMath")
            q_.operation = "MULTIPLY"
            q_.inputs[1].default_value = k
            L(src, q_.inputs[0])
            return q_.outputs[0]
        col = mix(scaled(rgb.outputs[0], 0.72), col, mix(0.6, (0.47, 0.37, 0.26), mid, "MULTIPLY"))
        col = mix(scaled(rgb.outputs[1], 0.6), col, (0.15, 0.105, 0.07))
        col = mix(scaled(rgb.outputs[2], 0.85), col, (0.72, 0.70, 0.66))
        L(col, b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.95
        b.inputs["Specular IOR Level"].default_value = 0.2
        bump = N("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.55
        bump.inputs["Distance"].default_value = 0.35
        L(noise(0.9, 6, 0.7), bump.inputs["Height"])
        L(bump.outputs[0], b.inputs["Normal"])
        me.materials.append(m)

    # ---------- things on the ground
    def _place(self, ob, x, y, yaw=0.0):
        ob.location = (x, y, float(self.height(x, y)) - 0.03)
        ob.rotation_euler = (0, 0, yaw)

    def _wheels(self, mb, xs, y, r=0.52, w=0.36):
        for x in xs:
            for s in (-1, 1):
                mb.cyl((x, s * y - w / 2, r), (x, s * y + w / 2, r), r, 1)
                mb.cyl((x, s * (y + w / 2), r), (x, s * (y + w / 2 + .03), r), r * .5, 2)

    def _vehicle(self, kind, paint):
        M = self.M
        mb = MeshBuilder()
        mats = [M[paint], M["black"], M["metal"], M["glass"], M["canvas"]]
        if kind == "tank":
            mb.hexa((0, 0, .55), (6.4, 2.2), (6.9, 3.3), .5, 0)
            mb.hexa((0, 0, 1.05), (6.9, 3.4), (5.3, 3.1), .42, 0, (-.4, 0))
            for s in (-1, 1):
                mb.box((0, s * 1.42, .55), (6.3, .56, .78), 1)
                mb.box((-.1, s * 1.62, 1.0), (6.5, .22, .34), 0)
                for x in np.linspace(-2.6, 2.6, 7):
                    mb.cyl((x, s * 1.44, .42), (x, s * 1.75, .42), .36, 2)
            mb.hexa((-.35, 0, 1.47), (3.5, 2.6), (2.5, 1.9), .72, 0, (-.2, 0))
            mb.box((-2.4, 0, 1.8), (.9, 2.1, .45), 0)
            mb.cyl((1.2, 0, 1.82), (5.6, 0, 1.92), .085, 0)
            mb.cyl((3.3, 0, 1.87), (3.9, 0, 1.885), .14, 0)
            mb.cyl((5.5, 0, 1.917), (5.8, 0, 1.924), .12, 2)
            mb.cyl((-.6, .5, 2.19), (-.6, .5, 2.4), .34, 0)
            mb.cyl((-.5, -.55, 2.19), (-.5, -.55, 2.3), .3, 0)
            mb.cyl((-.3, .5, 2.55), (.9, .5, 2.58), .035, 2)
            mb.cyl((-1.8, .7, 2.1), (-1.9, .7, 4.2), .015, 1, seg=6)
            for x in np.linspace(-3.0, -2.0, 5):
                mb.box((x, 0, 1.49), (.08, 2.0, .05), 1)
        else:                                               # wheeled chassis
            mb.box((0, 0, .85), (7.2, 1.0, .28), 1)
            self._wheels(mb, (2.6, -1.3, -2.7), 1.05)
            mb.hexa((2.75, 0, .95), (1.9, 2.4), (1.5, 2.2), 1.65, 0, (-.12, 0))
            mb.hexa((3.62, 0, 1.75), (.10, 2.0), (.08, 1.85), .62, 3, (-.17, 0))
            mb.box((3.75, 0, .85), (.2, 2.45, .35), 1)
            for s in (-1, 1):
                mb.box((2.75, s * 1.15, 2.0), (.85, .06, .5), 3)
            mb.box((-1.1, 0, 1.08), (5.2, 2.4, .16), 0)
            if kind == "cargo":
                th = np.linspace(0, np.pi, 13)
                prof = np.column_stack([np.cos(th) * 1.18, 1.75 + np.sin(th) * .85])
                prof = np.vstack([[1.18, 1.15], prof, [-1.18, 1.15]])
                mb.loft([np.column_stack([np.full(len(prof), x), prof[:, 0],
                         prof[:, 1] - (.05 if k % 2 else 0)])
                         for k, x in enumerate(np.linspace(-3.6, 1.4, 11))], 4)
            elif kind == "sam":
                Q = xform((-3.0, 0, 1.35), pitch=-math.radians(38))
                mb.box((2.3, 0, .1), (5.0, 2.0, .16), 0, Q)
                for y in (-.62, 0, .62):
                    for z in (.45, 1.02):
                        mb.cyl((-.1, y, z), (4.8, y, z), .26, 0, M=Q)
                        mb.cyl((4.8, y, z), (4.86, y, z), .22, 1, M=Q)
                mb.box((-.3, 0, 1.6), (.3, .5, 1.2), 2)
            elif kind == "radar":
                mb.box((-.2, 0, 1.95), (2.6, 2.3, 1.6), 0)
                mb.cyl((-2.6, 0, 1.1), (-2.6, 0, 3.0), .22, 2)
                Q = xform((-2.6, 0, 3.7), pitch=math.radians(-14))
                mb.box((0, 0, 0), (.22, 3.6, 1.9), 0, Q)
                for y in np.linspace(-1.6, 1.6, 9):
                    mb.box((-.14, y, 0), (.05, .08, 1.8), 1, Q)
            elif kind == "fuel":
                th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                mb.loft([np.column_stack([np.full(24, x), 1.12 * k * np.cos(th),
                         2.05 + .85 * k * np.sin(th)]) for x, k in
                         ((-3.6, .85), (-3.45, 1), (1.3, 1), (1.45, .85))], 0)
                for x in (-2.4, -1.0, .4):
                    mb.cyl((x, 0, 2.85), (x, 0, 3.02), .26, 2)
        return mb.build(kind, mats, 0.03)

    def _crates(self):
        mb = MeshBuilder()
        mb.box((0, 0, .32), (1.0, .8, .6), 0)
        mb.box((-.1, .05, .86), (.75, .6, .45), 1, xform(yaw=.3))
        mb.cyl((.15, -.62, 0), (.15, -.62, .75), .24, 2)
        return mb.build("crates", [self.M["olive"], self.M["tan"], self.M["rust"]], .02)

    def _targets(self):
        kinds = [("tank", "olive"), ("sam", "olive"), ("cargo", "tan"), ("radar", "olive"),
                 ("tank", "tan"), ("fuel", "olive")]
        k = 0
        for (x, y), big in zip(self.ms.targets, self.big):
            if big:
                ob = self._vehicle(*kinds[k % len(kinds)])
                k += 1
            else:
                ob = self._crates()
            self._place(ob, x, y, self.rng.uniform(0, 2 * math.pi))

    def _free(self, x, y, r):
        return all(math.hypot(x - a, y - b) > r + c for a, b, c in self.keepout)

    def _base(self):
        M, rng = self.M, self.rng
        x0, y0, x1, y1 = self.fence
        # earth-filled barrier around the area, with gates where the road passes
        mb = MeshBuilder()
        gate = self.pad[1]

        def cell(x, y):
            if abs(y - gate) < 6 and x > x1 - 2 or abs(x - self.road_x) < 7 and min(abs(y - y0), abs(y - y1)) < 2:
                return
            z = float(self.height(x, y))
            j = rng.uniform(-.06, .06, 3)
            mb.hexa((x + j[0], y + j[1], z - .1), (1.5, 1.5), (1.38, 1.38), 1.75 + j[2], 0)
        for x in np.arange(x0, x1 + .1, 1.55):
            cell(x, y0), cell(x, y1)
        for y in np.arange(y0 + 1.55, y1, 1.55):
            cell(x0, y), cell(x1, y)
        mb.build("hesco", [M["hesco"]], .1)

        def try_place(make, r, n, inside, yaws=(0, math.pi / 2)):
            done = 0
            for _ in range(400):
                if done == n:
                    break
                if inside:
                    x, y = rng.uniform(x0 + r + 2, x1 - r - 2), rng.uniform(y0 + r + 2, y1 - r - 2)
                else:
                    a, d = rng.uniform(0, 2 * math.pi), rng.uniform(.8, 2.0) * self.R + 25
                    x, y = self.cx + d * math.cos(a), self.cy + d * math.sin(a)
                    if x0 - r - 3 < x < x1 + r + 3 and y0 - r - 3 < y < y1 + r + 3:
                        continue
                if abs(x - self.road_x) < r + 5.5 or (x > self.road_x and abs(y - gate) < r + 5):
                    continue
                if not self._free(x, y, r):
                    continue
                self._place(make(done), x, y, float(rng.choice(yaws)) + rng.uniform(-.05, .05))
                self.keepout.append((x, y, r))
                done += 1

        def building(k):
            b = MeshBuilder()
            L_, W, H = rng.uniform(8, 13), rng.uniform(6, 9), rng.uniform(3, 3.8)
            b.box((0, 0, H / 2 - .2), (L_, W, H + .4), 0)
            for s in (-1, 1):                               # parapet
                b.box((0, s * (W / 2 - .12), H + .25), (L_, .24, .6), 0)
                b.box((s * (L_ / 2 - .12), 0, H + .25), (.24, W - .48, .6), 0)
                for x in np.arange(-L_ / 2 + 1.6, L_ / 2 - 1, 2.4):
                    b.box((x, s * W / 2, 1.8), (.9, .06, .9), 1)
            b.box((L_ * .2, W * .15, H + .45), (1.3, 1.0, .8), 2)
            b.cyl((-L_ * .3, -W * .2, H), (-L_ * .3, -W * .2, H + 1.3), .55, 1)
            b.cyl((-L_ * .1, W * .3, H), (-L_ * .1, W * .3, H + 5), .03, 2, seg=6)
            return b.build("building", [M["wall"], M["black"], M["metal"]], .04)

        def tent(k):
            b = MeshBuilder()
            th = np.linspace(0, np.pi, 15)
            prof = np.column_stack([np.cos(th) * 3, np.sin(th) ** .8 * 2.8])
            b.loft([np.column_stack([np.full(15, x), prof[:, 0], prof[:, 1] * (1 if i % 2 else .975)])
                    for i, x in enumerate(np.linspace(-5, 5, 13))], 0)
            b.box((5.02, 0, 1.0), (.05, 1.3, 2.0), 1)
            return b.build("tent", [M["canvas"], M["black"]])

        def container(k):
            b = MeshBuilder()
            b.box((0, 0, 1.3), (6.06, 2.44, 2.59), 0)
            for x in np.linspace(-2.9, 2.9, 24):
                for s in (-1, 1):
                    b.box((x, s * 1.23, 1.3), (.11, .06, 2.4), 0)
            return b.build("container", [M[("rust", "olive", "blue", "tan")[k % 4]]], .015)

        def tower(k):
            b = MeshBuilder()
            for sx in (-1, 1):
                for sy in (-1, 1):
                    b.cyl((sx * 1.5, sy * 1.5, 0), (sx * 1.1, sy * 1.1, 6), .09, 1, seg=8)
            b.box((0, 0, 6.05), (3, 3, .15), 1)
            for s in (-1, 1):
                b.box((0, s * 1.42, 6.6), (3, .12, 1.0), 0)
                b.box((s * 1.42, 0, 6.6), (.12, 2.7, 1.0), 0)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    b.cyl((sx * 1.4, sy * 1.4, 6), (sx * 1.4, sy * 1.4, 8.4), .05, 1, seg=8)
            b.hexa((0, 0, 8.4), (3.6, 3.6), (.4, .4), .7, 2)
            return b.build("tower", [M["hesco"], M["metal"], M["canvas"]], .01)

        try_place(building, 7.5, 3, True)
        try_place(tent, 6.0, 4, True)
        try_place(container, 3.8, 7, True)
        for x, y in ((x0 + 4, y0 + 4), (x1 - 4, y1 - 4)):
            self._place(tower(0), x, y)
        try_place(building, 8, 6, False)
        try_place(lambda k: self._vehicle("cargo", "olive"), 4.5, 3, True)

    def _scatter(self):
        """Rocks and desert scrub, denser near the area, one mesh each."""
        rng = self.rng
        import bmesh
        x0, y0, x1, y1 = self.fence

        def points(n, spread):
            d = np.abs(rng.normal(0, 1, n)) * spread
            a = rng.uniform(0, 2 * np.pi, n)
            x, y = self.cx + d * np.cos(a), self.cy + d * np.sin(a)
            keep = fbm(x / 35, y / 35, 3, 40) > rng.uniform(-.45, .2, n)
            keep &= np.abs(x - self.road_x - 2.5 * np.sin(y / 47)) > 5
            keep &= ~((x > self.road_x) & (np.abs(y - self.pad[1]) < 5))
            for a_, b_, r in self.keepout:
                keep &= np.hypot(x - a_, y - b_) > max(r, 3) + .5
            inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
            keep &= ~inside | (rng.uniform(0, 1, n) < .25)
            return x[keep], y[keep]

        def blob(sub):
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1)
            v = np.array([p.co[:] for p in bm.verts])
            f = np.array([[p.index for p in q.verts] for q in bm.faces])
            bm.free()
            return v, f

        def merged(name, x, y, sizes, sub, rough, flat, mat, clumps):
            v0, f0 = blob(sub)
            V, F, n = [], [], 0
            Z = self.height(x, y)
            for px, py, pz, s in zip(x, y, Z, sizes):
                for _ in range(clumps):
                    o = rng.normal(0, .45, 2) * s if clumps > 1 else (0, 0)
                    k = s * (rng.uniform(.5, .9) if clumps > 1 else 1)
                    v = v0 * (1 + rng.uniform(-rough, rough, (len(v0), 1))) * k * rng.uniform(.7, 1.3, 3)
                    v[:, 2] *= flat
                    V.append(v + (px + o[0], py + o[1], pz + k * flat * .5))
                    F.append(f0 + n)
                    n += len(v0)
            if not V:
                return
            V, F = np.vstack(V).astype(np.float32), np.vstack(F).astype(np.int32)
            me = self.bpy.data.meshes.new(name)
            me.vertices.add(len(V))
            me.vertices.foreach_set("co", V.ravel())
            me.loops.add(F.size)
            me.loops.foreach_set("vertex_index", F.ravel())
            me.polygons.add(len(F))
            me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
            me.update(calc_edges=True)
            me.materials.append(self.M[mat])
            ob = self.bpy.data.objects.new(name, me)
            self.sc.collection.objects.link(ob)

        s = self.R * 2.6 + 60
        x, y = points(9000, s)
        merged("rocks", x, y, rng.lognormal(-1.75, .55, len(x)), 1, .25, .65, "rock", 1)
        x, y = points(5000, s)
        merged("scrub", x, y, rng.uniform(.3, .85, len(x)), 2, .38, .75, "bush", 3)

    # ---------- aircraft
    def _uav(self, k):
        """Twin-boom pusher drone, 5 m span, nose along +X."""
        mb = MeshBuilder()
        th = np.linspace(0, 2 * np.pi, 28, endpoint=False)

        def ring(x, w, h, z):
            c, s = np.cos(th), np.sin(th)
            p = .82
            return np.column_stack([np.full(28, x), w * np.sign(c) * np.abs(c) ** p,
                                    z + h * np.sign(s) * np.abs(s) ** p])
        mb.loft([ring(*r) for r in ((1.62, .02, .02, -.02), (1.58, .09, .07, -.015), (1.46, .16, .125, 0),
                                    (1.22, .225, .185, .02), (.85, .265, .235, .04), (.35, .28, .26, .05),
                                    (-.3, .27, .25, .05), (-.8, .235, .215, .06), (-1.15, .18, .17, .07),
                                    (-1.28, .13, .13, .07))], 0)

        def wing(sections, mat=0, M=None):
            """sections: (span position point, chord, thickness ratio)."""
            u = np.concatenate([np.linspace(1, 0, 12) ** 1.6, np.linspace(0, 1, 12)[1:-1] ** 1.6])
            up = np.r_[np.ones(12), -np.ones(10)]
            t = 5 * (.2969 * np.sqrt(u) - .126 * u - .3516 * u ** 2 + .2843 * u ** 3 - .1036 * u ** 4)
            rings = []
            for (x, y, z), c, tk, nrm in sections:
                nrm = np.asarray(nrm, float)
                camber = .035 * np.sin(np.pi * u) * c
                off = (t * tk * c * np.where(up > 0, 1.1, -.7) + camber)[:, None] * nrm
                rings.append(np.column_stack([x - u * c, np.full(22, y), np.full(22, z)]) + off)
            mb.loft(rings, mat, M=M)
        up = (0, 0, 1)
        for s in (-1, 1):
            wing([((.34, s * .1, .24), .74, .14, up), ((.32, s * .9, .26), .68, .13, up),
                  ((.20, s * 2.35, .33), .40, .11, up), ((.12, s * 2.47, .345), .28, .10, up),
                  ((-.02, s * 2.52, .35), .10, .10, up)])
            wing([((.02, s * 2.49, .34), .24, .08, (0, 1, 0)),              # winglet
                  ((-.13, s * 2.53, .62), .13, .08, (0, 1, 0))], 1)
            mb.cyl((-.05, s * .78, .22), (-2.55, s * .78, .27), .055, 0, .036, 14)
            mb.ball((-.02, s * .78, .22), (.16, .062, .062), 0, 14, 8)
            n = np.array([0, s * .64, .77])
            wing([((-2.12, s * .78, .27), .44, .09, n),                      # inverted V tail
                  ((-2.22, s * .02, .92), .34, .09, n)])
            mb.ball((.12, s * 2.5, .355), .022, 6 if s > 0 else 7, 10, 6)    # nav lights
            mb.cyl((-.05, s * .17, -.16), (-.12, s * .46, -.50), .018, 5, seg=8)
            mb.cyl((-.12, s * .435, -.50), (-.12, s * .505, -.50), .085, 2, seg=18)
        mb.cyl((1.12, 0, -.13), (1.16, 0, -.50), .018, 5, seg=8)
        mb.cyl((1.16, -.035, -.50), (1.16, .035, -.50), .075, 2, seg=18)
        # sensor turret
        mb.cyl((.72, 0, -.15), (.72, 0, -.27), .135, 1)
        mb.ball((.72, 0, -.33), .15, 1)
        mb.cyl((.82, .03, -.36), (.885, .035, -.385), .058, 4, seg=18)
        mb.cyl((.82, -.065, -.34), (.868, -.075, -.36), .034, 4, seg=14)
        # engine, intake, antennas
        mb.hexa((-.72, 0, .24), (.62, .22), (.38, .12), .13, 1, (-.04, 0))
        mb.cyl((-1.26, 0, .07), (-1.45, 0, .07), .10, 5, .05)
        for s in (-1, 1):
            mb.cyl((-1.0, s * .17, .02), (-1.18, s * .28, 0), .03, 5, seg=10)
        mb.ball((.55, 0, .27), (.24, .14, .075), 0, 20, 8)
        for x, h in ((.05, .2), (-.28, .26)):
            mb.hexa((x, 0, .28), (.09, .012), (.04, .008), h, 1, (-.05, 0))
        mb.cyl((1.5, .1, .03), (1.86, .1, .03), .008, 5, seg=6)
        M = self.M
        ob = mb.build(f"uav{k}", [M["grey"], M["dgrey"], M["black"], M["black"], M["glass"],
                                  M["metal"], M["red"], M["green"]])
        ob.rotation_mode = "QUATERNION"
        # tail number on both wings
        for s in (-1, 1):
            cu = self.bpy.data.curves.new("num", "FONT")
            cu.body, cu.size, cu.align_x, cu.align_y = f"UAV {self.ms.ids[k]}", .26, "CENTER", "CENTER"
            cu.extrude = .001
            cu.materials.append(M["dgrey"])
            tx = self.bpy.data.objects.new("num", cu)
            self.sc.collection.objects.link(tx)
            tx.parent, tx.location = ob, (.06, s * 1.5, .372)
            tx.rotation_euler = (s * math.radians(2.6), 0, -math.pi / 2)
        # propeller: two blades inside a translucent blur disc
        mp = MeshBuilder()
        mp.cyl((0, 0, 0), (-.012, 0, 0), .56, 0, seg=48)
        for s in (-1, 1):
            mp.box((-.02, s * .28, 0), (.012, .54, .07), 1)
        pr = mp.build("prop", [M["disc"], M["black"]])
        pr.parent, pr.location = ob, (-1.44, 0, .07)
        ob["prop"] = pr.name
        return ob

    # ---------- render
    def _render_settings(self):
        s, a = self.sc, self.args
        q = dict(draft=(4, .5), normal=(6, .6667), high=(96, 1.0))[a.quality]
        r = s.render
        r.engine = "CYCLES"
        r.resolution_x, r.resolution_y = a.width, a.width * 9 // 16
        self.scale = a.render_scale or q[1]
        r.resolution_percentage = round(self.scale * 100)
        r.use_persistent_data = True
        r.use_motion_blur, r.motion_blur_shutter = True, .4
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGB"
        r.image_settings.compression = 5
        r.fps = a.fps
        c = s.cycles
        c.samples = a.samples or q[0]
        c.use_adaptive_sampling = True
        c.adaptive_threshold = .03
        c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces = (4, 2, 2) if a.quality == "high" else (2, 1, 1)
        c.transparent_max_bounces = 6
        c.sample_clamp_indirect = 4
        c.caustics_reflective = c.caustics_refractive = False
        s.view_settings.view_transform = "AgX"
        try:
            s.view_settings.look = "AgX - High Contrast"
        except TypeError:
            pass
        s.view_settings.exposure = .8
        self._use_gpu()

    def _use_gpu(self):
        c = self.sc.cycles
        c.device = "CPU"
        if self.args.cpu:
            return
        prefs = self.bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
            except (TypeError, RuntimeError):
                continue
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                c.device = "GPU"
                print("Rendering on", ", ".join(d.name for d in gpus))
                return
        print("No supported GPU found, rendering on the CPU")

    def animate(self, times, shots):
        """Key every aircraft and one camera per shot (cuts stay sharp)."""
        from mathutils import Euler, Matrix, Vector
        ms = self.ms
        for k, ob in enumerate(self.uavs):
            pr = self.bpy.data.objects[ob["prop"]]
            prev = None
            for f in range(-1, len(times) + 1):
                t = times[0] + f * (times[1] - times[0])
                # Blender: +pitch about Y is nose-down; a left turn rolls left (-X).
                q = Euler((-ms.at(ms.bank[k], t), math.radians(-2), ms.at(ms.az[k], t)), "XYZ").to_quaternion()
                if prev is not None and q.dot(prev) < 0:
                    q.negate()
                prev = q
                ob.location, ob.rotation_quaternion = ms.at(ms.pos[k], t), q
                ob.keyframe_insert("location", frame=f)
                ob.keyframe_insert("rotation_quaternion", frame=f)
                pr.rotation_euler = (f * 2.3, 0, 0)
                pr.keyframe_insert("rotation_euler", frame=f)
        self.cams = []
        for sh in shots:
            cd = self.bpy.data.cameras.new(sh["name"])
            cd.sensor_width, cd.clip_start, cd.clip_end = 36, .2, 40000
            cam = self.bpy.data.objects.new(sh["name"], cd)
            self.sc.collection.objects.link(cam)
            cam.rotation_mode = "QUATERNION"
            prev = None
            for f in range(sh["f0"] - 1, sh["f1"] + 1):
                t = times[0] + f * (times[1] - times[0])
                p, look, lens, up = sh["fn"](t)
                z = (Vector(p) - Vector(look)).normalized()
                x = Vector(up).cross(z).normalized()
                q = Matrix((x, z.cross(x), z)).transposed().to_quaternion()
                if prev is not None and q.dot(prev) < 0:
                    q.negate()
                prev = q
                cam.location, cam.rotation_quaternion, cd.lens = p, q, lens
                cam.keyframe_insert("location", frame=f)
                cam.keyframe_insert("rotation_quaternion", frame=f)
                cd.keyframe_insert("lens", frame=f)
            self.cams.append(cam)

    def render(self, frame, shot_index, path):
        s = self.sc
        s.camera = cam = self.cams[shot_index]
        s.frame_set(frame)
        s.render.filepath = str(path)
        self.bpy.ops.render.render(write_still=True)
        view = np.array(cam.matrix_world.inverted())
        return view, cam.data.lens / 36.0


# ═════════════════════════════ 4. CAMERA WORK ═══════════════════════════

def plan_shots(ms, times):
    """Cut the flight into shots. All cameras follow the logged positions."""
    n = len(ms.pos)
    tgt = np.array([(x, y, 0.0) for x, y in ms.targets] or [(*ms.center, 0.0)])
    UP, NORTH = (0, 0, 1), (0, 1, 0)

    def direction(el, az):
        """Unit vector from the subject towards the camera."""
        return np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])

    def frame_all(el, az0, spin, lens, with_targets=True, fill=(.86, .84), hold=.6):
        """Fixed viewing direction; the position is solved so that every UAV
        (and target) fits inside `fill` of the picture, whatever the log says."""
        hx, hy = 18 / lens * fill[0], 18 / lens * 9 / 16 * fill[1]
        step = .1
        grid = np.arange(ms.t0 - step, ms.t1 + 2 * step, step)
        cams = []
        for t in grid:
            f = -direction(el, az0 + spin * (t - ms.t0))
            r = np.cross(f, UP) / np.linalg.norm(np.cross(f, UP))
            u = np.cross(r, f)
            i, j = ms.index(t - hold), ms.index(t + hold) + 1
            P = np.vstack([p[i:j:10] for p in ms.pos] + ([tgt] if with_targets else []))
            pr, pu, pf = P @ r, P @ u, P @ f
            a1, a2 = (pr + hx * pf).min(), (pr - hx * pf).max()
            b1, b2 = (pu + hy * pf).min(), (pu - hy * pf).max()
            cf = min((a1 - a2) / (2 * hx), (b1 - b2) / (2 * hy), pf.min() - 12)
            cams.append((a1 + a2) / 2 * r + (b1 + b2) / 2 * u + cf * f)
        cams = smooth(np.array(cams), 6)

        def fn(t):
            g = np.clip((t - grid[0]) / step, 0, len(grid) - 1.001)
            c = cams[int(g)] + (cams[int(g) + 1] - cams[int(g)]) * (g - int(g))
            return c, c - direction(el, az0 + spin * (t - ms.t0)) * 50, lens, UP
        return fn

    def follow(k, dist, el, az0, spin, lens, off=(0, 0)):
        """Keeps station on UAV k. `off` shifts it in the frame (metres right, up)."""
        steady = smooth(ms.pos[k], 16)

        def fn(t):
            d = direction(el, az0 + spin * (t - ms.t0))
            r = np.cross(UP, d) / np.linalg.norm(np.cross(UP, d))
            c = ms.at(steady, t) + d * dist - r * off[0] - np.cross(d, r) * off[1]
            return c, c - d * 50, lens, UP
        return fn

    def sensor(k):
        """The aircraft's own stabilised camera, locked on its current target."""
        look = np.array([(*tgt.mean(0)[:2], .8)] * len(ms.t))
        for c in ms.cmds:
            if c["uav"] == ms.ids[k]:
                look[ms.index(c["t"]):] = (c["x"], c["y"], .8)
        look = smooth(look, 12)

        def fn(t):
            p = ms.at(ms.pos[k], t) - (0, 0, .75)
            q = ms.at(look, t)
            return p, q, 36 * np.linalg.norm(p - q) / 46, NORTH      # 46 m of ground across
        return fn

    R = math.radians
    b, c = min(1, n - 1), n - 1
    # share of the video, label, camera, UAV it belongs to
    table = [
        (.13, "FORMATION", frame_all(R(7), R(205), .10, 32, False, (.62, .62), .25), None),
        (.23, "OVERWATCH", frame_all(R(83), R(250), .05, 80), None),
        (.13, "CHASE", follow(0, 13, R(79), R(120), .05, 30, (-1.8, 1.0)), 0),
        (.13, "SENSOR", sensor(c), c),
        (.13, "CHASE", follow(b, 12, R(16), R(170), -.10, 30, (-1.0, .6)), b),
        (.25, "OVERWATCH", frame_all(R(76), R(200), .05, 70), None),
    ]
    N, shots, f, acc = len(times), [], 0, 0.0
    for frac, name, fn, k in table:
        acc += frac
        e = min(N, round(acc * N))
        if e > f:
            shots.append(dict(name=name, f0=f, f1=e, fn=fn, uav=k))
        f = e
    shots[-1]["f1"] = N
    return shots


# ═════════════════════════════ 5. LENS + HUD ════════════════════════════

class Overlay:
    def __init__(self, ms, scene, size, hud=True):
        self.ms, self.scene, self.size, self.hud = ms, scene, size, hud
        W, H = size
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((x / W - .5) ** 2 + (y / H - .5) ** 2)
        self.vig = (1 - .62 * r2)[..., None]
        self.rng = np.random.default_rng(0)
        self.f = {k: self._font(round(H * k / 1080)) for k in (17, 21, 26, 34)}
        self.tz = [float(scene.height(*p)) + .8 for p in ms.targets]
        # Closest approach over the ground, per command, while it was active.
        for c in ms.cmds:
            k = ms.ids.index(c["uav"])
            nxt = [d["t"] for d in ms.cmds if d["uav"] == c["uav"] and d["t"] > c["t"]]
            i, j = ms.index(c["t"]), ms.index(min(nxt, default=ms.t1)) + 1
            d = np.hypot(*(ms.pos[k][i:j, :2] - (c["x"], c["y"])).T)
            hit = np.nonzero(d < .5)[0]
            c["over"] = ms.t[i + hit[0]] if len(hit) else None

    @staticmethod
    def _font(px):
        from PIL import ImageFont
        for n in ("DejaVuSansMono-Bold.ttf", "consolab.ttf", "LiberationMono-Bold.ttf", "Menlo.ttc",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"):
            try:
                return ImageFont.truetype(n, px)
            except OSError:
                pass
        return ImageFont.load_default(px)

    def project(self, view, focal, p):
        """World point -> pixel, or None when behind the camera."""
        c = view[:3, :3] @ np.asarray(p, float) + view[:3, 3]
        if c[2] > -.5:
            return None
        W, H = self.size
        return W / 2 + c[0] / -c[2] * focal * W, H / 2 - c[1] / -c[2] * focal * W

    def finish(self, path, t, view, focal, shot):
        from PIL import Image, ImageDraw, ImageFilter
        W, H = self.size
        im = Image.open(path).convert("RGB")
        if im.size != self.size:
            im = im.resize(self.size, Image.LANCZOS)
        im = im.filter(ImageFilter.UnsharpMask(H / 600, 90, 2))
        a = np.asarray(im, np.float32) / 255
        soft = im.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(H / 120))
        glow = np.asarray(soft.resize(self.size, Image.BICUBIC), np.float32) / 255
        a = a + .22 * np.clip(glow - .62, 0, 1)
        grain = self.rng.normal(0, 1, (H // 2, W // 2, 1)).astype(np.float32).repeat(2, 0).repeat(2, 1)[:H, :W]
        lum = a @ np.array([.3, .59, .11], np.float32)
        sensor = shot["name"] == "SENSOR"
        if sensor:
            g = np.clip((lum - .5) * 1.35 + .5, 0, 1)[..., None]
            a = g * np.array([.93, 1, .95], np.float32) + grain * .028
            a[::3] *= .93
        else:                                               # cool shadows, warm lights
            l3 = lum[..., None]
            a = l3 + (a - l3) * 1.12
            a = a + .10 * (a - .45)
            a = a + (1 - l3) * np.array([-.012, .002, .012]) + l3 * np.array([.018, .004, -.018])
            a = a + grain * .008
        a = np.clip(a * self.vig, 0, 1)
        im = Image.fromarray((a * 255).astype(np.uint8))
        if self.hud:
            lay = Image.new("RGBA", self.size, (0, 0, 0, 0))
            self._draw(ImageDraw.Draw(lay), t, view, focal, shot)
            shadow = Image.new("RGBA", self.size, (0, 0, 0, 0))
            shadow.putalpha(lay.getchannel("A").filter(ImageFilter.GaussianBlur(H / 540)).point(lambda v: v * .7))
            im = Image.alpha_composite(Image.alpha_composite(im.convert("RGBA"), shadow), lay).convert("RGB")
        return im

    def _draw(self, d, t, view, focal, shot):
        ms, (W, H) = self.ms, self.size
        u = H / 1080
        lw = max(1, round(2 * u))
        white = (225, 235, 225)
        sensor = shot["name"] == "SENSOR"

        def text(x, y, s, col=white, f=21, a=235, anchor="la"):
            d.text((x, y), s, font=self.f[f], fill=(*col, a), anchor=anchor)

        def on(p, m=0):
            return p and -m < p[0] < W + m and -m < p[1] < H + m

        def corners(x, y, r, col, a=235, w=lw):
            k = r * .45
            for sx in (-1, 1):
                for sy in (-1, 1):
                    d.line([(x + sx * (r - k), y + sy * r), (x + sx * r, y + sy * r),
                            (x + sx * r, y + sy * (r - k))], fill=(*col, a), width=w)

        active = {}
        for uid in ms.ids:
            c = ms.active_command(uid, t)
            if c:
                active.setdefault(c["tgt"], []).append((uid, c))
        col_of = {uid: UAV_COLORS[i % len(UAV_COLORS)] for i, uid in enumerate(ms.ids)}

        # ground targets
        for i, (x, y) in enumerate(ms.targets):
            p = self.project(view, focal, (x, y, self.tz[i]))
            if not on(p):
                continue
            if i in active:
                col = col_of[active[i][0][0]]
                r = 25 * u if not sensor else 62 * u
                d.polygon([(p[0], p[1] - r), (p[0] + r, p[1]), (p[0], p[1] + r), (p[0] - r, p[1])],
                          outline=(*col, 240), width=lw)
                text(p[0] + r + 6 * u, p[1], f"TGT {i + 1:02d}", col, 21, anchor="lm")
            else:
                r = 11 * u
                d.polygon([(p[0], p[1] - r), (p[0] + r, p[1]), (p[0], p[1] + r), (p[0] - r, p[1])],
                          outline=(*white, 190), width=max(1, lw - 1))
                text(p[0] + r + 4 * u, p[1], f"{i + 1:02d}", white, 17, 200, "lm")

        # aircraft: trail, box, label, line to its target
        labels = []
        for k, uid in enumerate(ms.ids):
            if sensor and k == shot["uav"]:
                continue
            col, pos = col_of[uid], ms.at(ms.pos[k], t)
            p = self.project(view, focal, pos)
            if not sensor:
                prev = None
                back = 2.2
                for s in np.arange(max(ms.t0, t - back), t - .07, .03):
                    q = self.project(view, focal, ms.at(ms.pos[k], s))
                    if on(q, W) and prev:
                        d.line([prev, q], fill=(*col, int(210 * (1 - (t - s) / back))), width=lw + 1)
                    prev = q if on(q, W) else None
            c = ms.active_command(uid, t)
            if c and p and not sensor:
                q = self.project(view, focal, (c["x"], c["y"], self.tz[c["tgt"]]))
                if on(p, W) and on(q, W):
                    n = max(2, int(math.dist(p, q) / (14 * u)))
                    for j in range(0, n, 2):
                        A = [p[i] + (q[i] - p[i]) * j / n for i in (0, 1)]
                        B = [p[i] + (q[i] - p[i]) * min(1, (j + .8) / n) for i in (0, 1)]
                        d.line([*A, *B], fill=(*col, 150), width=lw)
            if not on(p, 40):
                continue
            depth = -(view[2, :3] @ pos + view[2, 3])
            r = max(16 * u, 2.9 / depth * focal * W)
            corners(*p, r, col)
            lx, ly = p[0] + r + 8 * u, p[1] - r
            while any(abs(lx - a_) < 90 * u and abs(ly - b_) < 24 * u for a_, b_ in labels):
                ly += 6 * u
            labels.append((lx, ly))
            text(lx, ly, f"UAV-{uid}", col, 21)

        # frame furniture
        m = 46 * u
        name = {"CHASE": f"CHASE  UAV-{ms.ids[shot['uav']] if shot['uav'] is not None else ''}",
                "OVERWATCH": "OVERWATCH",
                "FORMATION": "FORMATION",
                "SENSOR": f"EO SENSOR  UAV-{ms.ids[shot['uav'] or 0]}"}[shot["name"]]
        text(m, m, name, f=34)
        text(m, m + 44 * u, f"SIM TIME {t:06.2f} s", f=26)
        L_ = 34 * u
        for sx, x in ((1, m * .55), (-1, W - m * .55)):
            for sy, y in ((1, m * .55), (-1, H - m * .55)):
                d.line([(x + sx * L_, y), (x, y), (x, y + sy * L_)], fill=(*white, 170), width=lw)

        # flight data straight from the logs (at most six rows)
        rows = list(enumerate(ms.ids))[:6]
        y0 = H - m - (len(rows) + 1) * 30 * u
        d.rectangle([m - 12 * u, y0 - 10 * u, m + 615 * u, H - m + 4 * u], fill=(6, 12, 8, 120))
        text(m, y0, "ID        X       Y   HDG   SPD  TARGET", white, 21, 170)
        for r, (k, uid) in enumerate(rows):
            x, y = ms.at(ms.pos[k], t)[:2]
            hdg = (90 - math.degrees(ms.at(ms.az[k], t))) % 360       # compass, +Y north
            c = ms.active_command(uid, t)
            tg = "--"
            if c:
                tg = f"{c['tgt'] + 1:02d}" + (" OVERFLOWN" if c["over"] is not None and t >= c["over"] else "")
            text(m, y0 + (r + 1) * 30 * u,
                 f"UAV-{uid:<2d}{x:8.1f}{y:8.1f}  {hdg:03.0f}  {ms.at(ms.speed[k], t):4.0f}  {tg}", col_of[uid], 21)

        self._map(d, t, col_of, active, W - m, H - m, 250 * u, lw)

        if sensor:
            cx, cy = W / 2, H / 2
            for a_, b_ in ((60, 190),):
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    d.line([(cx + dx * a_ * u, cy + dy * a_ * u), (cx + dx * b_ * u, cy + dy * b_ * u)],
                           fill=(*white, 220), width=lw)
            corners(cx, cy, 300 * u, white, 200)
            c = ms.active_command(ms.ids[shot["uav"]], t)
            if c:
                rng = np.linalg.norm(ms.at(ms.pos[shot["uav"]], t) - (c["x"], c["y"], 0))
                text(cx, cy + 325 * u, f"TGT {c['tgt'] + 1:02d}   X {c['x']:.1f}  Y {c['y']:.1f}   RNG {rng:.0f} m",
                     white, 26, anchor="ma")

    def _map(self, d, t, col_of, active, x1, y1, s, lw):
        """Top-down map of the raw logged tracks, bottom right."""
        ms = self.ms
        k = s / (2.15 * ms.radius)
        cx, cy = x1 - s / 2, y1 - s / 2

        def P(x, y):
            return cx + (x - ms.center[0]) * k, cy - (y - ms.center[1]) * k
        d.rectangle([x1 - s, y1 - s, x1, y1], fill=(6, 12, 8, 120), outline=(225, 235, 225, 150), width=max(1, lw - 1))
        for i, (x, y) in enumerate(ms.targets):
            px, py = P(x, y)
            r = s * (.024 if i in active else .013)
            col = col_of[active[i][0][0]] if i in active else (225, 235, 225)
            d.polygon([(px, py - r), (px + r, py), (px, py + r), (px - r, py)], outline=(*col, 230),
                      width=max(1, lw - 1))
        for j, uid in enumerate(ms.ids):
            i = ms.index(t)
            tr = [P(*q) for q in ms.pos[j][max(0, i - 300):i + 1:4, :2]]
            if len(tr) > 1:
                d.line(tr, fill=(*col_of[uid], 150), width=max(1, lw - 1))
            px, py = P(*ms.pos[j][i, :2])
            a = ms.az[j][i]
            tri = [(px + s * .036 * math.cos(a + o) * q, py - s * .036 * math.sin(a + o) * q)
                   for o, q in ((0, 1), (2.5, .8), (-2.5, .8))]
            d.polygon(tri, fill=(*col_of[uid], 255))


# ═════════════════════════════ 6. MAIN ══════════════════════════════════

def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            sys.exit("ffmpeg not found. Install it, or: pip install imageio-ffmpeg")
    return exe


def main():
    ap = argparse.ArgumentParser(description="Render the UAV logs as a photorealistic 3D video.")
    ap.add_argument("--logs", default=Path(__file__).resolve().parent, help="folder with UAV*.txt (default: this one)")
    ap.add_argument("-o", "--output", help="output file (default: uav_scene.mp4 / uav_still.png)")
    ap.add_argument("--quality", choices=("draft", "normal", "high"), default="normal")
    ap.add_argument("--speed", type=float, default=.5, help="playback speed; 0.5 = half speed (default), 1 = real time")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--width", type=int, default=1920, help="output width, 16:9")
    ap.add_argument("--altitude", type=float, help="metres; default is Z0 from SimParams.ini")
    ap.add_argument("--separation", type=float, default=6, help="vertical gap between UAVs in metres")
    ap.add_argument("--no-hud", action="store_true", help="clean picture without overlay")
    ap.add_argument("--still", type=float, nargs="+", metavar="T", help="render PNG(s) at these simulation times only")
    ap.add_argument("--samples", type=int, help="override samples per pixel")
    ap.add_argument("--render-scale", type=float, help="render at this fraction of the width, then upscale")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    a = ap.parse_args()
    if a.speed <= 0 or a.fps <= 0:
        ap.error("--speed and --fps must be positive")
    a.width -= a.width % 32

    try:
        import bpy  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as e:
        sys.exit(f"Missing package ({e.name}). Run: pip install -r requirements-render.txt  (needs Python 3.13)")
    ffmpeg = None if a.still else find_ffmpeg()

    print(f"Reading logs from {Path(a.logs).resolve()}")
    ms = Mission(a.logs, a.altitude, a.separation)
    times = np.arange(ms.t0, ms.t1, a.speed / a.fps)
    if len(times) < 2:
        sys.exit("The logged flight is too short to make a video")
    shots = plan_shots(ms, times)
    print("Building scene ...")
    scene = Scene(ms, a)
    scene.animate(times, shots)
    size = (a.width, a.width * 9 // 16)
    over = Overlay(ms, scene, size, not a.no_hud)

    def frame(f, tmp):
        si = next(i for i, s in enumerate(shots) if s["f0"] <= f < s["f1"])
        view, focal = scene.render(int(f), si, tmp)
        return over.finish(tmp, float(times[f]), view, focal, shots[si])

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "frame.png"
        if a.still:
            out = Path(a.output or "uav_still.png")
            for t in a.still:
                f = int(np.argmin(np.abs(times - t)))
                p = out if len(a.still) == 1 else out.with_stem(f"{out.stem}_{t:g}")
                frame(f, tmp).save(p)
                print("Saved", p)
            return
        out = Path(a.output or "uav_scene.mp4")
        part = out.with_name(out.stem + ".part" + out.suffix)     # never leave a broken video
        enc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
             "-crf", "19", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)],
            stdin=subprocess.PIPE)
        start = time.time()
        for f in range(len(times)):
            enc.stdin.write(frame(f, tmp).tobytes())
            el = time.time() - start
            print(f"PROGRESS {f + 1}/{len(times)}  {el / 60:.1f} min, about "
                  f"{el / (f + 1) * (len(times) - f - 1) / 60:.0f} min left", flush=True)
        enc.stdin.close()
        if enc.wait():
            sys.exit("ffmpeg failed")
        part.replace(out)
        print("Saved", out.resolve())


if __name__ == "__main__":
    main()
