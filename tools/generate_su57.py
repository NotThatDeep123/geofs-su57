"""Procedural Sukhoi Su-57 Felon 3D model generator for GeoFS 4.0 (.glb).

Drafting coordinates (right-handed, meters, origin near CG):
  +X = forward (nose)
  +Y = left (port wing)
  +Z = up

Exported to glTF 2.0 Y-up (proper right-handed rotation, det = +1):
  glTF X = -Y  (starboard / right)
  glTF Y =  Z  (up)
  glTF Z = -X  (aft / tail; nose points along -Z)
"""
import os
import math
import numpy as np
from png_utils import save_png
from glb_writer import write_glb
from preview_render import render_contact_sheet


# ---------------------------------------------------------------------------
# Coordinate conversion helpers
# ---------------------------------------------------------------------------
def to_gltf(arr: np.ndarray) -> np.ndarray:
    """Convert drafting (x_fwd, y_left, z_up) -> glTF (x_right, y_up, z_back)."""
    a = np.asarray(arr, dtype=np.float32)
    out = np.empty_like(a)
    out[..., 0] = -a[..., 1]
    out[..., 1] = a[..., 2]
    out[..., 2] = -a[..., 0]
    return out


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------
def compute_vertex_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    tris = np.asarray(idx, dtype=np.int32).reshape(-1, 3)
    nrm = np.zeros_like(pos)
    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(nrm, tris[:, 0], fn)
    np.add.at(nrm, tris[:, 1], fn)
    np.add.at(nrm, tris[:, 2], fn)
    mag = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(mag > 1e-10, nrm / np.maximum(mag, 1e-10), np.array([0.0, 0.0, 1.0]))
    return nrm.astype(np.float32)


def planar_camo_uvs(pos: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Map world (x, y) to top half [0..0.48] or bottom half [0.52..1] of camo atlas."""
    u = np.clip((pos[:, 0] + 10.2) / 20.4, 0.004, 0.996)
    v_local = np.clip((pos[:, 1] + 7.3) / 14.6, 0.004, 0.996)
    # Use slight margin from 0.5 seam so filtered sampling never bleeds across halves
    is_bottom = nrm[:, 2] < -0.25
    v = np.where(is_bottom, 0.52 + 0.47 * v_local, 0.01 + 0.47 * v_local)
    return np.stack([u, v], axis=-1).astype(np.float32)


def merge_meshes(items):
    pos_list, nrm_list, uv_list, idx_list = [], [], [], []
    base = 0
    for p, n, u, idx in items:
        p = np.asarray(p, dtype=np.float32)
        n = np.asarray(n, dtype=np.float32)
        u = np.asarray(u, dtype=np.float32)
        idx = np.asarray(idx, dtype=np.uint32).reshape(-1)
        pos_list.append(p)
        nrm_list.append(n)
        uv_list.append(u)
        idx_list.append(idx + base)
        base += p.shape[0]
    return (
        np.concatenate(pos_list, axis=0),
        np.concatenate(nrm_list, axis=0),
        np.concatenate(uv_list, axis=0),
        np.concatenate(idx_list, axis=0),
    )


def loft_rings(rings: list, close_loop: bool = True, cap_start: bool = False, cap_end: bool = False,
               uv_fn=None):
    """Build a mesh from a list of (K, 3) rings."""
    rings = [np.asarray(r, dtype=np.float64) for r in rings]
    ns = len(rings)
    k = rings[0].shape[0]
    verts = np.concatenate(rings, axis=0)
    tris = []
    wrap = k if close_loop else k - 1
    for i in range(ns - 1):
        r0 = i * k
        r1 = (i + 1) * k
        for j in range(wrap):
            jn = (j + 1) % k
            tris.append([r0 + j, r1 + j, r1 + jn])
            tris.append([r0 + j, r1 + jn, r0 + jn])

    extra_verts = []
    next_idx = verts.shape[0]
    if cap_start:
        c = rings[0].mean(axis=0)
        extra_verts.append(c)
        ci = next_idx
        next_idx += 1
        for j in range(wrap):
            jn = (j + 1) % k
            tris.append([ci, jn, j])
    if cap_end:
        c = rings[-1].mean(axis=0)
        extra_verts.append(c)
        ci = next_idx
        next_idx += 1
        base = (ns - 1) * k
        for j in range(wrap):
            jn = (j + 1) % k
            tris.append([ci, base + j, base + jn])

    if extra_verts:
        verts = np.concatenate([verts, np.asarray(extra_verts, dtype=np.float64)], axis=0)
    idx = np.asarray(tris, dtype=np.uint32).reshape(-1)
    nrm = compute_vertex_normals(verts, idx)
    if uv_fn is not None:
        uvs = uv_fn(verts, nrm)
    else:
        uvs = planar_camo_uvs(verts, nrm)
    return verts.astype(np.float32), nrm, uvs, idx


def make_airfoil_section(chord: float, thickness: float, camber: float = 0.012,
                         n_half: int = 14) -> np.ndarray:
    """Sharp supersonic diamond-blended airfoil in (u_chord [0..1], z_rel)."""
    t = np.linspace(0.0, 1.0, n_half)
    # Cosine spacing concentrates verts near leading & trailing edges
    xc = 0.5 * (1.0 - np.cos(np.pi * t))
    # Smooth supersonic biconvex thickness envelope
    half_t = 0.5 * thickness * (4.0 * xc * (1.0 - xc)) ** 0.72
    # Subtle sharp diamond shoulder near mid-chord
    half_t = half_t * (0.85 + 0.15 * np.sin(np.pi * xc))
    yc = camber * chord * np.sin(np.pi * xc)
    xu = xc
    zu = yc + half_t
    xl = xc[::-1][1:-1]
    zl = (yc - half_t)[::-1][1:-1]
    u = np.concatenate([xu, xl])
    z = np.concatenate([zu, zl])
    return np.stack([u, z], axis=-1)


def build_lofted_surface(stations: list, n_half: int = 14, uv_fn=None, cap_tip: bool = True):
    """Build a wing / stabilator / fin from stations: (x_le, y, z_offset, chord, thickness, camber, twist_deg, tilt_fn)."""
    rings = []
    sec_cache = None
    for st in stations:
        x_le, y, z, chord, thick, camber = st[:6]
        prof = make_airfoil_section(chord, thick, camber=camber, n_half=n_half)
        u, pz = prof[:, 0], prof[:, 1]
        x = x_le - u * chord
        yy = np.full_like(x, y)
        zz = np.full_like(x, z) + pz
        rings.append(np.stack([x, yy, zz], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=cap_tip, uv_fn=uv_fn)


def mirror_y(mesh_tuple):
    """Mirror a mesh across Y=0 while flipping winding so normals stay outward."""
    p, n, u, idx = mesh_tuple
    pm = p.copy()
    pm[:, 1] = -pm[:, 1]
    nm = n.copy()
    nm[:, 1] = -nm[:, 1]
    im = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
    return pm, nm, u.copy(), im


def catmull_rom_resample(points: np.ndarray, n_out: int) -> np.ndarray:
    """Smoothly resample a polyline of shape (M, D) to (n_out, D)."""
    pts = np.asarray(points, dtype=np.float64)
    m = pts.shape[0]
    if m < 2 or n_out <= m:
        return pts
    # Parameterize by arc length in first col (x) for monotonic fuselage stations
    s_in = np.linspace(0.0, 1.0, m)
    s_out = np.linspace(0.0, 1.0, n_out)
    out = np.empty((n_out, pts.shape[1]), dtype=np.float64)
    for col in range(pts.shape[1]):
        vals = pts[:, col]
        # Simple padded Catmull-Rom spline
        ext = np.concatenate([[2 * vals[0] - vals[1]], vals, [2 * vals[-1] - vals[-2]]])
        for i, s in enumerate(s_out):
            f = s * (m - 1)
            k = min(int(math.floor(f)), m - 2)
            t = f - k
            p0, p1, p2, p3 = ext[k], ext[k + 1], ext[k + 2], ext[k + 3]
            t2, t3 = t * t, t * t * t
            out[i, col] = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
    return out


# ---------------------------------------------------------------------------
# Su-57 component builders
# ---------------------------------------------------------------------------
def build_fuselage():
    """Lifting-body stealth fuselage with sharp horizontal chine and central tail sting."""
    # (x, half_width, z_top, z_bot, z_chine, top_flatness, bot_flatness, chine_pinch)
    raw = np.array([
        [10.05, 0.015,  0.045,  0.015,  0.030, 0.80, 0.80, 0.25],  # nose tip
        [ 9.65, 0.200,  0.165, -0.105,  0.025, 0.82, 0.85, 0.50],
        [ 9.00, 0.420,  0.320, -0.245,  0.020, 0.84, 0.88, 0.65],
        [ 8.15, 0.640,  0.485, -0.375,  0.025, 0.85, 0.90, 0.72],
        [ 7.15, 0.840,  0.635, -0.460,  0.040, 0.86, 0.94, 0.80],  # end of radome
        [ 6.10, 1.010,  0.765, -0.505,  0.060, 0.86, 1.05, 0.85],  # windshield front
        [ 4.95, 1.240,  0.845, -0.530,  0.080, 0.90, 1.20, 0.88],  # cockpit mid
        [ 3.65, 1.620,  0.860, -0.550,  0.100, 1.05, 1.35, 0.90],  # behind cockpit / LERX start
        [ 2.25, 2.020,  0.825, -0.565,  0.100, 1.20, 1.55, 0.92],  # LEVCON shoulder
        [ 0.65, 2.260,  0.765, -0.575,  0.085, 1.35, 1.75, 0.92],  # center lifting body
        [-1.30, 2.300,  0.700, -0.565,  0.065, 1.45, 1.80, 0.90],  # weapons bay mid
        [-3.40, 2.220,  0.635, -0.530,  0.050, 1.45, 1.75, 0.86],  # aft wing root
        [-5.10, 2.020,  0.555, -0.455,  0.045, 1.35, 1.60, 0.80],  # transitioning to booms
        [-6.35, 1.420,  0.470, -0.355,  0.050, 1.15, 1.35, 0.72],  # narrowing between nozzles
        [-7.35, 0.660,  0.395, -0.255,  0.060, 0.95, 1.05, 0.58],  # tail sting root
        [-8.40, 0.420,  0.315, -0.165,  0.075, 0.90, 0.95, 0.45],
        [-9.35, 0.250,  0.240, -0.070,  0.085, 0.85, 0.85, 0.35],
        [-10.05, 0.085, 0.165,  0.030,  0.095, 0.80, 0.80, 0.25],  # tail sting tip (ECM)
    ], dtype=np.float64)

    stations = catmull_rom_resample(raw, 48)
    n_theta = 40
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ct = np.cos(theta)
    st = np.sin(theta)

    rings = []
    for row in stations:
        x, hw, zt, zb, zc, top_p, bot_p, pinch = row
        hw = max(hw, 0.01)
        # Keep slight dorsal cockpit/spine ridge along centerline
        ridge = 0.0
        if -5.5 < x < 3.6:
            ridge = 0.24 * math.sin(math.pi * (x + 5.5) / 9.1) ** 1.25
        y = hw * np.sign(ct) * (np.abs(ct) ** (1.0 - 0.14 * pinch))
        z = np.empty_like(theta)
        upper = st >= 0.0
        su = np.maximum(st[upper], 0.0)
        sl = np.maximum(-st[~upper], 0.0)
        # Superellipse-shaped upper loft + sharp chine pinch near y=±hw
        top_amp = max(zt - zc, 0.01)
        bot_amp = max(zc - zb, 0.01)
        z_up = zc + top_amp * (su ** (1.0 / max(top_p, 0.55)))
        # Add central spine ridge tapering nicely toward centerline
        y_frac = np.abs(ct[upper])
        spine = ridge * (np.maximum(0.0, 1.0 - (y_frac / 0.42) ** 2) ** 1.8)
        z[upper] = z_up + spine
        z[~upper] = zc - bot_amp * (sl ** (1.0 / max(bot_p, 0.55)))
        rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))

    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True)


def build_radome_tip():
    """Subtle slightly darker dielectric nosecone cap (x = 7.1 to 10.07) — separate mat for sharp contrast."""
    # Just use the nose stations slightly offset outward by 0.008 m so it never z-fights
    raw = np.array([
        [10.07, 0.016,  0.046,  0.014,  0.030, 0.80, 0.80, 0.25],
        [ 9.65, 0.206,  0.171, -0.111,  0.025, 0.82, 0.85, 0.50],
        [ 9.00, 0.426,  0.326, -0.251,  0.020, 0.84, 0.88, 0.65],
        [ 8.15, 0.646,  0.491, -0.381,  0.025, 0.85, 0.90, 0.72],
        [ 7.18, 0.842,  0.638, -0.464,  0.040, 0.86, 0.94, 0.80],
    ], dtype=np.float64)
    stations = catmull_rom_resample(raw, 16)
    n_theta = 32
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    rings = []
    for x, hw, zt, zb, zc, top_p, bot_p, pinch in stations:
        y = hw * np.sign(ct) * (np.abs(ct) ** (1.0 - 0.14 * pinch))
        z = np.empty_like(theta)
        upper = st >= 0.0
        z[upper] = zc + (zt - zc) * (np.maximum(st[upper], 0.0) ** (1.0 / top_p))
        z[~upper] = zc - (zc - zb) * (np.maximum(-st[~upper], 0.0) ** (1.0 / bot_p))
        rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=False)


def build_canopy():
    """Sleek teardrop smoked-gold stealth bubble canopy + frame arch + seat + dark sill fairing."""
    raw = np.array([
        [6.18, 0.04, 0.74, 0.77],
        [5.78, 0.27, 0.75, 0.96],
        [5.18, 0.43, 0.77, 1.25],
        [4.42, 0.49, 0.78, 1.46],
        [3.60, 0.46, 0.77, 1.44],
        [2.75, 0.37, 0.76, 1.26],
        [1.92, 0.24, 0.76, 1.02],
        [1.25, 0.06, 0.76, 0.84],
    ], dtype=np.float64)
    stations = catmull_rom_resample(raw, 24)
    n_arc = 24
    phi = np.linspace(0.0, np.pi, n_arc)
    rings = []
    for x, hw, zb, zp in stations:
        y = hw * np.cos(phi)
        z = zb + (zp - zb) * (np.sin(phi) ** 0.82)
        rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    glass = loft_rings(rings, close_loop=False, cap_start=True, cap_end=True)

    # Canopy bow frame arch separating windshield from clamshell
    frame_rings = []
    for dx in (-0.05, 0.0, 0.05):
        x = 4.65 + dx
        hw = 0.506
        zb = 0.77
        zp = 1.452
        y = hw * np.cos(phi)
        z = zb + (zp - zb) * (np.sin(phi) ** 0.82)
        frame_rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    arch = loft_rings(frame_rings, close_loop=False, cap_start=False, cap_end=False)

    # Cockpit headrest / ejection seat silhouette inside glass
    seat_raw = np.array([
        [4.12, 0.18, 0.80, 1.24],
        [3.84, 0.21, 0.80, 1.28],
        [3.54, 0.16, 0.80, 1.18],
    ], dtype=np.float64)
    s_rings = []
    for x, hw, zb, zp in seat_raw:
        t = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        y = hw * np.cos(t)
        z = 0.5 * (zb + zp) + 0.5 * (zp - zb) * np.sin(t)
        s_rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    seat = loft_rings(s_rings, close_loop=True, cap_start=True, cap_end=True)

    return glass, arch, seat


def build_irst_sensor():
    """Signature 101KS-V IRST electro-optical turret dome ahead of windshield."""
    base = build_sphere((6.40, 0.12, 0.75), radius=0.115, n_lat=8, n_lon=14)
    return base


def build_nacelle(side: int = 1):
    """Widely-spaced engine tunnel nacelle (side = +1 port/left, -1 starboard/right)."""
    yc = side * 1.48
    # (x, ry, z_center, rz_top, rz_bot)
    raw = np.array([
        [ 2.55, 0.52, -0.22, 0.34, 0.32],
        [ 1.70, 0.64, -0.18, 0.44, 0.38],
        [ 0.20, 0.72, -0.12, 0.54, 0.44],
        [-1.80, 0.75, -0.07, 0.60, 0.46],
        [-4.00, 0.74, -0.03, 0.60, 0.47],
        [-5.70, 0.68, -0.01, 0.56, 0.47],
        [-6.95, 0.60,  0.00, 0.54, 0.50],  # nozzle shroud lip
    ], dtype=np.float64)
    stations = catmull_rom_resample(raw, 22)
    n_t = 28
    th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    rings = []
    for x, ry, zc, rzt, rzb in stations:
        y = yc + ry * ct
        su = np.maximum(st, 0.0)
        sl = np.maximum(-st, 0.0)
        z = np.where(st >= 0.0, zc + rzt * (su ** 0.90), zc - rzb * (sl ** 0.92))
        rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=False, cap_end=True)


def build_intake(side: int = 1):
    """Beveled parallelogram S-duct intake with raked stealth splitter lip and dark recessed duct."""
    yc = side * 1.48
    # Outer cowl: slant the upper lip forward (x=3.05), lower lip back (x=2.25)
    # 4 rounded-corner stealth rectangle points in (dy, dz)
    def rect_ring(x_top, x_bot, half_w, z_top, z_bot, slant=0.14):
        pts = [
            (x_top, -side * (half_w - slant), z_top),
            (x_top,  side * (half_w + 0.02), z_top - 0.04),
            (x_top - 0.05, side * (half_w + 0.04), 0.5 * (z_top + z_bot)),
            (x_bot,  side * (half_w - 0.05), z_bot),
            (x_bot, -side * (half_w + 0.04), z_bot + 0.04),
            (x_bot + 0.08, -side * (half_w + 0.06), 0.5 * (z_top + z_bot) + 0.02),
        ]
        # Ensure consistent outward winding for both sides
        pts = pts[::-1]
        if side < 0:
            pts = pts[::-1]
        arr = np.asarray(pts, dtype=np.float64)
        arr[:, 1] += yc
        return arr

    outer_rings = [
        rect_ring(3.05, 2.25, 0.54,  0.08, -0.58, 0.14),
        rect_ring(2.35, 1.85, 0.62,  0.14, -0.60, 0.12),
        rect_ring(1.20, 1.00, 0.68,  0.22, -0.58, 0.08),
        rect_ring(-0.20, -0.20, 0.72, 0.28, -0.54, 0.06),
    ]
    outer = loft_rings(outer_rings, close_loop=True, cap_start=False, cap_end=True)

    # Dark recessed interior mouth inset inside outer cowl, capped at front-bottom so nothing peeks below belly
    inner_rings = [
        rect_ring(2.90, 2.38, 0.40, -0.02, -0.44, 0.10),
        rect_ring(2.15, 2.10, 0.34, -0.04, -0.36, 0.08),
    ]
    inner = loft_rings(inner_rings, close_loop=True, cap_start=False, cap_end=True)
    return outer, inner


def build_nozzle(side: int = 1):
    """AL-41F1 / Izdeliye-30 titanium collar + 12-petal serrated thrust-vectoring nozzle + glow disk."""
    yc = side * 1.48
    zc = 0.00
    n_t = 36
    th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    # Alternating chevron teeth along the exhaust lip (12 petals)
    sawtooth = 0.16 * np.abs(np.cos(6.0 * th))

    # Stations from shroud collar -> titanium turkey feathers -> serrated exit -> recessed dark wall
    rings = []
    # (x_base, radius, tooth_scale)
    spec = [
        (-6.80, 0.59, 0.0),
        (-7.25, 0.56, 0.0),
        (-7.68, 0.52, 0.0),
        (-8.22, 0.44, 1.0),  # serrated outer rim
        (-8.12, 0.39, 0.45), # thick inner rim lip
        (-7.35, 0.38, 0.0),  # deep exhaust interior
    ]
    for xb, rad, ts in spec:
        x = np.full_like(th, xb) - ts * sawtooth
        # Subtle radial petal fluting
        petal = 1.0 + (0.025 if ts >= 0 else 0.0) * np.cos(12.0 * th)
        r = rad * petal
        y = yc + r * ct
        z = zc + r * st
        rings.append(np.stack([x, y, z], axis=-1))

    # Custom cylindrical UVs for metallic streaks
    def nozzle_uv(v, n):
        ang = np.arctan2(v[:, 2] - zc, v[:, 1] - yc)
        u = (ang + np.pi) / (2.0 * np.pi)
        w = np.clip((-v[:, 0] - 6.75) / 1.75, 0.0, 1.0)
        return np.stack([u, w], axis=-1).astype(np.float32)

    nozzle = loft_rings(rings, close_loop=True, cap_start=False, cap_end=True, uv_fn=nozzle_uv)

    # Afterburner core glow disk recessed inside nozzle
    ab_ring0 = np.stack([
        np.full_like(th, -7.42),
        yc + 0.35 * ct,
        zc + 0.35 * st,
    ], axis=-1)
    ab_ring1 = np.stack([
        np.full_like(th, -7.75),
        yc + 0.24 * ct,
        zc + 0.24 * st,
    ], axis=-1)
    afterburner = loft_rings([ab_ring0, ab_ring1], close_loop=True, cap_start=True, cap_end=True, uv_fn=nozzle_uv)
    return nozzle, afterburner


def build_wing(side: int = 1):
    """Main trapezoidal diamond stealth wing (total span 14.1 m, ±7.05 m) with subtle forward-swept TE."""
    stations = [
        # (x_le, y, z, chord, thickness, camber)
        ( 2.15, side * 1.92, 0.09, 7.70, 0.38, 0.012),
        ( 0.60, side * 3.05, 0.05, 6.02, 0.29, 0.011),
        (-1.05, side * 4.38, 0.01, 4.30, 0.20, 0.010),
        (-2.65, side * 5.75, -0.02, 2.62, 0.125, 0.008),
        (-4.05, side * 7.05, -0.06, 1.12, 0.072, 0.006),
    ]
    if side < 0:
        stations = stations[::-1]
    return build_lofted_surface(stations, n_half=14)


def build_levcon(side: int = 1):
    """Signature Su-57 Leading-Edge Vortex Controllers (LEVCON) ahead of wing roots."""
    stations = [
        ( 4.80, side * 1.28, 0.25, 3.10, 0.13, 0.004),
        ( 3.85, side * 1.76, 0.19, 2.25, 0.095, 0.004),
        ( 2.85, side * 2.20, 0.13, 1.35, 0.065, 0.003),
    ]
    if side < 0:
        stations = stations[::-1]
    return build_lofted_surface(stations, n_half=10)


def build_hstab(side: int = 1):
    """All-moving horizontal stabilators mounted low outboard of the engine nozzles."""
    stations = [
        (-5.70, side * 2.10, -0.02, 2.55, 0.14, 0.002),
        (-6.75, side * 3.35, -0.05, 1.80, 0.10, 0.002),
        (-7.80, side * 4.78, -0.09, 1.00, 0.062, 0.001),
    ]
    if side < 0:
        stations = stations[::-1]
    return build_lofted_surface(stations, n_half=12)


def build_vstab(side: int = 1):
    """All-moving vertical stabilizers canted outward at ~28 degrees."""
    cant = math.radians(28.0)
    y0, z0 = side * 1.88, 0.30
    stations = [
        # (x_le, span_dist, chord, thickness)
        (-4.85, 0.00, 2.55, 0.15),
        (-5.55, 0.85, 2.08, 0.12),
        (-6.25, 1.75, 1.60, 0.092),
        (-6.85, 2.52, 1.15, 0.065),
    ]
    rings = []
    for x_le, h, chord, thick in stations:
        prof = make_airfoil_section(chord, thick, camber=0.0, n_half=10)
        u, pt = prof[:, 0], prof[:, 1]
        x = x_le - u * chord
        # Span direction tilts outward along (side * sin(cant), cos(cant)); thickness is perpendicular
        ny = math.cos(cant)
        nz = -side * math.sin(cant)
        y = y0 + side * h * math.sin(cant) + pt * ny
        z = z0 + h * math.cos(cant) + pt * nz
        rings.append(np.stack([x, y, z], axis=-1))

    rings = rings[::-1]

    def vstab_uv(v, n):
        # Local chord/span coordinates for crisp red-star tail decal + camo
        h = (v[:, 2] - z0) / (2.52 * math.cos(cant))
        x_le_h = -4.85 + h * (-6.85 - (-4.85))
        ch_h = 2.55 + h * (1.15 - 2.55)
        u = np.clip((x_le_h - v[:, 0]) / np.maximum(ch_h, 0.3), 0.0, 1.0)
        return np.stack([u, np.clip(h, 0.0, 1.0)], axis=-1).astype(np.float32)

    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True, uv_fn=vstab_uv)


def build_sphere(center, radius=0.075, n_lat=8, n_lon=12):
    cx, cy, cz = center
    rings = []
    for i in range(1, n_lat):
        phi = -0.5 * np.pi + np.pi * (i / n_lat)
        th = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        r = radius * math.cos(phi)
        x = cx + r * np.cos(th)
        y = cy + r * np.sin(th)
        z = cz + np.full_like(th, radius * math.sin(phi))
        rings.append(np.stack([x, y, z], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True)


# ---------------------------------------------------------------------------
# Procedural Su-57 "Pixel" Digital Camouflage & PBR Textures
# ---------------------------------------------------------------------------
def _value_noise(h: int, w: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, h // scale + 2)
    gw = max(2, w // scale + 2)
    grid = rng.random((gh, gw), dtype=np.float32)
    yy = np.linspace(0, gh - 1.001, h, dtype=np.float32)
    xx = np.linspace(0, gw - 1.001, w, dtype=np.float32)
    yi = yy.astype(np.int32)
    xi = xx.astype(np.int32)
    yf = (yy - yi)[:, None]
    xf = (xx - xi)[None, :]
    # Nearest/blocky blend for authentic crisp pixel camo look
    v00 = grid[yi[:, None], xi[None, :]]
    v01 = grid[yi[:, None], xi[None, :] + 1]
    v10 = grid[yi[:, None] + 1, xi[None, :]]
    v11 = grid[yi[:, None] + 1, xi[None, :] + 1]
    top = v00 * (1.0 - xf) + v01 * xf
    bot = v10 * (1.0 - xf) + v11 * xf
    return top * (1.0 - yf) + bot * yf


def generate_textures():
    rng = np.random.default_rng(57057)
    H, W = 1024, 1024

    # Upper/lower atlas: top half [0..512] dorsal pixel camo, bottom half [512..1024] light ice-blue underside
    # Quantize coordinates to create signature Su-57 blocky digital pixels!
    pix = 8
    sh = (H // 2 + pix - 1) // pix
    sw = (W + pix - 1) // pix
    n_coarse = _value_noise(sh, sw, 14, rng)
    n_mid = _value_noise(sh, sw, 7, rng)
    n_fine = _value_noise(sh, sw, 3, rng)
    field_small = 0.50 * n_coarse + 0.32 * n_mid + 0.18 * n_fine
    field = np.repeat(np.repeat(field_small, pix, axis=0), pix, axis=1)
    field = field[:H // 2, :W]

    # Symmetric Russian Aerospace Forces "Shark" silhouette dark dorsal pattern
    uu = np.linspace(-10.2, 10.2, W, dtype=np.float32)[None, :]
    vv = np.linspace(-7.3, 7.3, H // 2, dtype=np.float32)[:, None]
    sym_bias = (
        0.18 * np.exp(-((vv / 2.6) ** 2)) * np.exp(-(((uu - 0.8) / 7.0) ** 2))
        + 0.10 * np.exp(-(((np.abs(vv) - 4.2) / 1.4) ** 2)) * np.exp(-(((uu + 2.0) / 3.5) ** 2))
    )
    field = field + sym_bias

    # Authentic Russian Aerospace Forces Su-57 digital splinter palette (balanced, non-clipping)
    c_ice   = np.array([154, 174, 192], dtype=np.uint8)
    c_sky   = np.array([104, 132, 158], dtype=np.uint8)
    c_slate = np.array([ 62,  86, 110], dtype=np.uint8)
    c_dark  = np.array([ 36,  50,  66], dtype=np.uint8)
    c_ram   = np.array([ 54,  62,  72], dtype=np.uint8)
    c_belly = np.array([152, 174, 192], dtype=np.uint8)

    upper = np.empty((H // 2, W, 3), dtype=np.uint8)
    upper[:] = c_ice
    upper[field > 0.43] = c_sky
    upper[field > 0.56] = c_slate
    upper[field > 0.70] = c_dark

    # Crisp dark RAM leading-edge / wingtip dielectric stripes
    # Radome nose zone (u > 7.15)
    upper[:, uu[0] > 7.15] = c_ram
    # Wingtip accents
    wingtip_mask = (np.abs(vv[:, 0]) > 6.65)
    upper[wingtip_mask, :] = np.array([72, 82, 92], dtype=np.uint8)
    # Tail sting ECM cap
    upper[:, uu[0] < -9.35] = np.array([70, 78, 88], dtype=np.uint8)

    # Lower underside: clean light ice-blue with dark weapons bay outlines
    lower = np.broadcast_to(c_belly, (H // 2, W, 3)).copy()
    lower[:, uu[0] > 7.15] = c_ram
    lower[:, uu[0] < -9.35] = np.array([70, 78, 88], dtype=np.uint8)
    # Subtle tandem weapons bay seam rectangles on ventral centerline
    in_bay_y = (np.abs(vv) < 0.78)
    bay_edge_y = (np.abs(np.abs(vv) - 0.76) < 0.05) | (np.abs(vv) < 0.03)
    in_bay1_x = (uu > 0.0) & (uu < 3.0)
    in_bay2_x = (uu > -4.6) & (uu < -0.5)
    bay1_edge = ((np.abs(uu - 0.0) < 0.05) | (np.abs(uu - 3.0) < 0.05)) & in_bay_y
    bay2_edge = ((np.abs(uu + 4.6) < 0.05) | (np.abs(uu + 0.5) < 0.05)) & in_bay_y
    seam_mask = ((in_bay1_x | in_bay2_x) & bay_edge_y) | bay1_edge | bay2_edge
    lower[seam_mask] = (lower[seam_mask].astype(np.float32) * 0.65).astype(np.uint8)

    camo = np.concatenate([upper, lower], axis=0)

    # Subtle panel lines across whole atlas
    panel_mask = ((np.arange(H)[:, None] % 96 == 0) | (np.arange(W)[None, :] % 112 == 0))
    camo[panel_mask] = (camo[panel_mask].astype(np.float32) * 0.86).astype(np.uint8)

    # Subtle aircraft micro-grain so surfaces look painted, not flat plastic
    grain = rng.integers(-4, 5, size=(H, W, 1), dtype=np.int16)
    camo = np.clip(camo.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    # Metallic-Roughness texture (glTF uses G=roughness, B=metallic)
    mr = np.empty((H, W, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = 186  # roughness ~0.73 (semi-matte tactical stealth paint)
    mr[:, :, 2] = 28   # metallic ~0.11
    mr[panel_mask, 1] = 215

    # Vertical stabilizer texture (512x512) with pixel camo + Russian Aerospace Forces star
    vh, vw = 512, 512
    vn = _value_noise(vh // 8, vw // 8, 6, rng)
    vfield = np.repeat(np.repeat(vn, 8, axis=0), 8, axis=1)[:vh, :vw]
    vtex = np.empty((vh, vw, 3), dtype=np.uint8)
    vtex[:] = c_slate
    vtex[vfield < 0.42] = c_sky
    vtex[vfield > 0.60] = c_dark
    vtex[vfield < 0.25] = c_ice
    # Top tip band dark RAM
    vtex[int(vh * 0.90):, :] = c_ram
    # Draw crisp 5-point red star with white/blue outline near center
    sy, sx = np.mgrid[0:vh, 0:vw].astype(np.float32)
    cy, cx = vh * 0.42, vw * 0.50
    dy = sy - cy
    dx = sx - cx
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx) - 0.5 * np.pi  # point straight up
    # Star polar envelope
    sector = np.abs(np.mod(ang + np.pi / 5.0, 2.0 * np.pi / 5.0) - np.pi / 5.0)
    def star_mask(outer_r, inner_r):
        # Linear edge between outer tip (angle 0) and inner valley (angle pi/5)
        a = sector
        denom = inner_r * np.sin(np.pi / 5.0) * np.cos(a) + (outer_r - inner_r * np.cos(np.pi / 5.0)) * np.sin(a)
        edge = (outer_r * inner_r * np.sin(np.pi / 5.0)) / np.maximum(denom, 1e-4)
        return rr <= edge
    vtex[star_mask(92.0, 36.0)] = np.array([232, 238, 244], dtype=np.uint8)
    vtex[star_mask(78.0, 30.5)] = np.array([28, 66, 130], dtype=np.uint8)
    vtex[star_mask(64.0, 25.0)] = np.array([196, 36, 40], dtype=np.uint8)

    # Metallic heat-tinted titanium nozzle texture (256x512)
    nh, nw = 256, 512
    u_row = np.linspace(0.0, 1.0, nh, dtype=np.float32)[:, None]
    streak = _value_noise(nh, nw // 4, 8, rng)
    streak = np.repeat(streak, 4, axis=1)[:, :nw]
    # Cool brushed gunmetal -> heat-blued bronze -> dark sooty exit rim
    ntex = np.empty((nh, nw, 3), dtype=np.float32)
    ntex[:, :, 0] = 108 - 44 * u_row + 18 * np.sin(u_row * 6.0) + 18 * (streak - 0.5)
    ntex[:, :, 1] = 104 - 48 * u_row + 6 * np.sin(u_row * 5.0) + 14 * (streak - 0.5)
    ntex[:, :, 2] = 102 - 40 * u_row + 24 * np.sin(u_row * 4.0) + 14 * (streak - 0.5)
    # 12 crisp petal groove lines
    petal_groove = (np.arange(nw)[None, :] % (nw // 12)) < 3
    ntex[:, petal_groove[0], :] *= 0.45
    nozzle_tex = np.clip(ntex, 16, 200).astype(np.uint8)

    return {
        "camo_atlas": camo,
        "camo_mr": mr,
        "vstab_camo": vtex,
        "nozzle_metal": nozzle_tex,
    }


# ---------------------------------------------------------------------------
# Assemble full Su-57 model & export
# ---------------------------------------------------------------------------
def build_su57(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    textures = generate_textures()

    # Materials
    materials = [
        # 0: Tactical digital pixel camo (RAM matte)
        {
            "name": "Su57_PixelCamo",
            "_baseColorTexKey": "camo_atlas",
            "_metallicRoughnessTexKey": "camo_mr",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": True,
        },
        # 1: Radome / dark dielectric RAM
        {
            "name": "Su57_Radome",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.22, 0.25, 0.29, 1.0],
                "metallicFactor": 0.14,
                "roughnessFactor": 0.65,
            },
            "doubleSided": True,
        },
        # 2: Smoked gold-amber stealth ITO-coated canopy glass
        {
            "name": "Su57_CanopyGlass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.54, 0.44, 0.22, 0.90],
                "metallicFactor": 0.90,
                "roughnessFactor": 0.07,
            },
            "alphaMode": "BLEND",
            "doubleSided": True,
        },
        # 3: Dark canopy frame / interior tub / intake interior
        {
            "name": "Su57_DarkInterior",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.06, 0.07, 0.09, 1.0],
                "metallicFactor": 0.20,
                "roughnessFactor": 0.82,
            },
            "doubleSided": True,
        },
        # 4: Heat-tinted titanium engine nozzle
        {
            "name": "Su57_NozzleTitanium",
            "_baseColorTexKey": "nozzle_metal",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.88,
                "roughnessFactor": 0.34,
            },
            "doubleSided": True,
        },
        # 5: Vertical stabilizer camo + star
        {
            "name": "Su57_VStab",
            "_baseColorTexKey": "vstab_camo",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.12,
                "roughnessFactor": 0.72,
            },
            "doubleSided": True,
        },
        # 6: Afterburner glow
        {
            "name": "Su57_Afterburner",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.35, 0.55, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [0.85, 0.45, 0.18],
            "doubleSided": True,
        },
        # 7: Port navigation light (Red)
        {
            "name": "Su57_NavRed",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 0.12, 0.12, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [1.0, 0.08, 0.08],
        },
        # 8: Starboard navigation light (Green)
        {
            "name": "Su57_NavGreen",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.12, 1.0, 0.30, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [0.08, 1.0, 0.25],
        },
        # 9: Tail strobe / nav light (White)
        {
            "name": "Su57_NavWhite",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.2,
            },
            "emissiveFactor": [1.0, 0.98, 0.92],
        },
    ]

    # Build drafting-space components (name, (p, n, u, i), material_idx)
    canopy_glass, canopy_arch, cockpit_seat = build_canopy()
    intake_l_outer, intake_l_inner = build_intake(+1)
    intake_r_outer, intake_r_inner = build_intake(-1)
    nozzle_l, ab_l = build_nozzle(+1)
    nozzle_r, ab_r = build_nozzle(-1)

    raw_parts = [
        ("fuselage",          build_fuselage(),             0),
        ("radome",            build_radome_tip(),           1),
        ("irst_sensor",       build_irst_sensor(),          3),
        ("canopy_glass",      canopy_glass,                 2),
        ("canopy_frame",      canopy_arch,                  3),
        ("cockpit_seat",      cockpit_seat,                 3),
        ("nacelle_left",      build_nacelle(+1),            0),
        ("nacelle_right",     build_nacelle(-1),            0),
        ("intake_left",       intake_l_outer,               0),
        ("intake_left_duct",  intake_l_inner,               3),
        ("intake_right",      intake_r_outer,               0),
        ("intake_right_duct", intake_r_inner,               3),
        ("nozzle_left",       nozzle_l,                     4),
        ("nozzle_right",      nozzle_r,                     4),
        ("afterburner_left",  ab_l,                         6),
        ("afterburner_right", ab_r,                         6),
        ("wing_left",         build_wing(+1),               0),
        ("wing_right",        build_wing(-1),               0),
        ("levcon_left",       build_levcon(+1),             0),
        ("levcon_right",      build_levcon(-1),             0),
        ("hstab_left",        build_hstab(+1),              0),
        ("hstab_right",       build_hstab(-1),              0),
        ("vstab_left",        build_vstab(+1),              5),
        ("vstab_right",       build_vstab(-1),              5),
        ("nav_light_red",     build_sphere((-4.35, +7.05, -0.05), 0.085), 7),
        ("nav_light_green",   build_sphere((-4.35, -7.05, -0.05), 0.085), 8),
        ("nav_light_tail",    build_sphere((-10.02, 0.0, 0.14),   0.075), 9),
    ]

    # Stats
    total_verts = sum(p[1][0].shape[0] for p in raw_parts)
    total_tris = sum(p[1][3].size // 3 for p in raw_parts)
    all_pts = np.concatenate([p[1][0] for p in raw_parts], axis=0)
    bmin, bmax = all_pts.min(axis=0), all_pts.max(axis=0)
    print(f"Su-57 built: {len(raw_parts)} parts, {total_verts} verts, {total_tris} tris")
    print(f"Dimensions (m): L={bmax[0]-bmin[0]:.2f}m, W={bmax[1]-bmin[1]:.2f}m, H={bmax[2]-bmin[2]:.2f}m")

    # Export GLB in glTF Y-up space
    glb_parts = []
    for name, (pos, nrm, uv, idx), mat_idx in raw_parts:
        glb_parts.append({
            "name": name,
            "positions": to_gltf(pos),
            "normals": to_gltf(nrm),
            "uvs": uv,
            "indices": idx,
            "material": mat_idx,
        })

    models_dir = os.path.join(out_dir, "models")
    previews_dir = os.path.join(out_dir, "previews")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(previews_dir, exist_ok=True)

    glb_path = os.path.join(models_dir, "su57_felon.glb")
    glb_size = write_glb(glb_path, glb_parts, materials, textures)
    print(f"Exported GLB: {glb_path} ({glb_size / 1024:.1f} KB)")

    # Save camo preview texture too
    save_png(os.path.join(previews_dir, "camo_atlas_preview.png"), textures["camo_atlas"])
    save_png(os.path.join(previews_dir, "vstab_camo_preview.png"), textures["vstab_camo"])

    # Prepare software renderer meshes in drafting space (+X fwd, +Y left, +Z up)
    preview_meshes = []
    for name, (pos, nrm, uv, idx), mat_idx in raw_parts:
        mat = materials[mat_idx]
        pbr = mat["pbrMetallicRoughness"]
        tex_key = mat.get("_baseColorTexKey")
        preview_meshes.append({
            "positions": pos,
            "normals": nrm,
            "uvs": uv,
            "indices": idx,
            "texture": textures[tex_key] if tex_key else None,
            "base_color": pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0]),
            "metallic": pbr.get("metallicFactor", 0.1),
            "roughness": pbr.get("roughnessFactor", 0.7),
            "emissive": mat.get("emissiveFactor", [0.0, 0.0, 0.0]),
        })

    preview_path = os.path.join(previews_dir, "su57_preview.png")
    render_contact_sheet(preview_meshes, preview_path)


if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_su57(root_dir)
