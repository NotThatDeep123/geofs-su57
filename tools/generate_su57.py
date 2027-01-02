"""High-accuracy procedural Sukhoi Su-57 Felon ('01 Blue' production) 3D model generator (.glb).

Real-world dimensions matched:
  Length:              20.10 m (x = +10.05 nose tip .. -10.05 tail sting tip)
  Wingspan:            14.10 m (y = -7.05 starboard  .. +7.05 port)
  Height on gear:       4.60 m (z = -2.10 wheel base .. +2.50 fin tip)
  Wing LE sweep:        48 deg swept back
  Wing TE sweep:       -14 deg swept forward
  Total lifting area:  ~78 m^2
  Vertical tail cant:   27 deg outward
  Engine spacing:       2.56 m center-to-center (y = +-1.28 m)
  Intake mouth width:   ~0.90 m each, canted trapezoidal w/ RAM radar blocker
  Main gear track:      3.52 m (y = +-1.76 m)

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
from preview_render import render_view, render_contact_sheet


# ---------------------------------------------------------------------------
# Coordinate conversion & mesh helpers
# ---------------------------------------------------------------------------
def to_gltf(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    out = np.empty_like(a)
    out[..., 0] = -a[..., 1]
    out[..., 1] = a[..., 2]
    out[..., 2] = -a[..., 0]
    return out


def compute_vertex_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    tris = np.asarray(idx, dtype=np.int32).reshape(-1, 3)
    nrm = np.zeros_like(pos)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(nrm, tris[:, 0], fn)
    np.add.at(nrm, tris[:, 1], fn)
    np.add.at(nrm, tris[:, 2], fn)
    mag = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(mag > 1e-10, nrm / np.maximum(mag, 1e-10), np.array([0.0, 0.0, 1.0]))
    return nrm.astype(np.float32)


def ensure_outward(pos, nrm, uvs, idx):
    """Ensure closed/lofted mesh triangles have positive signed volume (outward normals)."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(idx, dtype=np.int32).reshape(-1, 3)
    vol = np.sum(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]]))) / 6.0
    if vol < -1e-6:
        idx = t[:, [0, 2, 1]].reshape(-1).astype(np.uint32)
        nrm = compute_vertex_normals(p, idx)
    return pos, nrm, uvs, idx


def planar_camo_uvs(pos: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Continuous world-space top/bottom atlas mapping so pixel camo flows seamlessly across all parts."""
    u = np.clip((pos[:, 0] + 10.2) / 20.4, 0.004, 0.996)
    v_local = np.clip((pos[:, 1] + 7.3) / 14.6, 0.004, 0.996)
    is_bottom = nrm[:, 2] < -0.22
    v = np.where(is_bottom, 0.52 + 0.47 * v_local, 0.01 + 0.47 * v_local)
    return np.stack([u, v], axis=-1).astype(np.float32)


def loft_rings(rings: list, close_loop: bool = True, cap_start: bool = False, cap_end: bool = False,
               uv_fn=None, auto_outward: bool = True):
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
        extra_verts.append(rings[0].mean(axis=0))
        ci = next_idx; next_idx += 1
        for j in range(wrap):
            tris.append([ci, (j + 1) % k, j])
    if cap_end:
        extra_verts.append(rings[-1].mean(axis=0))
        ci = next_idx; next_idx += 1
        base = (ns - 1) * k
        for j in range(wrap):
            tris.append([ci, base + j, base + (j + 1) % k])

    if extra_verts:
        verts = np.concatenate([verts, np.asarray(extra_verts, dtype=np.float64)], axis=0)
    idx = np.asarray(tris, dtype=np.uint32).reshape(-1)
    nrm = compute_vertex_normals(verts, idx)
    if auto_outward and close_loop and cap_start and cap_end:
        verts_f, nrm, _, idx = ensure_outward(verts.astype(np.float32), nrm, None, idx)
    else:
        verts_f = verts.astype(np.float32)
    uvs = uv_fn(verts_f, nrm) if uv_fn is not None else planar_camo_uvs(verts_f, nrm)
    return verts_f, nrm, uvs, idx


def make_box(pmin, pmax):
    x0, y0, z0 = pmin
    x1, y1, z1 = pmax
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float32)
    idx = np.array([
        0, 2, 1, 0, 3, 2,
        4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4,
        2, 3, 7, 2, 7, 6,
        0, 4, 7, 0, 7, 3,
        1, 2, 6, 1, 6, 5,
    ], dtype=np.uint32)
    nrm = compute_vertex_normals(verts, idx)
    uvs = np.zeros((verts.shape[0], 2), dtype=np.float32)
    return verts, nrm, uvs, idx


def make_cylinder(p0, p1, r0, r1=None, n_seg=18, cap_start=True, cap_end=True):
    """Build cylinder/cone frustum between arbitrary 3D points p0 and p1."""
    if r1 is None:
        r1 = r0
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    length = np.linalg.norm(axis)
    if length < 1e-6:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    th = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
    ring0 = p0[None, :] + r0 * (ct * u[None, :] + st * v[None, :])
    ring1 = p1[None, :] + r1 * (ct * u[None, :] + st * v[None, :])
    return loft_rings([ring0, ring1], close_loop=True, cap_start=cap_start, cap_end=cap_end)


def make_sphere(center, radius=0.075, n_lat=10, n_lon=14):
    cx, cy, cz = center
    rings = []
    for i in range(1, n_lat):
        phi = -0.5 * np.pi + np.pi * (i / n_lat)
        th = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        r = radius * math.cos(phi)
        rings.append(np.stack([cx + r * np.cos(th), cy + r * np.sin(th), cz + np.full_like(th, radius * math.sin(phi))], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True)


def make_wheel(center, radius, width, n_seg=28):
    """Build tire + inner metallic rim along Y axle (left-right wheel roll axis)."""
    cx, cy, cz = center
    hw = width * 0.5
    th = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    # Beveled realistic aircraft tire cross-section
    prof = [
        (-hw * 0.65, radius * 0.52),
        (-hw * 0.96, radius * 0.68),
        (-hw,        radius * 0.92),
        (-hw * 0.80, radius),
        ( hw * 0.80, radius),
        ( hw,        radius * 0.92),
        ( hw * 0.96, radius * 0.68),
        ( hw * 0.65, radius * 0.52),
    ]
    rings = []
    for dy, r in prof:
        rings.append(np.stack([cx + r * ct, np.full_like(th, cy + dy), cz + r * st], axis=-1))
    tire = loft_rings(rings, close_loop=True, cap_start=True, cap_end=True)
    rim = make_cylinder((cx, cy - hw * 0.72, cz), (cx, cy + hw * 0.72, cz), radius * 0.52, radius * 0.52, n_seg=20)
    return tire, rim


def merge_meshes(items):
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    base = 0
    for p, n, u, idx in items:
        p = np.asarray(p, dtype=np.float32)
        n = np.asarray(n, dtype=np.float32)
        u = np.asarray(u, dtype=np.float32)
        idx = np.asarray(idx, dtype=np.uint32).reshape(-1)
        pos_l.append(p); nrm_l.append(n); uv_l.append(u); idx_l.append(idx + base)
        base += p.shape[0]
    return np.concatenate(pos_l, 0), np.concatenate(nrm_l, 0), np.concatenate(uv_l, 0), np.concatenate(idx_l, 0)


def make_airfoil_section(chord: float, thickness: float, camber: float = 0.01, n_half: int = 16) -> np.ndarray:
    """Sharp supersonic biconvex/diamond stealth airfoil."""
    t = np.linspace(0.0, 1.0, n_half)
    xc = 0.5 * (1.0 - np.cos(np.pi * t))
    half_t = 0.5 * thickness * (4.0 * xc * (1.0 - xc)) ** 0.72
    half_t *= (0.82 + 0.18 * np.sin(np.pi * xc))
    yc = camber * chord * np.sin(np.pi * xc)
    u = np.concatenate([xc, xc[::-1][1:-1]])
    z = np.concatenate([yc + half_t, (yc - half_t)[::-1][1:-1]])
    return np.stack([u, z], axis=-1)


def build_lofted_surface(stations: list, n_half: int = 16, uv_fn=None):
    rings = []
    for x_le, y, z, chord, thick, camber in stations:
        prof = make_airfoil_section(chord, thick, camber=camber, n_half=n_half)
        u, pz = prof[:, 0], prof[:, 1]
        rings.append(np.stack([x_le - u * chord, np.full_like(u, y), z + pz], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True, uv_fn=uv_fn)


def catmull_rom_resample(points: np.ndarray, n_out: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    m = pts.shape[0]
    if m < 2 or n_out <= m:
        return pts
    s_out = np.linspace(0.0, 1.0, n_out)
    out = np.empty((n_out, pts.shape[1]), dtype=np.float64)
    for col in range(pts.shape[1]):
        vals = pts[:, col]
        ext = np.concatenate([[2 * vals[0] - vals[1]], vals, [2 * vals[-1] - vals[-2]]])
        for i, s in enumerate(s_out):
            f = s * (m - 1)
            k = min(int(math.floor(f)), m - 2)
            t = f - k
            p0, p1, p2, p3 = ext[k], ext[k + 1], ext[k + 2], ext[k + 3]
            t2, t3 = t * t, t * t * t
            out[i, col] = 0.5 * (
                2.0 * p1 + (-p0 + p2) * t +
                (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
                (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
    return out


# ---------------------------------------------------------------------------
# High-Accuracy Su-57 Airframe Components
# ---------------------------------------------------------------------------
def build_fuselage_and_radome():
    """Sleek flattened-oval ogive nose + sharp continuous stealth chine + wide lifting-body."""
    # Sleek center-core fuselage (hw ~0.82–0.92 m at intake station so intakes are 100% open & unobstructed!)
    # Blended lifting-body width comes authentically from the nacelles, intakes, LEVCONs, and wing roots.
    # (x, half_width, z_top, z_bot, z_chine, top_p, bot_p, pinch)
    raw = np.array([
        [10.05, 0.014,  0.035,  0.005,  0.020, 0.85, 0.85, 0.25],  # nose pitot base
        [ 9.65, 0.175,  0.150, -0.105,  0.018, 0.88, 0.90, 0.50],
        [ 8.95, 0.380,  0.310, -0.240,  0.018, 0.90, 0.94, 0.65],
        [ 8.10, 0.560,  0.475, -0.360,  0.025, 0.92, 0.96, 0.72],
        [ 7.15, 0.700,  0.625, -0.440,  0.038, 0.94, 1.00, 0.80],  # radome seam
        [ 6.10, 0.810,  0.750, -0.485,  0.055, 0.96, 1.15, 0.84],  # IRST/windshield front
        [ 4.95, 0.870,  0.820, -0.515,  0.078, 1.04, 1.32, 0.84],  # cockpit mid
        [ 3.65, 0.840,  0.830, -0.535,  0.095, 1.18, 1.50, 0.80],  # tapers cleanly for intakes!
        [ 2.25, 0.820,  0.795, -0.550,  0.092, 1.32, 1.72, 0.74],  # clear boundary-layer gap beside intakes
        [ 0.60, 0.960,  0.745, -0.560,  0.078, 1.48, 1.90, 0.78],  # central tandem weapons bay core
        [-1.35, 1.020,  0.690, -0.555,  0.060, 1.55, 1.92, 0.80],  # central weapons bay tunnel
        [-3.45, 0.960,  0.625, -0.525,  0.046, 1.50, 1.85, 0.76],  # aft between nacelles
        [-5.10, 0.840,  0.545, -0.445,  0.042, 1.35, 1.65, 0.70],  # narrowing to tail sting
        [-6.35, 0.680,  0.465, -0.345,  0.048, 1.15, 1.35, 0.62],  # valley between nozzles
        [-7.35, 0.500,  0.395, -0.245,  0.062, 0.96, 1.05, 0.54],  # tail sting root
        [-8.45, 0.345,  0.320, -0.150,  0.078, 0.92, 0.96, 0.44],
        [-9.40, 0.215,  0.245, -0.060,  0.088, 0.88, 0.88, 0.34],
        [-10.05, 0.075, 0.175,  0.035,  0.100, 0.82, 0.82, 0.24],  # L402 ECM sting tip
    ], dtype=np.float64)

    stations = catmull_rom_resample(raw, 60)
    n_theta = 48
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)

    def make_section_ring(row):
        x, hw, zt, zb, zc, top_p, bot_p, pinch = row
        hw = max(hw, 0.01)
        # Signature Su-57 dorsal spine curving down smoothly behind canopy
        ridge = 0.0
        if -5.8 < x < 2.9:
            ridge = 0.27 * (math.sin(math.pi * (x + 5.8) / 8.7) ** 1.15)
        y = hw * np.sign(ct) * (np.abs(ct) ** (1.0 - 0.16 * pinch))
        z = np.empty_like(theta)
        upper = st >= 0.0
        su = np.maximum(st[upper], 0.0)
        sl = np.maximum(-st[~upper], 0.0)
        top_amp = max(zt - zc, 0.01)
        bot_amp = max(zc - zb, 0.01)
        y_frac = np.abs(ct[upper])
        spine = ridge * (np.maximum(0.0, 1.0 - (y_frac / 0.36) ** 2) ** 1.7)
        z[upper] = zc + top_amp * (su ** (1.0 / max(top_p, 0.6))) + spine
        z[~upper] = zc - bot_amp * (sl ** (1.0 / max(bot_p, 0.6)))
        return np.stack([np.full_like(y, x), y, z], axis=-1)

    body_rows = [r for r in stations if r[0] <= 7.22]
    radome_rows = [r for r in stations if r[0] >= 7.12]
    fuselage = loft_rings([make_section_ring(r) for r in body_rows], close_loop=True, cap_start=True, cap_end=True)
    # Pale off-white / light blue-grey radome matching production Su-57!
    radome = loft_rings([make_section_ring(r) for r in radome_rows], close_loop=True, cap_start=True, cap_end=True)
    # Wide flat blended dorsal deck/LERX bridging the cockpit spine cleanly to the wing roots above the intakes!
    deck_l = build_lofted_surface([
        (5.15,  0.80, 0.09, 1.50, 0.08, 0.002),
        (3.85,  1.02, 0.11, 2.95, 0.12, 0.003),
        (2.45,  1.38, 0.10, 8.10, 0.24, 0.005),
        (2.05,  1.72, 0.09, 7.90, 0.34, 0.008),
    ], n_half=12)
    deck_r = build_lofted_surface([
        (2.05, -1.72, 0.09, 7.90, 0.34, 0.008),
        (2.45, -1.38, 0.10, 8.10, 0.24, 0.005),
        (3.85, -1.02, 0.11, 2.95, 0.12, 0.003),
        (5.15, -0.80, 0.09, 1.50, 0.08, 0.002),
    ], n_half=12)
    fuselage = merge_meshes([fuselage, deck_l, deck_r])
    return fuselage, radome


def build_cockpit_and_canopy():
    """Detailed forward-hinged smoked-gold bubble canopy + real 3D cockpit interior (HUD, MFDs, seat)."""
    # Outer canopy glass (single-piece streamlined teardrop, length ~3.8m w/ aft fairing)
    raw = np.array([
        [6.02, 0.04, 0.74, 0.78],
        [5.64, 0.27, 0.75, 0.99],
        [5.06, 0.43, 0.77, 1.29],
        [4.36, 0.49, 0.78, 1.48],
        [3.60, 0.46, 0.77, 1.45],
        [2.82, 0.37, 0.76, 1.27],
        [2.05, 0.24, 0.76, 1.03],
        [1.45, 0.06, 0.76, 0.85],
    ], dtype=np.float64)
    stations = catmull_rom_resample(raw, 28)
    n_arc = 28
    phi = np.linspace(0.0, np.pi, n_arc)
    rings = []
    for x, hw, zb, zp in stations:
        y = hw * np.cos(phi)
        z = zb + (zp - zb) * (np.sin(phi) ** 0.84)
        rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    glass = loft_rings(rings, close_loop=False, cap_start=True, cap_end=True, auto_outward=False)

    # Dark canopy bow frame arch + lower perimeter sill rails
    arch_rings = []
    for dx in (-0.045, 0.0, 0.045):
        y = 0.503 * np.cos(phi)
        z = 0.77 + (1.472 - 0.77) * (np.sin(phi) ** 0.84)
        arch_rings.append(np.stack([np.full_like(y, 4.62 + dx), y, z], axis=-1))
    arch = loft_rings(arch_rings, close_loop=False, cap_start=False, cap_end=False, auto_outward=False)

    sill_l = make_cylinder((5.92, 0.09, 0.76), (1.72, 0.22, 0.78), 0.032, 0.038, n_seg=10)
    sill_r = make_cylinder((5.92, -0.09, 0.76), (1.72, -0.22, 0.78), 0.032, 0.038, n_seg=10)
    frame = merge_meshes([arch, sill_l, sill_r])

    # Cockpit interior tub + glareshield + twin panoramic MFDs + HUD combiner + K-36D-5 seat
    tub = make_box((2.95, -0.40, 0.62), (5.30, 0.40, 0.80))
    glareshield = make_box((4.85, -0.38, 0.78), (5.42, 0.38, 0.97))
    mfd_panel = make_box((4.78, -0.34, 0.78), (4.86, 0.34, 0.95))
    hud_glass = make_box((4.96, -0.14, 0.97), (5.04, 0.14, 1.15))

    seat_pan = make_box((3.62, -0.22, 0.70), (4.20, 0.22, 0.84))
    seat_back = make_box((3.52, -0.20, 0.82), (3.78, 0.20, 1.24))
    seat_head = make_box((3.56, -0.13, 1.22), (3.76, 0.13, 1.35))
    seat = merge_meshes([seat_pan, seat_back, seat_head])
    interior = merge_meshes([tub, glareshield])

    return glass, frame, interior, mfd_panel, hud_glass, seat


def build_nacelle(side: int = 1):
    """Sleek widely-spaced engine tunnel nacelle (starts cleanly behind intake duct & radar blocker!)."""
    yc = side * 1.28
    raw = np.array([
        [ 1.38, 0.50, -0.14, 0.34, 0.33],
        [ 0.90, 0.58, -0.11, 0.43, 0.38],
        [ 0.10, 0.62, -0.09, 0.49, 0.42],
        [-1.85, 0.64, -0.05, 0.54, 0.44],
        [-4.10, 0.62, -0.02, 0.53, 0.45],
        [-5.75, 0.57, -0.01, 0.51, 0.46],
        [-6.95, 0.54,  0.00, 0.51, 0.50],
    ], dtype=np.float64)
    stations = catmull_rom_resample(raw, 28)
    n_t = 32
    th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    rings = []
    for x, ry, zc, rzt, rzb in stations:
        y = yc + ry * ct
        su, sl = np.maximum(st, 0.0), np.maximum(-st, 0.0)
        z = np.where(st >= 0.0, zc + rzt * (su ** 0.88), zc - rzb * (sl ** 0.90))
        rings.append(np.stack([np.full_like(y, x), y, z], axis=-1))
    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True)


def build_intake_and_side_bay(side: int = 1):
    """Realistic canted semi-elliptical/trapezoidal Su-57 intake (~0.90m wide) with:
    - raked knife-edge caret outer lip & dark RAM trim ring
    - recessed semi-S-duct interior
    - coaxial radial radar blocker grille (bullet hub + 12 RAM guide vanes)
    - visible boundary-layer diverter gap & low-profile side weapons bay fairing
    """
    yc = side * 1.28

    def canted_ring(x_top_in, x_top_out, x_bot_in, x_bot_out, half_w, z_top, z_bot, inset=0.0):
        """12-point beveled canted trapezoidal inlet cross-section (outward wall cant ~18 deg)."""
        # Local coordinates (u in [-1, 1] width, v in [-1, 1] height)
        # Apply outward cant so top-outer tucks nicely under chine/LEVCON while bottom-outer matches wing blend
        hw = max(0.18, half_w - inset)
        zt = z_top - inset
        zb = z_bot + inset
        zc = 0.5 * (zt + zb)
        hh = 0.5 * (zt - zb)
        # 12 rounded-chamfer parallelogram points around the inlet mouth
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        pts = []
        for a in angles:
            ca, sa = math.cos(a), math.sin(a)
            # Superellipse n=3.2 gives authentic rounded-bevel stealth trapezoid!
            su = math.copysign(abs(ca) ** 0.62, ca)  # -1 = inboard, +1 = outboard
            sv = math.copysign(abs(sa) ** 0.66, sa)  # -1 = bottom,  +1 = top
            # Slant outer wall inward toward top (parallel to ~20 deg stealth planform angle!)
            cant_shift = -0.10 * sv if su > 0 else 0.02 * sv
            y = yc + side * (hw * su + cant_shift)
            # Slight downward arch on outer lip corner
            z = zc + hh * sv - (0.04 if su > 0.4 and sv > 0.2 else 0.0)
            # Rake top-inner forward, bottom-outer back (signature Su-57 caret rake!)
            tf = 0.5 * (sv + 1.0)
            of = 0.5 * (su + 1.0)
            x_in = x_bot_in + tf * (x_top_in - x_bot_in)
            x_out = x_bot_out + tf * (x_top_out - x_bot_out)
            x = x_in + of * (x_out - x_in)
            pts.append((x, y, z))
        # Ensure consistent outward winding for both port (+1) and starboard (-1)
        if side < 0:
            pts = pts[::-1]
        return np.asarray(pts, dtype=np.float64)

    # Smooth outer cowl flowing back into the sleek engine nacelle (NO boxy slab!)
    outer_rings = [
        canted_ring(3.22, 2.98, 2.52, 2.34, 0.45,  0.03, -0.55, inset=0.00),  # sharp front inlet edge
        canted_ring(2.75, 2.58, 2.18, 2.04, 0.49,  0.08, -0.56, inset=0.00),  # smooth widening cheek
        canted_ring(1.90, 1.80, 1.55, 1.48, 0.54,  0.14, -0.55, inset=0.00),  # transitioning to nacelle
        canted_ring(0.75, 0.72, 0.65, 0.65, 0.59,  0.22, -0.51, inset=0.00),  # blended into engine tunnel
    ]
    outer = loft_rings(outer_rings, close_loop=True, cap_start=False, cap_end=True, auto_outward=False)

    # Crisp dark RAM-coated leading lip bezel right around the intake aperture
    lip_front = canted_ring(3.24, 3.00, 2.54, 2.36, 0.455, 0.035, -0.555, inset=0.00)
    lip_inner = canted_ring(3.16, 2.94, 2.49, 2.33, 0.44,  0.02, -0.535, inset=0.045)
    lip = loft_rings([lip_front, lip_inner], close_loop=True, cap_start=False, cap_end=False, auto_outward=False)

    # Deep recessed dark semi-S-duct interior tunnel
    inner_rings = [
        canted_ring(3.16, 2.94, 2.49, 2.33, 0.44,  0.02, -0.535, inset=0.045),
        canted_ring(2.35, 2.25, 2.00, 1.92, 0.40,  0.00, -0.47,  inset=0.055),
        canted_ring(1.45, 1.42, 1.38, 1.36, 0.36,  0.03, -0.41,  inset=0.055),
    ]
    inner = loft_rings(inner_rings, close_loop=True, cap_start=False, cap_end=True, auto_outward=False)

    # Signature Su-57 coaxial radial radar blocker grille inside dark duct (~12 RAM vanes + central bullet cone)
    blocker_parts = [
        make_cylinder((1.88, yc, -0.24), (2.52, yc, -0.24), 0.11, 0.03, n_seg=12),  # spinner bullet
    ]
    for k in range(12):
        ang = (2.0 * np.pi * k) / 12.0
        dy = 0.36 * math.cos(ang)
        dz = 0.24 * math.sin(ang)
        blocker_parts.append(make_cylinder((2.08, yc + 0.05 * math.cos(ang), -0.24 + 0.04 * math.sin(ang)),
                                           (2.22, yc + dy, -0.24 + dz), 0.022, 0.018, n_seg=6))
    radar_blocker = merge_meshes(blocker_parts)

    # Subtle recessed vertical boundary-layer diverter plate (keeps visible gap between intake & fuselage!)
    sx = side * 0.85
    splitter = make_box((2.35, sx - 0.018, -0.46), (2.92, sx + 0.018, 0.02))

    # Low-profile triangular side weapons-bay fairing (RVV-MD2), tucked snugly behind intake cheek
    sb_raw = np.array([
        [ 0.45, side * 1.78, -0.22, 0.06, 0.06],
        [-0.35, side * 1.85, -0.22, 0.15, 0.16],
        [-2.25, side * 1.86, -0.20, 0.15, 0.16],
        [-3.25, side * 1.78, -0.18, 0.06, 0.06],
    ], dtype=np.float64)
    th = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    sb_rings = [np.stack([np.full_like(th, r[0]), r[1] + r[3] * np.cos(th), r[2] + r[4] * np.sin(th)], axis=-1) for r in sb_raw]
    side_bay = loft_rings(sb_rings, close_loop=True, cap_start=True, cap_end=True)

    duct_with_lip = merge_meshes([lip, inner, radar_blocker])
    return outer, duct_with_lip, splitter, side_bay


def build_nozzle(side: int = 1):
    """AL-41F1 / Izdeliye-30 titanium collar + 12-petal serrated 3D TVC nozzle (~0.94 m exit diameter)."""
    yc = side * 1.28
    zc = 0.00
    n_t = 48
    th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    sawtooth = 0.18 * np.abs(np.cos(6.0 * th))

    spec = [
        (-6.75, 0.56, 0.0),
        (-7.22, 0.53, 0.0),
        (-7.68, 0.50, 0.0),
        (-8.28, 0.45, 1.0),
        (-8.18, 0.39, 0.45),
        (-7.35, 0.37, 0.0),
    ]
    rings = []
    for xb, rad, ts in spec:
        x = np.full_like(th, xb) - ts * sawtooth
        r = rad * (1.0 + 0.025 * np.cos(12.0 * th))
        rings.append(np.stack([x, yc + r * ct, zc + r * st], axis=-1))

    def nozzle_uv(v, n):
        ang = np.arctan2(v[:, 2] - zc, v[:, 1] - yc)
        return np.stack([(ang + np.pi) / (2.0 * np.pi), np.clip((-v[:, 0] - 6.7) / 1.8, 0.0, 1.0)], axis=-1).astype(np.float32)

    nozzle = loft_rings(rings, close_loop=True, cap_start=False, cap_end=True, uv_fn=nozzle_uv, auto_outward=False)

    ab0 = np.stack([np.full_like(th, -7.42), yc + 0.35 * ct, zc + 0.35 * st], axis=-1)
    ab1 = np.stack([np.full_like(th, -7.78), yc + 0.23 * ct, zc + 0.23 * st], axis=-1)
    ab = loft_rings([ab0, ab1], close_loop=True, cap_start=True, cap_end=True, uv_fn=nozzle_uv)
    return nozzle, ab


def build_wing(side: int = 1):
    """Exact 48 deg LE / -14 deg forward-swept TE clipped diamond wing (span 14.10 m, sleek root blend)."""
    ys = [1.72, 2.95, 4.35, 5.70, 7.05]
    thicks = [0.38, 0.29, 0.20, 0.125, 0.070]
    z_offs = [0.09, 0.05, 0.01, -0.025, -0.06]
    stations = []
    for y, thk, zo in zip(ys, thicks, z_offs):
        dy = y - 1.72
        x_le = 2.48 - dy * math.tan(math.radians(48.0))
        x_te = -5.85 + dy * math.tan(math.radians(14.0))
        stations.append((x_le, side * y, zo, x_le - x_te, thk, 0.011))
    if side < 0:
        stations = stations[::-1]
    return build_lofted_surface(stations, n_half=16)


def build_levcon(side: int = 1):
    """Signature Su-57 pivoting Leading-Edge Vortex Controller ahead of sleek wing root."""
    stations = [
        (5.00, side * 1.12, 0.25, 2.60, 0.12, 0.004),
        (3.98, side * 1.56, 0.19, 1.78, 0.090, 0.004),
        (2.92, side * 1.96, 0.13, 0.96, 0.056, 0.003),
    ]
    if side < 0:
        stations = stations[::-1]
    return build_lofted_surface(stations, n_half=12)


def build_hstab(side: int = 1):
    """Low-mounted diamond all-moving horizontal stabilators."""
    stations = [
        (-5.50, side * 1.76, -0.02, 3.05, 0.14, 0.002),
        (-6.60, side * 3.10, -0.05, 2.05, 0.10, 0.002),
        (-7.75, side * 4.65, -0.09, 1.00, 0.060, 0.001),
    ]
    if side < 0:
        stations = stations[::-1]
    return build_lofted_surface(stations, n_half=14)


def build_vstab(side: int = 1):
    """Sleek all-moving twin vertical stabilizers canted outward 27 deg atop rear nacelles."""
    cant = math.radians(27.0)
    y0, z0 = side * 1.62, 0.28
    stations = [
        (-4.35, 0.00, 2.90, 0.155),
        (-5.20, 0.85, 2.30, 0.120),
        (-6.05, 1.70, 1.72, 0.092),
        (-6.75, 2.49, 1.20, 0.062),
    ]
    rings = []
    for x_le, h, chord, thick in stations:
        prof = make_airfoil_section(chord, thick, camber=0.0, n_half=12)
        u, pt = prof[:, 0], prof[:, 1]
        x = x_le - u * chord
        y = y0 + side * h * math.sin(cant) + pt * math.cos(cant)
        z = z0 + h * math.cos(cant) - pt * side * math.sin(cant)
        rings.append(np.stack([x, y, z], axis=-1))
    rings = rings[::-1]

    def vstab_uv(v, n):
        h = (v[:, 2] - z0) / (2.49 * math.cos(cant))
        x_le_h = -4.35 + h * (-6.75 - (-4.35))
        ch_h = 2.90 + h * (1.20 - 2.90)
        u = np.clip((x_le_h - v[:, 0]) / np.maximum(ch_h, 0.3), 0.0, 1.0)
        return np.stack([u, np.clip(h, 0.0, 1.0)], axis=-1).astype(np.float32)

    return loft_rings(rings, close_loop=True, cap_start=True, cap_end=True, uv_fn=vstab_uv)


def build_landing_gear():
    """Tricycle heavy-duty rough-field undercarriage (exact bottom contact z = -2.10 m, track = 3.52 m)."""
    ng_strut = make_cylinder((4.85, 0.0, -0.44), (4.85, 0.0, -1.76), 0.078, 0.062, n_seg=14)
    ng_brace = make_cylinder((5.55, 0.0, -0.46), (4.85, 0.0, -1.25), 0.036, 0.036, n_seg=10)
    ng_axle  = make_cylinder((4.85, -0.22, -1.76), (4.85, 0.22, -1.76), 0.045, 0.045, n_seg=12)
    ng_t_l, ng_r_l = make_wheel((4.85,  0.16, -1.76), radius=0.34, width=0.14, n_seg=24)
    ng_t_r, ng_r_r = make_wheel((4.85, -0.16, -1.76), radius=0.34, width=0.14, n_seg=24)
    ng_tire = merge_meshes([ng_t_l, ng_t_r])
    ng_rim = merge_meshes([ng_r_l, ng_r_r])
    ng_door  = make_box((4.30, 0.28, -0.82), (5.55, 0.32, -0.44))
    nose_strut = merge_meshes([ng_strut, ng_brace, ng_axle])

    main_l_strut = merge_meshes([
        make_cylinder((-1.65, 1.32, -0.42), (-1.65, 1.76, -1.61), 0.095, 0.078, n_seg=14),
        make_cylinder((-2.25, 1.24, -0.46), (-1.65, 1.62, -1.16), 0.045, 0.045, n_seg=10),
        make_box((-1.75, 1.64, -1.66), (-1.55, 1.82, -1.42)),
    ])
    ml_tire, ml_rim = make_wheel((-1.65, 1.76, -1.61), radius=0.49, width=0.34, n_seg=28)
    ml_door = make_box((-2.40, 2.02, -0.94), (-0.85, 2.07, -0.46))

    main_r_strut = merge_meshes([
        make_cylinder((-1.65, -1.32, -0.42), (-1.65, -1.76, -1.61), 0.095, 0.078, n_seg=14),
        make_cylinder((-2.25, -1.24, -0.46), (-1.65, -1.62, -1.16), 0.045, 0.045, n_seg=10),
        make_box((-1.75, -1.82, -1.66), (-1.55, -1.64, -1.42)),
    ])
    mr_tire, mr_rim = make_wheel((-1.65, -1.76, -1.61), radius=0.49, width=0.34, n_seg=28)
    mr_door = make_box((-2.40, -2.07, -0.94), (-0.85, -2.02, -0.46))

    return {
        "gear_nose_strut": nose_strut,
        "gear_nose_tire": ng_tire,
        "gear_nose_rim": ng_rim,
        "gear_nose_door": ng_door,
        "gear_main_l_strut": main_l_strut,
        "gear_main_l_tire": ml_tire,
        "gear_main_l_rim": ml_rim,
        "gear_main_l_door": ml_door,
        "gear_main_r_strut": main_r_strut,
        "gear_main_r_tire": mr_tire,
        "gear_main_r_rim": mr_rim,
        "gear_main_r_door": mr_door,
    }


# ---------------------------------------------------------------------------
# Authentic '01 Blue' Production Su-57 Pixel Camouflage & PBR Textures
# ---------------------------------------------------------------------------
def _value_noise(h: int, w: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    gh = max(2, h // scale + 2)
    gw = max(2, w // scale + 2)
    grid = rng.random((gh, gw), dtype=np.float32)
    yy = np.linspace(0, gh - 1.001, h, dtype=np.float32)
    xx = np.linspace(0, gw - 1.001, w, dtype=np.float32)
    yi, xi = yy.astype(np.int32), xx.astype(np.int32)
    yf, xf = (yy - yi)[:, None], (xx - xi)[None, :]
    top = grid[yi[:, None], xi[None, :]] * (1.0 - xf) + grid[yi[:, None], xi[None, :] + 1] * xf
    bot = grid[yi[:, None] + 1, xi[None, :]] * (1.0 - xf) + grid[yi[:, None] + 1, xi[None, :] + 1] * xf
    return top * (1.0 - yf) + bot * yf


def _draw_red_star(img, cy, cx, r_out):
    h, w = img.shape[:2]
    sy, sx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy, dx = sy - cy, sx - cx
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx) - 0.5 * np.pi
    sector = np.abs(np.mod(ang + np.pi / 5.0, 2.0 * np.pi / 5.0) - np.pi / 5.0)

    def mask(ro, ri):
        denom = ri * np.sin(np.pi / 5.0) * np.cos(sector) + (ro - ri * np.cos(np.pi / 5.0)) * np.sin(sector)
        return rr <= (ro * ri * np.sin(np.pi / 5.0)) / np.maximum(denom, 1e-4)

    img[mask(r_out, r_out * 0.39)] = np.array([232, 238, 244], dtype=np.uint8)
    img[mask(r_out * 0.85, r_out * 0.33)] = np.array([28, 66, 132], dtype=np.uint8)
    img[mask(r_out * 0.70, r_out * 0.27)] = np.array([198, 36, 40], dtype=np.uint8)


def generate_textures():
    rng = np.random.default_rng(57001)
    H, W = 1024, 1024
    uh = H // 2

    # Authentic '01 Blue' symmetric Shark digital pixel scheme!
    # Compute on half-span and mirror across centerline for crisp authentic Russian VKS symmetry
    pix = 8
    sh = (uh // 2 + pix - 1) // pix
    sw = (W + pix - 1) // pix
    n_c = _value_noise(sh, sw, 9, rng)
    n_m = _value_noise(sh, sw, 4, rng)
    half_field = np.repeat(np.repeat(0.65 * n_c + 0.35 * n_m, pix, axis=0), pix, axis=1)[:uh // 2, :W]
    sym_noise = np.concatenate([half_field[::-1, :], half_field], axis=0)[:uh, :W]

    uu = np.linspace(-10.2, 10.2, W, dtype=np.float32)[None, :]
    vv = np.linspace(-7.3, 7.3, uh, dtype=np.float32)[:, None]

    # Quantize coordinates to crisp pixel blocks
    uq = np.floor((uu + 10.2) / 0.28) * 0.28 - 10.2
    vq = np.floor((np.abs(vv)) / 0.28) * 0.28

    # Iconic Su-57 dark 'arrowhead / shark' dorsal silhouette extending cleanly to tail sting & stabilators
    shark = (
        (vq < 1.95 - 0.14 * np.maximum(0.0, uq - 3.5) + 0.55 * np.exp(-(((uq + 0.5) / 3.8) ** 2)))
        & (uq > -8.9) & (uq < 6.8)
    )
    mid_patch = (
        (vq < 4.55 - 0.42 * np.maximum(0.0, uq + 1.2) + 0.9 * (sym_noise - 0.5))
        & (uq > -8.6) & (uq < 2.2)
    )
    hstab_camo = (uq > -8.7) & (uq < -5.2) & (vq > 1.8) & (vq < 4.8)

    c_ice   = np.array([176, 192, 208], dtype=np.uint8)  # authentic pale sky-grey outer & underside
    c_sky   = np.array([116, 144, 168], dtype=np.uint8)  # light Russian blue-grey
    c_slate = np.array([ 62,  88, 114], dtype=np.uint8)  # tactical blue-slate
    c_dark  = np.array([ 36,  52,  70], dtype=np.uint8)  # deep shark steel-blue
    c_ram   = np.array([ 58,  66,  76], dtype=np.uint8)  # thin RAM trim
    c_rad   = np.array([196, 204, 212], dtype=np.uint8)  # pale dielectric radome (non-clipping)

    upper = np.broadcast_to(c_ice, (uh, W, 3)).copy()
    edge_band = (sym_noise > 0.44) & (np.abs(vq - (2.4 + 0.6 * np.exp(-(((uq + 0.5) / 4.2) ** 2)))) < 1.95)
    upper[mid_patch] = c_sky
    upper[hstab_camo & (sym_noise > 0.42)] = c_sky
    upper[hstab_camo & (sym_noise > 0.64)] = c_slate
    upper[shark] = c_slate
    upper[shark & (sym_noise > 0.44)] = c_dark
    upper[edge_band & (uq > -8.6) & (uq < 6.6)] = c_slate
    upper[(sym_noise > 0.66) & (vq > 2.2) & (vq < 6.6) & (uq > -5.5) & (uq < 1.2)] = c_sky

    # Pale dielectric radome & wingtip accents
    upper[:, uu[0] > 7.12] = c_rad
    upper[:, uu[0] < -9.35] = c_ram
    # Crisp wing upper red stars (left & right outer wings)
    _draw_red_star(upper, cy=uh * 0.14, cx=W * 0.30, r_out=22.0)
    _draw_red_star(upper, cy=uh * 0.86, cx=W * 0.30, r_out=22.0)

    # Lower underside: authentic pale ice-grey + scattered pixel blocks along flanks & roots
    lower = np.broadcast_to(c_ice, (uh, W, 3)).copy()
    flank_mask = (vq > 0.85) & (vq < 3.4) & (uq > -5.5) & (uq < 5.0)
    lower[flank_mask & (sym_noise > 0.56)] = c_sky
    lower[flank_mask & (sym_noise > 0.74)] = c_slate
    lower[:, uu[0] > 7.12] = c_rad
    lower[:, uu[0] < -9.35] = c_ram

    # Tandem centerline main weapons bay doors + side weapons bay door seams
    in_bay_y = (np.abs(vv) < 0.76)
    bay_edge_y = (np.abs(np.abs(vv) - 0.74) < 0.045) | (np.abs(vv) < 0.03)
    b1 = (uu > 0.05) & (uu < 3.35)
    b2 = (uu > -4.65) & (uu < -0.35)
    be1 = ((np.abs(uu - 0.05) < 0.045) | (np.abs(uu - 3.35) < 0.045)) & in_bay_y
    be2 = ((np.abs(uu + 4.65) < 0.045) | (np.abs(uu + 0.35) < 0.045)) & in_bay_y
    seam = ((b1 | b2) & bay_edge_y) | be1 | be2
    lower[seam] = (lower[seam].astype(np.float32) * 0.62).astype(np.uint8)
    # Wing underside stars
    _draw_red_star(lower, cy=uh * 0.14, cx=W * 0.30, r_out=22.0)
    _draw_red_star(lower, cy=uh * 0.86, cx=W * 0.30, r_out=22.0)

    camo = np.concatenate([upper, lower], axis=0)
    panel_mask = ((np.arange(H)[:, None] % 88 == 0) | (np.arange(W)[None, :] % 104 == 0))
    camo[panel_mask] = (camo[panel_mask].astype(np.float32) * 0.88).astype(np.uint8)
    camo = np.clip(camo.astype(np.int16) + rng.integers(-3, 4, (H, W, 1), dtype=np.int16), 0, 255).astype(np.uint8)

    # Metallic-Roughness PBR map (G = roughness, B = metallic)
    mr = np.empty((H, W, 3), dtype=np.uint8)
    mr[:, :, 0] = 255
    mr[:, :, 1] = 178  # semi-matte stealth paint
    mr[:, :, 2] = 32   # slight metallic RAM sheen
    mr[panel_mask, 1] = 212

    # Vertical stabilizer pixel camo + red star
    vh, vw = 512, 512
    vn = _value_noise(vh // 8, vw // 8, 6, rng)
    vf = np.repeat(np.repeat(vn, 8, axis=0), 8, axis=1)[:vh, :vw]
    vtex = np.broadcast_to(c_slate, (vh, vw, 3)).copy()
    vtex[vf < 0.38] = c_sky
    vtex[vf > 0.60] = c_dark
    vtex[vf < 0.22] = c_ice
    vtex[int(vh * 0.90):, :] = c_ram
    _draw_red_star(vtex, cy=vh * 0.42, cx=vw * 0.50, r_out=92.0)

    # Heat-tinted brushed titanium nozzle texture
    nh, nw = 256, 512
    u_row = np.linspace(0.0, 1.0, nh, dtype=np.float32)[:, None]
    streak = np.repeat(_value_noise(nh, nw // 4, 8, rng), 4, axis=1)[:, :nw]
    ntex = np.empty((nh, nw, 3), dtype=np.float32)
    ntex[:, :, 0] = 116 - 46 * u_row + 18 * np.sin(u_row * 6.0) + 18 * (streak - 0.5)
    ntex[:, :, 1] = 110 - 50 * u_row + 6 * np.sin(u_row * 5.0) + 14 * (streak - 0.5)
    ntex[:, :, 2] = 108 - 40 * u_row + 26 * np.sin(u_row * 4.0) + 14 * (streak - 0.5)
    groove = (np.arange(nw)[None, :] % (nw // 12)) < 3
    ntex[:, groove[0], :] *= 0.42
    nozzle_tex = np.clip(ntex, 16, 210).astype(np.uint8)

    return {"camo_atlas": camo, "camo_mr": mr, "vstab_camo": vtex, "nozzle_metal": nozzle_tex}


# ---------------------------------------------------------------------------
# Assemble Full Su-57 Model & Export
# ---------------------------------------------------------------------------
def build_su57(out_dir: str):
    models_dir = os.path.join(out_dir, "models")
    previews_dir = os.path.join(out_dir, "previews")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(previews_dir, exist_ok=True)

    textures = generate_textures()
    materials = [
        # 0: Pixel camo (RAM matte)
        {"name": "Su57_PixelCamo", "_baseColorTexKey": "camo_atlas", "_metallicRoughnessTexKey": "camo_mr",
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1.0, "roughnessFactor": 1.0}, "doubleSided": True},
        # 1: Pale sky-grey dielectric radome (non-clipping authentic Su-57!)
        {"name": "Su57_Radome",
         "pbrMetallicRoughness": {"baseColorFactor": [0.76, 0.80, 0.84, 1.0], "metallicFactor": 0.08, "roughnessFactor": 0.55}, "doubleSided": True},
        # 2: Smoked gold-amber ITO stealth canopy glass
        {"name": "Su57_CanopyGlass",
         "pbrMetallicRoughness": {"baseColorFactor": [0.58, 0.46, 0.22, 0.72], "metallicFactor": 0.85, "roughnessFactor": 0.06}, "alphaMode": "BLEND", "doubleSided": True},
        # 3: Dark charcoal frame / cockpit tub / intake ducts
        {"name": "Su57_DarkInterior",
         "pbrMetallicRoughness": {"baseColorFactor": [0.07, 0.08, 0.10, 1.0], "metallicFactor": 0.18, "roughnessFactor": 0.82}, "doubleSided": True},
        # 4: Heat-tinted titanium serrated nozzles
        {"name": "Su57_NozzleTitanium", "_baseColorTexKey": "nozzle_metal",
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.88, "roughnessFactor": 0.32}, "doubleSided": True},
        # 5: Vertical stabilizer camo + star
        {"name": "Su57_VStab", "_baseColorTexKey": "vstab_camo",
         "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.12, "roughnessFactor": 0.70}, "doubleSided": True},
        # 6: Afterburner core glow
        {"name": "Su57_Afterburner",
         "pbrMetallicRoughness": {"baseColorFactor": [0.35, 0.58, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.2},
         "emissiveFactor": [0.85, 0.46, 0.18], "doubleSided": True},
        # 7/8/9: Nav & taxi lights
        {"name": "Su57_NavRed",   "pbrMetallicRoughness": {"baseColorFactor": [1, 0.12, 0.12, 1], "metallicFactor": 0, "roughnessFactor": 0.2}, "emissiveFactor": [1, 0.08, 0.08]},
        {"name": "Su57_NavGreen", "pbrMetallicRoughness": {"baseColorFactor": [0.12, 1, 0.3, 1], "metallicFactor": 0, "roughnessFactor": 0.2}, "emissiveFactor": [0.08, 1, 0.25]},
        {"name": "Su57_NavWhite", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 0.2}, "emissiveFactor": [1, 0.98, 0.92]},
        # 10: Landing gear brushed steel/grey strut
        {"name": "Su57_GearStrut",
         "pbrMetallicRoughness": {"baseColorFactor": [0.68, 0.71, 0.74, 1.0], "metallicFactor": 0.65, "roughnessFactor": 0.36}},
        # 11: Dark rubber tire
        {"name": "Su57_TireRubber",
         "pbrMetallicRoughness": {"baseColorFactor": [0.09, 0.09, 0.10, 1.0], "metallicFactor": 0.04, "roughnessFactor": 0.90}},
        # 12: Glowing HUD combiner glass
        {"name": "Su57_HUDGlass",
         "pbrMetallicRoughness": {"baseColorFactor": [0.20, 0.95, 0.48, 0.45], "metallicFactor": 0.2, "roughnessFactor": 0.10},
         "emissiveFactor": [0.18, 0.65, 0.35], "alphaMode": "BLEND", "doubleSided": True},
        # 13: MFD panel glow
        {"name": "Su57_MFDPanel",
         "pbrMetallicRoughness": {"baseColorFactor": [0.08, 0.24, 0.18, 1.0], "metallicFactor": 0.1, "roughnessFactor": 0.25},
         "emissiveFactor": [0.10, 0.42, 0.28]},
    ]

    fuselage, radome = build_fuselage_and_radome()
    c_glass, c_frame, c_int, c_mfd, c_hud, c_seat = build_cockpit_and_canopy()
    il_o, il_i, il_sp, il_sb = build_intake_and_side_bay(+1)
    ir_o, ir_i, ir_sp, ir_sb = build_intake_and_side_bay(-1)
    nl, al = build_nozzle(+1)
    nr, ar = build_nozzle(-1)
    gear = build_landing_gear()

    raw_parts = [
        ("fuselage",          fuselage,                           0),
        ("radome",            radome,                             1),
        ("irst_101ksv",       make_sphere((6.24, 0.11, 0.78), 0.105), 3),
        ("dircm_dorsal",      make_sphere((1.32, 0.0, 0.87), 0.095),  3),
        ("dircm_ventral",     make_sphere((6.60, 0.0, -0.49), 0.085), 3),
        ("canopy_glass",      c_glass,                            2),
        ("canopy_frame",      c_frame,                            3),
        ("cockpit_tub",       c_int,                              3),
        ("cockpit_mfd",       c_mfd,                              13),
        ("cockpit_hud",       c_hud,                              12),
        ("ejection_seat",     c_seat,                             3),
        ("nacelle_left",      build_nacelle(+1),                  0),
        ("nacelle_right",     build_nacelle(-1),                  0),
        ("intake_left",       il_o,                               0),
        ("intake_left_duct",  il_i,                               3),
        ("intake_left_split", il_sp,                              0),
        ("side_bay_left",     il_sb,                              0),
        ("intake_right",      ir_o,                               0),
        ("intake_right_duct", ir_i,                               3),
        ("intake_right_split",ir_sp,                              0),
        ("side_bay_right",    ir_sb,                              0),
        ("nozzle_left",       nl,                                 4),
        ("nozzle_right",      nr,                                 4),
        ("afterburner_left",  al,                                 6),
        ("afterburner_right", ar,                                 6),
        ("wing_left",         build_wing(+1),                     0),
        ("wing_right",        build_wing(-1),                     0),
        ("levcon_left",       build_levcon(+1),                   0),
        ("levcon_right",      build_levcon(-1),                   0),
        ("hstab_left",        build_hstab(+1),                    0),
        ("hstab_right",       build_hstab(-1),                    0),
        ("vstab_left",        build_vstab(+1),                    5),
        ("vstab_right",       build_vstab(-1),                    5),
        ("gear_nose_strut",   gear["gear_nose_strut"],            10),
        ("gear_nose_tire",    gear["gear_nose_tire"],             11),
        ("gear_nose_rim",     gear["gear_nose_rim"],              10),
        ("gear_nose_door",    gear["gear_nose_door"],             0),
        ("gear_main_l_strut", gear["gear_main_l_strut"],          10),
        ("gear_main_l_tire",  gear["gear_main_l_tire"],           11),
        ("gear_main_l_rim",   gear["gear_main_l_rim"],            10),
        ("gear_main_l_door",  gear["gear_main_l_door"],           0),
        ("gear_main_r_strut", gear["gear_main_r_strut"],          10),
        ("gear_main_r_tire",  gear["gear_main_r_tire"],           11),
        ("gear_main_r_rim",   gear["gear_main_r_rim"],            10),
        ("gear_main_r_door",  gear["gear_main_r_door"],           0),
        ("nav_light_red",     make_sphere((-4.15, +7.05, -0.05), 0.08), 7),
        ("nav_light_green",   make_sphere((-4.15, -7.05, -0.05), 0.08), 8),
        ("nav_light_tail",    make_sphere((-10.02, 0.0, 0.14),   0.07), 9),
        ("taxi_light",        make_sphere((4.90, 0.0, -0.95),    0.06), 9),
    ]

    total_verts = sum(p[1][0].shape[0] for p in raw_parts)
    total_tris = sum(p[1][3].size // 3 for p in raw_parts)
    all_pts = np.concatenate([p[1][0] for p in raw_parts], axis=0)
    bmin, bmax = all_pts.min(axis=0), all_pts.max(axis=0)
    print(f"Su-57 built: {len(raw_parts)} parts, {total_verts} verts, {total_tris} tris")
    print(f"Dimensions (m): L={bmax[0]-bmin[0]:.2f}m, W={bmax[1]-bmin[1]:.2f}m, H={bmax[2]-bmin[2]:.2f}m (z={bmin[2]:.2f}..{bmax[2]:.2f})")

    glb_parts = [{
        "name": name,
        "positions": to_gltf(pos),
        "normals": to_gltf(nrm),
        "uvs": uv,
        "indices": idx,
        "material": mat_idx,
    } for name, (pos, nrm, uv, idx), mat_idx in raw_parts]

    glb_path = os.path.join(models_dir, "su57_felon.glb")
    glb_size = write_glb(glb_path, glb_parts, materials, textures)
    print(f"Exported GLB: {glb_path} ({glb_size / 1024:.1f} KB)")

    save_png(os.path.join(previews_dir, "camo_atlas_preview.png"), textures["camo_atlas"])
    save_png(os.path.join(previews_dir, "vstab_camo_preview.png"), textures["vstab_camo"])

    preview_meshes = [{
        "positions": pos, "normals": nrm, "uvs": uv, "indices": idx,
        "texture": textures[materials[mat_idx]["_baseColorTexKey"]] if "_baseColorTexKey" in materials[mat_idx] else None,
        "base_color": materials[mat_idx]["pbrMetallicRoughness"].get("baseColorFactor", [0.8, 0.8, 0.8, 1.0]),
        "metallic": materials[mat_idx]["pbrMetallicRoughness"].get("metallicFactor", 0.1),
        "roughness": materials[mat_idx]["pbrMetallicRoughness"].get("roughnessFactor", 0.7),
        "emissive": materials[mat_idx].get("emissiveFactor", [0.0, 0.0, 0.0]),
    } for _, (pos, nrm, uv, idx), mat_idx in raw_parts]

    render_contact_sheet(preview_meshes, os.path.join(previews_dir, "su57_preview.png"))

    # Also render crisp Aircraft menu thumbnail
    thumb = render_view(
        preview_meshes, width=320, height=180,
        eye=(17.0, 13.5, 6.0), target=(-0.2, 0.0, 0.0), up=(0, 0, 1),
        fov_deg=36.0, bg_top=(68, 104, 148), bg_bot=(28, 46, 70),
    )
    save_png(os.path.join(models_dir, "su57_thumb.png"), thumb)
    print("Saved updated models/su57_thumb.png")


if __name__ == "__main__":
    build_su57(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
