"""Pure-NumPy Z-buffered textured triangle software renderer for GLB inspection."""
import numpy as np
from png_utils import save_png


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    fwd = _normalize(target - eye)
    right = _normalize(np.cross(fwd, up))
    true_up = np.cross(right, fwd)
    return eye, right, true_up, fwd


def render_view(meshes, width=640, height=400, eye=(22, 18, 12), target=(0, 0, 0.2),
                up=(0, 0, 1), fov_deg=38.0, bg_top=(30, 42, 58), bg_bot=(14, 19, 28)):
    """Render list of dicts: {positions, normals, uvs, indices, texture (H,W,3), base_color (4,), metallic, roughness, emissive (3,)}."""
    eye, right, true_up, fwd = look_at(eye, target, up)

    # Background vertical gradient
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top = np.array(bg_top, dtype=np.float32)[None, None, :]
    bot = np.array(bg_bot, dtype=np.float32)[None, None, :]
    img = (top * (1.0 - yy) + bot * yy).repeat(width, axis=1)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)

    aspect = width / float(height)
    f = 1.0 / np.tan(np.radians(fov_deg) * 0.5)
    light_dir = _normalize(np.array([0.45, 0.55, 0.70], dtype=np.float64))
    rim_dir = _normalize(np.array([-0.6, -0.5, 0.35], dtype=np.float64))

    for mesh in meshes:
        pos = np.asarray(mesh["positions"], dtype=np.float64)
        nrm = np.asarray(mesh["normals"], dtype=np.float64)
        uv = np.asarray(mesh["uvs"], dtype=np.float64)
        idx = np.asarray(mesh["indices"], dtype=np.int32).reshape(-1, 3)

        rel = pos - eye[None, :]
        cx = rel @ right
        cy = rel @ true_up
        cz = rel @ fwd

        # Project vertices
        valid_z = np.maximum(cz, 0.05)
        sx = (cx * (f / aspect) / valid_z + 1.0) * 0.5 * width
        sy = (1.0 - cy * f / valid_z) * 0.5 * height

        tex = mesh.get("texture", None)
        base_color = np.asarray(mesh.get("base_color", [0.7, 0.7, 0.7, 1.0])[:3], dtype=np.float32)
        metallic = float(mesh.get("metallic", 0.1))
        roughness = float(mesh.get("roughness", 0.7))
        emissive = np.asarray(mesh.get("emissive", [0.0, 0.0, 0.0]), dtype=np.float32)
        shininess = max(4.0, 2.0 / max(roughness ** 4, 1e-4) - 2.0)
        shininess = min(shininess, 180.0)

        if tex is not None:
            th, tw = tex.shape[:2]
            tex_f = tex.astype(np.float32) / 255.0
        else:
            th = tw = 0
            tex_f = None

        for tri in idx:
            i0, i1, i2 = tri
            z0, z1, z2 = cz[i0], cz[i1], cz[i2]
            if z0 < 0.1 or z1 < 0.1 or z2 < 0.1:
                continue
            x0, y0 = sx[i0], sy[i0]
            x1, y1 = sx[i1], sy[i1]
            x2, y2 = sx[i2], sy[i2]

            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if abs(area) < 1e-5:
                continue
            # Keep double-sided rendering visible if backfaces exist, or cull negligible area
            minx = max(0, int(np.floor(min(x0, x1, x2))))
            maxx = min(width - 1, int(np.ceil(max(x0, x1, x2))))
            miny = max(0, int(np.floor(min(y0, y1, y2))))
            maxy = min(height - 1, int(np.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue

            xs = np.arange(minx, maxx + 1, dtype=np.float64)[None, :] + 0.5
            ys = np.arange(miny, maxy + 1, dtype=np.float64)[:, None] + 0.5

            inv_area = 1.0 / area
            w0 = ((x1 - xs) * (y2 - ys) - (y1 - ys) * (x2 - xs)) * inv_area
            w1 = ((x2 - xs) * (y0 - ys) - (y2 - ys) * (x0 - xs)) * inv_area
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            # Perspective-correct depth & barycentrics
            iz0, iz1, iz2 = 1.0 / z0, 1.0 / z1, 1.0 / z2
            iz = w0 * iz0 + w1 * iz1 + w2 * iz2
            z = 1.0 / np.maximum(iz, 1e-8)

            sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
            mask = inside & (z < sub_z)
            if not np.any(mask):
                continue

            sub_z[mask] = z[mask].astype(np.float32)

            p0 = w0[mask] * iz0 / iz[mask]
            p1 = w1[mask] * iz1 / iz[mask]
            p2 = w2[mask] * iz2 / iz[mask]

            # Interpolated normal
            nn = p0[:, None] * nrm[i0] + p1[:, None] * nrm[i1] + p2[:, None] * nrm[i2]
            nn = _normalize(nn)
            # Flip normal toward camera if double-sided back face
            wp = p0[:, None] * pos[i0] + p1[:, None] * pos[i1] + p2[:, None] * pos[i2]
            vdir = _normalize(eye[None, :] - wp)
            flip = np.sum(nn * vdir, axis=-1, keepdims=True) < 0.0
            nn = np.where(flip, -nn, nn)

            if tex_f is not None:
                uu = p0 * uv[i0, 0] + p1 * uv[i1, 0] + p2 * uv[i2, 0]
                vv = p0 * uv[i0, 1] + p1 * uv[i1, 1] + p2 * uv[i2, 1]
                tx = np.clip((np.mod(uu, 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
                ty = np.clip((np.mod(vv, 1.0) * (th - 1)).astype(np.int32), 0, th - 1)
                albedo = tex_f[ty, tx] * base_color[None, :]
            else:
                albedo = np.broadcast_to(base_color[None, :], (nn.shape[0], 3)).copy()

            # Hemisphere ambient + key light + rim light + subtle belly bounce + Blinn-Phong spec
            hemi = 0.34 + 0.14 * (nn[:, 2:3] * 0.5 + 0.5)
            bounce = 0.18 * np.maximum(-nn[:, 2:3], 0.0)
            diff1 = np.maximum(np.sum(nn * light_dir[None, :], axis=-1, keepdims=True), 0.0)
            diff2 = np.maximum(np.sum(nn * rim_dir[None, :], axis=-1, keepdims=True), 0.0)
            hvec = _normalize(light_dir[None, :] + vdir)
            spec = np.maximum(np.sum(nn * hvec, axis=-1, keepdims=True), 0.0) ** shininess
            spec_strength = (0.06 + 0.65 * metallic) * (1.0 - 0.65 * roughness)

            col = (
                albedo * (hemi * (1.0 - 0.35 * metallic) + bounce + 0.72 * diff1 + 0.22 * diff2)
                + (albedo * metallic + (1.0 - metallic)) * spec * spec_strength
                + emissive[None, :]
            )
            col = np.clip(col * 255.0, 0.0, 255.0).astype(np.float32)

            sub_img = img[miny:maxy + 1, minx:maxx + 1]
            sub_img[mask] = col

    return np.clip(img, 0, 255).astype(np.uint8)


def render_contact_sheet(meshes, out_path):
    """Render a 2x3 multi-angle inspection sheet."""
    views = [
        ("iso_front", (19.0, 15.5, 9.5), (0.0, 0.0, 0.3), (0, 0, 1)),
        ("iso_rear",  (-20.0, -14.5, 8.5), (-1.5, 0.0, 0.3), (0, 0, 1)),
        ("top",       (0.0, 0.0, 29.0), (-0.5, 0.0, 0.0), (1, 0, 0)),
        ("bottom",    (0.0, 0.0, -29.0), (-0.5, 0.0, 0.0), (1, 0, 0)),
        ("side",      (-0.5, 27.0, 0.6), (-0.5, 0.0, 0.3), (0, 0, 1)),
        ("front",     (24.0, 0.0, 2.0), (0.0, 0.0, 0.3), (0, 0, 1)),
    ]
    cw, ch = 560, 360
    sheet = np.zeros((ch * 2, cw * 3, 3), dtype=np.uint8)
    for idx, (name, eye, target, up) in enumerate(views):
        r, c = divmod(idx, 3)
        img = render_view(meshes, width=cw, height=ch, eye=eye, target=target, up=up, fov_deg=40.0)
        sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = img
        print(f"Rendered view: {name}")
    save_png(out_path, sheet)
    print(f"Saved contact sheet: {out_path}")
