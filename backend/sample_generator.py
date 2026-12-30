"""Generate rich 1280x960 procedural test photographs for Lumina3D."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "frontend" / "samples"

SAMPLES_METADATA: List[Dict[str, str]] = [
    {
        "id": "backlit_portrait",
        "title": "Golden Sunset Silhouette",
        "subtitle": "Backlit Portrait · Heavy Face Shadow",
        "flaw": "Underexposed foreground (Luma 25–48) vs bright sunset sky",
        "url": "/samples/backlit_portrait.jpg",
        "suggested_rig": "golden_hour",
    },
    {
        "id": "night_cafe",
        "title": "Twilight Cafe & Bokeh",
        "subtitle": "Night Scene · 22 Pinpoint City Lights",
        "flaw": "High-ISO color noise, green tint & flat background depth",
        "url": "/samples/night_cafe.jpg",
        "suggested_rig": "neon_cyber",
    },
    {
        "id": "indoor_desk",
        "title": "Studio Perfume & Lens",
        "subtitle": "Flat Indoor Lighting · Multi-Depth Planes",
        "flaw": "Dull midtones, muted speculars & cluttered background",
        "url": "/samples/indoor_desk.jpg",
        "suggested_rig": "rembrandt_soft",
    },
]


def _smooth_noise(h: int, w: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    """Create smooth value noise in [0, 1] by upsampling a coarse grid."""
    gh = max(2, h // scale)
    gw = max(2, w // scale)
    coarse = rng.random((gh, gw), dtype=np.float32)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)


def _fbm(h: int, w: int, rng: np.random.Generator, scales=(160, 80, 40, 20)) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 0.5
    norm = 0.0
    for s in scales:
        acc += weight * _smooth_noise(h, w, s, rng)
        norm += weight
        weight *= 0.5
    return np.clip(acc / max(norm, 1e-6), 0.0, 1.0)


def _ellipsoid_height(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    power: float = 1.0,
) -> np.ndarray:
    q = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
    inside = np.clip(1.0 - q, 0.0, 1.0)
    return np.power(inside, 0.5 * power).astype(np.float32)


def _height_to_normals(height: np.ndarray, strength: float = 40.0) -> np.ndarray:
    gx = cv2.Sobel(height.astype(np.float32), cv2.CV_32F, 1, 0, ksize=5) / 32.0
    gy = cv2.Sobel(height.astype(np.float32), cv2.CV_32F, 0, 1, ksize=5) / 32.0
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1)


def _wood_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Create realistic fine horizontal wood grain without wavy zebra stripes."""
    fine = cv2.resize(rng.random((max(4, h // 4), max(4, w // 96)), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    med = cv2.resize(rng.random((max(4, h // 12), max(4, w // 180)), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    broad = cv2.resize(rng.random((max(4, h // 28), max(4, w // 260)), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = 0.45 * fine + 0.35 * med + 0.20 * broad
    # Subtle plank seam bands
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    seams = np.exp(-((np.mod(yy * 7.5, 1.0) - 0.5) / 0.014) ** 2)
    return np.clip(0.76 + 0.38 * grain - 0.18 * seams, 0.45, 1.25).astype(np.float32)


def _build_backlit_portrait(w: int = 1280, h: int = 960) -> np.ndarray:
    """Create a dramatic golden sunset backlit 3D portrait silhouette."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    # Multi-stop golden sunset sky (RGB float [0, 1])
    sky = np.zeros((h, w, 3), dtype=np.float32)
    stops = [
        (0.00, np.array([0.11, 0.15, 0.33], dtype=np.float32)),
        (0.24, np.array([0.46, 0.24, 0.36], dtype=np.float32)),
        (0.45, np.array([0.89, 0.41, 0.21], dtype=np.float32)),
        (0.62, np.array([1.00, 0.72, 0.31], dtype=np.float32)),
        (0.78, np.array([1.00, 0.89, 0.62], dtype=np.float32)),
        (1.00, np.array([0.55, 0.34, 0.24], dtype=np.float32)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        m = np.clip((v - t0) / (t1 - t0), 0.0, 1.0)
        mask = (v >= t0) & (v <= t1)
        for ch in range(3):
            sky[:, :, ch] = np.where(mask, c0[ch] * (1.0 - m) + c1[ch] * m, sky[:, :, ch])

    # Wispy sunset clouds lit warmly near horizon
    cloud_n = _fbm(h, w, rng, scales=(200, 100, 50, 25))
    cloud_band = np.exp(-((v - 0.30) / 0.20) ** 2) * np.clip((cloud_n - 0.43) * 2.4, 0.0, 1.0)
    cloud_col = np.array([1.0, 0.64, 0.38], dtype=np.float32)
    sky = sky * (1.0 - 0.48 * cloud_band[..., None]) + cloud_col * (0.48 * cloud_band[..., None])

    # Glowing sun disk + warm atmospheric halo behind right shoulder
    sx, sy = 0.69, 0.47
    dist_sun = np.sqrt(((u - sx) * (w / h)) ** 2 + (v - sy) ** 2)
    sun_halo = np.exp(-dist_sun * 3.8) * 0.65 + np.exp(-dist_sun * 11.0) * 0.52
    sun_disk = np.clip((0.064 - dist_sun) / 0.012, 0.0, 1.0)
    sky += sun_halo[..., None] * np.array([1.0, 0.72, 0.34], dtype=np.float32)
    sky = sky * (1.0 - sun_disk[..., None]) + np.array([1.0, 0.96, 0.86], dtype=np.float32) * sun_disk[..., None]

    # Distant layered rolling hills with atmospheric haze
    hill1 = 0.69 + 0.036 * np.sin(u * 6.2 + 0.4) + 0.016 * np.sin(u * 14.0 + 1.2)
    hill1_mask = np.clip((v - hill1) * 180.0, 0.0, 1.0)
    sky = sky * (1.0 - hill1_mask[..., None]) + np.array([0.44, 0.24, 0.21], dtype=np.float32) * hill1_mask[..., None]

    hill2 = 0.78 + 0.040 * np.sin(u * 4.5 + 2.0) + 0.014 * np.cos(u * 10.0)
    hill2_mask = np.clip((v - hill2) * 180.0, 0.0, 1.0)
    sky = sky * (1.0 - hill2_mask[..., None]) + np.array([0.20, 0.12, 0.13], dtype=np.float32) * hill2_mask[..., None]

    # Softly blur distant sunset background for shallow depth look
    sky = cv2.GaussianBlur(np.clip(sky, 0.0, 1.0), (0, 0), sigmaX=4.5)

    # Organic sculpted human silhouette (smooth union — NO sharp inner crease rings!)
    cx = 0.47
    aspect = float(w) / float(h)

    # Smooth cranium + tapered jaw mask
    dx_h = (u - cx) * aspect
    dy_h = v - 0.405
    jaw_taper = np.where(dy_h > 0.0, 1.0 + 1.55 * dy_h, 1.0)
    r_head = np.sqrt((dx_h / (0.128 / jaw_taper)) ** 2 + (dy_h / 0.188) ** 2)
    head_mask = np.clip((1.0 - r_head) * 28.0, 0.0, 1.0)

    # Natural wavy hair silhouette enveloping top and sides slightly
    hair_wave = 0.010 * np.sin(v * 34.0 + u * 8.0)
    r_hair = np.sqrt((dx_h / (0.155 + hair_wave)) ** 2 + ((v - 0.378) / 0.192) ** 2)
    hair_sil = np.clip((1.0 - r_hair) * 24.0, 0.0, 1.0) * np.clip((0.555 - v) * 28.0, 0.0, 1.0)

    # Smooth neck connecting head to sloped trapezius/shoulders (natural proportions)
    neck_half_w = 0.056 + 0.028 * np.clip((v - 0.54) / 0.16, 0.0, 1.0)
    neck_mask = (
        np.clip((neck_half_w - np.abs(u - cx)) * 120.0, 0.0, 1.0)
        * np.clip((v - 0.51) * 30.0, 0.0, 1.0)
        * np.clip((0.76 - v) * 30.0, 0.0, 1.0)
    )

    # Naturally curved sloped human shoulders running smoothly to bottom frame edges
    abs_dx = np.abs(u - cx)
    shoulder_top = 0.695 + 0.34 * np.power(abs_dx / 0.30, 1.45)
    shoulder_mask = np.clip((v - shoulder_top) * 95.0, 0.0, 1.0)

    # Smoothly union outer silhouette & compute clean distance-based 3D volume height
    fg_raw = np.maximum.reduce([head_mask, hair_sil, neck_mask, shoulder_mask])
    fg_mask = cv2.GaussianBlur(fg_raw, (0, 0), sigmaX=1.8)

    # Distance transform gives ultra-smooth pillowy 3D curvature with zero internal seam artifacts!
    fg_bin = (fg_raw > 0.5).astype(np.uint8)
    dist_in = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 5).astype(np.float32)
    dist_norm = np.clip(dist_in / (min(w, h) * 0.14), 0.0, 1.0)
    height_smooth = np.sqrt(np.clip(dist_norm * (2.0 - dist_norm), 0.0, 1.0))
    height_smooth = cv2.GaussianBlur(height_smooth, (0, 0), sigmaX=11.0)

    normals = _height_to_normals(height_smooth, strength=46.0)

    # Clean, soft photographic albedo for hair, face & dark jacket (NO harsh outline rings!)
    skin_region = np.clip((0.92 - r_head) * 14.0, 0.0, 1.0) * np.clip((v - 0.34) * 20.0, 0.0, 1.0)
    # Soft arched hairline parting
    hairline = 0.338 + 0.032 * np.abs((u - cx) / 0.095) ** 1.8
    skin_region *= np.clip((v - hairline) * 32.0, 0.0, 1.0)
    skin_region = np.maximum(skin_region, neck_mask * np.clip((0.68 - v) * 22.0, 0.0, 1.0))
    skin_region = cv2.GaussianBlur(skin_region, (0, 0), sigmaX=3.5)

    # Subtle collar & jacket shading
    collar_v = 0.672 + 0.11 * (1.0 - np.clip(abs_dx / 0.088, 0.0, 1.0))
    is_jacket = np.clip((v - collar_v) * 65.0, 0.0, 1.0) * np.clip((1.0 - skin_region) + 0.85, 0.0, 1.0)
    is_jacket = cv2.GaussianBlur(np.clip(is_jacket * fg_mask, 0.0, 1.0), (0, 0), sigmaX=2.2)

    skin_col = np.array([0.80, 0.57, 0.44], dtype=np.float32)
    hair_col = np.array([0.11, 0.08, 0.06], dtype=np.float32)
    jacket_col = np.array([0.13, 0.15, 0.21], dtype=np.float32)

    albedo = hair_col[None, None, :] * (1.0 - skin_region[..., None]) + skin_col[None, None, :] * skin_region[..., None]
    albedo = albedo * (1.0 - is_jacket[..., None]) + jacket_col[None, None, :] * is_jacket[..., None]

    # Very soft painted facial plane shading (brows, eye sockets, nose shadow, lips)
    brow_l = np.exp(-(((u - (cx - 0.036)) / 0.025) ** 2 + ((v - 0.398) / 0.0055) ** 2))
    brow_r = np.exp(-(((u - (cx + 0.036)) / 0.025) ** 2 + ((v - 0.398) / 0.0055) ** 2))
    eye_l = np.exp(-(((u - (cx - 0.035)) / 0.017) ** 2 + ((v - 0.422) / 0.009) ** 2))
    eye_r = np.exp(-(((u - (cx + 0.035)) / 0.017) ** 2 + ((v - 0.422) / 0.009) ** 2))
    nose_hi = np.exp(-(((u - (cx + 0.003)) / 0.010) ** 2 + ((v - 0.448) / 0.035) ** 2))
    nose_sh = np.exp(-(((u - (cx - 0.012)) / 0.012) ** 2 + ((v - 0.452) / 0.034) ** 2))
    mouth = np.exp(-(((u - cx) / 0.023) ** 2 + ((v - 0.514) / 0.0065) ** 2))
    face_shade = 1.0 - 0.30 * (brow_l + brow_r) - 0.34 * (eye_l + eye_r) - 0.16 * nose_sh - 0.24 * mouth + 0.14 * nose_hi
    albedo = np.clip(albedo * (1.0 - skin_region[..., None] + skin_region[..., None] * np.clip(face_shade, 0.42, 1.25)[..., None]), 0.0, 1.0)

    # Subtle backlit shadow exposure (~24-50 luma front) + golden rim wrapping outer edge only!
    L_fill = np.array([-0.28, -0.30, 0.91], dtype=np.float32)
    L_fill /= np.linalg.norm(L_fill)
    fill_ndotl = np.clip(np.sum(normals * L_fill[None, None, :], axis=-1), 0.0, 1.0)

    # Very slightly darker mid-head rim, crisp right-side sun rim wrapping hair & shoulder
    edge_rim = np.exp(-dist_in / 5.5) * fg_mask
    right_weight = np.clip((u - (cx - 0.06)) / 0.16, 0.10, 1.0) * np.clip(0.95 - np.abs(v - 0.48) * 0.55, 0.35, 1.0)
    left_weight = np.clip(((cx + 0.04) - u) / 0.18, 0.0, 0.50) * np.clip(0.85 - v * 0.4, 0.2, 1.0)

    fg_rgb = (
        albedo * (0.14 + 0.14 * fill_ndotl[..., None]) * np.array([0.92, 0.94, 1.06], dtype=np.float32)
        + np.array([1.00, 0.70, 0.32], dtype=np.float32) * (edge_rim * right_weight * 0.95)[..., None]
        + np.array([0.96, 0.56, 0.28], dtype=np.float32) * (edge_rim * left_weight * 0.55)[..., None]
    )

    rgb = sky * (1.0 - fg_mask[..., None]) + np.clip(fg_rgb, 0.0, 1.0) * fg_mask[..., None]

    # Subtle high-ISO shadow noise
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    noise_weight = np.clip(1.0 - luma * 1.45, 0.12, 1.0)[..., None]
    luma_noise = rng.normal(0.0, 0.016, (h, w, 1)).astype(np.float32)
    chroma_noise = rng.normal(0.0, 0.010, (h, w, 3)).astype(np.float32)
    rgb = np.clip(rgb + (luma_noise + chroma_noise) * noise_weight, 0.0, 1.0)

    return cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _build_night_cafe(w: int = 1280, h: int = 960) -> np.ndarray:
    """Create a moody twilight cafe scene with 22 pinpoint city lights for bokeh."""
    rng = np.random.default_rng(108)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    # Deep twilight blue-charcoal sky & street atmosphere
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    top_col = np.array([0.04, 0.06, 0.13], dtype=np.float32)
    mid_col = np.array([0.07, 0.10, 0.17], dtype=np.float32)
    low_col = np.array([0.06, 0.05, 0.07], dtype=np.float32)
    t1 = np.clip(v / 0.55, 0.0, 1.0)
    t2 = np.clip((v - 0.55) / 0.45, 0.0, 1.0)
    for ch in range(3):
        upper = top_col[ch] * (1.0 - t1) + mid_col[ch] * t1
        rgb[:, :, ch] = np.where(v < 0.55, upper, mid_col[ch] * (1.0 - t2) + low_col[ch] * t2)

    # Soft cafe building silhouettes & glowing interior window wash
    bldg_l = np.clip((0.30 - u) * 35.0, 0.0, 1.0) * np.clip((v - 0.12) * 20.0, 0.0, 1.0)
    bldg_r = np.clip((u - 0.68) * 35.0, 0.0, 1.0) * np.clip((v - 0.08) * 20.0, 0.0, 1.0)
    rgb *= (1.0 - 0.35 * np.maximum(bldg_l, bldg_r))[..., None]

    # Subtle warm interior cafe window rectangle (midground left)
    win_l = ((u > 0.05) & (u < 0.26) & (v > 0.26) & (v < 0.58)).astype(np.float32)
    win_l = cv2.GaussianBlur(win_l, (0, 0), sigmaX=6.0)
    rgb += win_l[..., None] * np.array([0.14, 0.09, 0.04], dtype=np.float32)

    # Subtle neon cyan signage wash (midground right)
    win_r = ((u > 0.72) & (u < 0.94) & (v > 0.24) & (v < 0.54)).astype(np.float32)
    win_r = cv2.GaussianBlur(win_r, (0, 0), sigmaX=7.0)
    rgb += win_r[..., None] * np.array([0.04, 0.12, 0.15], dtype=np.float32)

    # Awning stripes silhouette across top
    awning = np.clip((0.20 - v) * 25.0, 0.0, 1.0)
    stripes = (np.sin(u * 62.0) > 0.0).astype(np.float32)
    rgb *= (1.0 - 0.28 * awning * stripes)[..., None]

    # 22 bright pinpoint city lights & cafe Edison bulbs (for stunning f/1.4 bokeh orbs!)
    lights = [
        # (u, v, radius_px, color_rgb)
        (0.08, 0.19, 6.0, (1.00, 0.76, 0.36)),
        (0.14, 0.23, 5.2, (1.00, 0.86, 0.54)),
        (0.21, 0.20, 6.2, (1.00, 0.70, 0.28)),
        (0.28, 0.24, 4.8, (0.98, 0.92, 0.78)),
        (0.35, 0.17, 5.5, (1.00, 0.78, 0.40)),
        (0.42, 0.22, 4.6, (0.35, 0.90, 1.00)),
        (0.49, 0.16, 5.8, (1.00, 0.72, 0.32)),
        (0.56, 0.23, 5.0, (1.00, 0.84, 0.48)),
        (0.64, 0.18, 6.0, (0.30, 0.88, 1.00)),
        (0.71, 0.25, 4.9, (1.00, 0.44, 0.68)),
        (0.78, 0.19, 6.2, (1.00, 0.76, 0.35)),
        (0.86, 0.23, 5.6, (0.40, 0.95, 1.00)),
        (0.92, 0.17, 5.2, (1.00, 0.68, 0.30)),
        (0.11, 0.38, 6.4, (1.00, 0.66, 0.28)),
        (0.19, 0.44, 4.5, (1.00, 0.88, 0.60)),
        (0.29, 0.36, 5.8, (0.32, 0.92, 1.00)),
        (0.37, 0.41, 4.2, (1.00, 0.50, 0.34)),
        (0.62, 0.39, 5.6, (1.00, 0.78, 0.38)),
        (0.70, 0.45, 4.8, (0.98, 0.40, 0.72)),
        (0.77, 0.35, 6.0, (0.35, 0.94, 1.00)),
        (0.84, 0.42, 5.4, (1.00, 0.80, 0.42)),
        (0.91, 0.48, 4.6, (1.00, 0.56, 0.32)),
    ]
    for lu, lv, rad, col in lights:
        px = lu * w
        py = lv * h
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        # Crisp bright pinpoint bulb core so f/1.4 circular bokeh turns into clean glowing disks
        core = np.clip((rad * 0.85 - d) / 1.8, 0.0, 1.0)
        halo = np.exp(-(d * d) / (2.0 * (rad * 2.1) ** 2)) * 0.32
        c_arr = np.array(col, dtype=np.float32)
        rgb += (core[..., None] * np.array([1.0, 0.99, 0.95], dtype=np.float32) * 0.95
                + core[..., None] * c_arr * 0.45
                + halo[..., None] * c_arr)

    # Dark moody wooden cafe table in foreground (y > 0.66)
    table_mask = np.clip((v - 0.66) * 160.0, 0.0, 1.0)
    wood_g = _wood_texture(h, w, rng)
    wood_col = np.array([0.12, 0.08, 0.055], dtype=np.float32) * wood_g[..., None]
    # Subtle soft reflection of cyan & amber city lights on tabletop
    table_glow = (
        np.exp(-((u - 0.25) / 0.18) ** 2)[..., None] * np.array([0.10, 0.06, 0.02], dtype=np.float32)
        + np.exp(-((u - 0.75) / 0.20) ** 2)[..., None] * np.array([0.02, 0.09, 0.10], dtype=np.float32)
    )
    table_rgb = wood_col + table_glow * np.exp(-((v - 0.72) / 0.18) ** 2)[..., None]
    rgb = rgb * (1.0 - table_mask[..., None]) + table_rgb * table_mask[..., None]

    # Foreground hero: porcelain coffee cup + saucer + latte art (centered-left)
    cup_x, cup_y = 0.44, 0.70
    # Contact shadow under saucer
    shad = np.exp(-(((u - cup_x) / 0.155) ** 2 + ((v - 0.805) / 0.036) ** 2))
    rgb *= (1.0 - 0.58 * shad)[..., None]

    # Saucer ellipse
    saucer_h = _ellipsoid_height(u, v, cup_x, 0.790, 0.150, 0.042, power=0.75)
    saucer_m = np.clip((saucer_h - 0.08) / 0.06, 0.0, 1.0)
    saucer_n = _height_to_normals(saucer_h, strength=34.0)

    # Cup body cylinder with curved bottom matching saucer perspective
    dx_base = np.clip((u - cup_x) / 0.080, -1.0, 1.0)
    cup_bottom_y = 0.780 + 0.017 * np.sqrt(np.clip(1.0 - dx_base * dx_base, 0.0, 1.0))
    cup_in_y = (v >= 0.595) & (v <= cup_bottom_y)
    # Taper slightly narrower toward bottom
    taper = 1.0 - 0.17 * np.clip((v - 0.595) / 0.193, 0.0, 1.0)
    cup_dx_t = (u - cup_x) / (0.094 * taper)
    cup_body = np.sqrt(np.clip(1.0 - cup_dx_t * cup_dx_t, 0.0, 1.0)) * cup_in_y.astype(np.float32)
    cup_m = np.clip((cup_body - 0.04) / 0.05, 0.0, 1.0)
    cup_n = _height_to_normals(cup_body, strength=42.0)

    # Cup handle on right
    hdl_q = ((u - (cup_x + 0.098)) / 0.034) ** 2 + ((v - 0.685) / 0.048) ** 2
    hdl_m = ((hdl_q < 1.0) & (hdl_q > 0.34)).astype(np.float32)
    hdl_m = cv2.GaussianBlur(hdl_m, (0, 0), sigmaX=1.2)
    hdl_m = np.clip(hdl_m * (1.0 - cup_m), 0.0, 1.0)

    # Top espresso opening ellipse
    rim_q = ((u - cup_x) / 0.094) ** 2 + ((v - 0.596) / 0.028) ** 2
    rim_outer = np.clip((1.06 - rim_q) / 0.08, 0.0, 1.0)
    coffee_in = np.clip((0.88 - rim_q) / 0.08, 0.0, 1.0)

    # Light directions (underexposed cafe ambient)
    L_warm = np.array([-0.6, -0.45, 0.66], dtype=np.float32)
    L_warm /= np.linalg.norm(L_warm)
    L_cool = np.array([0.75, -0.2, 0.63], dtype=np.float32)
    L_cool /= np.linalg.norm(L_cool)

    porcelain = np.array([0.28, 0.27, 0.25], dtype=np.float32)
    saucer_col = porcelain * (0.45 + 0.65 * np.clip(np.sum(saucer_n * L_warm, axis=-1), 0, 1)[..., None])
    saucer_col += np.array([0.08, 0.16, 0.20], dtype=np.float32) * np.clip(np.sum(saucer_n * L_cool, axis=-1), 0, 1)[..., None]

    cup_col = (
        porcelain * (0.38 + 0.68 * np.clip(np.sum(cup_n * L_warm, axis=-1), 0, 1)[..., None])
        + np.array([0.20, 0.14, 0.08], dtype=np.float32) * np.power(np.clip(np.sum(cup_n * L_warm, axis=-1), 0, 1), 16.0)[..., None]
        + np.array([0.06, 0.15, 0.19], dtype=np.float32) * np.power(np.clip(np.sum(cup_n * L_cool, axis=-1), 0, 1), 10.0)[..., None]
    )

    rgb = rgb * (1.0 - saucer_m[..., None]) + np.clip(saucer_col, 0.0, 1.0) * saucer_m[..., None]
    rgb = rgb * (1.0 - hdl_m[..., None]) + np.array([0.22, 0.20, 0.18], dtype=np.float32) * hdl_m[..., None]
    rgb = rgb * (1.0 - cup_m[..., None]) + np.clip(cup_col, 0.0, 1.0) * cup_m[..., None]

    # Rim & latte art interior
    rgb = rgb * (1.0 - rim_outer[..., None]) + np.array([0.36, 0.34, 0.31], dtype=np.float32) * rim_outer[..., None]
    latte_heart = np.exp(-(((u - cup_x) / 0.032) ** 2 + ((v - 0.596) / 0.011) ** 2))
    espresso_col = np.array([0.13, 0.08, 0.04], dtype=np.float32) * (1.0 - latte_heart[..., None]) + np.array([0.42, 0.35, 0.27], dtype=np.float32) * latte_heart[..., None]
    rgb = rgb * (1.0 - coffee_in[..., None]) + espresso_col * coffee_in[..., None]

    # Small rounded warm glass candle votive on right side of table
    vx = 0.65
    vdx = np.clip((u - vx) / 0.040, -1.0, 1.0)
    v_bot = 0.774 + 0.011 * np.sqrt(np.clip(1.0 - vdx * vdx, 0.0, 1.0))
    v_top = 0.674 + 0.008 * np.sqrt(np.clip(1.0 - vdx * vdx, 0.0, 1.0))
    votive_body = ((np.abs(u - vx) < 0.040) & (v >= v_top - 0.012) & (v <= v_bot)).astype(np.float32)
    votive_body = cv2.GaussianBlur(votive_body, (0, 0), sigmaX=1.2)
    votive_cyl = np.sqrt(np.clip(1.0 - vdx * vdx, 0.0, 1.0)) * votive_body
    votive_glow = np.exp(-(((u - vx) / 0.065) ** 2 + ((v - 0.715) / 0.075) ** 2))
    rgb += votive_glow[..., None] * np.array([0.36, 0.20, 0.06], dtype=np.float32)
    rgb = rgb * (1.0 - 0.58 * votive_body[..., None]) + (
        np.array([0.32, 0.19, 0.09], dtype=np.float32) * (0.45 + 0.65 * votive_cyl[..., None])
    ) * (0.58 * votive_body[..., None])
    flame = np.exp(-(((u - vx) / 0.009) ** 2 + ((v - 0.704) / 0.020) ** 2))
    rgb += flame[..., None] * np.array([1.0, 0.80, 0.40], dtype=np.float32) * 0.95

    # Subtle rising steam wisps above coffee cup
    steam_n = _fbm(h, w, rng, scales=(100, 48, 24))
    steam = (
        np.exp(-((u - (cup_x + 0.015 * np.sin(v * 28.0))) / 0.045) ** 2)
        * np.clip((0.59 - v) / 0.05, 0.0, 1.0)
        * np.exp(-np.clip(0.58 - v, 0.0, 1.0) * 8.5)
        * np.clip((steam_n - 0.36) * 2.0, 0.0, 1.0)
    )
    rgb += steam[..., None] * np.array([0.22, 0.24, 0.26], dtype=np.float32)

    # Intentional flaw: slight greenish fluorescent cast + high-ISO color noise
    rgb[:, :, 0] *= 0.94
    rgb[:, :, 1] = rgb[:, :, 1] * 1.05 + 0.018
    rgb[:, :, 2] *= 1.01
    luma_n = rng.normal(0.0, 0.026, (h, w, 1)).astype(np.float32)
    chroma_n = rng.normal(0.0, 0.022, (h, w, 3)).astype(np.float32)
    rgb = np.clip(rgb + luma_n + chroma_n, 0.0, 1.0)

    return cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _build_indoor_desk(w: int = 1280, h: int = 960) -> np.ndarray:
    """Create a flatly lit indoor studio desk scene with perfume bottle & camera lens."""
    rng = np.random.default_rng(777)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)

    # Muted cool taupe studio wall backdrop
    wall_noise = _fbm(h, w, rng, scales=(180, 90, 45))
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    base_wall = np.array([0.24, 0.25, 0.27], dtype=np.float32)
    rgb += base_wall[None, None, :] * (0.85 + 0.26 * wall_noise[..., None])
    # Subtle soft falloff from left window
    rgb *= (0.72 + 0.42 * np.exp(-((u - 0.14) / 0.55) ** 2))[..., None]

    # Frosted studio window (far background left)
    win_mask = ((u > 0.05) & (u < 0.34) & (v > 0.08) & (v < 0.56)).astype(np.float32)
    win_glow = np.array([0.52, 0.57, 0.64], dtype=np.float32) * (0.85 + 0.18 * (1.0 - v[..., None]))
    rgb = rgb * (1.0 - win_mask[..., None]) + win_glow * win_mask[..., None]
    # Window frame mullions
    mullion = (
        ((np.abs(u - 0.195) < 0.008) | (np.abs(v - 0.32) < 0.010)) & (win_mask > 0.5)
    ).astype(np.float32)
    frame_border = (
        ((np.abs(u - 0.05) < 0.012) | (np.abs(u - 0.34) < 0.012) | (np.abs(v - 0.08) < 0.014) | (np.abs(v - 0.56) < 0.014))
        & (u > 0.03) & (u < 0.36) & (v > 0.06) & (v < 0.58)
    ).astype(np.float32)
    rgb = rgb * (1.0 - np.maximum(mullion, frame_border)[..., None]) + np.array([0.15, 0.14, 0.14], dtype=np.float32) * np.maximum(mullion, frame_border)[..., None]

    # Floating wooden bookshelf + books (far/mid background right)
    shelf_m = ((u > 0.54) & (u < 0.96) & (v > 0.37) & (v < 0.40)).astype(np.float32)
    rgb = rgb * (1.0 - shelf_m[..., None]) + np.array([0.23, 0.17, 0.12], dtype=np.float32) * shelf_m[..., None]
    books = [
        (0.56, 0.595, 0.17, (0.34, 0.18, 0.19)),
        (0.597, 0.630, 0.19, (0.19, 0.24, 0.32)),
        (0.632, 0.662, 0.21, (0.44, 0.37, 0.24)),
        (0.664, 0.702, 0.16, (0.21, 0.29, 0.25)),
        (0.704, 0.734, 0.20, (0.48, 0.45, 0.40)),
        (0.736, 0.768, 0.18, (0.32, 0.21, 0.27)),
    ]
    for x0, x1, y0, col in books:
        bm = ((u >= x0) & (u <= x1) & (v >= y0) & (v <= 0.37)).astype(np.float32)
        rgb = rgb * (1.0 - bm[..., None]) + np.array(col, dtype=np.float32) * bm[..., None]

    # Small minimalist potted plant on right end of shelf
    pot_m = ((u > 0.83) & (u < 0.91) & (v > 0.29) & (v < 0.37)).astype(np.float32)
    rgb = rgb * (1.0 - pot_m[..., None]) + np.array([0.45, 0.38, 0.33], dtype=np.float32) * pot_m[..., None]
    for lx, ly, rx, ry in [(0.87, 0.23, 0.025, 0.06), (0.84, 0.25, 0.032, 0.038), (0.90, 0.25, 0.030, 0.038)]:
        lm = _ellipsoid_height(u, v, lx, ly, rx, ry) > 0.18
        rgb[lm] = np.array([0.19, 0.29, 0.21], dtype=np.float32)

    # Gently blur far background for natural room depth
    rgb = cv2.GaussianBlur(rgb, (0, 0), sigmaX=2.2)

    # Soft matte wooden desk surface (y > 0.63) with realistic elongated wood grain
    desk_m = np.clip((v - 0.63) * 140.0, 0.0, 1.0)
    wood_g = _wood_texture(h, w, rng)
    desk_col = np.array([0.27, 0.21, 0.16], dtype=np.float32) * wood_g[..., None]
    rgb = rgb * (1.0 - desk_m[..., None]) + desk_col * desk_m[..., None]

    # Soft ambient desk contact shadows
    shad_p = np.exp(-(((u - 0.43) / 0.12) ** 2 + ((v - 0.775) / 0.032) ** 2))
    shad_l = np.exp(-(((u - 0.67) / 0.11) ** 2 + ((v - 0.805) / 0.030) ** 2))
    rgb *= (1.0 - 0.42 * np.maximum(shad_p, shad_l))[..., None]

    # Hero 1: Glossy Luxury Glass Perfume Bottle (foreground center-left)
    bx = 0.42
    # Rounded glass body heightfield
    body_rx = 0.095
    body_in = (v >= 0.45) & (v <= 0.77) & (np.abs(u - bx) <= body_rx)
    norm_dx = (u - bx) / body_rx
    norm_dy = (v - 0.61) / 0.16
    bottle_h = np.sqrt(np.clip(1.0 - np.power(np.abs(norm_dx), 2.8) - 0.12 * np.power(np.abs(norm_dy), 4.0), 0.0, 1.0)) * body_in.astype(np.float32)
    bottle_m = np.clip((bottle_h - 0.05) / 0.08, 0.0, 1.0)
    bottle_n = _height_to_normals(bottle_h, strength=44.0)

    # Glass specular + warm amber perfume liquid interior
    is_liquid = np.clip((v - 0.50) / 0.02, 0.0, 1.0)
    amber = np.array([0.46, 0.31, 0.17], dtype=np.float32)
    clear_glass = np.array([0.38, 0.41, 0.43], dtype=np.float32)
    glass_base = clear_glass * (1.0 - 0.75 * is_liquid[..., None]) + amber * (0.75 * is_liquid[..., None])
    L_win = np.array([-0.68, -0.35, 0.64], dtype=np.float32)
    L_win /= np.linalg.norm(L_win)
    spec_glass = np.power(np.clip(np.sum(bottle_n * L_win, axis=-1), 0.0, 1.0), 18.0)
    rim_glass = np.power(np.clip(1.0 - bottle_n[:, :, 2], 0.0, 1.0), 2.0) * 0.25
    bottle_col = glass_base * (0.65 + 0.45 * bottle_n[:, :, 2][..., None]) + spec_glass[..., None] * 0.42 + rim_glass[..., None]

    # Embossed minimalist cream label
    lbl_m = ((np.abs(u - bx) < 0.062) & (v > 0.555) & (v < 0.695)).astype(np.float32)
    lbl_col = np.array([0.62, 0.59, 0.54], dtype=np.float32) * (0.85 + 0.18 * bottle_n[:, :, 2][..., None])
    bottle_col = bottle_col * (1.0 - lbl_m[..., None]) + lbl_col * lbl_m[..., None]
    # Tiny dark label typographic accent lines
    line_m = ((np.abs(u - bx) < 0.036) & ((np.abs(v - 0.610) < 0.004) | (np.abs(v - 0.635) < 0.0025)) & (lbl_m > 0.5)).astype(np.float32)
    bottle_col = bottle_col * (1.0 - 0.65 * line_m[..., None])

    rgb = rgb * (1.0 - bottle_m[..., None]) + np.clip(bottle_col, 0.0, 1.0) * bottle_m[..., None]

    # Metallic brass collar
    collar_m = ((np.abs(u - bx) < 0.032) & (v > 0.405) & (v < 0.455)).astype(np.float32)
    cdx = (u - bx) / 0.032
    collar_n_x = np.clip(cdx, -1.0, 1.0)
    collar_sheen = np.exp(-((collar_n_x + 0.35) / 0.32) ** 2)
    collar_col = np.array([0.48, 0.39, 0.25], dtype=np.float32) * (0.55 + 0.80 * collar_sheen[..., None])
    rgb = rgb * (1.0 - collar_m[..., None]) + np.clip(collar_col, 0.0, 1.0) * collar_m[..., None]

    # Matte obsidian rounded cap
    cap_m = ((np.abs(u - bx) < 0.044) & (v > 0.315) & (v < 0.406)).astype(np.float32)
    cap_dx = np.clip((u - bx) / 0.044, -1.0, 1.0)
    cap_cyl = np.sqrt(np.clip(1.0 - cap_dx * cap_dx, 0.0, 1.0))
    cap_col = np.array([0.12, 0.12, 0.14], dtype=np.float32) * (0.6 + 0.9 * cap_cyl[..., None])
    rgb = rgb * (1.0 - cap_m[..., None]) + np.clip(cap_col, 0.0, 1.0) * cap_m[..., None]

    # Hero 2: Vintage Camera Lens resting upright/angled (foreground right)
    lx, ly = 0.67, 0.695
    lens_in = (np.abs(u - lx) < 0.088) & (v > 0.59) & (v < 0.80)
    ldx = (u - lx) / 0.088
    lens_cyl = np.sqrt(np.clip(1.0 - ldx * ldx, 0.0, 1.0)) * lens_in.astype(np.float32)
    lens_m = np.clip((lens_cyl - 0.05) / 0.05, 0.0, 1.0)
    # Ribbed rubber focus grip
    ribs = 0.5 + 0.5 * np.sin((u - lx) * 520.0)
    is_rib = ((v > 0.635) & (v < 0.745)).astype(np.float32)
    lens_col = np.array([0.13, 0.13, 0.15], dtype=np.float32) * (0.55 + 0.75 * lens_cyl[..., None]) * (1.0 - 0.25 * is_rib[..., None] * ribs[..., None])
    # Silver aperture ring
    silv_m = ((v > 0.752) & (v < 0.772) & (lens_m > 0.5)).astype(np.float32)
    lens_col = lens_col * (1.0 - silv_m[..., None]) + (np.array([0.46, 0.48, 0.51], dtype=np.float32) * (0.6 + 0.6 * lens_cyl[..., None])) * silv_m[..., None]
    # Classic tiny red dot accent
    dot_m = (((u - (lx - 0.025)) ** 2 + (v - 0.762) ** 2) < 0.0065 ** 2).astype(np.float32)
    lens_col = lens_col * (1.0 - dot_m[..., None]) + np.array([0.75, 0.14, 0.14], dtype=np.float32) * dot_m[..., None]
    rgb = rgb * (1.0 - lens_m[..., None]) + np.clip(lens_col, 0.0, 1.0) * lens_m[..., None]

    # Curved multi-coated front glass element at top of lens
    top_q = ((u - lx) / 0.082) ** 2 + ((v - 0.592) / 0.032) ** 2
    bezel_m = np.clip((1.08 - top_q) / 0.09, 0.0, 1.0)
    glass_m = np.clip((0.82 - top_q) / 0.08, 0.0, 1.0)
    rgb = rgb * (1.0 - bezel_m[..., None]) + np.array([0.11, 0.11, 0.13], dtype=np.float32) * bezel_m[..., None]
    coat_g = np.exp(-(((u - (lx - 0.022)) / 0.036) ** 2 + ((v - 0.586) / 0.015) ** 2))
    coat_m = np.exp(-(((u - (lx + 0.028)) / 0.030) ** 2 + ((v - 0.598) / 0.012) ** 2))
    optic_col = (
        np.array([0.07, 0.10, 0.15], dtype=np.float32)
        + coat_g[..., None] * np.array([0.14, 0.42, 0.46], dtype=np.float32)
        + coat_m[..., None] * np.array([0.32, 0.14, 0.38], dtype=np.float32)
    )
    rgb = rgb * (1.0 - glass_m[..., None]) + np.clip(optic_col, 0.0, 1.0) * glass_m[..., None]

    # Deliberately flat dim indoor tone + mild sensor noise
    rgb = np.clip(rgb * 0.88 + 0.035 + rng.normal(0.0, 0.009, (h, w, 3)).astype(np.float32), 0.0, 1.0)
    return cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def generate_samples(force: bool = False) -> List[Dict[str, str]]:
    """Ensure all 3 sample photographs exist in frontend/samples/ and return metadata."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "backlit_portrait": _build_backlit_portrait,
        "night_cafe": _build_night_cafe,
        "indoor_desk": _build_indoor_desk,
    }

    for meta in SAMPLES_METADATA:
        sample_id = meta["id"]
        out_path = SAMPLES_DIR / f"{sample_id}.jpg"
        if force or not out_path.exists():
            img_bgr = builders[sample_id](1280, 960)
            cv2.imwrite(str(out_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

    return [dict(m) for m in SAMPLES_METADATA]
