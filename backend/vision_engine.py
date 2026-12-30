"""Pure OpenCV + NumPy + PIL Computer Vision engine for Lumina3D."""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw JPEG/PNG/WEBP image bytes to BGR uint8 ndarray."""
    if not image_bytes:
        raise ValueError("Empty image payload")

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is not None and img_bgr.size > 0:
        return img_bgr

    # Fallback to Pillow (handles edge-case WEBP/PNG/EXIF cleanly)
    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            rgb = np.array(pil_img, dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc


def _encode_rgb_png_data_url(rgb_uint8: np.ndarray) -> str:
    """Encode a 3-channel opaque 24-bit RGB uint8 image as a PNG data URL.

    Never includes an alpha channel, avoiding WebGL premultiplied-alpha corruption.
    """
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError("Expected 3-channel RGB image for opaque PNG encoding")
    pil_img = Image.fromarray(np.ascontiguousarray(rgb_uint8, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=False, compress_level=3)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def _detect_faces_prior(gray_u8: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return smooth elliptical 3D head/torso depth prior and count of detected faces."""
    h, w = gray_u8.shape[:2]
    prior = np.zeros((h, w), dtype=np.float32)
    faces_count = 0

    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            faces = cascade.detectMultiScale(
                gray_u8,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(max(32, min(h, w) // 10), max(32, min(h, w) // 10)),
            )
            if len(faces) > 0:
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                for (fx, fy, fw, fh) in faces:
                    faces_count += 1
                    cx = fx + fw * 0.5
                    cy = fy + fh * 0.48
                    rx = max(fw * 0.62, 1.0)
                    ry = max(fh * 0.78, 1.0)
                    q_head = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
                    head_dome = 0.74 + 0.26 * np.sqrt(np.clip(1.0 - q_head, 0.0, 1.0))
                    head_dome = np.where(q_head <= 1.0, head_dome, 0.0)

                    # Soft torso dome below head
                    tx = cx
                    ty = fy + fh * 2.15
                    trx = max(fw * 1.65, 1.0)
                    try_r = max(fh * 1.45, 1.0)
                    q_torso = ((xx - tx) / trx) ** 2 + ((yy - ty) / try_r) ** 2
                    torso_dome = 0.66 + 0.22 * np.sqrt(np.clip(1.0 - q_torso, 0.0, 1.0))
                    torso_dome = np.where(q_torso <= 1.0, torso_dome, 0.0)

                    prior = np.maximum(prior, np.maximum(head_dome, torso_dome).astype(np.float32))
    except Exception:
        pass

    return prior, faces_count


def compute_depth_and_normals(img_bgr: np.ndarray, max_side: int = 768) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute relative depth map [0..1] and 3D RGB surface normal map uint8."""
    work = _resize_max_side(img_bgr, max_side)
    h, w = work.shape[:2]

    # Mild pre-smoothing so sensor noise doesn't contaminate depth or normals
    smooth_bgr = cv2.bilateralFilter(work, d=7, sigmaColor=36, sigmaSpace=28)
    gray_u8 = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray_u8.astype(np.float32) / 255.0

    # LAB color distance from top/side border (great for foreground vs sky/wall separation)
    lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_pixels = np.concatenate(
        [
            lab[: max(4, h // 10), :, :].reshape(-1, 3),
            lab[:, : max(4, w // 12), :].reshape(-1, 3),
            lab[:, -max(4, w // 12) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_pixels, axis=0)
    dist_bg = np.sqrt(np.sum((lab - bg_med[None, None, :]) ** 2, axis=-1))
    dist_bg = dist_bg / (np.percentile(dist_bg, 97) + 1e-6)
    dist_bg = np.clip(dist_bg, 0.0, 1.0)

    # Local gradient / focus energy saliency (sharp foreground subjects vs soft background)
    gx_s = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx_s * gx_s + gy_s * gy_s)
    ksize = max(15, (min(h, w) // 16) | 1)
    focus_sal = cv2.GaussianBlur(edge_mag, (ksize, ksize), sigmaX=ksize * 0.35)
    focus_sal = focus_sal / (np.percentile(focus_sal, 98) + 1e-6)
    focus_sal = np.clip(focus_sal, 0.0, 1.0)

    # Spatial composition priors: ground plane ramp + center-lower hero bias
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1.0, float(w - 1))
    v = yy / max(1.0, float(h - 1))
    ground_prior = np.power(np.clip((v - 0.10) / 0.90, 0.0, 1.0), 1.15)
    center_prior = np.exp(-(((u - 0.50) / 0.38) ** 2 + ((v - 0.58) / 0.42) ** 2))

    # Combine heuristic cues cleanly
    depth = (
        0.34 * dist_bg
        + 0.24 * ground_prior
        + 0.22 * center_prior
        + 0.20 * focus_sal
    ).astype(np.float32)

    # Boost foreground if face(s) detected via Haar Cascade
    face_prior, faces_count = _detect_faces_prior(gray_u8)
    if faces_count > 0:
        face_prior = cv2.GaussianBlur(face_prior, (0, 0), sigmaX=max(4.0, min(h, w) * 0.018))
        depth = np.maximum(depth, face_prior)

    # Multi-pass edge-aware bilateral smoothing so silhouettes align cleanly
    depth_u8_init = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    d_smooth = cv2.bilateralFilter(depth_u8_init, d=9, sigmaColor=42, sigmaSpace=38)
    d_smooth = cv2.bilateralFilter(d_smooth, d=9, sigmaColor=30, sigmaSpace=26)
    depth_f = d_smooth.astype(np.float32) / 255.0

    # Robust contrast stretch so depth uses full [0..1] range
    lo = float(np.percentile(depth_f, 2))
    hi = float(np.percentile(depth_f, 99))
    if hi - lo > 0.05:
        depth_f = np.clip((depth_f - lo) / (hi - lo), 0.0, 1.0)

    # 3D Surface Normals: macro Sobel from depth + subtle micro-relief from luminance
    d_macro = cv2.GaussianBlur(depth_f, (0, 0), sigmaX=max(1.5, min(h, w) * 0.008))
    dz_dx = cv2.Sobel(d_macro, cv2.CV_32F, 1, 0, ksize=5) / 32.0
    dz_dy = cv2.Sobel(d_macro, cv2.CV_32F, 0, 1, ksize=5) / 32.0

    luma_soft = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=1.2)
    dl_dx = cv2.Sobel(luma_soft, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dl_dy = cv2.Sobel(luma_soft, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    # Image space (+x right, +y down, +z toward camera)
    fg_relief = 0.35 + 0.65 * depth_f
    nx = -(dz_dx * 14.0 + dl_dx * 2.2 * fg_relief)
    ny = -(dz_dy * 14.0 + dl_dy * 2.2 * fg_relief)
    nz = np.ones_like(depth_f, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz = np.maximum(nz * inv_len, 0.05)

    normals = np.stack([nx, ny, nz], axis=-1)
    normal_rgb = np.clip((normals * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return depth_f, normal_rgb, faces_count


def analyze_depth_and_normals(image_bytes: bytes) -> Dict[str, Any]:
    """Return JSON payload with TWO separate opaque 24-bit RGB PNG data URLs."""
    img_bgr = decode_image(image_bytes)
    depth_f, normal_rgb, faces_count = compute_depth_and_normals(img_bgr, max_side=768)
    h, w = depth_f.shape[:2]

    depth_u8 = np.clip(depth_f * 255.0, 0, 255).astype(np.uint8)
    depth_rgb = np.stack([depth_u8, depth_u8, depth_u8], axis=-1)

    return {
        "ok": True,
        "width": int(w),
        "height": int(h),
        "faces_detected": int(faces_count),
        "depth_map": _encode_rgb_png_data_url(depth_rgb),
        "normal_map": _encode_rgb_png_data_url(normal_rgb),
    }


def apply_free_pipeline(
    img_bgr: np.ndarray,
    shadow_lift: float = 0.65,
    denoise: float = 0.50,
    warmth: float = 0.0,
    contrast: float = 0.15,
    clarity: float = 0.25,
) -> np.ndarray:
    """Apply fast highlight-safe shadow rescue, colored denoising, warmth & clarity."""
    shadow_lift = _clamp(shadow_lift, 0.0, 1.5)
    denoise = _clamp(denoise, 0.0, 1.0)
    warmth = _clamp(warmth, -1.0, 1.0)
    contrast = _clamp(contrast, -0.5, 1.0)
    clarity = _clamp(clarity, 0.0, 1.0)

    work = _resize_max_side(img_bgr, 1920)

    # Fast colored denoising scaled smoothly by denoise parameter
    if denoise > 0.02:
        h_luma = 1.5 + 6.5 * denoise
        h_color = 2.5 + 8.5 * denoise
        work = cv2.fastNlMeansDenoisingColored(
            work,
            None,
            h=h_luma,
            hColor=h_color,
            templateWindowSize=5,
            searchWindowSize=15,
        )

    # Convert to CIE LAB for perceptual highlight-safe tone mapping
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_u8 = np.clip(lab[:, :, 0], 0, 255).astype(np.uint8)
    L_norm = lab[:, :, 0] / 255.0

    # Adaptive highlight-safe shadow lift (leaves bright sunset skies > 165 safe!)
    if shadow_lift > 0.005:
        gamma = max(0.30, 1.0 - 0.56 * min(shadow_lift, 1.25))
        lifted = np.power(np.clip(L_norm, 1e-5, 1.0), gamma)
        # Preferentially target shadows (L < ~165 / 255)
        w_shadow = np.clip((0.68 - L_norm) / 0.44, 0.0, 1.0)
        w_shadow = w_shadow * w_shadow * (3.0 - 2.0 * w_shadow)
        # Extra gentle toe lift for very deep backlit faces (L < 0.28)
        toe_boost = np.clip((0.30 - L_norm) / 0.30, 0.0, 1.0) * 0.14 * min(shadow_lift, 1.2)
        L_out = L_norm * (1.0 - w_shadow) + lifted * w_shadow + toe_boost
        L_out = np.clip(L_out, 0.0, 1.0)
    else:
        L_out = L_norm

    # Gentle CLAHE local contrast blended subtly to add pop without halos
    if contrast > 0.02 or clarity > 0.02:
        clahe = cv2.createCLAHE(clipLimit=1.5 + 1.2 * max(0.0, contrast), tileGridSize=(8, 8))
        L_clahe = clahe.apply(np.clip(L_out * 255.0, 0, 255).astype(np.uint8)).astype(np.float32) / 255.0
        blend = min(0.28, 0.14 * max(0.0, contrast) + 0.14 * clarity)
        L_out = L_out * (1.0 - blend) + L_clahe * blend

    # Smooth S-curve contrast around mid-gray
    if abs(contrast) > 0.005:
        strength = contrast * 0.42
        s_curve = L_out + strength * (L_out - 0.5) * (1.0 - 4.0 * (L_out - 0.5) ** 2)
        L_out = np.clip(s_curve, 0.0, 1.0)

    lab[:, :, 0] = np.clip(L_out * 255.0, 0.0, 255.0)
    # Warmth shift in CIE a/b channels (positive = golden amber, negative = cool twilight)
    if abs(warmth) > 0.005:
        lab[:, :, 1] = np.clip(lab[:, :, 1] + warmth * 3.8, 0.0, 255.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] + warmth * 16.5, 0.0, 255.0)

    out_bgr = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Midtone clarity via subtle luminance unsharp mask
    if clarity > 0.02:
        blur = cv2.GaussianBlur(out_bgr, (0, 0), sigmaX=1.6)
        amount = 0.25 + 0.65 * clarity
        out_bgr = cv2.addWeighted(out_bgr, 1.0 + amount, blur, -amount, 0)

    return out_bgr


def process_free_enhance(
    image_bytes: bytes,
    shadow_lift: float = 0.65,
    denoise: float = 0.50,
    warmth: float = 0.0,
    contrast: float = 0.15,
    clarity: float = 0.25,
) -> Tuple[bytes, int, int]:
    """Run free HD enhancement pipeline and encode clean watermark-free JPEG."""
    img_bgr = decode_image(image_bytes)
    enhanced = apply_free_pipeline(
        img_bgr,
        shadow_lift=shadow_lift,
        denoise=denoise,
        warmth=warmth,
        contrast=contrast,
        clarity=clarity,
    )
    h, w = enhanced.shape[:2]
    ok, buf = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Failed to encode enhanced JPEG")
    return buf.tobytes(), int(w), int(h)


def _apply_3d_relight(
    rgb_f: np.ndarray,
    depth: np.ndarray,
    normals: np.ndarray,
    light_x: float,
    light_y: float,
    light_z: float,
    light_intensity: float,
    light_color: str,
    ambient_dim: float,
) -> np.ndarray:
    """Apply 3D Lambertian + Blinn-Phong point relighting in float32 RGB [0..1]."""
    h, w = rgb_f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1.0, float(w - 1))
    v = yy / max(1.0, float(h - 1))
    z = depth * 0.35

    # Studio background ambient dimming for separation
    if ambient_dim > 0.005:
        bg_factor = 1.0 - 0.62 * _clamp(ambient_dim, 0.0, 1.0) * np.power(1.0 - depth, 1.25)
        rgb_f = rgb_f * bg_factor[..., None]

    if light_intensity <= 0.005:
        return np.clip(rgb_f, 0.0, 1.0)

    def _point_light(lx: float, ly: float, lz: float, col: Tuple[float, float, float], power: float) -> np.ndarray:
        dx = lx - u
        dy = ly - v
        dz = lz - z
        dist2 = dx * dx + dy * dy + dz * dz + 1e-6
        inv_dist = 1.0 / np.sqrt(dist2)
        L_x = dx * inv_dist
        L_y = dy * inv_dist
        L_z = dz * inv_dist

        atten = 1.0 / (1.0 + 1.05 * dist2)
        ndotl = np.clip(normals[:, :, 0] * L_x + normals[:, :, 1] * L_y + normals[:, :, 2] * L_z, 0.0, 1.0)

        # Soft Blinn-Phong specular highlight weighted by foreground depth
        hx = L_x
        hy = L_y
        hz = L_z + 1.0
        h_inv = 1.0 / np.sqrt(hx * hx + hy * hy + hz * hz + 1e-6)
        ndoth = np.clip(
            normals[:, :, 0] * hx * h_inv + normals[:, :, 1] * hy * h_inv + normals[:, :, 2] * hz * h_inv,
            0.0,
            1.0,
        )
        fg_weight = 0.12 + 0.88 * np.power(depth, 1.35)
        spec = np.power(ndoth, 24.0) * 0.45 * fg_weight

        diffuse_amt = (ndotl * 0.85 * fg_weight + spec) * atten * power
        col_arr = np.array(col, dtype=np.float32)
        # Blend multiplicative albedo illumination + additive soft sheen
        return (rgb_f * col_arr * (diffuse_amt[..., None] * 1.15)) + (col_arr * (diffuse_amt[..., None] * 0.14))

    palette = {
        "golden_hour": (1.00, 0.79, 0.48),
        "rembrandt_soft": (1.00, 0.91, 0.78),
        "moonlight_cool": (0.58, 0.78, 1.00),
        "sunset_rim": (1.00, 0.50, 0.28),
    }

    if light_color == "neon_cyber":
        # Dual opposing magenta & cyan studio rim lights
        contrib_a = _point_light(light_x, light_y, light_z, (1.00, 0.22, 0.78), light_intensity * 0.78)
        contrib_b = _point_light(1.0 - light_x, max(0.1, min(0.9, light_y + 0.08)), light_z, (0.16, 0.92, 1.00), light_intensity * 0.78)
        lit = rgb_f + contrib_a + contrib_b
    else:
        col = palette.get(light_color, palette["golden_hour"])
        lit = rgb_f + _point_light(light_x, light_y, light_z, col, light_intensity)

    # Gentle photographic highlight roll-off (Reinhard-inspired knee above 0.85)
    over = np.maximum(lit - 0.85, 0.0)
    lit = np.where(lit > 0.85, 0.85 + over / (1.0 + over * 1.8), lit)
    return np.clip(lit, 0.0, 1.0)


def _apply_dslr_bokeh(
    rgb_f: np.ndarray,
    depth: np.ndarray,
    bokeh_blur: float,
    focal_depth: float,
) -> np.ndarray:
    """Apply circular disk aperture f/1.4 bokeh with highlight orb bloom."""
    bokeh_blur = _clamp(bokeh_blur, 0.0, 1.0)
    if bokeh_blur <= 0.02:
        return rgb_f

    h, w = rgb_f.shape[:2]
    scale = max(h, w) / 1280.0
    radius = int(round(6 + bokeh_blur * 19.0 * scale))
    radius = max(5, min(27, radius))
    ksize = radius * 2 + 1

    # Crisp flat-topped circular optical aperture kernel for unmistakable f/1.4 bokeh orbs
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    cv2.circle(kernel, (radius, radius), radius, 1.0, thickness=-1, lineType=cv2.LINE_AA)
    kernel = cv2.GaussianBlur(kernel, (3, 3), sigmaX=0.4)
    kernel /= float(np.sum(kernel)) + 1e-8

    # Non-linear highlight boost before disk convolution so pinpoint lights bloom into luminous orbs
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    hi_boost = np.clip((luma - 0.62) / 0.34, 0.0, 1.0)
    # Weight primarily background pixels so bright foreground rim doesn't bleed heavily
    bg_weight = np.clip(1.0 - (depth - focal_depth) * 1.8, 0.20, 1.0)
    boosted = rgb_f * (1.0 + (hi_boost * hi_boost * 6.5 * bokeh_blur * bg_weight)[..., None])

    blurred = cv2.filter2D(np.ascontiguousarray(boosted, dtype=np.float32), -1, kernel, borderType=cv2.BORDER_REFLECT)
    blurred = np.clip(blurred, 0.0, 1.0)

    # Smooth Circle-of-Confusion transition from sharp focal plane to blurred background/foreground
    coc = np.clip((np.abs(depth - _clamp(focal_depth, 0.0, 1.0)) - 0.08) / 0.34, 0.0, 1.0)
    coc = coc * coc * (3.0 - 2.0 * coc)
    coc = cv2.GaussianBlur(coc.astype(np.float32), (0, 0), sigmaX=2.2)

    return np.clip(rgb_f * (1.0 - coc[..., None]) + blurred * coc[..., None], 0.0, 1.0)


def _apply_film_lut(rgb_f: np.ndarray, film_lut: str) -> np.ndarray:
    """Apply subtle photographic film-stock color emulation."""
    if film_lut == "portra_400":
        # Warm filmic lifted toe, golden skin mids, creamy slightly muted highlights
        out = np.empty_like(rgb_f)
        out[:, :, 0] = np.clip(0.025 + rgb_f[:, :, 0] * 1.02, 0.0, 1.0)
        out[:, :, 1] = np.clip(0.018 + rgb_f[:, :, 1] * 0.99, 0.0, 1.0)
        out[:, :, 2] = np.clip(0.012 + rgb_f[:, :, 2] * 0.93, 0.0, 1.0)
        # Mild pastel highlight shoulder
        out = np.power(out, 0.96)
        luma = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2])[..., None]
        return np.clip(luma + (out - luma) * 1.06, 0.0, 1.0)

    if film_lut == "cinestill_800t":
        # Cool tungsten cyan shadows, warm amber highlights & subtle halation glow
        luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        shad = np.clip(1.0 - luma * 1.5, 0.0, 1.0)[..., None]
        high = np.clip((luma - 0.52) / 0.48, 0.0, 1.0)[..., None]
        out = rgb_f + shad * np.array([-0.025, 0.012, 0.055], dtype=np.float32) + high * np.array([0.055, 0.015, -0.025], dtype=np.float32)
        # Classic red-orange halation around ultra-bright highlights
        bright = np.clip((luma - 0.80) / 0.20, 0.0, 1.0)
        halo = cv2.GaussianBlur(bright, (0, 0), sigmaX=9.0)[..., None]
        out += halo * np.array([0.22, 0.05, 0.02], dtype=np.float32)
        return np.clip(out, 0.0, 1.0)

    if film_lut == "leica_bw":
        # Dramatic silver-gelatin monochrome favoring crisp red-channel skin luminance
        mono = 0.42 * rgb_f[:, :, 0] + 0.46 * rgb_f[:, :, 1] + 0.12 * rgb_f[:, :, 2]
        mono = np.clip(0.5 + (mono - 0.5) * 1.24, 0.0, 1.0)
        # Rich filmic shadow curve
        mono = np.power(mono, 1.04)
        return np.stack([mono, mono, mono], axis=-1)

    return rgb_f


def process_vip_4k(image_bytes: bytes, params: Dict[str, Any]) -> Tuple[bytes, int, int]:
    """Run full 3D Relight + f/1.4 Bokeh + Film LUT + 4K UHD upscale pipeline."""
    shadow_lift = float(params.get("shadow_lift", 0.65))
    denoise = float(params.get("denoise", 0.50))
    warmth = float(params.get("warmth", 0.0))
    contrast = float(params.get("contrast", 0.15))
    clarity = float(params.get("clarity", 0.25))

    light_x = _clamp(float(params.get("light_x", 0.35)), 0.0, 1.0)
    light_y = _clamp(float(params.get("light_y", 0.30)), 0.0, 1.0)
    light_z = _clamp(float(params.get("light_z", 0.55)), 0.15, 1.5)
    light_intensity = _clamp(float(params.get("light_intensity", 0.85)), 0.0, 2.0)
    light_color = str(params.get("light_color", "golden_hour")).strip().lower()
    ambient_dim = _clamp(float(params.get("ambient_dim", 0.25)), 0.0, 1.0)

    bokeh_blur = _clamp(float(params.get("bokeh_blur", 0.35)), 0.0, 1.0)
    focal_depth = _clamp(float(params.get("focal_depth", 0.78)), 0.0, 1.0)
    film_lut = str(params.get("film_lut", "none")).strip().lower()

    # 1. Shadow rescue & colored denoising at working resolution (<= 1920px)
    img_bgr = decode_image(image_bytes)
    enhanced_bgr = apply_free_pipeline(
        img_bgr,
        shadow_lift=shadow_lift,
        denoise=denoise,
        warmth=warmth,
        contrast=contrast,
        clarity=clarity,
    )
    h, w = enhanced_bgr.shape[:2]

    # 2. Compute depth & 3D normals matching exact working resolution
    depth_small, normal_rgb_small, _ = compute_depth_and_normals(enhanced_bgr, max_side=768)
    depth = cv2.resize(depth_small, (w, h), interpolation=cv2.INTER_LINEAR)
    normal_rgb = cv2.resize(normal_rgb_small, (w, h), interpolation=cv2.INTER_LINEAR)
    normals = (normal_rgb.astype(np.float32) / 255.0) * 2.0 - 1.0
    n_len = np.sqrt(np.sum(normals * normals, axis=-1, keepdims=True)) + 1e-8
    normals = normals / n_len

    # 3. 3D Directional/Point Relighting
    rgb_f = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_f = _apply_3d_relight(
        rgb_f,
        depth=depth,
        normals=normals,
        light_x=light_x,
        light_y=light_y,
        light_z=light_z,
        light_intensity=light_intensity,
        light_color=light_color,
        ambient_dim=ambient_dim,
    )

    # 4. Optical DSLR f/1.4 Depth-of-Field Bokeh
    rgb_f = _apply_dslr_bokeh(rgb_f, depth=depth, bokeh_blur=bokeh_blur, focal_depth=focal_depth)

    # 5. Film Stock LUT
    rgb_f = _apply_film_lut(rgb_f, film_lut=film_lut)

    # 6. Upscale to 4K UHD (3840px long edge) via LANCZOS4 + crisp luminance unsharp mask
    if w >= h:
        out_w = 3840
        out_h = max(1, int(round(h * (3840.0 / float(w)))))
    else:
        out_h = 3840
        out_w = max(1, int(round(w * (3840.0 / float(h)))))

    work_bgr = cv2.cvtColor(np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    upscaled = cv2.resize(work_bgr, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

    # Luminance-only detail synthesis unsharp mask (prevents color fringing)
    ycrcb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[:, :, 0].astype(np.float32)
    y_blur = cv2.GaussianBlur(y_ch, (0, 0), sigmaX=1.35)
    y_sharp = y_ch + 0.42 * (y_ch - y_blur)
    ycrcb[:, :, 0] = np.clip(y_sharp, 0, 255).astype(np.uint8)
    final_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    ok, buf = cv2.imencode(".jpg", final_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Failed to encode 4K VIP JPEG")
    return buf.tobytes(), int(out_w), int(out_h)
