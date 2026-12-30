"""Local zero-token verification suite for Lumina3D (Port 8082).

Verifies:
1. Frontend static serving (index.html, CSS, ES6 JS modules) and Content-Type headers.
2. DOM ID integrity (every document.getElementById('...') in JS exists in index.html).
3. ES6 module import/export integrity across frontend/js/*.js.
4. Full backend API flow: /api/health, /api/samples, 3 JPG samples (1280x960),
   /api/analyze-depth (opaque 24-bit RGB depth & normal PNGs), /api/free-enhance
   (shadow lift without highlight clipping), 402 VIP gating on /api/vip-render-4k,
   /api/checkout ($1 24h pass), /api/verify-pass, /api/vip-render-4k (3840x2880 4K UHD),
   and /api/stats.

Run:
    python test_local.py
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BASE_URL = "http://127.0.0.1:8082"
ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"


def http_get(path: str) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(BASE_URL + path, timeout=15) as resp:
        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()


def http_post(path: str, data: bytes, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers or {}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def check_frontend_static_and_integrity() -> None:
    print("[1/3] Checking frontend static files, DOM IDs, and ES6 imports...")
    status, headers, body = http_get("/")
    assert status == 200, f"GET / returned {status}"
    assert "text/html" in headers.get("content-type", ""), f"Unexpected HTML content-type: {headers}"
    html = body.decode("utf-8")

    html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', html))
    assets = re.findall(r'(?:href|src)="(\.?/(?:css|js)/[^"?]+)(?:\?[^"]*)?"', html)
    assert assets, "No /css/ or /js/ assets found in index.html"
    for raw_asset in assets:
        asset = raw_asset.lstrip(".")
        st, hdr, _ = http_get(asset)
        assert st == 200, f"Asset {asset} returned {st}"
        if asset.endswith(".js"):
            assert "javascript" in hdr.get("content-type", ""), f"Bad MIME for {asset}: {hdr}"
        if asset.endswith(".css"):
            assert "text/css" in hdr.get("content-type", ""), f"Bad MIME for {asset}: {hdr}"

    js_files = sorted((FRONTEND / "js").glob("*.js"))
    assert js_files, "No JS files in frontend/js/"

    exports_by_file: dict[str, set[str]] = {}
    for jf in js_files:
        st, hdr, raw = http_get(f"/js/{jf.name}")
        assert st == 200, f"/js/{jf.name} returned {st}"
        assert "javascript" in hdr.get("content-type", ""), f"Bad JS content-type for {jf.name}"
        src = raw.decode("utf-8")

        exported: set[str] = set()
        exported.update(re.findall(r"\bexport\s+(?:async\s+)?function\s+([A-Za-z0-9_]+)", src))
        exported.update(re.findall(r"\bexport\s+class\s+([A-Za-z0-9_]+)", src))
        exported.update(re.findall(r"\bexport\s+(?:const|let|var)\s+([A-Za-z0-9_]+)", src))
        for block in re.findall(r"\bexport\s*\{([^}]+)\}", src):
            for item in block.split(","):
                name = item.strip().split(" as ")[-1].strip()
                if name:
                    exported.add(name)
        exports_by_file[jf.name] = exported

        missing_ids = sorted(set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", src)) - html_ids)
        assert not missing_ids, f"{jf.name} references missing DOM ID(s): {missing_ids}"

    for jf in js_files:
        src = jf.read_text(encoding="utf-8")
        for spec, target in re.findall(r"import\s*\{([^}]+)\}\s*from\s*['\"]\./([^'\"?]+)(?:\?[^'\"]*)?['\"]", src):
            assert target in exports_by_file, f"{jf.name} imports missing module ./{target}"
            for item in spec.split(","):
                name = item.strip().split(" as ")[0].strip()
                if name:
                    assert name in exports_by_file[target], f"{jf.name} imports '{name}' missing from {target}"

    print(f"      OK — {len(html_ids)} DOM IDs, {len(js_files)} ES6 modules, all imports/exports matched.")


def check_samples_depth_and_free() -> bytes:
    print("[2/3] Checking /api/health, /api/samples, depth/normal maps, and Free enhance...")
    st, _, raw = http_get("/api/health")
    assert st == 200 and json.loads(raw).get("ok") is True, "Health check failed"

    st, _, raw = http_get("/api/samples")
    assert st == 200
    samples = json.loads(raw)["samples"]
    assert len(samples) == 3, f"Expected 3 samples, got {len(samples)}"

    sample_map: dict[str, bytes] = {}
    for sample in samples:
        js, _, jbytes = http_get(sample["url"])
        assert js == 200 and len(jbytes) > 50_000, f"Sample {sample['url']} failed ({js})"
        im = Image.open(io.BytesIO(jbytes))
        assert im.size == (1280, 960), f"Unexpected size for {sample['id']}: {im.size}"
        sample_map[sample["id"]] = jbytes

    test_jpg = sample_map.get("backlit_portrait") or next(iter(sample_map.values()))
    in_l = np.asarray(Image.open(io.BytesIO(test_jpg)).convert("L"), dtype=np.float32)

    t0 = time.perf_counter()
    st, _, dm_raw = http_post("/api/analyze-depth", test_jpg, {"Content-Type": "image/jpeg"})
    dt_depth = time.perf_counter() - t0
    assert st == 200, f"/api/analyze-depth failed: {st}"
    dm = json.loads(dm_raw)
    assert dm.get("ok") is True
    for key in ("depth_map", "normal_map"):
        assert dm[key].startswith("data:image/png;base64,")
        png = Image.open(io.BytesIO(base64.b64decode(dm[key].split(",", 1)[1])))
        assert png.mode == "RGB", f"{key} must be opaque RGB PNG, got {png.mode}"
    print(f"      OK — Depth/Normal maps {dm['width']}x{dm['height']} opaque RGB PNG ({dt_depth:.2f}s).")

    t0 = time.perf_counter()
    st, hdr, free_jpg = http_post(
        "/api/free-enhance?shadow_lift=0.75&denoise=0.5&clarity=0.25",
        test_jpg,
        {"Content-Type": "image/jpeg"},
    )
    dt_free = time.perf_counter() - t0
    assert st == 200, f"/api/free-enhance failed: {st}"
    out_l = np.asarray(Image.open(io.BytesIO(free_jpg)).convert("L"), dtype=np.float32)
    shadow_mask = in_l < 60
    high_mask = in_l > 210
    shadow_before = float(in_l[shadow_mask].mean())
    shadow_after = float(out_l[shadow_mask].mean())
    assert shadow_after > shadow_before + 10.0, f"Insufficient shadow lift: {shadow_before:.1f} -> {shadow_after:.1f}"
    if np.any(high_mask):
        hi_before = float(in_l[high_mask].mean())
        hi_after = float(out_l[high_mask].mean())
        assert hi_after < hi_before + 20.0, f"Highlights clipped: {hi_before:.1f} -> {hi_after:.1f}"
        hi_msg = f", highlights {hi_before:.1f}->{hi_after:.1f}"
    else:
        hi_msg = ""
    print(f"      OK — Free HD shadows {shadow_before:.1f}->{shadow_after:.1f}{hi_msg} ({dt_free:.2f}s, {len(free_jpg):,} bytes).")
    return test_jpg


def check_vip_billing_and_4k(sample_jpg: bytes) -> None:
    print("[3/3] Checking 402 paywall, $1 checkout, 4K UHD VIP render, and /api/stats...")
    st, _, stats_before_raw = http_get("/api/stats")
    assert st == 200
    stats_before = json.loads(stats_before_raw)

    st, _, raw = http_post(
        "/api/vip-render-4k?light_color=golden_hour&bokeh_blur=0.75",
        sample_jpg,
        {"Content-Type": "image/jpeg"},
    )
    assert st == 402, f"Expected 402 without token, got {st}"
    assert json.loads(raw).get("error") == "vip_required"

    st, _, raw = http_post(
        "/api/checkout",
        json.dumps({"email": "local-test@lumina3d.app", "mode": "sandbox"}).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    assert st == 200
    token = json.loads(raw)["pass_token"]

    st, _, raw = http_get(f"/api/verify-pass?token={token}")
    assert st == 200 and json.loads(raw).get("valid") is True

    t0 = time.perf_counter()
    st, hdr, vip_jpg = http_post(
        "/api/vip-render-4k?light_color=golden_hour&bokeh_blur=0.75&film_lut=portra_400",
        sample_jpg,
        {"Content-Type": "image/jpeg", "X-VIP-Token": token},
    )
    dt_4k = time.perf_counter() - t0
    assert st == 200, f"/api/vip-render-4k failed: {st}"
    im = Image.open(io.BytesIO(vip_jpg))
    assert max(im.size) == 3840, f"Expected 4K long edge 3840, got {im.size}"
    print(f"      OK — VIP 4K rendered {im.size[0]}x{im.size[1]} (header={hdr.get('x-output-resolution')}, {len(vip_jpg):,} bytes, {dt_4k:.2f}s).")

    st, _, stats_after_raw = http_get("/api/stats")
    assert st == 200
    stats_after = json.loads(stats_after_raw)
    assert stats_after["total_passes"] >= stats_before["total_passes"] + 1
    assert stats_after["total_vip_exports"] >= stats_before["total_vip_exports"] + 1
    assert stats_after["revenue_usd"] >= stats_before["revenue_usd"] + 1.99
    print(f"      OK — Stats updated: passes={stats_after['total_passes']}, revenue=${stats_after['revenue_usd']:.2f}, exports={stats_after['total_vip_exports']}")


def main() -> int:
    print(f"=== Lumina3D Local Test Suite ({BASE_URL}) ===")
    try:
        check_frontend_static_and_integrity()
        sample_jpg = check_samples_depth_and_free()
        check_vip_billing_and_4k(sample_jpg)
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print("ALL LUMINA3D LOCAL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
