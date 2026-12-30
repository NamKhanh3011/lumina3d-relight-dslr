# Lumina3D — 3D Relight & DSLR Bokeh Photo Studio

> **EN:** A lightweight, zero-GPU-cloud **$1 Freemium Photo Studio SaaS** that runs real-time **WebGL2 3D relighting** in the browser paired with a **pure Python (OpenCV + NumPy + Pillow)** computer vision backend for depth/normal extraction, highlight-safe shadow rescue, optical `f/1.4` circular bokeh, film stock LUTs, and **4K UHD (`3840px`)** exports.
>
> **VI:** Ứng dụng SaaS chỉnh ảnh **3D Relight & Bokeh DSLR Freemium $1** chạy siêu nhẹ trên máy cá nhân/server CPU nhỏ: xem trước **ánh sáng 3D thời gian thực bằng WebGL2** kết hợp backend **Python thuần (OpenCV + NumPy + Pillow)** để trích xuất bản đồ độ sâu (Depth) & pháp tuyến 3D (Normals), cứu vùng tối an toàn không cháy sáng trời, xóa phông bokeh tròn `f/1.4`, giả lập màu phim, và xuất ảnh **4K UHD (`3840px`)**.

---

## Architecture / Kiến trúc

```text
relight-3d-dslr/
├── server.py                  # ThreadingHTTPServer entry point (default :8082)
├── run.bat                    # Windows 1-click launcher
├── .env.example               # Port & payment webhook config template
├── data/
│   └── billing.db             # Auto-created SQLite VIP Pass store
├── backend/
│   ├── __init__.py
│   ├── sample_generator.py    # Procedural 1280x960 studio sample photos
│   ├── vision_engine.py       # Depth/Normals, Shadow Rescue, 3D Relight, Bokeh, 4K
│   ├── billing_db.py          # Thread-safe SQLite VIP Pass + HMAC webhook verify
│   └── api_handler.py         # REST API (raw binary bodies) + static file serving
└── frontend/
    └── samples/               # Auto-generated test JPGs
```

### WebGL2 + OpenCV Pipeline / Quy trình xử lý
1. **Opaque Dual PNG Maps (`/api/analyze-depth`):** Returns **two separate 24-bit opaque RGB PNG data URLs** (`depth_map` grayscale R=G=B and `normal_map` RGB=(Nx, Ny, Nz)) — never packing depth into PNG alpha — so WebGL textures stay free of premultiplied-alpha corruption.
2. **Free HD Pipeline (`/api/free-enhance`):** Highlight-safe CIE LAB shadow lift (`L_norm^gamma` preferentially targeting shadows `L < 165`), gentle `fastNlMeansDenoisingColored`, CLAHE local contrast, warmth shift, and clarity unsharp mask. Clean, watermark-free export up to `1920px`.
3. **VIP 4K Darkroom (`/api/vip-render-4k`):**
   - 3D Lambertian + Blinn-Phong point relighting (`golden_hour`, `rembrandt_soft`, `moonlight_cool`, `sunset_rim`, and dual opposing `neon_cyber`).
   - Background `ambient_dim` separation.
   - Circular disk aperture `f/1.4` optical bokeh with non-linear highlight bloom orbs.
   - Film stock LUTs (`portra_400`, `cinestill_800t`, `leica_bw`).
   - `cv2.INTER_LANCZOS4` upscale to **4K UHD (`3840px` long edge)** + luminance detail synthesis.

---

## Quick Start / Khởi chạy nhanh

Requires **Python 3.12+** with `opencv-python`, `numpy`, and `Pillow` installed.

### Windows 1-Click
Double-click `run.bat` — opens `http://127.0.0.1:8082` automatically.

### Command Line / PowerShell
```powershell
python server.py --port 8082
```

---

## REST API Contract

| Method | Endpoint | Body / Headers | Response |
|---|---|---|---|
| `GET` | `/api/health` | — | `{ ok, app, port }` |
| `GET` | `/api/samples` | — | `{ samples: [...] }` |
| `POST` | `/api/analyze-depth` | Raw image bytes | `{ ok, width, height, faces_detected, depth_map, normal_map }` |
| `POST` | `/api/free-enhance?...` | Raw image bytes | `image/jpeg` (up to `1920px`, clean) |
| `POST` | `/api/vip-render-4k?...` | Raw image bytes + `X-VIP-Token` | `image/jpeg` (`3840px` long edge) or `402` |
| `POST` | `/api/checkout` | JSON `{ email, mode }` | `{ ok, pass_token, expires_at, remaining_seconds, plan, mode }` |
| `GET` | `/api/verify-pass?token=...` | — | `{ valid, expires_at, remaining_seconds, exports_count, email }` |
| `GET` | `/api/stats` | — | `{ total_passes, active_passes, revenue_usd, total_vip_exports }` |
| `POST` | `/api/webhooks/payment` | Raw JSON + `X-Signature` | `{ ok, pass_token, expires_at }` |

---

## $1 24-Hour VIP Pass Economics & Payments / Mô hình $1 & Thanh toán

- **Free Tier:** Unlimited real-time WebGL2 preview + watermark-free HD (`1920px`) shadow rescue, denoise, warmth, contrast & clarity exports.
- **24-Hour VIP Darkroom Pass (\$1.00):** Unlimited 4K UHD (`3840px`) renders with 3D relighting, optical `f/1.4` bokeh, and film stock LUTs.
- **Unit Economics:** Because OpenCV runs on standard CPU without GPU rentals, compute cost per 4K render is fractions of a cent — gross margin remains high even at a \$1 impulse price point.
- **Payment Integration:** Copy `.env.example` to `.env`, set `PAYMENT_PROVIDER=lemonsqueezy` (or `paddle` / `stripe`), add your hosted `CHECKOUT_URL_1USD`, and configure `WEBHOOK_SECRET` for constant-time HMAC-SHA256 verification on `/api/webhooks/payment`. Leave `CHECKOUT_URL_1USD` empty for local sandbox testing.


---

## Cloud & Online Deployment

This repository supports **three** deployment modes out of the box:

1. **24/7 Static CDN (GitHub Pages — $0/month)**
   - Workflow: `.github/workflows/pages.yml` deploys `./frontend` automatically on push to `main`.
   - Includes precomputed RGB depth & surface normal maps for all 3 demo photos (`./samples/*_depth.png`, `*_normal.png`). For user-uploaded photos or exports in static mode, the browser falls back seamlessly to client-side depth/normal estimation and offscreen WebGL2 4K (`3840px`) JPEG rendering.
2. **Full Python OpenCV Backend on Cloud (Render / Hugging Face Spaces / Railway / Fly.io)**
   - Ready-to-run `Dockerfile`, `requirements.txt`, and `render.yaml` included.
   - Binds `--host 0.0.0.0 --port ${PORT:-7860}`.
3. **Live Full-Stack Share From Your Own PC (Cloudflare Tunnel)**
   - Run `share_online.bat` (uses `cloudflared`) to expose your local Python OpenCV server on a free public `https://*.trycloudflare.com` URL.
