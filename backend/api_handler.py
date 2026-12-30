"""HTTP API & static file request handler for Lumina3D."""

from __future__ import annotations

import hmac
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, unquote, urlparse

from backend import billing_db, sample_generator, vision_engine

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB raw image cap
LIFETIME_SECONDS = 100 * 365 * 86400  # 3153600000s (permanent lifetime unlock)

MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".glsl": "text/plain; charset=utf-8",
}


def _get_float_param(qs: Dict[str, list[str]], key: str, default: float) -> float:
    raw = qs.get(key, [None])[0]
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _get_str_param(qs: Dict[str, list[str]], key: str, default: str) -> str:
    raw = qs.get(key, [None])[0]
    if raw is None or raw == "":
        return default
    return str(raw).strip()


class ApiHandler(BaseHTTPRequestHandler):
    """Unified handler for Lumina3D REST API and static frontend assets."""

    server_port: int = 8082

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[Lumina3D] {self.address_string()} - {format % args}")

    def _set_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-VIP-Token, X-Signature")
        self.send_header("Access-Control-Expose-Headers", "X-Output-Resolution, Content-Disposition")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._set_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self._set_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("Negative Content-Length header")
        if length > MAX_UPLOAD_BYTES:
            raise OverflowError(f"Payload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
        return self.rfile.read(length) if length > 0 else b""

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if route == "/api/health":
                self._send_json(200, {"ok": True, "app": "Lumina3D", "port": int(self.server_port)})
                return

            if route == "/api/samples":
                samples = sample_generator.generate_samples(force=False)
                self._send_json(200, {"samples": samples})
                return

            if route == "/api/verify-pass":
                token = _get_str_param(qs, "token", "") or self.headers.get("X-VIP-Token", "")
                res = billing_db.verify_pass(token)
                self._send_json(200, res)
                return

            if route == "/api/stats":
                self._send_json(200, billing_db.get_stats())
                return

            if route.startswith("/api/"):
                self._send_json(404, {"error": "not_found", "message": f"Unknown API route: {route}"})
                return

            self._serve_static(route)
        except Exception as exc:
            self._send_json(500, {"error": "server_error", "message": str(exc)})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if route == "/api/analyze-depth":
                raw = self._read_body()
                result = vision_engine.analyze_depth_and_normals(raw)
                self._send_json(200, result)
                return

            if route == "/api/free-enhance":
                raw = self._read_body()
                shadow_lift = _get_float_param(qs, "shadow_lift", 0.65)
                denoise = _get_float_param(qs, "denoise", 0.50)
                warmth = _get_float_param(qs, "warmth", 0.0)
                contrast = _get_float_param(qs, "contrast", 0.15)
                clarity = _get_float_param(qs, "clarity", 0.25)

                jpeg_bytes, out_w, out_h = vision_engine.process_free_enhance(
                    raw,
                    shadow_lift=shadow_lift,
                    denoise=denoise,
                    warmth=warmth,
                    contrast=contrast,
                    clarity=clarity,
                )
                self._send_bytes(
                    200,
                    jpeg_bytes,
                    "image/jpeg",
                    {
                        "X-Output-Resolution": f"{out_w}x{out_h}",
                        "Content-Disposition": 'attachment; filename="lumina3d_clean_hd.jpg"',
                    },
                )
                return

            if route == "/api/vip-render-4k":
                token = self.headers.get("X-VIP-Token", "").strip()
                edge_secret = os.environ.get("EDGE_TUNNEL_SECRET", "").strip()
                req_edge_secret = self.headers.get("X-Edge-Tunnel-Secret", "").strip()
                edge_trusted = bool(edge_secret and req_edge_secret and hmac.compare_digest(req_edge_secret, edge_secret))

                if not edge_trusted:
                    check = billing_db.verify_pass(token)
                    if not check.get("valid"):
                        try:
                            self._read_body()
                        except Exception:
                            pass
                        self._send_json(
                            402,
                            {
                                "error": "vip_required",
                                "message": "Unlock Lifetime 4K Darkroom VIP for $1.99",
                            },
                        )
                        return

                raw = self._read_body()
                params = {
                    "shadow_lift": _get_float_param(qs, "shadow_lift", 0.65),
                    "denoise": _get_float_param(qs, "denoise", 0.50),
                    "warmth": _get_float_param(qs, "warmth", 0.0),
                    "contrast": _get_float_param(qs, "contrast", 0.15),
                    "clarity": _get_float_param(qs, "clarity", 0.25),
                    "light_x": _get_float_param(qs, "light_x", 0.35),
                    "light_y": _get_float_param(qs, "light_y", 0.30),
                    "light_z": _get_float_param(qs, "light_z", 0.55),
                    "light_intensity": _get_float_param(qs, "light_intensity", 0.85),
                    "light_color": _get_str_param(qs, "light_color", "golden_hour"),
                    "ambient_dim": _get_float_param(qs, "ambient_dim", 0.25),
                    "bokeh_blur": _get_float_param(qs, "bokeh_blur", 0.35),
                    "focal_depth": _get_float_param(qs, "focal_depth", 0.78),
                    "film_lut": _get_str_param(qs, "film_lut", "none"),
                }
                jpeg_bytes, out_w, out_h = vision_engine.process_vip_4k(raw, params)
                if not edge_trusted:
                    billing_db.increment_export(token)
                self._send_bytes(
                    200,
                    jpeg_bytes,
                    "image/jpeg",
                    {
                        "X-Output-Resolution": f"{out_w}x{out_h}",
                        "Content-Disposition": 'attachment; filename="lumina3d_vip_4k.jpg"',
                    },
                )
                return

            if route == "/api/checkout":
                raw = self._read_body()
                data = json.loads(raw.decode("utf-8")) if raw else {}
                email = str(data.get("email", "guest@lumina3d.app")).strip() or "guest@lumina3d.app"
                mode = str(data.get("mode", "sandbox")).strip() or "sandbox"
                info = billing_db.create_pass(email=email, mode=mode, duration_seconds=LIFETIME_SECONDS, amount_cents=199)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "pass_token": info["token"],
                        "expires_at": info["expires_at"],
                        "remaining_seconds": info["remaining_seconds"],
                        "plan": "Lifetime Unlimited 4K Darkroom VIP ($1.99 — One-Time)",
                        "mode": info["mode"],
                    },
                )
                return

            if route == "/api/webhooks/payment":
                raw = self._read_body()
                secret = os.environ.get("WEBHOOK_SECRET", "").strip()
                sig = self.headers.get("X-Signature", "") or self.headers.get("Stripe-Signature", "")
                if secret and not billing_db.verify_webhook_signature(raw, sig, secret):
                    self._send_json(401, {"error": "invalid_signature", "message": "Webhook HMAC verification failed"})
                    return

                payload = json.loads(raw.decode("utf-8")) if raw else {}
                email = (
                    payload.get("data", {}).get("attributes", {}).get("user_email")
                    or payload.get("email")
                    or "vip@lumina3d.app"
                )
                info = billing_db.create_pass(email=str(email), mode="webhook", duration_seconds=LIFETIME_SECONDS, amount_cents=199)
                self._send_json(200, {"ok": True, "pass_token": info["token"], "expires_at": info["expires_at"]})
                return

            self._send_json(404, {"error": "not_found", "message": f"Unknown API route: {route}"})
        except OverflowError as exc:
            self._send_json(413, {"error": "payload_too_large", "message": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"error": "bad_request", "message": str(exc)})
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid_json", "message": "Malformed JSON body"})
        except Exception as exc:
            self._send_json(500, {"error": "server_error", "message": str(exc)})

    def _serve_static(self, route: str) -> None:
        rel = unquote(route).lstrip("/")
        if not rel:
            rel = "index.html"

        target = (FRONTEND_DIR / rel).resolve()
        frontend_root = FRONTEND_DIR.resolve()
        if not str(target).startswith(str(frontend_root)):
            self._send_json(403, {"error": "forbidden", "message": "Access denied"})
            return

        if not target.exists() or not target.is_file():
            self._send_json(404, {"error": "not_found", "message": f"File not found: /{rel}"})
            return

        ext = target.suffix.lower()
        content_type = MIME_OVERRIDES.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        cache_ctrl = "no-cache" if ext in {".html", ".js", ".css"} else "public, max-age=3600"
        self._send_bytes(200, data, content_type, {"Cache-Control": cache_ctrl})
