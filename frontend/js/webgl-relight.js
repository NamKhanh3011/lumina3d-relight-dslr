/**
 * Lumina3D — Real-Time 60fps WebGL2 3D Relight & Optical DSLR Bokeh Engine
 * Includes a clean Canvas2D fallback for headless/software environments without WebGL2.
 */

const VERTEX_SHADER = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  v_uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_image;
uniform sampler2D u_depth;
uniform sampler2D u_normal;

uniform vec2 u_texelSize;
uniform float u_aspect;

// Free Clean HD controls
uniform float u_shadowLift;
uniform float u_denoise;
uniform float u_warmth;
uniform float u_contrast;
uniform float u_clarity;

// VIP 3D Relight controls
uniform vec3 u_lightPos;       // x, y in normalized canvas coords (0..1, top-left origin), z = height
uniform float u_lightIntensity;
uniform vec3 u_lightColor;
uniform int u_isNeon;          // 1 = dual magenta/cyan opposing rim
uniform int u_isSunsetRim;     // 1 = extra warm silhouette rim
uniform float u_ambientDim;

// Optical DSLR Bokeh controls
uniform float u_bokehBlur;
uniform float u_focalDepth;

// Film Stock LUT (0=none, 1=portra_400, 2=cinestill_800t, 3=leica_bw)
uniform int u_filmLut;

// Viewport split & inspection mode
uniform float u_splitX;        // < 0 disables split curtain (100% enhanced)
uniform int u_viewMode;        // 0=enhanced/split, 1=depth, 2=normal

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Fast edge-preserving bilateral-inspired 5-tap denoise + clarity micro-detail
vec3 sampleCleaned(vec2 uv) {
  vec3 c0 = texture(u_image, uv).rgb;
  if (u_denoise <= 0.001 && u_clarity <= 0.001) {
    return c0;
  }

  vec2 dx = vec2(u_texelSize.x * 1.4, 0.0);
  vec2 dy = vec2(0.0, u_texelSize.y * 1.4);

  vec3 n1 = texture(u_image, uv + dx).rgb;
  vec3 n2 = texture(u_image, uv - dx).rgb;
  vec3 n3 = texture(u_image, uv + dy).rgb;
  vec3 n4 = texture(u_image, uv - dy).rgb;

  // Bilateral weights preserve crisp edges while smoothing shadow chroma/luma grain
  float sigma = mix(0.03, 0.14, u_denoise);
  float inv2S = 1.0 / (2.0 * sigma * sigma + 1e-4);

  float w1 = exp(-dot(n1 - c0, n1 - c0) * inv2S);
  float w2 = exp(-dot(n2 - c0, n2 - c0) * inv2S);
  float w3 = exp(-dot(n3 - c0, n3 - c0) * inv2S);
  float w4 = exp(-dot(n4 - c0, n4 - c0) * inv2S);

  vec3 blur = (c0 + n1 * w1 + n2 * w2 + n3 * w3 + n4 * w4) / (1.0 + w1 + w2 + w3 + w4);
  // Stronger denoise in shadows
  float shadowMask = 1.0 - smoothstep(0.12, 0.65, luma(c0));
  vec3 clean = mix(c0, blur, u_denoise * mix(0.35, 0.92, shadowMask));

  // Clarity micro-sharpen using midtone-weighted high-pass
  vec3 avg = (n1 + n2 + n3 + n4) * 0.25;
  vec3 highPass = c0 - avg;
  float midWeight = 1.0 - abs(luma(c0) - 0.5) * 1.4;
  clean += highPass * u_clarity * max(midWeight, 0.25) * 0.85;

  return clamp(clean, 0.0, 1.0);
}

// 16-tap Vogel Golden-Angle Disk Optical Bokeh with highlight bloom
vec3 sampleBokeh(vec2 uv) {
  float centerDepth = texture(u_depth, uv).r;
  float rawCoc = abs(centerDepth - u_focalDepth);
  float coc = smoothstep(0.035, 0.24, rawCoc) * u_bokehBlur;

  if (coc < 0.004) {
    return sampleCleaned(uv);
  }

  // Max radius scaled gently to image resolution (~18px equivalent on 1080p)
  float maxRadiusPx = mix(0.0, 18.0, coc);
  vec2 radius = u_texelSize * maxRadiusPx;

  const float GOLDEN_ANGLE = 2.39996323;
  const int SAMPLES = 16;

  vec3 accum = vec3(0.0);
  float totalW = 0.0;

  for (int i = 0; i < SAMPLES; i++) {
    float fi = float(i);
    float r = sqrt((fi + 0.5) / float(SAMPLES));
    float theta = fi * GOLDEN_ANGLE;
    vec2 offset = vec2(cos(theta), sin(theta)) * r * radius;
    vec2 sUv = clamp(uv + offset, vec2(0.001), vec2(0.999));

    vec3 sc = texture(u_image, sUv).rgb;
    float sDepth = texture(u_depth, sUv).r;

    // Slight foreground bleed rejection so crisp subject edges stay clean
    float depthDiff = sDepth - centerDepth;
    float fgGuard = (centerDepth < u_focalDepth - 0.08 && depthDiff > 0.14) ? 0.22 : 1.0;

    // Non-linear highlight bloom creates buttery DSLR bokeh balls
    float sl = luma(sc);
    float highlightBoost = 1.0 + pow(sl, 3.0) * 2.8 * coc;
    float w = fgGuard * highlightBoost;

    accum += sc * w;
    totalW += w;
  }

  vec3 blurred = accum / max(totalW, 1e-4);
  vec3 sharp = sampleCleaned(uv);
  return mix(sharp, blurred, smoothstep(0.01, 0.16, coc));
}

// Highlight-safe shadow rescue, warmth & contrast
vec3 applyBaseGrade(vec3 c) {
  float y = luma(c);

  // Highlight-safe shadow lift curve
  float shadowMask = pow(clamp(1.0 - y, 0.0, 1.0), 1.85);
  float liftAmount = u_shadowLift * 0.42 * shadowMask;
  c = c + liftAmount * (1.0 - c) * mix(vec3(1.0), c / max(y, 0.02), 0.35);

  // Subtle exposure cushion for very dark regions
  float toe = pow(clamp(c.r + c.g + c.b, 0.0, 3.0) / 3.0, 0.5);
  c = mix(c, c * (1.0 + u_shadowLift * 0.22), shadowMask * (1.0 - toe * 0.5));

  // Color warmth (balanced luminance shift)
  if (abs(u_warmth) > 0.001) {
    vec3 warmShift = vec3(0.14, 0.03, -0.15) * u_warmth;
    c += warmShift * (0.25 + 0.75 * (1.0 - abs(y - 0.5) * 1.1));
  }

  // Smooth S-curve contrast around 0.5
  if (abs(u_contrast) > 0.001) {
    vec3 sCurve = c * c * (3.0 - 2.0 * c);
    c = mix(c, sCurve, clamp(u_contrast * 1.35, -0.5, 0.95));
  }

  return clamp(c, 0.0, 1.0);
}

// 3D Normal-mapped Studio Relighting with depth-weighted ambient mood dim
vec3 applyRelight3D(vec3 baseColor, vec2 uv) {
  float depth = texture(u_depth, uv).r;
  vec3 N = normalize(texture(u_normal, uv).rgb * 2.0 - 1.0);

  // Convert orb coords (top-left origin) to UV coords (bottom-left origin)
  vec2 lightUv = vec2(u_lightPos.x, 1.0 - u_lightPos.y);

  // Aspect-corrected 3D vector from pixel to light orb
  vec3 delta = vec3((lightUv.x - uv.x) * u_aspect, lightUv.y - uv.y, u_lightPos.z);
  float dist = length(delta);
  vec3 L = normalize(delta);

  // Soft inverse attenuation keeps a realistic pool of studio light
  float atten = 1.0 / (1.0 + dist * dist * 1.45);
  float depthEmphasis = mix(0.42, 1.18, smoothstep(0.12, 0.88, depth));

  // Wrap diffuse + Blinn-Phong sheen
  float ndl = max(dot(N, L), 0.0);
  float wrapDiff = max((dot(N, L) + 0.28) / 1.28, 0.0);
  vec3 V = vec3(0.0, 0.0, 1.0);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 28.0);

  // Foreground stays illuminated while background dims for cinematic mood
  float fgKeep = mix(1.0 - u_ambientDim, 1.0 - u_ambientDim * 0.22, smoothstep(0.2, 0.85, depth));
  vec3 lit = baseColor * fgKeep;

  float keyPower = u_lightIntensity * atten * depthEmphasis;
  float y = luma(baseColor);
  vec3 keyLight = u_lightColor * (wrapDiff * 0.85 + ndl * 0.35) * keyPower;
  lit += baseColor * keyLight * 1.15;
  // Soft sheen & subtle colored glaze
  lit += u_lightColor * spec * keyPower * mix(0.18, 0.42, smoothstep(0.2, 0.8, y));
  lit += u_lightColor * keyLight * 0.14 * smoothstep(0.1, 0.7, depth);

  // Dual opposing magenta/cyan neon rim for Cyberpunk rig
  if (u_isNeon == 1) {
    vec2 rimUv = vec2(1.0 - u_lightPos.x, 1.0 - u_lightPos.y * 0.92);
    vec3 deltaR = vec3((rimUv.x - uv.x) * u_aspect, rimUv.y - uv.y, max(u_lightPos.z * 0.85, 0.22));
    float distR = length(deltaR);
    vec3 LR = normalize(deltaR);
    float attenR = 1.0 / (1.0 + distR * distR * 1.35);
    float rimWrap = max((dot(N, LR) + 0.32) / 1.32, 0.0);
    float fresnel = pow(1.0 - clamp(N.z, 0.0, 1.0), 1.8);
    vec3 HR = normalize(LR + V);
    float rimSpec = pow(max(dot(N, HR), 0.0), 24.0);
    vec3 cyan = vec3(0.0, 0.90, 1.0);
    float rimPow = u_lightIntensity * attenR * depthEmphasis * 0.95;
    lit += baseColor * cyan * (rimWrap * 0.9 + fresnel * 0.65) * rimPow;
    lit += cyan * (rimSpec * 0.36 + fresnel * 0.18) * rimPow;
  }

  // Warm edge backlight rim for Sunset Rim rig
  if (u_isSunsetRim == 1) {
    float fresnel = pow(1.0 - clamp(N.z, 0.0, 1.0), 2.1);
    float topBias = smoothstep(0.1, 0.95, uv.y);
    vec3 rimCol = vec3(1.0, 0.56, 0.26);
    lit += rimCol * fresnel * (0.45 + 0.55 * topBias) * u_lightIntensity * depthEmphasis * 0.55;
  }

  // Subtle darkroom optical vignette
  vec2 vc = uv - 0.5;
  float vig = 1.0 - dot(vc, vc) * (0.28 + u_ambientDim * 0.38);
  lit *= clamp(vig, 0.55, 1.0);

  return clamp(lit, 0.0, 1.0);
}

// Cinema Film Stock LUT transforms
vec3 applyFilmLut(vec3 c) {
  float y = luma(c);
  if (u_filmLut == 1) {
    // Kodak Portra 400 — warm creamy highlights, lifted velvety shadows, refined skin tones
    vec3 lifted = c * 0.92 + vec3(0.032, 0.028, 0.026);
    vec3 tinted = lifted * vec3(1.04, 1.01, 0.94);
    float sat = 0.88;
    vec3 portra = mix(vec3(luma(tinted)), tinted, sat);
    portra = mix(portra, portra * vec3(1.05, 1.01, 0.93), smoothstep(0.45, 0.95, y));
    return clamp(portra, 0.0, 1.0);
  } else if (u_filmLut == 2) {
    // Cinestill 800T — cool tungsten teal shadows + warm amber/crimson halation highlights
    vec3 tealShadow = vec3(-0.03, 0.025, 0.065) * (1.0 - smoothstep(0.0, 0.58, y));
    vec3 warmHigh = vec3(0.085, 0.02, -0.04) * smoothstep(0.52, 1.0, y);
    vec3 cs = c + tealShadow + warmHigh;
    cs = cs * cs * (3.0 - 2.0 * cs) * 0.38 + cs * 0.62;
    return clamp(cs, 0.0, 1.0);
  } else if (u_filmLut == 3) {
    // Leica Monochrom — deep silver-gelatin blacks, crisp tonal separation
    float mono = dot(c, vec3(0.32, 0.56, 0.12));
    mono = smoothstep(0.02, 0.98, mono);
    mono = mix(mono, mono * mono * (3.0 - 2.0 * mono), 0.42);
    return vec3(mono * 1.01, mono, mono * 0.97);
  }
  return c;
}

void main() {
  if (u_viewMode == 1) {
    float d = texture(u_depth, v_uv).r;
    // Subtle optical silver-cyan depth ramp for clear inspection
    vec3 nearCol = vec3(0.96, 0.95, 0.91);
    vec3 midCol  = vec3(0.42, 0.52, 0.64);
    vec3 farCol  = vec3(0.05, 0.07, 0.11);
    vec3 vis = d < 0.5
      ? mix(farCol, midCol, d * 2.0)
      : mix(midCol, nearCol, (d - 0.5) * 2.0);
    outColor = vec4(vis, 1.0);
    return;
  }

  if (u_viewMode == 2) {
    vec3 n = texture(u_normal, v_uv).rgb;
    outColor = vec4(n, 1.0);
    return;
  }

  // Split curtain: left side shows untouched original frame
  if (u_splitX >= 0.0 && v_uv.x < u_splitX) {
    outColor = vec4(texture(u_image, v_uv).rgb, 1.0);
    return;
  }

  vec3 col = sampleBokeh(v_uv);
  col = applyBaseGrade(col);
  col = applyRelight3D(col, v_uv);
  col = applyFilmLut(col);

  outColor = vec4(col, 1.0);
}
`;

function hexToRgbVec(hex) {
  const clean = (hex || '#ffb464').replace('#', '');
  const full = clean.length === 3
    ? clean.split('').map((ch) => ch + ch).join('')
    : clean.padEnd(6, '0').slice(0, 6);
  const num = parseInt(full, 16);
  if (Number.isNaN(num)) return [1.0, 0.71, 0.39];
  return [((num >> 16) & 255) / 255, ((num >> 8) & 255) / 255, (num & 255) / 255];
}

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

const LUT_INDEX = {
  none: 0,
  portra_400: 1,
  cinestill_800t: 2,
  leica_bw: 3,
};

export class WebGLRelightEngine {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {{ preserveDrawingBuffer?: boolean }} [opts]
   */
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.preserveDrawingBuffer = Boolean(opts.preserveDrawingBuffer);
    this.gl = null;
    this.ctx2d = null;
    this.mode = 'webgl2';
    this.program = null;
    this.vao = null;
    this.uniforms = {};
    this.textures = {};
    this.imageWidth = 960;
    this.imageHeight = 720;
    this.rafId = null;
    this.dirty = false;

    // Fallback 2D source images
    this.sourceImg = null;
    this.depthImg = null;
    this.normalImg = null;

    this.state = {
      shadow_lift: 0.65,
      denoise: 0.5,
      warmth: 0.0,
      contrast: 0.15,
      clarity: 0.25,
      light_x: 0.28,
      light_y: 0.24,
      light_z: 0.45,
      light_intensity: 0.85,
      light_color: '#ffb464',
      rig_id: 'golden_hour',
      ambient_dim: 0.35,
      bokeh_blur: 0.5,
      focal_depth: 0.78,
      film_lut: 'none',
      split_x: 0.5,
      view_mode: 0, // 0=enhanced/split, 1=depth, 2=normal
    };

    this._init();
  }

  _init() {
    let gl = null;
    try {
      gl = this.canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        preserveDrawingBuffer: this.preserveDrawingBuffer,
        powerPreference: 'high-performance',
      });
    } catch {
      gl = null;
    }

    if (!gl) {
      this._initFallback2D();
      return;
    }

    try {
      const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
      const program = gl.createProgram();
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw new Error(`Program link error: ${gl.getProgramInfoLog(program)}`);
      }
      gl.deleteShader(vs);
      gl.deleteShader(fs);

      this.gl = gl;
      this.program = program;
      this.vao = gl.createVertexArray();
      this.mode = 'webgl2';

      const names = [
        'u_image', 'u_depth', 'u_normal', 'u_texelSize', 'u_aspect',
        'u_shadowLift', 'u_denoise', 'u_warmth', 'u_contrast', 'u_clarity',
        'u_lightPos', 'u_lightIntensity', 'u_lightColor', 'u_isNeon', 'u_isSunsetRim',
        'u_ambientDim', 'u_bokehBlur', 'u_focalDepth', 'u_filmLut',
        'u_splitX', 'u_viewMode',
      ];
      for (const name of names) {
        this.uniforms[name] = gl.getUniformLocation(program, name);
      }

      // Consistent texture unpacking rules
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

      // Neutral 1x1 defaults so images render before depth/normal finish
      this.textures.image = this._createSolidTexture(16, 18, 22, 255);
      this.textures.depth = this._createSolidTexture(185, 185, 185, 255);
      this.textures.normal = this._createSolidTexture(128, 128, 255, 255);

      this.canvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        this._initFallback2D();
        this.requestRender();
      }, false);
    } catch (err) {
      console.warn('[Lumina3D] WebGL2 init failed, using Canvas2D fallback:', err);
      this._initFallback2D();
    }
  }

  _initFallback2D() {
    this.gl = null;
    this.mode = 'canvas2d';
    this.ctx2d = this.canvas.getContext('2d');
  }

  _createSolidTexture(r, g, b, a) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([r, g, b, a])
    );
    return tex;
  }

  _uploadTexture(key, imgElement) {
    const gl = this.gl;
    if (!gl || !imgElement) return;
    const tex = this.textures[key];
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, imgElement);
  }

  /**
   * Loads the primary photo texture and resets neutral depth/normal until analyzed.
   * @param {HTMLImageElement} img
   */
  setSourceImage(img) {
    const natW = img.naturalWidth || img.width || 960;
    const natH = img.naturalHeight || img.height || 720;
    const maxDim = 1920;
    const scale = Math.min(1, maxDim / Math.max(natW, natH));
    this.imageWidth = Math.max(1, Math.round(natW * scale));
    this.imageHeight = Math.max(1, Math.round(natH * scale));
    this.canvas.width = this.imageWidth;
    this.canvas.height = this.imageHeight;
    this.sourceImg = img;

    if (this.mode === 'webgl2' && this.gl) {
      this._uploadTexture('image', img);
      // Reset depth/normal to neutral placeholders until new analysis returns
      const gl = this.gl;
      gl.deleteTexture(this.textures.depth);
      gl.deleteTexture(this.textures.normal);
      this.textures.depth = this._createSolidTexture(185, 185, 185, 255);
      this.textures.normal = this._createSolidTexture(128, 128, 255, 255);
    }
    this.depthImg = null;
    this.normalImg = null;
    this.requestRender();
  }

  /**
   * Uploads opaque RGB depth PNG returned by /api/analyze-depth.
   * @param {HTMLImageElement} img
   */
  setDepthMap(img) {
    this.depthImg = img;
    if (this.mode === 'webgl2' && this.gl) {
      this._uploadTexture('depth', img);
    }
    this.requestRender();
  }

  /**
   * Uploads opaque RGB normal PNG returned by /api/analyze-depth.
   * @param {HTMLImageElement} img
   */
  setNormalMap(img) {
    this.normalImg = img;
    if (this.mode === 'webgl2' && this.gl) {
      this._uploadTexture('normal', img);
    }
    this.requestRender();
  }

  /**
   * Updates one or more shader parameters and schedules a 60fps rAF draw.
   * @param {Partial<typeof this.state>} patch
   */
  updateParams(patch) {
    Object.assign(this.state, patch);
    this.requestRender();
  }

  requestRender() {
    this.dirty = true;
    if (this.rafId !== null) return;
    this.rafId = requestAnimationFrame(() => {
      this.rafId = null;
      if (this.dirty) {
        this.dirty = false;
        this.render();
      }
    });
  }

  render() {
    if (this.mode === 'webgl2' && this.gl) {
      this._renderWebGL2();
    } else {
      this._renderCanvas2D();
    }
  }

  _renderWebGL2() {
    const gl = this.gl;
    const s = this.state;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.image);
    gl.uniform1i(this.uniforms.u_image, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.depth);
    gl.uniform1i(this.uniforms.u_depth, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.normal);
    gl.uniform1i(this.uniforms.u_normal, 2);

    gl.uniform2f(this.uniforms.u_texelSize, 1.0 / this.canvas.width, 1.0 / this.canvas.height);
    gl.uniform1f(this.uniforms.u_aspect, this.canvas.width / Math.max(1, this.canvas.height));

    gl.uniform1f(this.uniforms.u_shadowLift, s.shadow_lift);
    gl.uniform1f(this.uniforms.u_denoise, s.denoise);
    gl.uniform1f(this.uniforms.u_warmth, s.warmth);
    gl.uniform1f(this.uniforms.u_contrast, s.contrast);
    gl.uniform1f(this.uniforms.u_clarity, s.clarity);

    gl.uniform3f(this.uniforms.u_lightPos, s.light_x, s.light_y, s.light_z);
    gl.uniform1f(this.uniforms.u_lightIntensity, s.light_intensity);
    const [lr, lg, lb] = hexToRgbVec(s.light_color);
    gl.uniform3f(this.uniforms.u_lightColor, lr, lg, lb);
    gl.uniform1i(this.uniforms.u_isNeon, s.rig_id === 'neon_cyber' ? 1 : 0);
    gl.uniform1i(this.uniforms.u_isSunsetRim, s.rig_id === 'sunset_rim' ? 1 : 0);
    gl.uniform1f(this.uniforms.u_ambientDim, s.ambient_dim);

    gl.uniform1f(this.uniforms.u_bokehBlur, s.bokeh_blur);
    gl.uniform1f(this.uniforms.u_focalDepth, s.focal_depth);
    gl.uniform1i(this.uniforms.u_filmLut, LUT_INDEX[s.film_lut] ?? 0);

    gl.uniform1f(this.uniforms.u_splitX, s.split_x);
    gl.uniform1i(this.uniforms.u_viewMode, s.view_mode);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  _renderCanvas2D() {
    const ctx = this.ctx2d;
    if (!ctx) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const s = this.state;

    ctx.save();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090a0d';
    ctx.fillRect(0, 0, w, h);

    if (s.view_mode === 1 && this.depthImg) {
      ctx.drawImage(this.depthImg, 0, 0, w, h);
      ctx.restore();
      return;
    }
    if (s.view_mode === 2 && this.normalImg) {
      ctx.drawImage(this.normalImg, 0, 0, w, h);
      ctx.restore();
      return;
    }
    if (!this.sourceImg) {
      ctx.restore();
      return;
    }

    // Left untouched original when split is active
    if (s.split_x >= 0) {
      ctx.drawImage(this.sourceImg, 0, 0, w, h);
      ctx.beginPath();
      ctx.rect(Math.round(s.split_x * w), 0, w, h);
      ctx.clip();
    }

    // CSS filter approximation for enhanced side
    const brightness = 1 + s.shadow_lift * 0.25 - s.ambient_dim * 0.22;
    const contrast = 1 + s.contrast * 0.45 + s.clarity * 0.2;
    const sepia = s.film_lut === 'portra_400' ? 0.18 : Math.max(0, s.warmth * 0.35);
    const grayscale = s.film_lut === 'leica_bw' ? 1 : 0;
    ctx.filter = `brightness(${brightness.toFixed(2)}) contrast(${contrast.toFixed(2)}) sepia(${sepia.toFixed(2)}) grayscale(${grayscale})`;
    ctx.drawImage(this.sourceImg, 0, 0, w, h);
    ctx.filter = 'none';

    // Radial light glow approximation for the orb
    if (s.light_intensity > 0.02) {
      const gx = s.light_x * w;
      const gy = s.light_y * h;
      const r = Math.max(w, h) * (0.45 + s.light_z * 0.35);
      const grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, r);
      const [lr, lg, lb] = hexToRgbVec(s.light_color);
      const rgb = `${Math.round(lr * 255)}, ${Math.round(lg * 255)}, ${Math.round(lb * 255)}`;
      const alpha = Math.min(0.45, s.light_intensity * 0.28);
      grad.addColorStop(0, `rgba(${rgb}, ${alpha})`);
      grad.addColorStop(1, `rgba(${rgb}, 0)`);
      ctx.globalCompositeOperation = 'screen';
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      ctx.globalCompositeOperation = 'source-over';
    }

    ctx.restore();
  }

  getEngineLabel() {
    return this.mode === 'webgl2' ? 'WebGL2 60fps' : 'Canvas2D Fallback';
  }

  dispose() {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.dirty = false;
    if (this.gl) {
      const gl = this.gl;
      try {
        Object.values(this.textures).forEach((tex) => tex && gl.deleteTexture(tex));
        if (this.program) gl.deleteProgram(this.program);
        if (this.vao) gl.deleteVertexArray(this.vao);
        const loseExt = gl.getExtension('WEBGL_lose_context');
        if (loseExt) loseExt.loseContext();
      } catch {
        // ignore cleanup errors
      }
      this.gl = null;
    }
    this.textures = {};
  }
}
