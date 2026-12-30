/**
 * Lumina3D — Main Darkroom Studio Controller
 * Wires DOM controls, drag-and-drop uploads, /api/samples auto-loading,
 * /api/analyze-depth normal/depth textures, real-time WebGL2 shader updates, and exports.
 */

import { WebGLRelightEngine } from './webgl-relight.js?v=4';
import { StageOverlayController } from './split-view.js?v=4';
import { CheckoutManager } from './checkout.js?v=4';

const LIGHTING_RIGS = {
  golden_hour: {
    name: 'Golden Hour',
    color: '#ffb464',
    x: 0.28,
    y: 0.24,
    z: 0.45,
    intensity: 0.85,
    ambient_dim: 0.35,
  },
  neon_cyber: {
    name: 'Cyberpunk Neon',
    color: '#ff2a85',
    x: 0.16,
    y: 0.32,
    z: 0.38,
    intensity: 1.05,
    ambient_dim: 0.55,
  },
  rembrandt_soft: {
    name: 'Rembrandt Studio',
    color: '#ffe6c4',
    x: 0.3,
    y: 0.22,
    z: 0.62,
    intensity: 0.78,
    ambient_dim: 0.46,
  },
  moonlight_cool: {
    name: 'Cool Moonlight',
    color: '#78a6ff',
    x: 0.72,
    y: 0.2,
    z: 0.52,
    intensity: 0.88,
    ambient_dim: 0.52,
  },
  sunset_rim: {
    name: 'Sunset Rim',
    color: '#ff6e42',
    x: 0.78,
    y: 0.28,
    z: 0.36,
    intensity: 0.96,
    ambient_dim: 0.42,
  },
};

const FREE_DEFAULTS = {
  shadow_lift: 0.65,
  denoise: 0.5,
  clarity: 0.25,
  warmth: 0.0,
  contrast: 0.15,
};

const VIP_DEFAULTS = {
  rig_id: 'golden_hour',
  light_x: 0.28,
  light_y: 0.24,
  light_z: 0.45,
  light_intensity: 0.85,
  light_color: '#ffb464',
  ambient_dim: 0.35,
  bokeh_blur: 0.5,
  focal_depth: 0.78,
  film_lut: 'none',
};

function bokehToApertureLabel(blurVal) {
  const b = Math.max(0, Math.min(1, Number(blurVal)));
  const f = 16 * Math.pow(1.4 / 16, b);
  return f >= 10 ? `f/${Math.round(f)}` : `f/${f.toFixed(1)}`;
}

function formatSigned(val) {
  const n = Number(val);
  if (Math.abs(n) < 0.005) return '0.00';
  return (n > 0 ? '+' : '') + n.toFixed(2);
}

function updateSliderFill(inputEl) {
  const min = parseFloat(inputEl.min || '0');
  const max = parseFloat(inputEl.max || '1');
  const val = parseFloat(inputEl.value || '0');
  const pct = ((val - min) / Math.max(1e-6, max - min)) * 100;
  inputEl.style.setProperty('--pct', `${pct.toFixed(1)}%`);
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load image'));
    img.src = src;
  });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

function showToast(message, kind = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  const dot = document.createElement('span');
  dot.className = 'toast-dot';
  const text = document.createElement('span');
  text.textContent = message;
  el.append(dot, text);
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity 220ms ease';
    setTimeout(() => el.remove(), 240);
  }, 3600);
}

async function normalizeBlobForUpload(blob) {
  const type = (blob.type || '').toLowerCase();
  if (type === 'image/jpeg' || type === 'image/png') {
    return { bytes: blob, contentType: type };
  }
  // Convert webp or untyped blobs to clean JPEG bytes
  const objUrl = URL.createObjectURL(blob);
  try {
    const img = await loadImage(objUrl);
    const off = document.createElement('canvas');
    off.width = img.naturalWidth || img.width;
    off.height = img.naturalHeight || img.height;
    const ctx = off.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const jpegBlob = await new Promise((resolve) =>
      off.toBlob((b) => resolve(b), 'image/jpeg', 0.94)
    );
    return { bytes: jpegBlob || blob, contentType: 'image/jpeg' };
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

class LuminaApp {
  constructor() {
    this.canvas = document.getElementById('relight-canvas');
    this.frameEl = document.getElementById('canvas-frame');
    this.stageEl = document.getElementById('viewport-stage');
    this.statusEl = document.getElementById('stage-status');
    this.statusTextEl = document.getElementById('stage-status-text');
    this.dropOverlayEl = document.getElementById('drop-overlay');

    this.currentImageBlob = null;
    this.currentContentType = 'image/jpeg';
    this.currentBasename = 'lumina3d-photo';
    this.currentViewMode = 'split';
    this.analyzeSeq = 0;

    this.state = {
      ...FREE_DEFAULTS,
      ...VIP_DEFAULTS,
      split_x: 0.5,
      view_mode: 0,
    };

    this.engine = new WebGLRelightEngine(this.canvas);
    document.getElementById('engine-badge').textContent = this.engine.getEngineLabel();

    this.overlay = new StageOverlayController({
      frameEl: this.frameEl,
      splitOverlayEl: document.getElementById('split-overlay'),
      splitLineEl: document.getElementById('split-line'),
      orbEl: document.getElementById('light-orb'),
      orbSecondaryEl: document.getElementById('light-orb-secondary'),
      orbLabelEl: document.getElementById('light-orb-label'),
      tagLeftEl: document.getElementById('tag-left'),
      tagRightEl: document.getElementById('tag-right'),
      onSplitChange: (x) => {
        this.state.split_x = x;
        if (this.currentViewMode === 'split') {
          this.engine.updateParams({ split_x: x });
        }
      },
      onOrbMove: (x, y) => {
        this.state.light_x = x;
        this.state.light_y = y;
        this.engine.updateParams({ light_x: x, light_y: y });
      },
    });

    this.checkout = new CheckoutManager({
      vipBadgeEl: document.getElementById('vip-badge'),
      vipBadgeTextEl: document.getElementById('vip-badge-text'),
      exportVipBtnEl: document.getElementById('btn-export-vip'),
      exportVipTextEl: document.getElementById('btn-export-vip-text'),
      checkoutModalEl: document.getElementById('checkout-modal'),
      checkoutFormEl: document.getElementById('checkout-form'),
      checkoutEmailEl: document.getElementById('checkout-email'),
      checkoutSubmitEl: document.getElementById('btn-checkout-submit'),
      closeCheckoutEl: document.getElementById('btn-close-checkout'),
      statsModalEl: document.getElementById('stats-modal'),
      openStatsEl: document.getElementById('btn-stats'),
      closeStatsEl: document.getElementById('btn-close-stats'),
      refreshStatsEl: document.getElementById('btn-refresh-stats'),
      onToast: showToast,
    });

    this._bindControls();
    this._bindUploadAndDragDrop();
    this._bindMobileAndPwa();
    this._bindResize();
    this._syncAllControlsToState();
    this.overlay.setOrbAppearance(this.state.light_color, this.state.rig_id === 'neon_cyber');
    this.overlay.setOrbPos(this.state.light_x, this.state.light_y, false);
    this.engine.updateParams(this.state);

    this._boot();
  }

  async _boot() {
    this.checkout.verifyStoredPass();
    await this._loadSamples();
  }

  _setStatus(text, mode = 'ready') {
    this.statusTextEl.textContent = text;
    this.statusEl.classList.remove('busy', 'error');
    if (mode === 'busy') this.statusEl.classList.add('busy');
    if (mode === 'error') this.statusEl.classList.add('error');
  }

  _fitFrameToViewport() {
    const stageRect = this.stageEl.getBoundingClientRect();
    const padX = 48;
    const padY = 68;
    const maxW = Math.max(240, stageRect.width - padX);
    const maxH = Math.max(200, stageRect.height - padY);
    const imgRatio = this.engine.imageWidth / Math.max(1, this.engine.imageHeight);

    let w = maxW;
    let h = w / imgRatio;
    if (h > maxH) {
      h = maxH;
      w = h * imgRatio;
    }

    this.frameEl.style.width = `${Math.round(w)}px`;
    this.frameEl.style.height = `${Math.round(h)}px`;
  }

  _bindResize() {
    const ro = new ResizeObserver(() => this._fitFrameToViewport());
    ro.observe(this.stageEl);
    window.addEventListener('resize', () => this._fitFrameToViewport());
  }

  _bindControls() {
    // View mode segmented control
    document.querySelectorAll('#view-mode-group .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.mode;
        this._setViewMode(mode);
      });
    });

    // Slider bindings
    const sliderConfigs = [
      { id: 'slider-shadow-lift', key: 'shadow_lift', valId: 'val-shadow-lift', fmt: formatSigned },
      { id: 'slider-denoise', key: 'denoise', valId: 'val-denoise', fmt: (v) => Number(v).toFixed(2) },
      { id: 'slider-clarity', key: 'clarity', valId: 'val-clarity', fmt: formatSigned },
      { id: 'slider-warmth', key: 'warmth', valId: 'val-warmth', fmt: formatSigned },
      { id: 'slider-contrast', key: 'contrast', valId: 'val-contrast', fmt: formatSigned },
      { id: 'slider-light-intensity', key: 'light_intensity', valId: 'val-light-intensity', fmt: (v) => Number(v).toFixed(2) },
      { id: 'slider-light-z', key: 'light_z', valId: 'val-light-z', fmt: (v) => Number(v).toFixed(2) },
      { id: 'slider-ambient-dim', key: 'ambient_dim', valId: 'val-ambient-dim', fmt: (v) => Number(v).toFixed(2) },
      { id: 'slider-bokeh', key: 'bokeh_blur', valId: 'val-bokeh', fmt: bokehToApertureLabel },
      { id: 'slider-focal-depth', key: 'focal_depth', valId: 'val-focal-depth', fmt: (v) => Number(v).toFixed(2) },
    ];

    this.sliderConfigs = sliderConfigs;

    for (const cfg of sliderConfigs) {
      const input = document.getElementById(cfg.id);
      const valEl = document.getElementById(cfg.valId);
      if (!input) continue;
      input.addEventListener('input', () => {
        const num = parseFloat(input.value);
        this.state[cfg.key] = num;
        if (valEl) valEl.textContent = cfg.fmt(num);
        updateSliderFill(input);
        this.engine.updateParams({ [cfg.key]: num });
      });
    }

    // Reset buttons
    document.getElementById('btn-reset-free').addEventListener('click', () => {
      Object.assign(this.state, FREE_DEFAULTS);
      this._syncAllControlsToState();
      this.engine.updateParams(FREE_DEFAULTS);
      showToast('Free Clean HD adjustments reset.', 'info');
    });

    document.getElementById('btn-reset-vip').addEventListener('click', () => {
      Object.assign(this.state, VIP_DEFAULTS);
      this._syncAllControlsToState();
      this.overlay.setOrbAppearance(this.state.light_color, false);
      this.overlay.setOrbPos(this.state.light_x, this.state.light_y, false);
      this.engine.updateParams(VIP_DEFAULTS);
      showToast('3D Darkroom rig & lens reset.', 'info');
    });

    // 5 One-click Lighting Rigs
    document.querySelectorAll('#rig-grid .rig-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        this._applyRig(chip.dataset.rig);
      });
    });

    // 4 Cinema Film Stocks
    document.querySelectorAll('#film-grid .film-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        const lut = chip.dataset.lut;
        this.state.film_lut = lut;
        this._syncFilmChips();
        this.engine.updateParams({ film_lut: lut });
      });
    });

    // Export Buttons
    document.getElementById('btn-export-free').addEventListener('click', () => this._exportFree());
    document.getElementById('btn-export-vip').addEventListener('click', () => this._exportVip4K());
    document.getElementById('btn-share-compare').addEventListener('click', () => this._shareBeforeAfter());
  }

  _bindMobileAndPwa() {
    // Mobile dock category tabs
    const dock = document.querySelector('.control-dock');
    const tabBtns = document.querySelectorAll('#mobile-dock-tabs .dock-tab-btn');
    tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const tab = btn.dataset.dockTab;
        if (dock && tab) dock.setAttribute('data-active-tab', tab);
        tabBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle('active', active);
          b.setAttribute('aria-selected', String(active));
        });
      });
    });

    // Register Service Worker for installable PWA
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('./sw.js').catch(() => {});
    }

    // PWA Install App prompt handling
    const installBtn = document.getElementById('btn-install-pwa');
    const iosModal = document.getElementById('ios-install-modal');
    const closeIos = () => iosModal && iosModal.classList.add('hidden');
    document.getElementById('btn-close-ios-install').addEventListener('click', closeIos);
    document.getElementById('btn-got-it-install').addEventListener('click', closeIos);
    iosModal.addEventListener('click', (e) => {
      if (e.target === iosModal) closeIos();
    });

    const isStandalone = window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;
    if (isStandalone && installBtn) {
      installBtn.classList.add('hidden');
    }

    this._deferredInstallPrompt = null;
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      this._deferredInstallPrompt = e;
      if (installBtn) installBtn.classList.remove('hidden');
    });

    window.addEventListener('appinstalled', () => {
      this._deferredInstallPrompt = null;
      if (installBtn) installBtn.classList.add('hidden');
      showToast('Lumina3D installed to your Home Screen!', 'vip');
    });

    if (installBtn) {
      installBtn.addEventListener('click', async () => {
        if (this._deferredInstallPrompt) {
          this._deferredInstallPrompt.prompt();
          await this._deferredInstallPrompt.userChoice.catch(() => {});
          this._deferredInstallPrompt = null;
        } else {
          iosModal.classList.remove('hidden');
        }
      });
    }
  }

  async _shareBeforeAfter() {
    if (!this.engine.sourceImg) {
      showToast('Load a photo first to create a Before/After card.', 'error');
      return;
    }

    const btn = document.getElementById('btn-share-compare');
    btn.disabled = true;
    try {
      const natW = this.engine.sourceImg.naturalWidth || this.engine.imageWidth;
      const natH = this.engine.sourceImg.naturalHeight || this.engine.imageHeight;
      const scale = Math.min(1, 1600 / Math.max(natW, natH));
      const ow = Math.max(320, Math.round(natW * scale));
      const oh = Math.max(240, Math.round(natH * scale));

      const off = document.createElement('canvas');
      off.width = ow;
      off.height = oh;
      const offEngine = new WebGLRelightEngine(off, { preserveDrawingBuffer: true });
      let outCanvas = off;
      try {
        offEngine.setSourceImage(this.engine.sourceImg);
        if (this.engine.depthImg) offEngine.setDepthMap(this.engine.depthImg);
        if (this.engine.normalImg) offEngine.setNormalMap(this.engine.normalImg);
        offEngine.updateParams({
          ...this.state,
          split_x: 0.5,
          view_mode: 0,
        });
        if (offEngine.rafId !== null) {
          cancelAnimationFrame(offEngine.rafId);
          offEngine.rafId = null;
        }
        offEngine.dirty = false;
        off.width = ow;
        off.height = oh;
        offEngine.render();
        if (offEngine.gl) offEngine.gl.finish();

        const comp = document.createElement('canvas');
        comp.width = ow;
        comp.height = oh;
        const ctx = comp.getContext('2d');
        ctx.drawImage(off, 0, 0, ow, oh);

        // Crisp brass split line + minimal watermarked labels on viral share card
        const sx = Math.round(ow * 0.5);
        ctx.fillStyle = '#e5a93c';
        ctx.fillRect(sx - 1, 0, 3, oh);

        const pad = Math.max(12, Math.round(ow * 0.018));
        const fontSize = Math.max(13, Math.round(ow * 0.017));
        ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.textBaseline = 'middle';

        const drawPill = (text, x, y, alignRight, accent) => {
          const metrics = ctx.measureText(text);
          const pw = Math.round(metrics.width + fontSize * 1.3);
          const ph = Math.round(fontSize * 1.9);
          const px = alignRight ? x - pw : x;
          ctx.fillStyle = 'rgba(11, 12, 14, 0.78)';
          ctx.beginPath();
          ctx.roundRect(px, y, pw, ph, 6);
          ctx.fill();
          ctx.strokeStyle = accent ? 'rgba(229, 169, 60, 0.85)' : 'rgba(255, 255, 255, 0.25)';
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.fillStyle = accent ? '#f3c76b' : '#f4f4f5';
          ctx.fillText(text, px + fontSize * 0.65, y + ph / 2);
        };

        drawPill('BEFORE', pad, pad, false, false);
        drawPill('LUMINA3D • 3D RELIGHT', ow - pad, pad, true, true);
        outCanvas = comp;
      } finally {
        offEngine.dispose();
      }

      const blob = await new Promise((resolve) => outCanvas.toBlob((b) => resolve(b), 'image/jpeg', 0.92));
      if (!blob) throw new Error('Could not encode comparison card.');

      const filename = `${this.currentBasename}-before-after.jpg`;
      const shareFile = new File([blob], filename, { type: 'image/jpeg' });
      if (navigator.canShare && navigator.canShare({ files: [shareFile] })) {
        try {
          await navigator.share({
            files: [shareFile],
            title: 'Lumina3D — 3D Studio Relight',
            text: 'Rescued this dark photo with Lumina3D 3D Relight & f/1.4 Bokeh!',
          });
          showToast('Shared Before/After card!', 'vip');
          return;
        } catch (err) {
          if (err && err.name === 'AbortError') return;
        }
      }

      triggerDownload(blob, filename);
      showToast('Saved Before/After comparison card for TikTok/Reels!', 'success');
    } catch (err) {
      showToast(`Share card error: ${err.message}`, 'error');
    } finally {
      btn.disabled = false;
    }
  }

  _setViewMode(mode) {
    this.currentViewMode = mode;
    document.querySelectorAll('#view-mode-group .seg-btn').forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });

    this.overlay.setViewMode(mode);
    if (mode === 'split') {
      this.engine.updateParams({ view_mode: 0, split_x: this.overlay.splitX });
    } else if (mode === 'orb') {
      this.engine.updateParams({ view_mode: 0, split_x: -1.0 });
    } else if (mode === 'depth') {
      this.engine.updateParams({ view_mode: 1, split_x: -1.0 });
    } else if (mode === 'normal') {
      this.engine.updateParams({ view_mode: 2, split_x: -1.0 });
    }
  }

  _applyRig(rigInput) {
    if (!rigInput) return;
    const rigId = typeof rigInput === 'string' ? rigInput : (rigInput.rig || rigInput.id || 'golden_hour');
    const preset = LIGHTING_RIGS[rigId];
    if (!preset) return;

    this.state.rig_id = rigId;
    this.state.light_color = preset.color;
    this.state.light_x = preset.x;
    this.state.light_y = preset.y;
    this.state.light_z = preset.z;
    this.state.light_intensity = preset.intensity;
    this.state.ambient_dim = preset.ambient_dim;

    // Allow backend suggested_rig object to override defaults if supplied
    if (typeof rigInput === 'object') {
      if (typeof rigInput.light_x === 'number') this.state.light_x = rigInput.light_x;
      if (typeof rigInput.light_y === 'number') this.state.light_y = rigInput.light_y;
      if (typeof rigInput.light_z === 'number') this.state.light_z = rigInput.light_z;
      if (typeof rigInput.light_intensity === 'number') this.state.light_intensity = rigInput.light_intensity;
      if (typeof rigInput.ambient_dim === 'number') this.state.ambient_dim = rigInput.ambient_dim;
      if (typeof rigInput.light_color === 'string') this.state.light_color = rigInput.light_color;
      if (typeof rigInput.bokeh_blur === 'number') this.state.bokeh_blur = rigInput.bokeh_blur;
      if (typeof rigInput.focal_depth === 'number') this.state.focal_depth = rigInput.focal_depth;
      if (typeof rigInput.film_lut === 'string') this.state.film_lut = rigInput.film_lut;
    }

    this._syncAllControlsToState();
    this.overlay.setOrbAppearance(this.state.light_color, rigId === 'neon_cyber');
    this.overlay.setOrbPos(this.state.light_x, this.state.light_y, false);
    this.engine.updateParams({
      rig_id: this.state.rig_id,
      light_color: this.state.light_color,
      light_x: this.state.light_x,
      light_y: this.state.light_y,
      light_z: this.state.light_z,
      light_intensity: this.state.light_intensity,
      ambient_dim: this.state.ambient_dim,
      bokeh_blur: this.state.bokeh_blur,
      focal_depth: this.state.focal_depth,
      film_lut: this.state.film_lut,
    });
  }

  _syncRigChips() {
    const activeRig = LIGHTING_RIGS[this.state.rig_id];
    const labelEl = document.getElementById('active-rig-name');
    if (labelEl && activeRig) labelEl.textContent = activeRig.name;

    document.querySelectorAll('#rig-grid .rig-chip').forEach((chip) => {
      chip.classList.toggle('active', chip.dataset.rig === this.state.rig_id);
    });
  }

  _syncFilmChips() {
    document.querySelectorAll('#film-grid .film-chip').forEach((chip) => {
      chip.classList.toggle('active', chip.dataset.lut === this.state.film_lut);
    });
  }

  _syncAllControlsToState() {
    for (const cfg of this.sliderConfigs) {
      const input = document.getElementById(cfg.id);
      const valEl = document.getElementById(cfg.valId);
      if (!input) continue;
      input.value = String(this.state[cfg.key]);
      if (valEl) valEl.textContent = cfg.fmt(this.state[cfg.key]);
      updateSliderFill(input);
    }
    this._syncRigChips();
    this._syncFilmChips();
  }

  _bindUploadAndDragDrop() {
    const uploadBtn = document.getElementById('btn-upload');
    const fileInput = document.getElementById('file-input');

    uploadBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files && fileInput.files[0];
      if (!file) return;
      fileInput.value = '';
      await this._loadUserFile(file);
    });

    let dragDepth = 0;
    this.stageEl.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragDepth += 1;
      this.dropOverlayEl.classList.remove('hidden');
    });
    this.stageEl.addEventListener('dragover', (e) => {
      e.preventDefault();
    });
    this.stageEl.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        this.dropOverlayEl.classList.add('hidden');
      }
    });
    this.stageEl.addEventListener('drop', async (e) => {
      e.preventDefault();
      dragDepth = 0;
      this.dropOverlayEl.classList.add('hidden');
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (!file) return;
      if (!file.type.startsWith('image/')) {
        showToast('Please drop a JPEG, PNG, or WebP image file.', 'error');
        return;
      }
      await this._loadUserFile(file);
    });
  }

  async _loadSamples() {
    const strip = document.getElementById('sample-strip');
    this._setStatus('Loading demo darkroom photos…', 'busy');
    try {
      let res = await fetch('./api/samples').catch(() => null);
      if (!res || !res.ok) {
        res = await fetch('./samples/manifest.json');
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const rawSamples = Array.isArray(data.samples) ? data.samples : [];
      const samples = rawSamples.map((s) => ({
        ...s,
        url: typeof s.url === 'string' && s.url.startsWith('/samples/') ? `.${s.url}` : s.url,
      }));
      strip.innerHTML = '';

      if (samples.length === 0) {
        this._setStatus('Upload a photo to begin', 'ready');
        return;
      }

      samples.forEach((sample, idx) => {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'sample-chip';
        chip.dataset.sampleId = sample.id;

        const thumb = document.createElement('img');
        thumb.className = 'sample-thumb';
        thumb.src = sample.url;
        thumb.alt = sample.title || `Sample ${idx + 1}`;
        thumb.loading = 'eager';

        const meta = document.createElement('span');
        meta.className = 'sample-meta';
        const title = document.createElement('span');
        title.className = 'sample-title';
        title.textContent = sample.title || `Demo ${idx + 1}`;
        const flaw = document.createElement('span');
        flaw.className = 'sample-flaw';
        flaw.textContent = sample.flaw || sample.subtitle || 'Low Light';

        meta.append(title, flaw);
        chip.append(thumb, meta);
        chip.addEventListener('click', () => this._selectSample(sample, chip));
        strip.appendChild(chip);
      });

      // Auto-load the first demo photo and run /api/analyze-depth immediately
      const firstChip = strip.querySelector('.sample-chip');
      await this._selectSample(samples[0], firstChip);
    } catch (err) {
      this._setStatus('Could not load demo samples', 'error');
      showToast(`Failed to load samples: ${err.message}`, 'error');
    }
  }

  async _selectSample(sample, chipEl) {
    document.querySelectorAll('#sample-strip .sample-chip').forEach((c) => {
      c.classList.toggle('active', c === chipEl);
    });
    this.currentSampleMeta = sample;
    if (sample.suggested_rig) {
      this._applyRig(sample.suggested_rig);
    }
    this.currentBasename = sample.id || 'lumina3d-sample';
    this._setStatus(`Loading ${sample.title || 'demo photo'}…`, 'busy');
    try {
      const res = await fetch(sample.url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      await this._ingestImageBlob(blob);
    } catch (err) {
      this._setStatus('Failed to load sample image', 'error');
      showToast(`Sample load error: ${err.message}`, 'error');
    }
  }

  async _loadUserFile(file) {
    document.querySelectorAll('#sample-strip .sample-chip').forEach((c) => c.classList.remove('active'));
    this.currentSampleMeta = null;
    this.currentBasename = (file.name || 'lumina3d-photo').replace(/\.[^.]+$/, '');
    this._setStatus('Preparing uploaded photo…', 'busy');
    await this._ingestImageBlob(file);
  }

  _buildClientDepthAndNormals(img) {
    const maxSide = 384;
    const iw = img.naturalWidth || img.width || 640;
    const ih = img.naturalHeight || img.height || 480;
    const scale = Math.min(1, maxSide / Math.max(iw, ih));
    const w = Math.max(32, Math.round(iw * scale));
    const h = Math.max(32, Math.round(ih * scale));

    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = w;
    srcCanvas.height = h;
    const sCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
    sCtx.drawImage(img, 0, 0, w, h);
    const pixels = sCtx.getImageData(0, 0, w, h).data;

    const luma = new Float32Array(w * h);
    for (let i = 0; i < w * h; i += 1) {
      const p = i * 4;
      luma[i] = (0.2126 * pixels[p] + 0.7152 * pixels[p + 1] + 0.0722 * pixels[p + 2]) / 255;
    }

    const depth = new Float32Array(w * h);
    for (let y = 0; y < h; y += 1) {
      const ny = y / Math.max(1, h - 1);
      for (let x = 0; x < w; x += 1) {
        const nx = x / Math.max(1, w - 1);
        const dx = (nx - 0.5) / 0.42;
        const dy = (ny - 0.62) / 0.52;
        const radial = Math.exp(-(dx * dx + dy * dy) * 0.9);
        const idx = y * w + x;
        const rx = x > 0 && x < w - 1 ? Math.abs(luma[idx + 1] - luma[idx - 1]) : 0;
        const ry = y > 0 && y < h - 1 ? Math.abs(luma[idx + w] - luma[idx - w]) : 0;
        const edgeSal = Math.min(1, (rx + ry) * 2.2);
        depth[idx] = Math.max(0.02, Math.min(0.99, radial * 0.78 + ny * 0.14 + edgeSal * 0.16));
      }
    }

    const dCanvas = document.createElement('canvas');
    dCanvas.width = w;
    dCanvas.height = h;
    const dCtx = dCanvas.getContext('2d');
    const dData = dCtx.createImageData(w, h);

    const nCanvas = document.createElement('canvas');
    nCanvas.width = w;
    nCanvas.height = h;
    const nCtx = nCanvas.getContext('2d');
    const nData = nCtx.createImageData(w, h);

    for (let y = 0; y < h; y += 1) {
      const y0 = Math.max(0, y - 1);
      const y1 = Math.min(h - 1, y + 1);
      for (let x = 0; x < w; x += 1) {
        const x0 = Math.max(0, x - 1);
        const x1 = Math.min(w - 1, x + 1);
        const i = y * w + x;
        const dv = Math.round(depth[i] * 255);
        const p = i * 4;
        dData.data[p] = dv;
        dData.data[p + 1] = dv;
        dData.data[p + 2] = dv;
        dData.data[p + 3] = 255;

        const ddx = (depth[y * w + x1] - depth[y * w + x0]) * 5.2 + (luma[y * w + x1] - luma[y * w + x0]) * 1.4;
        const ddy = (depth[y1 * w + x] - depth[y0 * w + x]) * 5.2 + (luma[y1 * w + x] - luma[y0 * w + x]) * 1.4;
        let nx = -ddx;
        let ny = ddy;
        let nz = 0.55;
        const inv = 1 / Math.hypot(nx, ny, nz);
        nx *= inv;
        ny *= inv;
        nz *= inv;
        nData.data[p] = Math.round((nx * 0.5 + 0.5) * 255);
        nData.data[p + 1] = Math.round((ny * 0.5 + 0.5) * 255);
        nData.data[p + 2] = Math.round((nz * 0.5 + 0.5) * 255);
        nData.data[p + 3] = 255;
      }
    }

    dCtx.putImageData(dData, 0, 0);
    nCtx.putImageData(nData, 0, 0);
    return { depthEl: dCanvas, normalEl: nCanvas, width: w, height: h };
  }

  async _renderOffscreenJpeg(maxLongEdge, isVip) {
    if (!this.engine.sourceImg) {
      throw new Error('No image loaded.');
    }
    const natW = this.engine.sourceImg.naturalWidth || this.engine.sourceImg.width || this.engine.imageWidth;
    const natH = this.engine.sourceImg.naturalHeight || this.engine.sourceImg.height || this.engine.imageHeight;
    const scale = isVip ? maxLongEdge / Math.max(natW, natH) : Math.min(1, maxLongEdge / Math.max(natW, natH));
    const ow = Math.max(1, Math.round(natW * scale));
    const oh = Math.max(1, Math.round(natH * scale));

    const off = document.createElement('canvas');
    off.width = ow;
    off.height = oh;
    const offEngine = new WebGLRelightEngine(off, { preserveDrawingBuffer: true });
    try {
      offEngine.setSourceImage(this.engine.sourceImg);
      if (this.engine.depthImg) offEngine.setDepthMap(this.engine.depthImg);
      if (this.engine.normalImg) offEngine.setNormalMap(this.engine.normalImg);
      offEngine.updateParams({
        ...this.state,
        ...(isVip ? {} : { light_intensity: 0, ambient_dim: 0, bokeh_blur: 0, film_lut: 'none' }),
        split_x: -1.0,
        view_mode: 0,
      });

      // Cancel async rAF and restore target export dimensions before synchronous draw
      if (offEngine.rafId !== null) {
        cancelAnimationFrame(offEngine.rafId);
        offEngine.rafId = null;
      }
      offEngine.dirty = false;
      off.width = ow;
      off.height = oh;
      offEngine.render();
      if (offEngine.gl) offEngine.gl.finish();

      let blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), 'image/jpeg', 0.94));
      if (!blob) {
        const dataUrl = off.toDataURL('image/jpeg', 0.94);
        const bin = atob(dataUrl.split(',')[1]);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
        blob = new Blob([bytes], { type: 'image/jpeg' });
      }
      if (!blob || blob.size === 0) throw new Error('Could not encode JPEG output.');
      return { blob, resolution: `${ow}x${oh}` };
    } finally {
      offEngine.dispose();
    }
  }

  async _ingestImageBlob(rawBlob) {
    const seq = ++this.analyzeSeq;
    const normalized = await normalizeBlobForUpload(rawBlob);
    this.currentImageBlob = normalized.bytes;
    this.currentContentType = normalized.contentType;

    let loadedImg = null;
    const objUrl = URL.createObjectURL(normalized.bytes);
    try {
      loadedImg = await loadImage(objUrl);
      if (seq !== this.analyzeSeq) return;
      this.engine.setSourceImage(loadedImg);
      this._fitFrameToViewport();
    } finally {
      URL.revokeObjectURL(objUrl);
    }

    // Run 3D depth + surface normal analysis immediately (API first, static fallback on GitHub Pages)
    this._setStatus('Analyzing 3D Normals & Depth Map…', 'busy');
    try {
      let res = null;
      try {
        res = await fetch('./api/analyze-depth', {
          method: 'POST',
          headers: { 'Content-Type': this.currentContentType },
          body: this.currentImageBlob,
        });
      } catch {
        res = null;
      }

      if (!res || res.status === 404 || res.status === 405) {
        if (this.currentSampleMeta?.depth_url && this.currentSampleMeta?.normal_url) {
          const [dImg, nImg] = await Promise.all([
            loadImage(this.currentSampleMeta.depth_url),
            loadImage(this.currentSampleMeta.normal_url),
          ]);
          if (seq !== this.analyzeSeq) return;
          this.engine.setDepthMap(dImg);
          this.engine.setNormalMap(nImg);
          const faces = Number(this.currentSampleMeta.faces_detected || 0);
          const faceNote = faces > 0 ? ` • ${faces} ${faces === 1 ? 'face' : 'faces'}` : '';
          this._setStatus(`AI Depth Ready • ${dImg.width}×${dImg.height}${faceNote}`, 'ready');
          return;
        }
        const local = this._buildClientDepthAndNormals(loadedImg);
        if (seq !== this.analyzeSeq) return;
        this.engine.setDepthMap(local.depthEl);
        this.engine.setNormalMap(local.normalEl);
        this._setStatus(`Client 3D Depth Ready • ${local.width}×${local.height}`, 'ready');
        return;
      }

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || errData.message || `HTTP ${res.status}`);
      }
      const data = await res.json();
      if (seq !== this.analyzeSeq) return;

      const promises = [];
      if (data.depth_map) {
        promises.push(loadImage(data.depth_map).then((dImg) => this.engine.setDepthMap(dImg)));
      }
      if (data.normal_map) {
        promises.push(loadImage(data.normal_map).then((nImg) => this.engine.setNormalMap(nImg)));
      }
      await Promise.all(promises);

      const dims = `${data.width || this.engine.imageWidth}×${data.height || this.engine.imageHeight}`;
      const faces = Number(data.faces_detected || 0);
      const faceNote = faces > 0 ? ` • ${faces} ${faces === 1 ? 'face' : 'faces'}` : '';
      this._setStatus(`AI Depth Ready • ${dims}${faceNote}`, 'ready');
    } catch (err) {
      if (seq !== this.analyzeSeq) return;
      this._setStatus('Depth analysis unavailable — Base shader active', 'error');
      showToast(`3D analysis error: ${err.message}`, 'error');
    }
  }

  async _exportFree() {
    if (!this.currentImageBlob) {
      showToast('Load a photo first before exporting.', 'error');
      return;
    }

    const btn = document.getElementById('btn-export-free');
    const prev = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = 'Rendering Clean HD Master…';

    try {
      const qs = new URLSearchParams({
        shadow_lift: this.state.shadow_lift.toFixed(2),
        denoise: this.state.denoise.toFixed(2),
        warmth: this.state.warmth.toFixed(2),
        contrast: this.state.contrast.toFixed(2),
        clarity: this.state.clarity.toFixed(2),
      });
      let res = null;
      try {
        res = await fetch(`./api/free-enhance?${qs.toString()}`, {
          method: 'POST',
          headers: { 'Content-Type': this.currentContentType },
          body: this.currentImageBlob,
        });
      } catch {
        res = null;
      }

      let resHeader;
      let blob;
      if (!res || res.status === 404 || res.status === 405) {
        const out = await this._renderOffscreenJpeg(1920, false);
        blob = out.blob;
        resHeader = `${out.resolution} • WebGL2`;
      } else if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      } else {
        resHeader = res.headers.get('X-Output-Resolution') || 'HD';
        blob = await res.blob();
      }

      triggerDownload(blob, `${this.currentBasename}-clean-hd.jpg`);
      showToast(`Downloaded Clean HD Master (${resHeader}) — No Watermark!`, 'success');
    } catch (err) {
      showToast(`Clean HD export failed: ${err.message}`, 'error');
    } finally {
      btn.disabled = false;
      btn.innerHTML = prev;
    }
  }

  async _exportVip4K() {
    if (!this.currentImageBlob) {
      showToast('Load a photo first before exporting.', 'error');
      return;
    }

    const isActive = await this.checkout.ensureActivePass();
    if (!isActive) {
      this.checkout.openCheckout(() => this._exportVip4K());
      return;
    }

    const btn = document.getElementById('btn-export-vip');
    btn.disabled = true;
    const textEl = document.getElementById('btn-export-vip-text');
    const prevText = textEl.textContent;
    textEl.textContent = 'Rendering 4K Ultra-HD Master (3840p)…';

    try {
      const qs = new URLSearchParams({
        shadow_lift: this.state.shadow_lift.toFixed(2),
        denoise: this.state.denoise.toFixed(2),
        warmth: this.state.warmth.toFixed(2),
        contrast: this.state.contrast.toFixed(2),
        clarity: this.state.clarity.toFixed(2),
        light_x: this.state.light_x.toFixed(3),
        light_y: this.state.light_y.toFixed(3),
        light_z: this.state.light_z.toFixed(3),
        light_intensity: this.state.light_intensity.toFixed(2),
        light_color: this.state.rig_id || 'golden_hour',
        ambient_dim: this.state.ambient_dim.toFixed(2),
        bokeh_blur: this.state.bokeh_blur.toFixed(2),
        focal_depth: this.state.focal_depth.toFixed(2),
        film_lut: this.state.film_lut,
      });

      let res = null;
      try {
        res = await fetch(`./api/vip-render-4k?${qs.toString()}`, {
          method: 'POST',
          headers: {
            'Content-Type': this.currentContentType,
            'X-VIP-Token': this.checkout.getToken() || '',
          },
          body: this.currentImageBlob,
        });
      } catch {
        res = null;
      }

      if (res && res.status === 402) {
        this.checkout.invalidatePass();
        this.checkout.openCheckout(() => this._exportVip4K());
        showToast('Lifetime VIP Pass required for 4K Ultra-HD exports.', 'vip');
        return;
      }

      let resHeader;
      let blob;
      if (!res || res.status === 404 || res.status === 405) {
        const out = await this._renderOffscreenJpeg(3840, true);
        blob = out.blob;
        resHeader = `${out.resolution} • WebGL2`;
        if (typeof this.checkout.recordLocalExport === 'function') {
          this.checkout.recordLocalExport();
        }
      } else if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.message || errData.detail || `HTTP ${res.status}`);
      } else {
        resHeader = res.headers.get('X-Output-Resolution') || '3840px';
        blob = await res.blob();
      }

      triggerDownload(blob, `${this.currentBasename}-lumina3d-4k-master.jpg`);
      showToast(`Exported 4K Ultra-HD Master (${resHeader})!`, 'vip');
    } catch (err) {
      showToast(`4K export failed: ${err.message}`, 'error');
    } finally {
      btn.disabled = false;
      textEl.textContent = prevText;
      this.checkout._syncUI();
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  try {
    window.__luminaApp = new LuminaApp();
  } catch (err) {
    console.error('[Lumina3D] Fatal startup error:', err);
    showToast(`Startup error: ${err.message}`, 'error');
  }
});
