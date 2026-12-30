/**
 * Lumina3D — Stage Overlay Controller
 * Smooth pointer-drag handling for the Before/After split curtain and the 3D Light Orb.
 */

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

export class StageOverlayController {
  /**
   * @param {object} opts
   * @param {HTMLElement} opts.frameEl
   * @param {HTMLElement} opts.splitOverlayEl
   * @param {HTMLElement} opts.splitLineEl
   * @param {HTMLElement} opts.orbEl
   * @param {HTMLElement} opts.orbSecondaryEl
   * @param {HTMLElement} opts.orbLabelEl
   * @param {HTMLElement} opts.tagLeftEl
   * @param {HTMLElement} opts.tagRightEl
   * @param {(x: number) => void} opts.onSplitChange
   * @param {(x: number, y: number) => void} opts.onOrbMove
   */
  constructor(opts) {
    this.frameEl = opts.frameEl;
    this.splitOverlayEl = opts.splitOverlayEl;
    this.splitLineEl = opts.splitLineEl;
    this.orbEl = opts.orbEl;
    this.orbSecondaryEl = opts.orbSecondaryEl;
    this.orbLabelEl = opts.orbLabelEl;
    this.tagLeftEl = opts.tagLeftEl;
    this.tagRightEl = opts.tagRightEl;
    this.onSplitChange = opts.onSplitChange;
    this.onOrbMove = opts.onOrbMove;

    this.splitX = 0.5;
    this.orbX = 0.28;
    this.orbY = 0.24;
    this.viewMode = 'split'; // 'split' | 'orb' | 'depth' | 'normal'
    this.isNeon = false;

    this.dragTarget = null; // 'split' | 'orb' | null
    this._bindEvents();
    this._syncUI();
  }

  _bindEvents() {
    this.splitLineEl.addEventListener('pointerdown', (e) => {
      if (this.viewMode !== 'split') return;
      e.preventDefault();
      e.stopPropagation();
      this.dragTarget = 'split';
      this.splitLineEl.classList.add('dragging');
      this.splitLineEl.setPointerCapture(e.pointerId);
      this._handlePointerMove(e);
    });

    this.orbEl.addEventListener('pointerdown', (e) => {
      if (this.viewMode !== 'orb' && this.viewMode !== 'split') return;
      e.preventDefault();
      e.stopPropagation();
      this.dragTarget = 'orb';
      this.orbEl.classList.add('dragging');
      this.orbEl.setPointerCapture(e.pointerId);
      this._handlePointerMove(e);
    });

    // Also allow clicking anywhere on the canvas in 'orb' mode to jump the light orb smoothly
    this.frameEl.addEventListener('pointerdown', (e) => {
      if (this.viewMode !== 'orb') return;
      if (e.target === this.orbEl || this.orbEl.contains(e.target)) return;
      e.preventDefault();
      this.dragTarget = 'orb';
      this.orbEl.classList.add('dragging');
      this.frameEl.setPointerCapture(e.pointerId);
      this._handlePointerMove(e);
    });

    const onMove = (e) => {
      if (!this.dragTarget) return;
      this._handlePointerMove(e);
    };

    const onUp = () => {
      if (!this.dragTarget) return;
      this.splitLineEl.classList.remove('dragging');
      this.orbEl.classList.remove('dragging');
      this.dragTarget = null;
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);

    // Keyboard accessibility for split divider
    this.splitLineEl.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.setSplitX(this.splitX - 0.04, true);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.setSplitX(this.splitX + 0.04, true);
      }
    });

    // Keyboard accessibility for 3D light orb
    this.orbEl.addEventListener('keydown', (e) => {
      const step = 0.04;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.setOrbPos(this.orbX - step, this.orbY, true);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.setOrbPos(this.orbX + step, this.orbY, true);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        this.setOrbPos(this.orbX, this.orbY - step, true);
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        this.setOrbPos(this.orbX, this.orbY + step, true);
      }
    });
  }

  _handlePointerMove(e) {
    const rect = this.frameEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = clamp((e.clientX - rect.left) / rect.width, 0.0, 1.0);
    const ny = clamp((e.clientY - rect.top) / rect.height, 0.0, 1.0);

    if (this.dragTarget === 'split') {
      this.setSplitX(clamp(nx, 0.03, 0.97), true);
    } else if (this.dragTarget === 'orb') {
      this.setOrbPos(clamp(nx, 0.02, 0.98), clamp(ny, 0.02, 0.98), true);
    }
  }

  setViewMode(mode) {
    this.viewMode = mode;
    this._syncUI();
  }

  setSplitX(x, notify = false) {
    this.splitX = clamp(x, 0.03, 0.97);
    this.splitLineEl.style.left = `${(this.splitX * 100).toFixed(2)}%`;
    this.splitLineEl.setAttribute('aria-valuenow', String(Math.round(this.splitX * 100)));
    if (notify && this.onSplitChange) {
      this.onSplitChange(this.splitX);
    }
  }

  setOrbPos(x, y, notify = false) {
    this.orbX = clamp(x, 0.02, 0.98);
    this.orbY = clamp(y, 0.02, 0.98);
    this._syncOrbPosition();
    if (notify && this.onOrbMove) {
      this.onOrbMove(this.orbX, this.orbY);
    }
  }

  setOrbAppearance(color, isNeon = false) {
    this.isNeon = isNeon;
    this.orbEl.style.setProperty('--orb-color', color || '#ffb464');
    this._syncUI();
  }

  _syncOrbPosition() {
    this.orbEl.style.left = `${(this.orbX * 100).toFixed(2)}%`;
    this.orbEl.style.top = `${(this.orbY * 100).toFixed(2)}%`;
    if (this.orbLabelEl) {
      this.orbLabelEl.textContent = `KEY ${this.orbX.toFixed(2)}, ${this.orbY.toFixed(2)}`;
    }
    if (this.orbSecondaryEl) {
      const rx = 1.0 - this.orbX;
      const ry = this.orbY * 0.92;
      this.orbSecondaryEl.style.left = `${(rx * 100).toFixed(2)}%`;
      this.orbSecondaryEl.style.top = `${(ry * 100).toFixed(2)}%`;
    }
  }

  _syncUI() {
    const mode = this.viewMode;
    this.splitOverlayEl.classList.toggle('hidden', mode !== 'split');

    const showOrb = mode === 'orb' || mode === 'split';
    this.orbEl.classList.toggle('hidden', !showOrb);
    this.orbEl.style.opacity = mode === 'orb' ? '1' : '0.78';

    this.orbSecondaryEl.classList.toggle('hidden', !(showOrb && this.isNeon));

    if (mode === 'split') {
      this.tagLeftEl.classList.remove('hidden');
      this.tagLeftEl.textContent = 'Original';
      this.tagRightEl.classList.remove('hidden');
      this.tagRightEl.textContent = 'Enhanced';
    } else if (mode === 'orb') {
      this.tagLeftEl.classList.add('hidden');
      this.tagRightEl.classList.remove('hidden');
      this.tagRightEl.textContent = '3D Studio Relight';
    } else if (mode === 'depth') {
      this.tagLeftEl.classList.add('hidden');
      this.tagRightEl.classList.remove('hidden');
      this.tagRightEl.textContent = 'AI Depth Map (Z)';
    } else if (mode === 'normal') {
      this.tagLeftEl.classList.add('hidden');
      this.tagRightEl.classList.remove('hidden');
      this.tagRightEl.textContent = '3D Surface Normals';
    }

    this._syncOrbPosition();
  }
}
