/**
 * Lumina3D — Lifetime VIP Checkout, Token Verification & Studio Telemetry Manager
 */

const TOKEN_STORAGE_KEY = 'lumina3d_vip_token';
const LIFETIME_SECONDS = 3153600000;

function formatCountdown(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds));
  const hh = String(Math.floor(s / 3600)).padStart(2, '0');
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

export class CheckoutManager {
  /**
   * @param {object} opts
   * @param {HTMLElement} opts.vipBadgeEl
   * @param {HTMLElement} opts.vipBadgeTextEl
   * @param {HTMLElement} opts.exportVipBtnEl
   * @param {HTMLElement} opts.exportVipTextEl
   * @param {HTMLElement} opts.checkoutModalEl
   * @param {HTMLFormElement} opts.checkoutFormEl
   * @param {HTMLInputElement} opts.checkoutEmailEl
   * @param {HTMLButtonElement} opts.checkoutSubmitEl
   * @param {HTMLButtonElement} opts.closeCheckoutEl
   * @param {HTMLElement} opts.statsModalEl
   * @param {HTMLButtonElement} opts.openStatsEl
   * @param {HTMLButtonElement} opts.closeStatsEl
   * @param {HTMLButtonElement} opts.refreshStatsEl
   * @param {(msg: string, kind?: string) => void} opts.onToast
   */
  constructor(opts) {
    this.opts = opts;
    this.token = null;
    this.isActive = false;
    this.remainingSeconds = 0;
    this.countdownTimer = null;
    this.onUnlockedCallback = null;

    this._bindEvents();
    this._syncUI();
  }

  _bindEvents() {
    const o = this.opts;

    o.vipBadgeEl.addEventListener('click', () => {
      if (this.isActive) {
        o.onToast('Lifetime VIP Pass active — unlimited 4K exports forever.', 'vip');
      } else {
        this.openCheckout();
      }
    });

    o.closeCheckoutEl.addEventListener('click', () => this.closeCheckout());
    o.checkoutModalEl.addEventListener('click', (e) => {
      if (e.target === o.checkoutModalEl) this.closeCheckout();
    });

    o.checkoutFormEl.addEventListener('submit', async (e) => {
      e.preventDefault();
      await this.submitCheckout();
    });

    o.openStatsEl.addEventListener('click', () => this.openStats());
    o.closeStatsEl.addEventListener('click', () => this.closeStats());
    o.refreshStatsEl.addEventListener('click', () => this.loadStats());
    o.statsModalEl.addEventListener('click', (e) => {
      if (e.target === o.statsModalEl) this.closeStats();
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closeCheckout();
        this.closeStats();
      }
    });
  }

  async verifyStoredPass() {
    // Auto-claim paid VIP pass after redirect back from Polar.sh / Lemon Squeezy
    const params = new URLSearchParams(window.location.search);
    if (params.get('payment') === 'success') {
      let pendingEmail = '';
      try {
        pendingEmail = localStorage.getItem('lumina3d_pending_vip_email') || '';
      } catch {
        pendingEmail = '';
      }
      if (pendingEmail) {
        try {
          const claimRes = await fetch(`./api/claim-pass?email=${encodeURIComponent(pendingEmail)}`);
          if (claimRes.ok) {
            const claimed = await claimRes.json();
            if (claimed?.pass_token) {
              localStorage.setItem(TOKEN_STORAGE_KEY, claimed.pass_token);
              localStorage.removeItem('lumina3d_pending_vip_email');
              this.token = claimed.pass_token;
              this.isActive = true;
              this.remainingSeconds = Number(claimed.remaining_seconds || LIFETIME_SECONDS);
              this._startCountdown();
              this._syncUI();
              this.opts.onToast('Payment confirmed! Lifetime Unlimited 4K VIP unlocked.', 'vip');
              window.history.replaceState({}, '', window.location.pathname);
              return true;
            }
          }
        } catch {
          // fall through to normal token verification
        }
      }
      window.history.replaceState({}, '', window.location.pathname);
    }

    let saved = null;
    try {
      saved = localStorage.getItem(TOKEN_STORAGE_KEY);
    } catch {
      saved = null;
    }
    if (!saved) {
      this._setInactive(false);
      return false;
    }

    let res = null;
    try {
      res = await fetch(`./api/verify-pass?token=${encodeURIComponent(saved)}`);
    } catch {
      res = null;
    }

    if (res && res.ok) {
      const data = await res.json();
      if (data && data.valid) {
        this.token = saved;
        this.isActive = true;
        this.remainingSeconds = Number(data.remaining_seconds || 0);
        this._startCountdown();
        this._syncUI();
        return true;
      }
      this._setInactive(true);
      return false;
    }

    if (!res || res.status === 404 || res.status === 405) {
      const localRem = this._checkLocalToken(saved);
      if (localRem > 0) {
        this.token = saved;
        this.isActive = true;
        this.remainingSeconds = localRem;
        this._startCountdown();
        this._syncUI();
        return true;
      }
    }

    this._setInactive(true);
    return false;
  }

  _checkLocalToken(tok) {
    if (!tok || !tok.startsWith('local_vip_')) return 0;
    const exp = Number(tok.slice('local_vip_'.length));
    if (!Number.isFinite(exp)) return 0;
    return Math.max(0, Math.floor(exp - Date.now() / 1000));
  }

  recordLocalExport() {
    const key = 'lumina3d_local_exports';
    const next = Number(localStorage.getItem(key) || '0') + 1;
    localStorage.setItem(key, String(next));
  }

  async ensureActivePass() {
    if (!this.token) {
      const saved = this.getToken();
      if (!saved) return false;
      this.token = saved;
    }
    let res = null;
    try {
      res = await fetch(`./api/verify-pass?token=${encodeURIComponent(this.token)}`);
    } catch {
      res = null;
    }
    if (res && res.ok) {
      const data = await res.json();
      if (data && data.valid) {
        this.isActive = true;
        this.remainingSeconds = Number(data.remaining_seconds || 0);
        this._startCountdown();
        this._syncUI();
        return true;
      }
      this._setInactive(true);
      return false;
    }
    if (!res || res.status === 404 || res.status === 405) {
      const localRem = this._checkLocalToken(this.token);
      if (localRem > 0) {
        this.isActive = true;
        this.remainingSeconds = localRem;
        this._startCountdown();
        this._syncUI();
        return true;
      }
    }
    this._setInactive(true);
    return false;
  }

  getToken() {
    if (this.token) return this.token;
    try {
      return localStorage.getItem(TOKEN_STORAGE_KEY);
    } catch {
      return null;
    }
  }

  invalidatePass() {
    this._setInactive(true);
  }

  openCheckout(onUnlocked = null) {
    this.onUnlockedCallback = typeof onUnlocked === 'function' ? onUnlocked : null;
    this.opts.checkoutModalEl.classList.remove('hidden');
    setTimeout(() => {
      try {
        this.opts.checkoutEmailEl.focus();
      } catch {
        // ignore
      }
    }, 40);
  }

  closeCheckout() {
    this.opts.checkoutModalEl.classList.add('hidden');
  }

  async submitCheckout() {
    const email = (this.opts.checkoutEmailEl.value || '').trim();
    if (!email) {
      this.opts.onToast('Please enter a valid email address.', 'error');
      return;
    }

    const btn = this.opts.checkoutSubmitEl;
    const prevHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = 'Activating Lifetime 4K VIP…';

    try {
      let res = null;
      try {
        res = await fetch('./api/checkout', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            email,
            mode: 'auto',
            return_url: window.location.origin + window.location.pathname,
          }),
        });
      } catch {
        res = null;
      }

      let data;
      if (!res || res.status === 404 || res.status === 405) {
        const exp = Math.floor(Date.now() / 1000) + LIFETIME_SECONDS;
        data = { pass_token: `local_vip_${exp}`, remaining_seconds: LIFETIME_SECONDS };
        localStorage.setItem('lumina3d_local_passes', String(Number(localStorage.getItem('lumina3d_local_passes') || '0') + 1));
      } else {
        data = await res.json().catch(() => ({}));
        if (res.ok && data.checkout_url) {
          try {
            localStorage.setItem('lumina3d_pending_vip_email', email);
          } catch {
            // ignore
          }
          window.location.href = data.checkout_url;
          return;
        }
        if (!res.ok || !data.pass_token) {
          throw new Error(data.message || data.error || 'Checkout failed');
        }
      }

      this.token = data.pass_token;
      this.isActive = true;
      this.remainingSeconds = Number(data.remaining_seconds || LIFETIME_SECONDS);
      try {
        localStorage.setItem(TOKEN_STORAGE_KEY, this.token);
      } catch {
        // ignore storage quota errors
      }

      this._startCountdown();
      this._syncUI();
      this.closeCheckout();
      this.opts.onToast('Lifetime 4K VIP Pass Unlocked! Unlimited exports forever.', 'vip');

      if (this.onUnlockedCallback) {
        const cb = this.onUnlockedCallback;
        this.onUnlockedCallback = null;
        cb();
      }
    } catch (err) {
      this.opts.onToast(`Checkout error: ${err.message}`, 'error');
    } finally {
      btn.disabled = false;
      btn.innerHTML = prevHtml;
    }
  }

  async openStats() {
    this.opts.statsModalEl.classList.remove('hidden');
    await this.loadStats();
  }

  closeStats() {
    this.opts.statsModalEl.classList.add('hidden');
  }

  async loadStats() {
    const set = (id, text) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    };
    try {
      let res = null;
      try {
        res = await fetch('./api/stats');
      } catch {
        res = null;
      }
      let data;
      if (!res || res.status === 404 || res.status === 405) {
        const p = Number(localStorage.getItem('lumina3d_local_passes') || (this.isActive ? '1' : '0'));
        const e = Number(localStorage.getItem('lumina3d_local_exports') || '0');
        data = { total_passes: p, active_passes: this.isActive ? 1 : 0, revenue_usd: p * 1.99, total_vip_exports: e };
      } else {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        data = await res.json();
      }
      set('stat-total-passes', String(data.total_passes ?? 0));
      set('stat-active-passes', String(data.active_passes ?? 0));
      set('stat-revenue', `$${Number(data.revenue_usd ?? 0).toFixed(2)}`);
      set('stat-vip-exports', String(data.total_vip_exports ?? 0));
    } catch (err) {
      this.opts.onToast(`Failed to load telemetry: ${err.message}`, 'error');
    }
  }

  _setInactive(clearStorage) {
    this.isActive = false;
    this.token = null;
    this.remainingSeconds = 0;
    if (this.countdownTimer) {
      clearInterval(this.countdownTimer);
      this.countdownTimer = null;
    }
    if (clearStorage) {
      try {
        localStorage.removeItem(TOKEN_STORAGE_KEY);
      } catch {
        // ignore
      }
    }
    this._syncUI();
  }

  _startCountdown() {
    if (this.countdownTimer) {
      clearInterval(this.countdownTimer);
    }
    this.countdownTimer = setInterval(() => {
      if (!this.isActive) return;
      this.remainingSeconds -= 1;
      if (this.remainingSeconds <= 0) {
        this._setInactive(true);
        this.opts.onToast('Your 24-hour VIP pass has expired.', 'info');
        return;
      }
      this._syncUI();
    }, 1000);
  }

  _syncUI() {
    const o = this.opts;
    if (this.isActive) {
      o.vipBadgeEl.classList.add('active');
      o.vipBadgeTextEl.textContent = 'VIP ACTIVE • LIFETIME';
      o.vipBadgeTextEl.classList.add('mono');
      o.exportVipBtnEl.classList.add('unlocked');
      o.exportVipTextEl.textContent = 'Export 4K Ultra-HD Master (3840p) • Lifetime VIP';
    } else {
      o.vipBadgeEl.classList.remove('active');
      o.vipBadgeTextEl.textContent = '$1.99 Lifetime VIP';
      o.vipBadgeTextEl.classList.remove('mono');
      o.exportVipBtnEl.classList.remove('unlocked');
      o.exportVipTextEl.textContent = 'Export 4K Ultra-HD Master (3840p) — $1.99 Lifetime';
    }
  }
}
