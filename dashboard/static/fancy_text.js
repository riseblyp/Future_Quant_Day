// ═══════════════════════════════════════════════════════════════
// FancyText — pretext-powered canvas text
//
// pretext's killer feature: variable-width wrap per line. For each
// line we ask pretext to fit text into whatever horizontal band is
// free after accounting for obstacles (animated orb, mouse cursor).
// Text re-flows LIVE around the obstacle at 60fps.
//
// API:
//   new FancyText(canvas, { font, lineHeight, color, accent, ... })
//   .setText(text)           — new text, triggers typewriter reveal
//   .setAccent(color)        — change highlight color
//   .setAnimatedObstacles(fn) — fn(t, W, H) → [{x, y, r}]
//   .setMouseFollowing(true) — mouse dodges instead of animation
//   .destroy()
// ═══════════════════════════════════════════════════════════════

let pretext = null;
let pretextLoadPromise = null;

async function ensurePretext() {
  if (pretext) return pretext;
  if (pretextLoadPromise) return pretextLoadPromise;
  pretextLoadPromise = (async () => {
    try {
      // Vendored locally on purpose — see vendor/README.md. The dashboard must
      // run air-gapped, and this page shows live position/PnL state, so it does
      // not execute JavaScript pulled from a CDN at load time.
      const mod = await import("./vendor/pretext.bundle.mjs");
      const ok = mod
        && typeof mod.prepareWithSegments === "function"
        && typeof mod.layoutNextLineRange === "function"
        && typeof mod.materializeLineRange === "function";
      if (!ok) throw new Error("pretext API mismatch");
      pretext = mod;
      console.info("[FancyText] pretext loaded (layoutNextLineRange available)");
      return pretext;
    } catch (e) {
      console.warn("[FancyText] pretext load failed → fallback wrap:", e);
      pretext = makeFallback();
      return pretext;
    }
  })();
  return pretextLoadPromise;
}
ensurePretext();

// Fallback: approximate variable-width wrap using canvas measureText.
function makeFallback() {
  const _cvs = document.createElement("canvas");
  const _ctx = _cvs.getContext("2d");
  function tokenize(text) {
    // keep whitespace and newlines as separate tokens
    return text.split(/(\s+|\n)/).filter(Boolean);
  }
  // fallback uses LayoutCursor shape { segmentIndex, graphemeIndex }
  // to stay compatible with the real pretext API. We only use segmentIndex;
  // graphemeIndex is always 0.
  return {
    _fallback: true,
    prepareWithSegments: (text, font) => ({ tokens: tokenize(text), font }),
    layoutNextLineRange: (prep, cursor, maxWidth) => {
      _ctx.font = prep.font;
      const start = cursor?.segmentIndex ?? 0;
      if (start >= prep.tokens.length) return null;
      let end = start, w = 0, lineText = "";
      for (let i = start; i < prep.tokens.length; i++) {
        const tok = prep.tokens[i];
        if (tok === "\n") { end = i + 1; break; }
        const tw = _ctx.measureText(tok).width;
        if (w + tw > maxWidth && lineText.trim().length) { end = i; break; }
        lineText += tok; w += tw; end = i + 1;
      }
      if (end === start) end = start + 1;
      return {
        start: { segmentIndex: start, graphemeIndex: 0 },
        end:   { segmentIndex: end,   graphemeIndex: 0 },
        _text: lineText.replace(/\n$/, ""),
      };
    },
    materializeLineRange: (_prep, range) => ({ text: range._text ?? "" }),
  };
}

// ── color helpers ─────────────────────────────────────────────
function parseColor(c) {
  const s = (c || "").trim();
  if (s.startsWith("#")) {
    const h = s.slice(1);
    if (h.length === 3) return [parseInt(h[0]+h[0],16), parseInt(h[1]+h[1],16), parseInt(h[2]+h[2],16), 1];
    return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16), 1];
  }
  const m = s.match(/rgba?\(([^)]+)\)/);
  if (m) { const p = m[1].split(",").map(parseFloat); return [p[0]|0, p[1]|0, p[2]|0, p[3] ?? 1]; }
  return [255,255,255,1];
}
function mixColor(c1, c2, t) {
  const a = parseColor(c1), b = parseColor(c2);
  return `rgba(${Math.round(a[0]+(b[0]-a[0])*t)},${Math.round(a[1]+(b[1]-a[1])*t)},${Math.round(a[2]+(b[2]-a[2])*t)},${a[3]+(b[3]-a[3])*t})`;
}

// ── FancyText ─────────────────────────────────────────────────
export class FancyText {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.container = opts.container || canvas.parentElement || canvas;

    this.font = opts.font || '13.5px "Inter", -apple-system, sans-serif';
    this.lineHeight = opts.lineHeight || 21;
    this.color = opts.color || "#eef2fb";
    this.accent = opts.accent || "#6aa6ff";
    this.orbColor = opts.orbColor || "#6aa6ff";
    this.dimColor = opts.dimColor || "rgba(154,166,189,0.35)";

    this.revealDuration = opts.revealDuration ?? 900;
    this.revealPerChar = opts.revealPerChar ?? 260;
    this.fadeOutDuration = opts.fadeOutDuration ?? 380;
    this.cursor = opts.cursor ?? true;
    this.fillHeight = opts.fillHeight ?? false;
    this.mouseRadius = opts.mouseRadius ?? 34;
    this.whiteSpace = opts.whiteSpace || "pre-wrap";
    this.wordBreak = opts.wordBreak || "keep-all";

    this.text = "";
    this.prepared = null;
    this.lines = [];        // [{text, x, y}]
    this.charMeta = [];     // [{ch, x, y, g}]
    this.totalChars = 0;
    this.revealStart = 0;
    this.prev = null;

    this.animatedObstaclesFn = null;
    this.mouseObstacle = null;
    this.obstacles = [];

    this._pendingText = null;
    this._rafId = null;
    this._destroyed = false;

    // mouse tracking (only activates when setMouseFollowing(true) or
    // when the caller opts in via setAnimatedObstacles — we still let
    // the mouse override an animated orb for extra interactivity)
    this._onMouseMove = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.mouseObstacle = {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        r: this.mouseRadius,
      };
      this._run();  // ensure RAF is alive to react
    };
    this._onMouseLeave = () => {
      this.mouseObstacle = null;
      this._run();  // one more frame to clear obstacle and reflow text back
    };

    // ResizeObserver fires whenever the host container resizes — this
    // happens surprisingly often (parent grid cells shifting by a pixel
    // when sibling content changes). Setting canvas.width clears the
    // bitmap, so we synchronously re-render right after re-layout to
    // avoid a blank-canvas flicker, and kick RAF in case animations
    // are active.
    this._ro = new ResizeObserver(() => {
      this._layout();
      try { this._render(performance.now()); } catch {}
      this._run();
    });
    this._ro.observe(this.container);

    ensurePretext().then(() => {
      if (this._destroyed) return;
      if (this._pendingText != null) {
        const t = this._pendingText; this._pendingText = null;
        this.setText(t);
      }
    });
  }

  setAccent(c) { this.accent = c; }

  _wireMouse() {
    if (this._mouseWired) return;
    this.canvas.addEventListener("mousemove", this._onMouseMove);
    this.canvas.addEventListener("mouseleave", this._onMouseLeave);
    this._mouseWired = true;
  }

  /** Enable mouse-follow reflow without a persistent animated orb. */
  setMouseOnly(enabled = true) {
    if (enabled) {
      this.animatedObstaclesFn = null;
      this._wireMouse();
    }
    this._run();
  }

  setAnimatedObstacles(fn) {
    this.animatedObstaclesFn = fn;
    if (fn) this._wireMouse();
    this._run();
  }

  setText(text) {
    const t = text || "";
    if (t === this.text && pretext) return;
    if (!pretext) { this._pendingText = t; return; }

    if (this.lines.length && this.text) {
      this.prev = { lines: this.lines.slice(), ts: performance.now() };
    }
    this.text = t;
    try {
      this.prepared = pretext.prepareWithSegments(t, this.font, {
        whiteSpace: this.whiteSpace, wordBreak: this.wordBreak,
      });
    } catch (e) {
      console.warn("[FancyText] prepareWithSegments failed:", e);
      this.prepared = null;
    }
    this.revealStart = performance.now();
    this._layout();
    this._run();
  }

  // ── obstacle band calc ──────────────────────────────────────
  // for a horizontal strip (y .. y+lineHeight), return the widest
  // contiguous free band [left, right] after subtracting obstacles.
  _bandAt(lineY, canvasWidth) {
    const top = lineY;
    const bot = lineY + this.lineHeight;
    let left = 0, right = canvasWidth;

    for (const o of this.obstacles) {
      // vertical overlap?
      if (o.y + o.r < top || o.y - o.r > bot) continue;

      // horizontal chord of circle intersected with this strip.
      // Use the worst case (widest intersection): the y closest to o.y.
      const closestY = Math.max(top, Math.min(bot, o.y));
      const dy = Math.abs(o.y - closestY);
      const half = Math.sqrt(Math.max(0, o.r * o.r - dy * dy));
      const oLeft  = o.x - half;
      const oRight = o.x + half;

      // overlap with current [left, right]
      const ovL = Math.max(left, oLeft);
      const ovR = Math.min(right, oRight);
      if (ovR <= ovL) continue;  // no actual overlap in current band

      const leftBand  = oLeft - left;
      const rightBand = right - oRight;
      if (leftBand >= rightBand && leftBand > 24) {
        right = oLeft - 6;
      } else if (rightBand > 24) {
        left = oRight + 6;
      } else {
        // no usable band on this strip — signal skip
        return { left: 0, right: 0, skip: true };
      }
    }
    return { left, right, skip: false };
  }

  _layout() {
    if (!pretext || !this.prepared) return;
    const containerW = Math.max(60, (this.container.clientWidth || 300) - 2);
    const containerH = this.container.clientHeight || 0;
    const dpr = window.devicePixelRatio || 1;

    const lines = [];
    // LayoutCursor is { segmentIndex, graphemeIndex } — NOT null.
    let cursor = { segmentIndex: 0, graphemeIndex: 0 };
    let y = 0;
    const maxLines = 80;
    const hCap = this.fillHeight && containerH ? containerH : Infinity;

    for (let i = 0; i < maxLines; i++) {
      if (y + this.lineHeight > hCap + this.lineHeight * 0.5) break;
      const band = this._bandAt(y, containerW);
      if (band.skip) { y += this.lineHeight; continue; }
      const w = band.right - band.left;
      if (w < 24) { y += this.lineHeight; continue; }
      let range;
      try { range = pretext.layoutNextLineRange(this.prepared, cursor, w); }
      catch (e) { console.warn("[FancyText] layoutNextLineRange threw:", e); break; }
      if (!range) break;  // reached end of text
      let text = "";
      try {
        const mat = pretext.materializeLineRange(this.prepared, range);
        text = mat?.text ?? "";
      } catch (e) {
        console.warn("[FancyText] materializeLineRange threw:", e);
      }
      // detect no-progress: cursor didn't advance
      const advanced =
        range.end && cursor &&
        (range.end.segmentIndex !== cursor.segmentIndex
          || range.end.graphemeIndex !== cursor.graphemeIndex);
      lines.push({ text, x: band.left, y });
      if (!advanced) break;
      cursor = range.end;
      y += this.lineHeight;
    }
    this.lines = lines;

    // char meta
    const ctx = this.ctx;
    ctx.font = this.font;
    this.charMeta = [];
    let g = 0;
    for (const line of lines) {
      let x = line.x;
      for (const ch of line.text) {
        const w = ctx.measureText(ch).width;
        this.charMeta.push({ ch, x, y: line.y, g });
        x += w;
        g++;
      }
    }
    this.totalChars = g;

    // canvas sizing — only touch canvas.width/height when it actually
    // changed, since assigning to those resets the bitmap (clears pixels)
    const naturalH = Math.max(this.lineHeight, lines.length * this.lineHeight);
    const height = this.fillHeight && containerH ? containerH : naturalH;
    this.canvas.style.width = containerW + "px";
    this.canvas.style.height = height + "px";
    const wPx = Math.round(containerW * dpr);
    const hPx = Math.round(height * dpr);
    if (this.canvas.width !== wPx)   this.canvas.width  = wPx;
    if (this.canvas.height !== hPx)  this.canvas.height = hPx;
  }

  _currentObstacles(now) {
    // mouse override wins
    if (this.mouseObstacle) return [this.mouseObstacle];
    if (this.animatedObstaclesFn) {
      const dpr = window.devicePixelRatio || 1;
      const W = this.canvas.width / dpr;
      const H = this.canvas.height / dpr;
      try { return this.animatedObstaclesFn(now, W, H) || []; }
      catch { return []; }
    }
    return [];
  }

  _run() {
    if (this._rafId) return;
    const tick = (now) => {
      this._rafId = null;
      if (this._destroyed) return;

      // update obstacles and re-layout if they changed
      const newObs = this._currentObstacles(now);
      if (newObs.length || this.obstacles.length) {
        this.obstacles = newObs;
        this._layout();
      }

      this._render(now);

      const revealActive = (now - this.revealStart) < (this.revealDuration + this.revealPerChar + 100);
      const prevActive = this.prev && (now - this.prev.ts < this.fadeOutDuration);
      const obstaclesActive = !!this.animatedObstaclesFn || !!this.mouseObstacle;
      if (revealActive || prevActive || obstaclesActive) {
        this._rafId = requestAnimationFrame(tick);
      }
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _render(now) {
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = this.canvas.width / dpr;
    const H = this.canvas.height / dpr;
    ctx.clearRect(0, 0, W, H);

    // ── draw obstacles (glowing orbs) ────────────────────────
    for (const o of this.obstacles) {
      const R = o.r;
      // outer soft halo
      const halo = ctx.createRadialGradient(o.x, o.y, 0, o.x, o.y, R * 1.8);
      halo.addColorStop(0,   "rgba(106,166,255,0.35)");
      halo.addColorStop(0.45,"rgba(140,123,255,0.18)");
      halo.addColorStop(1,   "rgba(106,166,255,0)");
      ctx.fillStyle = halo;
      ctx.beginPath(); ctx.arc(o.x, o.y, R * 1.8, 0, Math.PI * 2); ctx.fill();

      // solid core
      const core = ctx.createRadialGradient(o.x - R * 0.3, o.y - R * 0.3, R * 0.1, o.x, o.y, R);
      core.addColorStop(0,   "rgba(200,220,255,0.85)");
      core.addColorStop(0.6, "rgba(106,166,255,0.55)");
      core.addColorStop(1,   "rgba(106,166,255,0.15)");
      ctx.fillStyle = core;
      ctx.beginPath(); ctx.arc(o.x, o.y, R, 0, Math.PI * 2); ctx.fill();

      // crisp outline
      ctx.strokeStyle = "rgba(220,230,255,0.35)";
      ctx.lineWidth = 0.8;
      ctx.beginPath(); ctx.arc(o.x, o.y, R, 0, Math.PI * 2); ctx.stroke();
    }

    // ── previous lines: drift up + fade out ──────────────────
    if (this.prev) {
      const age = now - this.prev.ts;
      const a = Math.max(0, 1 - age / this.fadeOutDuration);
      if (a > 0.01) {
        const dy = -age * 0.06;
        ctx.font = this.font; ctx.textBaseline = "top";
        ctx.fillStyle = this.dimColor;
        for (let i = 0; i < this.prev.lines.length; i++) {
          ctx.globalAlpha = a * 0.55;
          ctx.fillText(this.prev.lines[i].text, this.prev.lines[i].x || 0, (this.prev.lines[i].y ?? i * this.lineHeight) + dy);
        }
      } else {
        this.prev = null;
      }
    }

    // ── current text: per-char reveal ────────────────────────
    ctx.font = this.font;
    ctx.textBaseline = "top";
    const elapsed = now - this.revealStart;
    const stride = this.totalChars ? Math.max(1, this.revealDuration / this.totalChars) : 1;

    let lastPartialX = 0, lastPartialY = 0, hasPartial = false;
    for (const meta of this.charMeta) {
      const birth = meta.g * stride;
      const age = elapsed - birth;
      if (age <= 0) continue;

      const entry = Math.min(1, age / this.revealPerChar);
      const eased = 1 - Math.pow(1 - entry, 3);

      ctx.globalAlpha = eased;
      ctx.fillStyle = mixColor(this.accent, this.color, eased);
      const riseDy = (1 - eased) * 6;
      ctx.fillText(meta.ch, meta.x, meta.y + riseDy);

      if (entry < 1) {
        lastPartialX = meta.x + ctx.measureText(meta.ch).width;
        lastPartialY = meta.y;
        hasPartial = true;
      }
    }

    // ── reveal cursor ────────────────────────────────────────
    if (this.cursor && hasPartial) {
      const blink = 0.55 + 0.45 * Math.sin(now * 0.012);
      ctx.globalAlpha = blink;
      ctx.fillStyle = this.accent;
      ctx.fillRect(lastPartialX + 1, lastPartialY + 3, 2, this.lineHeight - 6);
      ctx.globalAlpha = blink * 0.22;
      ctx.fillRect(lastPartialX - 24, lastPartialY + 3, 24, this.lineHeight - 6);
    }

    ctx.globalAlpha = 1;
  }

  destroy() {
    this._destroyed = true;
    this._ro?.disconnect();
    if (this._mouseWired) {
      this.canvas.removeEventListener("mousemove", this._onMouseMove);
      this.canvas.removeEventListener("mouseleave", this._onMouseLeave);
    }
    if (this._rafId) cancelAnimationFrame(this._rafId);
  }
}
