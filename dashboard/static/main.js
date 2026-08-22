// ═══════════════════════════════════════════════════════════════
// PRO QUANT v3.2 — dashboard client
// vanilla JS, ES modules, no build step
// ═══════════════════════════════════════════════════════════════

import { FancyText } from "./fancy_text.js";

const WS_PATH = "/ws";
const MAX_LOGS = 2500;
const MAX_LOG_DOM = 400;        // simplest virtualization: just cap rendered rows
const SPARK_LEN = 60;           // price points kept per asset
const PNL_SPARK_LEN = 80;

// ── state ───────────────────────────────────────────────────────
const state = {
  perAsset: {},
  globals: {},
  news: [],
  trades: [],
  logs: [],           // {seq, ts, level, logger, message}
  logsPaused: false,
  logFilter: "",
  logLevels: { info: true, warning: true, error: true, critical: true },
  connected: false,
  priceHistory: {},   // sym -> [ {ts, price} ]
  pnlHistory: [],     // running cum pnl samples
  startedAt: null,    // server uptime anchor
  // Reversal 전략 — AI와 분리된 슬롯
  reversalPerAsset: {},
  reversalTrades: [],
  reversalPnlToday: { total: 0, trades: 0, wins: 0, losses: 0 },
  // 정량 엣지(edge 페이퍼) + relval 신호 — 별도 슬롯
  edgePerAsset: {},
  edgeTrades: [],
  edgePnlToday: { total: 0, trades: 0, wins: 0, losses: 0 },
  relvalSignals: {},
};

// ── WS client ───────────────────────────────────────────────────
let ws = null;
let reconnectTimer = null;

function connect() {
  setWsState(false);
  const url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + WS_PATH;
  try { ws = new WebSocket(url); }
  catch { scheduleReconnect(); return; }

  ws.onopen = () => { setWsState(true); clearTimeout(reconnectTimer); };
  ws.onclose = () => { setWsState(false); scheduleReconnect(); };
  ws.onerror = () => { try { ws.close(); } catch {} };
  ws.onmessage = (e) => {
    let msg;
    try { msg = JSON.parse(e.data); } catch { return; }
    handleMessage(msg);
  };
}
function scheduleReconnect() {
  clearTimeout(reconnectTimer);
  reconnectTimer = setTimeout(connect, 1500);
}

function handleMessage(msg) {
  if (msg.type === "snapshot") {
    const s = msg.state || {};
    state.perAsset = s.per_asset || {};
    state.globals = s.globals || {};
    state.news = s.news || [];
    state.trades = s.trades || [];
    state.startedAt = s.started_at || state.startedAt;
    state.reversalPerAsset = s.reversal_per_asset || {};
    state.reversalTrades = s.reversal_trades || [];
    state.reversalPnlToday = s.reversal_pnl_today || state.reversalPnlToday;
    state.edgePerAsset = s.edge_per_asset || {};
    state.edgeTrades = s.edge_trades || [];
    state.edgePnlToday = s.edge_pnl_today || state.edgePnlToday;
    state.relvalSignals = s.relval_signals || {};
    state.logs = [];
    for (const ev of msg.events || []) if (ev.type === "log") pushLog(ev, true);
    ingestPriceHistory();
    rebuildPnlHistory();
    renderAll();
    return;
  }
  if (msg.type === "event") {
    applyEvent(msg.event);
    if (msg.state) {
      state.perAsset = msg.state.per_asset || state.perAsset;
      state.globals = msg.state.globals || state.globals;
      state.news = msg.state.news || state.news;
      state.trades = msg.state.trades || state.trades;
      state.startedAt = msg.state.started_at || state.startedAt;
      state.reversalPerAsset = msg.state.reversal_per_asset || state.reversalPerAsset;
      state.reversalTrades = msg.state.reversal_trades || state.reversalTrades;
      state.reversalPnlToday = msg.state.reversal_pnl_today || state.reversalPnlToday;
      state.edgePerAsset = msg.state.edge_per_asset || state.edgePerAsset;
      state.edgeTrades = msg.state.edge_trades || state.edgeTrades;
      state.edgePnlToday = msg.state.edge_pnl_today || state.edgePnlToday;
      state.relvalSignals = msg.state.relval_signals || state.relvalSignals;
      ingestPriceHistory();
    }
    renderLight();
  }
}

function applyEvent(ev) {
  switch (ev.type) {
    case "log":
      pushLog(ev);
      break;
    case "trade":
      state.trades.push({
        timestamp: new Date(ev.ts * 1000).toISOString(),
        symbol: ev.payload.symbol,
        action: ev.payload.action,
        pnl: ev.payload.pnl,
        cum_pnl: ev.payload.cum_pnl,
        reason: ev.payload.reason,
        price: ev.payload.price,
      });
      if (state.trades.length > 200) state.trades = state.trades.slice(-200);
      rebuildPnlHistory();
      break;
    case "rev_trade":
      // Reversal 전략 trade — AI와 분리된 슬롯
      state.reversalTrades.push(ev.payload);
      if (state.reversalTrades.length > 200) state.reversalTrades = state.reversalTrades.slice(-200);
      break;
    case "edge_trade":
      // 정량 엣지 페이퍼 trade — 별도 슬롯
      state.edgeTrades.push(ev.payload);
      if (state.edgeTrades.length > 200) state.edgeTrades = state.edgeTrades.slice(-200);
      break;
    case "relval_signal":
      if (ev.payload && ev.payload.symbol) {
        const k = ev.payload.symbol;
        state.relvalSignals[k] = { ...(state.relvalSignals[k] || {}), ...ev.payload };
      }
      break;
  }
}

function pushLog(ev, silent = false) {
  if (state.logsPaused && !silent) return;
  state.logs.push({
    seq: ev.seq,
    ts: ev.ts,
    level: ev.level || "info",
    logger: ev.payload?.logger || "",
    message: ev.payload?.message || "",
    _fresh: !silent,
  });
  if (state.logs.length > MAX_LOGS) state.logs = state.logs.slice(-MAX_LOGS);
}

function ingestPriceHistory() {
  const nowTs = Date.now() / 1000;
  for (const [sym, a] of Object.entries(state.perAsset)) {
    const price = Number(a?.price);
    if (!Number.isFinite(price)) continue;
    const arr = state.priceHistory[sym] || (state.priceHistory[sym] = []);
    const last = arr[arr.length - 1];
    if (!last || last.price !== price || nowTs - last.ts > 2) {
      arr.push({ ts: nowTs, price });
      if (arr.length > SPARK_LEN) arr.shift();
    }
  }
}

function rebuildPnlHistory() {
  const trades = [...(state.trades || [])].sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
  let cum = 0;
  state.pnlHistory = trades.map(t => {
    cum += Number(t.pnl || 0);
    return { ts: +new Date(t.timestamp), cum };
  }).slice(-PNL_SPARK_LEN);
}

// ── helpers ─────────────────────────────────────────────────────
function setWsState(on) {
  state.connected = on;
  document.getElementById("wsDot").dataset.state = on ? "on" : "off";
}
const fmt = {
  num: (v, d = 2) => (v == null || Number.isNaN(Number(v))) ? "–" : Number(v).toFixed(d),
  int: (v) => (v == null) ? "–" : Math.round(v).toString(),
  pnl: (v) => {
    if (v == null || v === 0) return "$0";
    const sign = v > 0 ? "+" : "−";
    return `${sign}$${Math.abs(v).toFixed(0)}`;
  },
  pnlLarge: (v) => {
    if (v == null || v === 0) return "$0";
    const sign = v > 0 ? "+" : "−";
    const abs = Math.abs(v);
    if (abs >= 1000) return `${sign}$${(abs/1000).toFixed(2)}k`;
    return `${sign}$${abs.toFixed(0)}`;
  },
  r: (v) => {
    if (v == null || v === 0) return "0";
    const sign = v > 0 ? "+" : "";
    return `${sign}${Number(v).toFixed(2)}R`;
  },
  time: (iso) => {
    if (!iso) return "";
    try { return new Date(iso).toTimeString().slice(0, 8); } catch { return ""; }
  },
  timeFromTs: (ts) => {
    try { return new Date(ts * 1000).toTimeString().slice(0, 8); } catch { return ""; }
  },
  hhmm: (iso) => {
    if (!iso) return "";
    try { return new Date(iso).toTimeString().slice(0, 5); } catch { return ""; }
  },
  mmdd: (iso) => {
    if (!iso) return "";
    try {
      const d = new Date(iso);
      return `${String(d.getMonth() + 1).padStart(2, "0")}/${String(d.getDate()).padStart(2, "0")}`;
    } catch { return ""; }
  },
  ago: (minutes) => {
    if (minutes == null) return "";
    if (minutes < 1) return "now";
    if (minutes < 60) return `${Math.round(minutes)}m`;
    if (minutes < 1440) return `${Math.round(minutes / 60)}h`;
    return `${Math.round(minutes / 1440)}d`;
  },
};

const escape = (s) => (s ?? "").toString().replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const escapeAttr = (s) => escape(s).replace(/\n/g, " ");

// ── RENDER: topbar ──────────────────────────────────────────────
function renderTop() {
  const g = state.globals || {};
  const badge = document.getElementById("modeBadge");
  const mode = g.mode || "–";
  badge.dataset.mode = mode;
  document.body.dataset.mode = mode;
  document.getElementById("modeLetter").textContent = mode;
  document.getElementById("modeName").textContent = g.mode_name || "…";
  document.getElementById("modeScan").textContent = g.scan_interval ? `scan ${g.scan_interval}s` : "";

  document.getElementById("statVix").textContent = g.vix != null ? Number(g.vix).toFixed(1) : "–";
  document.getElementById("statFg").textContent = g.fear_greed != null ? Math.round(g.fear_greed) : "–";
  document.getElementById("statAi").textContent = g.ai_usage || "–";
  const dd = g.drawdown_tripped ? "TRIPPED" : (g.trading_blocked ? "BLOCKED" : "OK");
  const ddEl = document.getElementById("statDD");
  ddEl.textContent = dd;
  ddEl.style.color = dd === "OK" ? "" : "var(--short)";

  // today pnl
  const todayPnl = state.pnlHistory.length ? state.pnlHistory[state.pnlHistory.length - 1].cum : 0;
  const pnlEl = document.getElementById("pnlValue");
  pnlEl.textContent = fmt.pnlLarge(todayPnl);
  pnlEl.classList.toggle("pos", todayPnl > 0);
  pnlEl.classList.toggle("neg", todayPnl < 0);

  // win rate
  const trades = state.trades || [];
  const closed = trades.filter(t => Number(t.pnl || 0) !== 0);
  const wins = closed.filter(t => Number(t.pnl) > 0).length;
  const wr = closed.length ? ((wins / closed.length) * 100).toFixed(0) + "%" : "–";
  document.getElementById("pnlWr").textContent = `WR ${wr}`;
  document.getElementById("pnlCount").textContent = `${closed.length}`;

  drawPnlSpark();
}

function drawPnlSpark() {
  const cvs = document.getElementById("pnlSpark");
  if (!cvs) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cvs.width = cvs.clientWidth * dpr || 220 * dpr;
  const H = cvs.height = cvs.clientHeight * dpr || 42 * dpr;
  const ctx = cvs.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  const hist = state.pnlHistory;
  if (hist.length < 2) return;
  const min = Math.min(0, ...hist.map(p => p.cum));
  const max = Math.max(0, ...hist.map(p => p.cum));
  const range = Math.max(1, max - min);
  const x = i => (i / (hist.length - 1)) * W;
  const y = v => H - ((v - min) / range) * (H - 4 * dpr) - 2 * dpr;

  // zero line
  const zeroY = y(0);
  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.setLineDash([4 * dpr, 4 * dpr]);
  ctx.lineWidth = 1 * dpr;
  ctx.beginPath(); ctx.moveTo(0, zeroY); ctx.lineTo(W, zeroY); ctx.stroke();
  ctx.setLineDash([]);

  // area fill
  const lastPos = hist[hist.length - 1].cum >= 0;
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  if (lastPos) {
    grad.addColorStop(0, "rgba(47,227,154,0.35)");
    grad.addColorStop(1, "rgba(47,227,154,0)");
  } else {
    grad.addColorStop(0, "rgba(255,92,114,0.35)");
    grad.addColorStop(1, "rgba(255,92,114,0)");
  }
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(x(0), zeroY);
  hist.forEach((p, i) => ctx.lineTo(x(i), y(p.cum)));
  ctx.lineTo(x(hist.length - 1), zeroY);
  ctx.closePath();
  ctx.fill();

  // line
  ctx.strokeStyle = lastPos ? "#2fe39a" : "#ff5c72";
  ctx.lineWidth = 1.8 * dpr;
  ctx.beginPath();
  hist.forEach((p, i) => { i ? ctx.lineTo(x(i), y(p.cum)) : ctx.moveTo(x(i), y(p.cum)); });
  ctx.stroke();

  // last dot
  ctx.fillStyle = lastPos ? "#2fe39a" : "#ff5c72";
  ctx.beginPath();
  ctx.arc(x(hist.length - 1), y(hist[hist.length - 1].cum), 2.5 * dpr, 0, Math.PI * 2);
  ctx.fill();
}

// ── RENDER: asset cards ─────────────────────────────────────────
function renderCards() {
  const panel = document.getElementById("assetCards");
  const inner = document.getElementById("cardsInner");
  const symbols = Object.keys(state.perAsset).sort();
  inner.dataset.count = symbols.length;

  // 자산 가격 요약 + 상관관계 짧은 strip (한 줄)
  const priceStr = symbols.map(s => {
    const a = state.perAsset[s];
    return `${s} ${fmt.num(a?.price, 2)}`;
  }).join(" · ");
  const matrix = (state.globals && state.globals.corr_matrix) || {};
  const corrPairs = ["MNQ-CL", "MNQ-GC", "CL-GC"];
  const corrStr = corrPairs
    .filter(k => matrix[k] !== undefined && matrix[k] !== null)
    .map(k => {
      const v = Number(matrix[k]);
      const sign = v >= 0 ? "+" : "";
      return `<span class="corr-chip ${v >= 0 ? 'pos' : 'neg'}" title="${k} 24h corr">${k} ${sign}${v.toFixed(2)}</span>`;
    }).join(" ");
  document.getElementById("cardsSub").innerHTML = `<span class="cards-prices">${escape(priceStr)}</span>${corrStr ? ` <span class="cards-corr">${corrStr}</span>` : ""}`;

  if (!symbols.length) {
    inner.innerHTML = `
      <div class="skeleton-card">
        <div class="sk-line sk-title"></div>
        <div class="sk-line sk-price"></div>
        <div class="sk-line sk-row"></div>
        <div class="sk-line sk-row sk-row-70"></div>
        <div class="sk-line sk-row"></div>
      </div>
      <div class="skeleton-card">
        <div class="sk-line sk-title"></div>
        <div class="sk-line sk-price"></div>
        <div class="sk-line sk-row"></div>
        <div class="sk-line sk-row sk-row-70"></div>
        <div class="sk-line sk-row"></div>
      </div>`;
    return;
  }

  // clear skeleton cards once real data arrives
  for (const sk of inner.querySelectorAll(".skeleton-card")) sk.remove();

  for (const sym of symbols) {
    let card = inner.querySelector(`[data-sym="${sym}"]`);
    if (!card) {
      card = document.createElement("div");
      card.className = "asset-card";
      card.dataset.sym = sym;
      card.innerHTML = `
        <div class="asset-head">
          <div class="asset-sym-wrap">
            <span class="asset-sym"></span>
            <span class="asset-src"></span>
          </div>
          <span class="asset-tier">T0</span>
        </div>
        <div class="asset-price-row">
          <div class="asset-price"></div>
          <canvas class="asset-spark"></canvas>
        </div>
        <div class="asset-chips"></div>
        <div class="asset-regime"></div>
        <div class="asset-reason"></div>
        <div class="asset-metrics">
          <div class="metric"><span class="metric-label">ADX</span><span class="metric-value mADX">–</span><div class="metric-bar bADX"></div></div>
          <div class="metric"><span class="metric-label">MFI</span><span class="metric-value mMFI">–</span><div class="metric-bar bMFI"></div></div>
          <div class="metric"><span class="metric-label">RSI</span><span class="metric-value mRSI">–</span><div class="metric-bar bRSI"></div></div>
          <div class="metric"><span class="metric-label">CONF</span><span class="metric-value mCONF">–</span><div class="metric-bar bCONF"></div></div>
        </div>
        <div class="asset-pos"></div>`;
      inner.appendChild(card);
    }
    fillCard(card, sym, state.perAsset[sym]);
  }
  for (const el of inner.querySelectorAll(".asset-card")) {
    if (!symbols.includes(el.dataset.sym)) {
      const r = el.querySelector(".asset-reason");
      if (r?._fancy) r._fancy.destroy();
      el.remove();
    }
  }
}

const _lastPrice = {};
function fillCard(card, sym, r) {
  if (!r) return;
  card.dataset.state = r.pos_state || "NONE";
  card.querySelector(".asset-sym").textContent = sym;
  card.querySelector(".asset-src").textContent = r.price_source || "–";

  const tierEl = card.querySelector(".asset-tier");
  const tier = Number(r.ai_tier || 0);
  tierEl.textContent = `T${tier}`;
  tierEl.dataset.tier = String(tier);

  const priceEl = card.querySelector(".asset-price");
  const newPrice = Number(r.price);
  const old = _lastPrice[sym];
  if (old != null && !Number.isNaN(newPrice) && old !== newPrice) {
    priceEl.classList.remove("tick-up", "tick-down");
    void priceEl.offsetWidth;
    priceEl.classList.add(newPrice > old ? "tick-up" : "tick-down");
    setTimeout(() => priceEl.classList.remove("tick-up", "tick-down"), 800);
  }
  _lastPrice[sym] = newPrice;
  priceEl.textContent = fmt.num(newPrice, 2);

  // sparkline
  drawSpark(card.querySelector(".asset-spark"), state.priceHistory[sym] || []);

  // chips
  const chips = [];
  const sig = r.signal || "NEUTRAL";
  if (sig.includes("LONG"))       chips.push(chip(`▲ ${sig}`, "long strong"));
  else if (sig.includes("SHORT")) chips.push(chip(`▼ ${sig}`, "short strong"));
  else if (sig.includes("BLOCKED")) chips.push(chip("✕ BLOCKED", "warn"));
  else if (sig.includes("EXIT") || sig.includes("TP") || sig.includes("SL")) chips.push(chip(sig, "warn"));
  else chips.push(chip("OBS", "neutral"));

  if (r.confidence > 0) {
    const pct = Math.round(r.confidence * 100);
    chips.push(chip(`${pct}%`, pct >= 80 ? "long" : pct >= 60 ? "info" : "neutral"));
  }
  if (r.crash_soar) {
    const cs = r.crash_soar.toString();
    chips.push(chip(cs.slice(0, 22), cs.startsWith("CRASH") ? "short strong" : "long strong"));
  }
  if (r.news_bias && r.news_bias !== "N/A") chips.push(chip(`news:${r.news_bias}`, r.news_bias.toLowerCase().includes("bull") ? "long" : r.news_bias.toLowerCase().includes("bear") ? "short" : "info"));
  if (r.social_bias && r.social_bias !== "N/A") chips.push(chip(`social:${r.social_bias}`, "neutral"));
  if (r.recently_released) chips.push(chip(`⚡ ${String(r.recently_released).slice(0, 30)}`, "warn"));
  card.querySelector(".asset-chips").innerHTML = chips.join("");

  // regime
  const regimeEl = card.querySelector(".asset-regime");
  regimeEl.textContent = (r.regime || "").slice(0, 140);

  // reason (pretext-powered FancyText canvas — live reveal on updates)
  const reasonEl = card.querySelector(".asset-reason");
  reasonEl.classList.remove("long-bias", "short-bias", "warn-bias");
  let accent = "#6aa6ff";
  if (sig.includes("LONG"))           { reasonEl.classList.add("long-bias");  accent = "#2fe39a"; }
  else if (sig.includes("SHORT"))     { reasonEl.classList.add("short-bias"); accent = "#ff5c72"; }
  else if (sig.includes("BLOCKED") || sig.includes("EXIT")) { reasonEl.classList.add("warn-bias"); accent = "#ffb547"; }

  if (!reasonEl._fancy) {
    reasonEl.innerHTML = "";
    const canvas = document.createElement("canvas");
    canvas.className = "reason-canvas";
    reasonEl.appendChild(canvas);
    reasonEl._fancy = new FancyText(canvas, {
      container: reasonEl,
      font: '12.5px "Inter", -apple-system, sans-serif',
      lineHeight: 19,
      color: "#eef2fb",
      accent,
      revealDuration: 650,
      revealPerChar: 180,
    });
  }
  reasonEl._fancy.setAccent(accent);
  const reason = r.reason || "Observing";
  const warn = r.regime_warnings ? `\n⚠ ${r.regime_warnings}` : "";
  reasonEl._fancy.setText(reason + warn);

  // metrics with bars
  setMetric(card, "ADX", r.adx, 50);
  setMetric(card, "MFI", r.mfi, 100);
  setMetric(card, "RSI", r.rsi, 100);
  const confPct = r.confidence ? Math.round(r.confidence * 100) : null;
  setMetric(card, "CONF", confPct, 100, "%");

  // position
  const posEl = card.querySelector(".asset-pos");
  const active = r.pos_state === "IN_LONG" || r.pos_state === "IN_SHORT";
  posEl.classList.toggle("flat", !active);
  if (active) {
    const rMult = Number(r.pos_current_r || 0);
    const thisPnl = Number(r.pos_this_pnl || 0);
    const cumPnl = Number(r.pos_realized_pnl || 0);
    const side = r.pos_state === "IN_LONG" ? "LONG" : "SHORT";
    posEl.innerHTML = `
      <div class="cell"><span class="k">${side}</span><span class="v">${fmt.num(r.pos_entry, 2)}</span></div>
      <div class="cell"><span class="k">R</span><span class="v" style="color:${rMult >= 0 ? "var(--long)" : "var(--short)"}">${fmt.r(rMult)}</span></div>
      <div class="cell"><span class="k">PnL</span><span class="v" style="color:${thisPnl >= 0 ? "var(--long)" : "var(--short)"}">${fmt.pnl(thisPnl)}</span></div>
      <div class="cell"><span class="k">cum</span><span class="v" style="color:${cumPnl >= 0 ? "var(--long)" : "var(--short)"}">${fmt.pnl(cumPnl)}</span></div>`;
  } else {
    const cumPnl = Number(r.pos_realized_pnl || 0);
    posEl.innerHTML = `
      <div class="cell"><span class="k">STATE</span><span class="v">FLAT</span></div>
      <div class="cell" style="grid-column: 2 / -1; align-items: flex-end; text-align:right"><span class="k">today cum</span><span class="v" style="color:${cumPnl >= 0 ? "var(--long)" : "var(--short)"}">${fmt.pnl(cumPnl)}</span></div>`;
  }
}

function setMetric(card, key, val, max, suffix = "") {
  const valEl = card.querySelector(`.m${key}`);
  const barEl = card.querySelector(`.b${key}`);
  if (val == null || Number.isNaN(Number(val))) { valEl.textContent = "–"; barEl.style.width = "0%"; return; }
  valEl.textContent = (key === "ADX" ? Math.round(val) : Math.round(val)) + suffix;
  // color tint
  valEl.classList.remove("long", "short", "warn");
  if (key === "RSI") {
    if (val > 70) valEl.classList.add("short");
    else if (val < 30) valEl.classList.add("long");
  } else if (key === "MFI") {
    if (val > 80) valEl.classList.add("short");
    else if (val < 20) valEl.classList.add("long");
  } else if (key === "ADX") {
    if (val > 25) valEl.classList.add("long");
    else if (val < 15) valEl.classList.add("warn");
  } else if (key === "CONF") {
    if (val >= 80) valEl.classList.add("long");
    else if (val < 50) valEl.classList.add("warn");
  }
  const pct = Math.max(0, Math.min(100, (val / max) * 100));
  barEl.style.width = pct + "%";
}

function chip(text, cls) { return `<span class="chip ${cls}">${escape(text)}</span>`; }

function drawSpark(cvs, points) {
  if (!cvs || points.length < 2) { if (cvs) { const c = cvs.getContext("2d"); c.clearRect(0,0,cvs.width,cvs.height); } return; }
  const dpr = window.devicePixelRatio || 1;
  const W = cvs.width = (cvs.clientWidth || 120) * dpr;
  const H = cvs.height = (cvs.clientHeight || 34) * dpr;
  const ctx = cvs.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  const prices = points.map(p => p.price);
  const min = Math.min(...prices), max = Math.max(...prices);
  const range = Math.max(max - min, (max || 1) * 0.0001);
  const x = i => (i / (points.length - 1)) * W;
  const y = v => H - ((v - min) / range) * (H - 4 * dpr) - 2 * dpr;

  const up = prices[prices.length - 1] >= prices[0];
  const color = up ? "#2fe39a" : "#ff5c72";

  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, up ? "rgba(47,227,154,0.28)" : "rgba(255,92,114,0.28)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(x(0), H);
  points.forEach((p, i) => ctx.lineTo(x(i), y(p.price)));
  ctx.lineTo(x(points.length - 1), H);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5 * dpr;
  ctx.beginPath();
  points.forEach((p, i) => { i ? ctx.lineTo(x(i), y(p.price)) : ctx.moveTo(x(i), y(p.price)); });
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x(points.length - 1), y(points[points.length - 1].price), 2.2 * dpr, 0, Math.PI * 2);
  ctx.fill();
}

// ── RENDER: strategy tab ───────────────────────────────────────
function renderCorrelation() {
  const body = document.getElementById("corrBody");
  if (!body) return;
  const g = state.globals || {};
  const prices = g.corr_prices || {};
  const matrix = g.corr_matrix || {};
  const updated = g.corr_updated_at;

  const fmtCorr = (v) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toFixed(2);
  const corrColor = (v) => {
    if (v === null || v === undefined || isNaN(v)) return "var(--text-faint)";
    const a = Math.min(1, Math.abs(v));
    return v >= 0
      ? `rgba(47, 227, 154, ${0.18 + a * 0.55})`   // 양상관 = 녹색
      : `rgba(255, 92, 114, ${0.18 + a * 0.55})`;  // 음상관 = 적색
  };

  // CORRELATES 가격 카드 (DXY / 10Y / VIX)
  const labels = [["DXY", "DXY"], ["10Y", "10Y(%)"], ["VIX", "VIX"]];
  const priceCards = labels.map(([k, lbl]) => {
    const p = prices[k];
    if (!p) {
      return `<div class="corr-price-card"><span class="k">${lbl}</span><span class="v">–</span><span class="chg">–</span></div>`;
    }
    const chg = Number(p.chg_pct || 0);
    const chgCls = chg > 0 ? "pos" : chg < 0 ? "neg" : "";
    return `<div class="corr-price-card">
      <span class="k">${lbl}</span>
      <span class="v">${escape(Number(p.value).toFixed(2))}</span>
      <span class="chg ${chgCls}">${chg > 0 ? "+" : ""}${chg.toFixed(2)}%</span>
    </div>`;
  }).join("");

  // 자산간 corr 매트릭스 — 그리드 형태
  const pairs = [
    ["MNQ-CL", "MNQ ↔ CL"],
    ["MNQ-GC", "MNQ ↔ GC"],
    ["CL-GC",  "CL ↔ GC"],
    ["MNQ-DXY", "MNQ ↔ DXY"],
    ["CL-DXY",  "CL ↔ DXY"],
    ["GC-DXY",  "GC ↔ DXY"],
    ["MNQ-VIX", "MNQ ↔ VIX"],
    ["GC-VIX",  "GC ↔ VIX"],
  ];
  const pairCells = pairs.map(([key, lbl]) => {
    const v = matrix[key];
    const color = corrColor(v);
    const num = fmtCorr(v);
    return `<div class="corr-pair" style="background:${color}">
      <span class="lbl">${escape(lbl)}</span>
      <span class="num">${num}</span>
    </div>`;
  }).join("");

  // 최근 갱신 시각
  let timeStr = "–";
  if (updated) {
    try {
      const dt = new Date(updated);
      const mins = Math.max(0, Math.floor((Date.now() - dt.getTime()) / 60000));
      timeStr = mins === 0 ? "방금" : `${mins}분 전`;
    } catch {}
  }

  body.innerHTML = `
    <div class="corr-section">
      <div class="corr-section-head">CORRELATES (last)</div>
      <div class="corr-prices">${priceCards}</div>
    </div>
    <div class="corr-section">
      <div class="corr-section-head">24h ROLLING CORRELATIONS · ${timeStr}</div>
      <div class="corr-grid">${pairCells}</div>
    </div>
    <div class="corr-hint">+1.00 완전 양상관 (같이 움직임) · -1.00 완전 음상관 (반대) · 0 무관</div>`;
}

function renderStrategy() {
  const body = document.getElementById("strategyBody");
  if (!body || body.hasAttribute("hidden")) return; // skip when not visible
  const g = state.globals || {};
  const s = g.self_stats || {};
  const kws = g.empirical_kws || [];

  // self-stats summary
  const total = s.total || 0;
  const wr = s.win_rate != null ? Math.round(s.win_rate * 100) : null;
  const avgW = s.avg_win ?? 0;
  const avgL = s.avg_loss ?? 0;
  const wrCls = wr == null ? "" : wr >= 50 ? "pos" : wr >= 35 ? "mid" : "neg";

  // by-setup P&L bars
  const setups = s.by_setup || {};
  const setupEntries = Object.entries(setups)
    .map(([name, v]) => ({ name, w: v.w || 0, l: v.l || 0, pnl: Number(v.pnl || 0) }))
    .filter(x => x.w + x.l > 0)
    .sort((a, b) => Math.abs(b.pnl) - Math.abs(a.pnl));
  const maxAbsPnl = Math.max(1, ...setupEntries.map(x => Math.abs(x.pnl)));
  const setupBars = setupEntries.map(x => {
    const pct = Math.min(100, Math.abs(x.pnl) / maxAbsPnl * 100);
    const side = x.pnl >= 0 ? "pos" : "neg";
    return `<div class="setup-row">
      <span class="setup-name">${escape(x.name)}</span>
      <span class="setup-wl">${x.w}W/${x.l}L</span>
      <div class="setup-bar-wrap">
        <div class="setup-bar ${side}" style="width:${pct}%"></div>
      </div>
      <span class="setup-pnl ${side}">${escape(fmt.pnl(x.pnl))}</span>
    </div>`;
  }).join("");

  // 24h heatmap (ET hour buckets)
  const byHour = s.by_hour || {};
  const hourCells = [];
  for (let h = 0; h < 24; h++) {
    const key = String(h).padStart(2, "0");
    const v = byHour[key] || { w: 0, l: 0 };
    const t = v.w + v.l;
    let cls = "empty", label = "–";
    if (t > 0) {
      const rate = v.w / t;
      label = `${v.w}/${t}`;
      cls = rate >= 0.6 ? "pos-strong"
          : rate >= 0.45 ? "pos"
          : rate >= 0.25 ? "neg"
          : "neg-strong";
    }
    hourCells.push(`<div class="hour-cell ${cls}" title="hour ${key}: ${v.w}W/${v.l}L">
      <span class="h">${key}</span><span class="v">${escape(label)}</span>
    </div>`);
  }

  // per-asset AI plan
  const perAsset = state.perAsset || {};
  const planRows = Object.keys(perAsset).sort().map(sym => {
    const r = perAsset[sym];
    const plan = r.ai_plan;
    const sig = r.signal || "";
    const posState = r.pos_state || "NONE";
    let stance = "OBS", stanceCls = "neutral";
    if (posState === "IN_LONG") { stance = "HOLDING LONG"; stanceCls = "long"; }
    else if (posState === "IN_SHORT") { stance = "HOLDING SHORT"; stanceCls = "short"; }
    else if (sig.includes("LONG")) { stance = "BIAS LONG"; stanceCls = "long"; }
    else if (sig.includes("SHORT")) { stance = "BIAS SHORT"; stanceCls = "short"; }
    else if (sig.includes("BLOCKED")) { stance = "BLOCKED"; stanceCls = "warn"; }

    const confPct = Math.round((r.confidence || 0) * 100);
    const tpR = plan?.tp_r ? `TP ${plan.tp_r}R` : "";
    const inval = plan?.invalidation ? `무효화: ${plan.invalidation}` : "";
    const reason = plan?.reason || r.reason || "";
    return `<div class="plan-row">
      <div class="plan-head">
        <span class="plan-sym">${escape(sym)}</span>
        <span class="plan-stance ${stanceCls}">${escape(stance)}</span>
        ${confPct ? `<span class="plan-conf">${confPct}%</span>` : ""}
        ${tpR ? `<span class="plan-tpr">${escape(tpR)}</span>` : ""}
      </div>
      ${reason ? `<div class="plan-reason">${escape(reason)}</div>` : ""}
      ${inval ? `<div class="plan-inval">${escape(inval)}</div>` : ""}
    </div>`;
  }).join("");

  // learned keywords from news_empirical
  const kwRows = kws.slice(0, 10).map(k => {
    const ewma = Number(k.ewma || 0);
    const hits = Number(k.hits || 0);
    const barPct = Math.min(100, ewma * 50); // 2% move = 100
    return `<div class="kw-row">
      <span class="kw-name">${escape(k.kw)}</span>
      <div class="kw-bar-wrap"><div class="kw-bar" style="width:${barPct}%"></div></div>
      <span class="kw-ewma">${ewma.toFixed(2)}%</span>
      <span class="kw-hits">${hits}×</span>
    </div>`;
  }).join("");

  body.innerHTML = `
    <div class="strat-section strat-summary">
      <div class="strat-kv"><span class="k">Trades</span><span class="v">${total}</span></div>
      <div class="strat-kv"><span class="k">Win Rate</span><span class="v ${wrCls}">${wr != null ? wr + "%" : "–"}</span></div>
      <div class="strat-kv"><span class="k">Avg W</span><span class="v pos">${escape(fmt.pnl(avgW))}</span></div>
      <div class="strat-kv"><span class="k">Avg L</span><span class="v neg">${escape(fmt.pnl(avgL))}</span></div>
    </div>

    <div class="strat-section">
      <div class="strat-label">AI Plan — current stance per asset</div>
      ${planRows || '<div class="strat-muted">AI 분석 아직 없음 (Tier 2 elevated_analysis 대기)</div>'}
    </div>

    <div class="strat-section">
      <div class="strat-label">Setup P&amp;L</div>
      ${setupBars || '<div class="strat-muted">setup 데이터 부족</div>'}
    </div>

    <div class="strat-section">
      <div class="strat-label">Hour-of-day win rate (ET)</div>
      <div class="hour-grid">${hourCells.join("")}</div>
    </div>

    <div class="strat-section">
      <div class="strat-label">Learned news keywords (EWMA 10-min realized move)</div>
      ${kwRows || '<div class="strat-muted">학습 데이터 누적 중 (10분 관찰창 필요)</div>'}
    </div>
  `;
}

// ── RENDER: narrative (pretext + canvas) ───────────────────────
let _narrativeFancy = null;
function renderNarrative() {
  const g = state.globals || {};
  const body = document.getElementById("narrativeBody");

  const plainParts = [];
  if (g.narrative) plainParts.push(g.narrative);

  const tagParts = [];
  if (g.attention) tagParts.push({ label: "주시", text: g.attention, cls: "warn" });
  if (g.topics) tagParts.push({ label: "토픽", text: g.topics });
  if (g.event_mode) tagParts.push({ label: "LIVE", text: g.event_mode, cls: "hot" });
  if (g.news_reaction_mode && g.news_reaction_mode !== "BALANCED" && g.news_reaction_mode !== "UNKNOWN")
    tagParts.push({ label: "반응", text: g.news_reaction_mode, cls: "warn" });

  const hasContent = plainParts.length > 0;
  const hasTags = tagParts.length > 0;

  if (!hasContent && !hasTags) {
    // empty state
    if (_narrativeFancy) { _narrativeFancy.destroy(); _narrativeFancy = null; }
    body.innerHTML = `
      <div class="empty-state">
        <span class="pulse-dot"></span>
        <span class="label">awaiting first scan</span>
        <span class="hint">엔진이 뉴스·거시·자산을 처음 분석하는 중입니다. 첫 루프 완료 시 나타납니다.</span>
      </div>`;
    document.getElementById("narrativeSub").textContent = g.mode_name || "";
    return;
  }

  // ensure structure
  if (!body.querySelector(".narrative-canvas-wrap")) {
    body.innerHTML = `
      <div class="narrative-tags" id="narrativeTags"></div>
      <div class="narrative-canvas-wrap"><canvas class="narrative-canvas" id="narrativeCanvas"></canvas></div>`;
    _narrativeFancy = null;
  }

  // tag chips
  document.getElementById("narrativeTags").innerHTML = tagParts.map(t =>
    `<span class="nr-tag ${t.cls || ''}"><span class="k">${escape(t.label)}</span>${escape(t.text)}</span>`
  ).join("");

  // fancy canvas text with obstacle-aware reflow
  if (!_narrativeFancy) {
    const canvas = document.getElementById("narrativeCanvas");
    _narrativeFancy = new FancyText(canvas, {
      container: canvas.parentElement,
      font: '13.5px "Inter", -apple-system, sans-serif',
      lineHeight: 22,
      color: "#eef2fb",
      accent: "#6aa6ff",
      revealDuration: 1400,
      revealPerChar: 280,
      fillHeight: true,        // fill panel, stable height
      mouseRadius: 40,
    });
    // Orb appears only when the user hovers the narrative panel; text
    // re-flows around the cursor live, back to full width on leave.
    _narrativeFancy.setMouseOnly(true);
  }
  _narrativeFancy.setText(hasContent ? plainParts.join("\n\n") : "");

  document.getElementById("narrativeSub").textContent = g.mode_name || "";
}

// ── RENDER: news ───────────────────────────────────────────────
function renderNews() {
  const list = document.getElementById("newsList");
  const raw = state.news || [];
  // 점수 내림차순 정렬 (backend 이미 정렬해서 보내지만 defensive).
  // 동점 시 breaking 우선, 그 다음 최신순.
  const news = [...raw].sort((a, b) => {
    const sb = (b.impact_score ?? 0) - (a.impact_score ?? 0);
    if (sb !== 0) return sb;
    if (!!b.is_breaking !== !!a.is_breaking) return b.is_breaking ? 1 : -1;
    return (a.minutes_ago ?? 9999) - (b.minutes_ago ?? 9999);
  });
  const brkCount = raw.filter(n => n.is_breaking).length;
  const hot = raw.filter(n => (n.impact_score ?? 0) >= 60).length;
  document.getElementById("newsSub").textContent =
    `${news.length} · ${brkCount} brk · ${hot} hot`;

  if (!news.length) {
    list.innerHTML = `<div class="empty-state">
      <span class="pulse-dot"></span>
      <span class="label">fetching headlines</span>
      <span class="hint">뉴스 피드를 처음 로딩 중입니다.</span>
    </div>`;
    return;
  }

  const scoreTier = (s) => {
    if (s >= 80) return "crit";
    if (s >= 60) return "high";
    if (s >= 40) return "mid";
    if (s >= 20) return "low";
    return "min";
  };

  list.innerHTML = news.slice(0, 60).map(h => {
    const s = (h.sentiment || "?").toString();
    const lower = s.toLowerCase();
    const cls = h.is_breaking ? "brk"
      : (s.startsWith("P") || s.startsWith("B") || lower === "positive" || lower === "bullish") ? "pos"
      : (s.startsWith("N") || lower === "negative" || lower === "bearish") ? "neg"
      : "";
    const chipText = h.is_breaking ? "!" : (s[0] || "·").toUpperCase();
    const rel = h.asset_relevance || {};
    const mnqR = Number(rel.MNQ || 0), clR = Number(rel.CL || 0);
    const assetChips = [];
    if (mnqR >= 3) assetChips.push(`<span class="asset-tag mnq" title="MNQ relevance ${mnqR}">MNQ</span>`);
    if (clR  >= 3) assetChips.push(`<span class="asset-tag cl"  title="CL relevance ${clR}">CL</span>`);
    const meta = [
      assetChips.join(""),
      h.source ? `<span class="src">${escape(h.source)}</span>` : "",
      h.category ? `<span class="cat">${escape(h.category)}</span>` : "",
    ].filter(Boolean).join(" · ");
    const sc = Number(h.impact_score || 0);
    const scBadge = sc >= 20
      ? `<span class="impact-score" data-tier="${scoreTier(sc)}" title="market-impact score">${Math.round(sc)}</span>`
      : "";
    return `<li class="news-item ${cls}" title="${escapeAttr(h.headline)}">
      <span class="sent ${cls}">${escape(chipText)}</span>
      <span class="body">
        <span class="headline">${escape(h.headline)}</span>
        ${meta ? `<span class="meta">${meta}</span>` : ""}
      </span>
      <span class="age-col">
        ${scBadge}
        <span class="age">${escape(fmt.ago(h.minutes_ago))}</span>
      </span>
    </li>`;
  }).join("");
}

// ── RENDER: trades ─────────────────────────────────────────────
function renderTrades() {
  const panel = document.querySelector(".trades");
  const list = document.getElementById("tradesList");
  const trades = [...(state.trades || [])];
  const reversed = trades.slice().reverse().slice(0, 80);

  const total = trades.length;
  const pnlSum = trades.reduce((a, t) => a + Number(t.pnl || 0), 0);
  const closed = trades.filter(t => Number(t.pnl || 0) !== 0);
  const wins = closed.filter(t => Number(t.pnl) > 0).length;
  const wr = closed.length ? ((wins / closed.length) * 100).toFixed(0) : "–";
  const avgR = closed.length
    ? (closed.reduce((a, t) => a + (Number(t.pnl) > 0 ? 1 : -1), 0) / closed.length).toFixed(2)
    : "–";

  document.getElementById("tradesSub").textContent = `${total}`;

  // summary bar (insert once)
  let sum = panel.querySelector(".trades-summary");
  if (!sum) {
    sum = document.createElement("div");
    sum.className = "trades-summary";
    panel.insertBefore(sum, list);
  }
  const pnlCls = pnlSum > 0 ? "pos" : pnlSum < 0 ? "neg" : "";
  sum.innerHTML = `
    <div class="seg"><span class="k">Total</span><span class="v">${total}</span></div>
    <div class="seg"><span class="k">Wins</span><span class="v">${wins}/${closed.length}</span></div>
    <div class="seg"><span class="k">WR</span><span class="v">${wr === "–" ? wr : wr + "%"}</span></div>
    <div class="seg"><span class="k">PnL</span><span class="v ${pnlCls}">${fmt.pnlLarge(pnlSum)}</span></div>`;

  list.innerHTML = reversed.map(t => {
    const act = (t.action || "").toString();
    const actCls = act.includes("LONG") ? "long" : act.includes("SHORT") ? "short"
      : act.includes("EXIT") || act.includes("SL") || act.includes("TP") ? "exit" : "";
    const rowCls = act.includes("LONG") ? "long" : act.includes("SHORT") ? "short"
      : act.includes("EXIT") || act.includes("SL") || act.includes("TP") ? "exit" : "";
    const pnl = Number(t.pnl || 0);
    const pnlCls = pnl > 0 ? "pos" : pnl < 0 ? "neg" : "";
    const reason = (t.reason || "").toString();
    const mmdd = fmt.mmdd(t.timestamp);
    const hhmm = fmt.hhmm(t.timestamp);
    return `<li class="trade-item ${rowCls}" data-sym="${escapeAttr(t.symbol || "")}" title="${escapeAttr(reason)}">
      <span class="t">
        <span class="date">${escape(mmdd)}</span>
        <span class="time">${escape(hhmm)}</span>
      </span>
      <span class="sym">${escape(t.symbol || "")}</span>
      <span class="act ${actCls}">${escape(act.slice(0, 8))}</span>
      <span class="reason">${escape(reason)}</span>
      <span class="pnl ${pnlCls}">${escape(fmt.pnl(pnl))}</span>
    </li>`;
  }).join("");
}

// ── RENDER: reversal panel (마이크로구조 스캘프, AI와 분리) ───
function renderReversal() {
  const subEl = document.getElementById("reversalSub");
  const posWrap = document.getElementById("revPositions");
  const tradesEl = document.getElementById("revTradesList");

  // Today PnL 별도 집계 (AI와 독립)
  const pnl = state.reversalPnlToday || { total: 0, trades: 0, wins: 0, losses: 0 };
  const wr = (pnl.wins + pnl.losses) > 0
    ? ((pnl.wins / (pnl.wins + pnl.losses)) * 100).toFixed(0) + "%"
    : "–";
  const totalCls = pnl.total > 0 ? "pos" : pnl.total < 0 ? "neg" : "";
  subEl.innerHTML = `
    <span class="rev-summary" style="display:inline-flex">
      <span class="seg"><span class="k">today</span><span class="v ${totalCls}">${fmt.pnlLarge(pnl.total)}</span></span>
      <span class="seg"><span class="k">trades</span><span class="v">${pnl.trades}</span></span>
      <span class="seg"><span class="k">W/L</span><span class="v">${pnl.wins}/${pnl.losses}</span></span>
      <span class="seg"><span class="k">WR</span><span class="v">${wr}</span></span>
    </span>`;

  // 활성 포지션 카드 (자산별) — ASSETS dict의 키를 동적으로 가져옴
  const known = (state.perAsset && Object.keys(state.perAsset).length)
    ? Object.keys(state.perAsset).sort()
    : ["MNQ", "CL", "GC"];
  posWrap.innerHTML = known.map(sym => {
    const p = state.reversalPerAsset[sym];
    if (!p) {
      return `<div class="rev-pos-card flat">
        <span class="sym">${sym}</span>
        <span class="side flat">flat</span>
        <span style="color:var(--text-dim); font-size:11px">no signal yet</span>
        <span></span>
      </div>`;
    }
    if (!p.active) {
      const cum = Number(p.cum_pnl || 0);
      const cumCls = cum > 0 ? "pos" : cum < 0 ? "neg" : "";
      return `<div class="rev-pos-card flat">
        <span class="sym">${sym}</span>
        <span class="side flat">flat</span>
        <span style="color:var(--text-dim); font-size:11px">last cum: <span class="${cumCls}" style="font-family:var(--mono)">${fmt.pnl(cum)}</span> · ${p.trades_today || 0} trades</span>
        <span></span>
      </div>`;
    }
    const sideCls = (p.side || "").toLowerCase();
    const r = Number(p.current_r || 0);
    const rCls = r > 0 ? "pos" : r < 0 ? "neg" : "";
    const rPct = (r * 100).toFixed(0);
    const armedBadge = p.be_armed ? `<span class="badge armed">BE armed</span>` : "";
    return `<div class="rev-pos-card">
      <span class="sym">${sym}</span>
      <span class="side ${sideCls}">${(p.side || "").toUpperCase()}</span>
      <span class="grid2">
        <span class="k">entry</span><span class="v">${Number(p.entry).toFixed(4)}</span>
        <span class="k">cur</span><span class="v">${Number(p.current_price).toFixed(4)}</span>
        <span class="k">TP</span><span class="v">${Number(p.tp).toFixed(4)}</span>
        <span class="k">SL</span><span class="v">${Number(p.sl_live).toFixed(4)}</span>
        <span class="k">R</span><span class="v ${rCls}">${rPct}%</span>
        <span class="k">MFE</span><span class="v">${Number(p.mfe).toFixed(3)}</span>
      </span>
      <span class="badges">${armedBadge}</span>
    </div>`;
  }).join("");

  // 최근 reversal trade (최신 위)
  const trades = (state.reversalTrades || []).slice().reverse().slice(0, 30);
  tradesEl.innerHTML = trades.map(t => {
    const act = String(t.action || "");
    let cls = "entry";
    if (act === "EXIT_REV_TP") cls = "exit-tp";
    else if (act === "EXIT_REV_SL") cls = "exit-sl";
    else if (act === "EXIT_REV_BE") cls = "exit-be";
    const p = Number(t.pnl || 0);
    const pCls = p > 0 ? "pos" : p < 0 ? "neg" : "";
    const hhmm = fmt.hhmm(t.timestamp);
    const reason = (t.reason || "").toString();
    return `<li class="rev-trade-item ${cls}" title="${escapeAttr(reason)}">
      <span class="t">${escape(hhmm)}</span>
      <span class="sym">${escape(t.symbol || "")}</span>
      <span class="act">${escape(act.replace("EXIT_REV_", "").replace("REV_", ""))}</span>
      <span class="reason">${escape(reason)}</span>
      <span class="pnl ${pCls}">${escape(p === 0 && act.startsWith("REV_") ? "—" : fmt.pnl(p))}</span>
    </li>`;
  }).join("") || `<li style="padding:8px 12px; color:var(--text-dim); font-size:11px">no reversal trades yet</li>`;
}

// ── RENDER: 정량 엣지(edge 페이퍼) + relval 신호 — reversal 패턴 미러 ───
function renderEdge() {
  const subEl = document.getElementById("edgeSub");
  const relvalEl = document.getElementById("edgeRelval");
  const posWrap = document.getElementById("edgePositions");
  const tradesEl = document.getElementById("edgeTradesList");
  if (!subEl || !posWrap || !tradesEl) return;

  const pnl = state.edgePnlToday || { total: 0, trades: 0, wins: 0, losses: 0 };
  const wr = (pnl.wins + pnl.losses) > 0
    ? ((pnl.wins / (pnl.wins + pnl.losses)) * 100).toFixed(0) + "%" : "–";
  const totalCls = pnl.total > 0 ? "pos" : pnl.total < 0 ? "neg" : "";
  subEl.innerHTML = `
    <span class="rev-summary" style="display:inline-flex">
      <span class="seg"><span class="k">paper today</span><span class="v ${totalCls}">${fmt.pnlLarge(pnl.total)}</span></span>
      <span class="seg"><span class="k">trades</span><span class="v">${pnl.trades}</span></span>
      <span class="seg"><span class="k">W/L</span><span class="v">${pnl.wins}/${pnl.losses}</span></span>
      <span class="seg"><span class="k">WR</span><span class="v">${wr}</span></span>
    </span>`;

  // relval 신호 스트립 (거래 없음 · 신호만)
  if (relvalEl) {
    const sigs = Object.values(state.relvalSignals || {});
    if (!sigs.length) {
      relvalEl.innerHTML = `<span style="color:var(--text-faint)">relval: 신호 수집 중 (xasset 누적 필요)</span>`;
    } else {
      relvalEl.innerHTML = sigs.map(s => {
        const z = Number(s.z || 0);
        const zCls = z > 0 ? "pos" : z < 0 ? "neg" : "";
        const brk = s.break_flag ? `<span class="brk">BREAK</span>` : "";
        const dir = s.break_flag ? "—" : (s.direction || "FLAT");
        return `<span class="rv"><span class="pair">${escape(s.pair || s.symbol || "")}</span>` +
          `<span class="z ${zCls}">z=${z.toFixed(2)}</span>` +
          `<span>${escape(dir)}</span>` +
          (s.half_life != null ? `<span>hl=${escape(String(s.half_life))}</span>` : "") +
          `${brk}</span>`;
      }).join("");
    }
  }

  const known = (state.perAsset && Object.keys(state.perAsset).length)
    ? Object.keys(state.perAsset).sort() : ["MNQ", "CL", "GC"];
  posWrap.innerHTML = known.map(sym => {
    const p = state.edgePerAsset[sym];
    if (!p || !p.active) {
      const cum = Number((p && p.cum_pnl) || 0);
      const cumCls = cum > 0 ? "pos" : cum < 0 ? "neg" : "";
      const sub = p ? `last cum: <span class="${cumCls}" style="font-family:var(--mono)">${fmt.pnl(cum)}</span> · ${p.trades_today || 0} trades`
                    : "no paper signal yet";
      return `<div class="rev-pos-card flat"><span class="sym">${sym}</span>` +
        `<span class="side flat">flat</span>` +
        `<span style="color:var(--text-dim); font-size:11px">${sub}</span><span></span></div>`;
    }
    const sideCls = (p.side || "").toLowerCase();
    const r = Number(p.current_r || 0);
    const rCls = r > 0 ? "pos" : r < 0 ? "neg" : "";
    return `<div class="rev-pos-card">
      <span class="sym">${sym}</span>
      <span class="side ${sideCls}">${(p.side || "").toUpperCase()}</span>
      <span class="grid2">
        <span class="k">entry</span><span class="v">${Number(p.entry).toFixed(4)}</span>
        <span class="k">cur</span><span class="v">${Number(p.current_price).toFixed(4)}</span>
        <span class="k">TP</span><span class="v">${Number(p.tp).toFixed(4)}</span>
        <span class="k">SL</span><span class="v">${Number(p.sl_live).toFixed(4)}</span>
        <span class="k">R</span><span class="v ${rCls}">${(r * 100).toFixed(0)}%</span>
      </span>
      <span class="badges"></span>
    </div>`;
  }).join("");

  const trades = (state.edgeTrades || []).slice().reverse().slice(0, 30);
  tradesEl.innerHTML = trades.map(t => {
    const act = String(t.action || "");
    let cls = "entry";
    if (act === "EXIT_EDGE_TP") cls = "exit-tp";
    else if (act === "EXIT_EDGE_SL") cls = "exit-sl";
    else if (act === "EXIT_EDGE_TIME") cls = "exit-be";
    const p = Number(t.pnl || 0);
    const pCls = p > 0 ? "pos" : p < 0 ? "neg" : "";
    const reason = (t.reason || "").toString();
    return `<li class="rev-trade-item ${cls}" title="${escapeAttr(reason)}">
      <span class="t">${escape(fmt.hhmm(t.timestamp))}</span>
      <span class="sym">${escape(t.symbol || "")}</span>
      <span class="act">${escape(act.replace("EXIT_EDGE_", "").replace("EDGE_", ""))}</span>
      <span class="reason">${escape(reason)}</span>
      <span class="pnl ${pCls}">${escape(p === 0 && act.startsWith("EDGE_") ? "—" : fmt.pnl(p))}</span>
    </li>`;
  }).join("") || `<li style="padding:8px 12px; color:var(--text-dim); font-size:11px">no paper trades yet</li>`;
}

// ── RENDER: log stream (simple, newest first) ──────────────────
function renderLogs() {
  const rowsEl = document.getElementById("logRows");
  const filter = state.logFilter.toLowerCase().trim();
  let logs = state.logs.filter(l => state.logLevels[l.level] !== false);
  if (filter) {
    logs = logs.filter(l =>
      l.message.toLowerCase().includes(filter)
      || (l.logger || "").toLowerCase().includes(filter));
  }
  document.getElementById("logCount").textContent = `${logs.length}/${state.logs.length}`;

  // newest at TOP, cap DOM
  const display = logs.slice(-MAX_LOG_DOM).reverse();
  const frag = document.createDocumentFragment();
  for (const l of display) {
    const row = document.createElement("div");
    row.className = "log-row" + (l._fresh ? " new" : "");
    row.dataset.level = l.level || "info";
    const logger = (l.logger || "").slice(0, 14);
    row.innerHTML = `
      <span class="t">${escape(fmt.timeFromTs(l.ts))}</span>
      <span class="lg" title="${escapeAttr(l.logger)}">${escape(logger)}</span>
      <span class="m">${escape(l.message)}</span>`;
    frag.appendChild(row);
    l._fresh = false;
  }
  rowsEl.replaceChildren(frag);
}

// ── RENDER: countdown ──────────────────────────────────────────
let _countdownRAF = null;
function renderCountdown() {
  cancelAnimationFrame(_countdownRAF);
  const loop = () => {
    const g = state.globals;
    const bar = document.getElementById("countdownFill");
    const value = document.getElementById("countdownValue");
    if (g?.next_scan_ts && g?.scan_interval) {
      const now = Date.now() / 1000;
      const remaining = g.next_scan_ts - now;
      if (remaining <= 0) {
        // next_scan time passed — engine is mid-loop running analysis
        bar.style.width = "100%";
        value.textContent = "scanning…";
        bar.classList.add("scanning");
      } else {
        const pct = 100 * (1 - remaining / g.scan_interval);
        bar.style.width = Math.max(0, Math.min(100, pct)) + "%";
        value.textContent = Math.round(remaining) + "s";
        bar.classList.remove("scanning");
      }
    } else {
      bar.style.width = "0%";
      value.textContent = "booting…";
      bar.classList.remove("scanning");
    }
    _countdownRAF = requestAnimationFrame(loop);
  };
  loop();
}

// ── clock ──────────────────────────────────────────────────────
function startClock() {
  const el = document.getElementById("clock");
  const sub = document.getElementById("clockSub");
  const center = document.getElementById("footerCenter");
  const host = document.getElementById("footerHost");
  host.textContent = location.host;
  const TZ_ET = "America/New_York";
  setInterval(() => {
    const d = new Date();
    el.textContent = d.toTimeString().slice(0, 8);
    try {
      const etTime = d.toLocaleTimeString("en-US", { timeZone: TZ_ET, hour12: false });
      sub.textContent = `ET ${etTime.slice(0, 5)}`;
    } catch {
      sub.textContent = "";
    }
    const iso = d.toISOString().slice(0, 10);
    center.textContent = `${iso} · uptime ${uptime()}`;
  }, 1000);
}
function uptime() {
  if (!state.startedAt) return "–";
  const s = Math.floor((Date.now() / 1000) - state.startedAt);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return `${h}h${String(m).padStart(2, "0")}m`;
}

// ── top-level render ───────────────────────────────────────────
function renderAll() {
  renderTop();
  renderCards();
  renderNarrative();
  renderStrategy();
  renderCorrelation();
  renderNews();
  renderTrades();
  renderReversal();
  renderEdge();
  renderLogs();
}
let _lightTimer = null;
function renderLight() {
  if (_lightTimer) return;
  _lightTimer = requestAnimationFrame(() => {
    _lightTimer = null;
    renderTop();
    renderCards();
    renderNarrative();
    renderStrategy();
    renderCorrelation();
    renderNews();
    renderTrades();
    renderReversal();
  renderEdge();
    renderLogs();
  });
}

// ── input wiring ──────────────────────────────────────────────
function wireInputs() {
  // Narrative ↔ Strategy tab toggle
  const tabs = document.getElementById("narrativeTabs");
  if (tabs) {
    tabs.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-tab]");
      if (!btn) return;
      const tab = btn.dataset.tab;
      tabs.querySelectorAll(".tab-btn").forEach(b =>
        b.classList.toggle("on", b.dataset.tab === tab));
      document.getElementById("narrativePanel").dataset.tab = tab;
      const nb = document.getElementById("narrativeBody");
      const sb = document.getElementById("strategyBody");
      const cb = document.getElementById("corrBody");
      if (tab === "strategy") {
        nb.setAttribute("hidden", "");
        sb.removeAttribute("hidden");
        if (cb) cb.setAttribute("hidden", "");
        renderStrategy();
      } else if (tab === "corr") {
        nb.setAttribute("hidden", "");
        sb.setAttribute("hidden", "");
        if (cb) cb.removeAttribute("hidden");
        renderCorrelation();
      } else {
        sb.setAttribute("hidden", "");
        if (cb) cb.setAttribute("hidden", "");
        nb.removeAttribute("hidden");
        // Force FancyText to re-layout after its container was display:none.
        if (_narrativeFancy) {
          requestAnimationFrame(() => {
            try {
              _narrativeFancy._layout();
              _narrativeFancy._render(performance.now());
              _narrativeFancy._run();
            } catch {}
          });
        }
      }
    });
  }

  const filter = document.getElementById("logFilter");
  filter.addEventListener("input", (e) => { state.logFilter = e.target.value || ""; renderLogs(); });

  const pause = document.getElementById("logPause");
  pause.addEventListener("change", (e) => { state.logsPaused = e.target.checked; });

  // level toggles
  const levels = document.getElementById("logLevels");
  levels.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-lvl]");
    if (!btn) return;
    const lvl = btn.dataset.lvl;
    const isOn = btn.classList.toggle("on");
    state.logLevels[lvl] = isOn;
    if (lvl === "error") state.logLevels.critical = isOn;
    renderLogs();
  });

  // card hover → highlight matching trades
  document.getElementById("assetCards").addEventListener("mouseover", (e) => {
    const card = e.target.closest(".asset-card");
    if (!card) return;
    const sym = card.dataset.sym;
    for (const item of document.querySelectorAll(".trade-item")) {
      item.style.opacity = item.dataset.sym === sym ? "1" : "0.3";
    }
  });
  document.getElementById("assetCards").addEventListener("mouseleave", () => {
    for (const item of document.querySelectorAll(".trade-item")) item.style.opacity = "";
  });

  // trade hover → highlight matching card
  document.getElementById("tradesList").addEventListener("mouseover", (e) => {
    const row = e.target.closest(".trade-item");
    if (!row) return;
    const sym = row.dataset.sym;
    for (const c of document.querySelectorAll(".asset-card")) {
      c.style.opacity = c.dataset.sym === sym ? "1" : "0.35";
    }
  });
  document.getElementById("tradesList").addEventListener("mouseleave", () => {
    for (const c of document.querySelectorAll(".asset-card")) c.style.opacity = "";
  });

  window.addEventListener("resize", () => { renderAll(); });
}

// ── bootstrap ─────────────────────────────────────────────────
wireInputs();
startClock();
renderCountdown();
renderAll();
connect();
