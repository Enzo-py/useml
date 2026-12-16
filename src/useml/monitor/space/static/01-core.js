"use strict";
// ── preferences, kept in this browser only ──────────────────────────────────
const prefs = {
  get(key, fallback) {
    try { const raw = localStorage.getItem(`useml.${key}`); return raw === null ? fallback : JSON.parse(raw); }
    catch (error) { return fallback; }
  },
  set(key, value) { try { localStorage.setItem(`useml.${key}`, JSON.stringify(value)); } catch (error) { /* private mode */ } },
};
let names = prefs.get("names", {});              // alias -> name shown in this browser
let pins = new Set(prefs.get("pins", []));       // "alias::experience"
let following = prefs.get("live", prefs.get("interval", 10) !== 0);   // follow changes as they come
let filter = prefs.get("filter", "all");
let query = "";
let state = null, lastOk = 0, lastError = null, busy = false, rev = 0;
let details = {};                                // "alias::name" -> heavy experience
let setups = {};                                 // alias -> setup
let route = null, activeTab = "overview", renaming = null, shownSetup = null;

const $ = (id) => document.getElementById(id);
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
function svgIcon(path, extra = "") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.innerHTML = `<path d="${path}" fill="${extra || "none"}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
  return svg;
}
const STAR = "M12 3.5l2.6 5.3 5.9.9-4.25 4.1 1 5.8L12 16.9l-5.25 2.7 1-5.8L3.5 9.7l5.9-.9z";
const PEN = "M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4";

// ── formatting ──────────────────────────────────────────────────────────────
function ago(seconds) {
  if (seconds === null || seconds === undefined || isNaN(seconds)) return "—";
  seconds = Math.max(0, seconds);
  if (seconds < 5) return "just now";
  if (seconds < 90) return `${Math.round(seconds)} s ago`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 172800) return `${(seconds / 3600).toFixed(1)} h ago`;
  return `${Math.round(seconds / 86400)} d ago`;
}
function duration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}
function bytes(value) {
  if (value === null || value === undefined) return "?";
  const units = ["B", "KB", "MB", "GB", "TB"]; let i = 0;
  while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
  return `${value.toFixed(i ? 1 : 0)} ${units[i]}`;
}
function number(value) {
  if (typeof value !== "number" || !isFinite(value)) return String(value);
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-3 || size >= 1e6)) return value.toExponential(2);
  if (size >= 1000) return Math.round(value).toLocaleString();
  return String(parseFloat(value.toPrecision(4)));
}
function meter(fraction, color, thick) {
  const fill = el("i"); fill.style.width = `${Math.max(0, Math.min(1, fraction || 0)) * 100}%`;
  const node = el("div", {class: `meter${thick ? " thick" : ""}`}, fill);
  if (color) node.style.setProperty("--c", color);
  return node;
}
function load(fraction) { return fraction > .9 ? "var(--bad)" : fraction > .75 ? "var(--warn)" : "var(--accent)"; }

const LABELS = {running: "Running", done: "Done", failed: "Failed", died: "Died", stopped: "Stopped",
                new: "Waiting", silent: "No signal"};
function pill(status) { return el("span", {class: `pill st-${status}`}, LABELS[status] || status); }

// ── the model ───────────────────────────────────────────────────────────────
const SILENT_AFTER = 180;
function machineName(machine) {
  const info = machine.snapshot.machine || {};
  return names[machine.alias] || info.label || machine.alias;
}
function statusOf(experience, machine) {
  // A running experience on a machine that stopped talking is "silent", not "running".
  if (experience.status === "running" && machine.polled_age > SILENT_AFTER) return "silent";
  return experience.status || "new";
}
const PROBLEM = new Set(["failed", "died", "silent"]);
function items() {
  const out = [];
  for (const machine of state?.machines || []) {
    for (const experience of machine.snapshot.experiences || []) {
      const key = `${machine.alias}::${experience.name}`;
      out.push({key, machine, experience, status: statusOf(experience, machine),
                updated: experience.updated ? state.now - experience.updated : null});
    }
  }
  return out;
}
const RANK = {running: 0, silent: 1, failed: 2, died: 2, new: 3, stopped: 4, done: 5};
function byActivity(a, b) {
  return (RANK[a.status] ?? 9) - (RANK[b.status] ?? 9) || (a.updated ?? 1e12) - (b.updated ?? 1e12);
}
function latestMetrics(experience) {
  // The current step's curves, else the last step that has some.
  const metrics = experience.metrics || {};
  const steps = Object.keys(metrics);
  if (!steps.length) return null;
  const step = steps.includes(experience.current_step) ? experience.current_step : steps[steps.length - 1];
  const points = metrics[step];
  const keys = [...new Set(points.flatMap((p) => Object.keys(p)).filter((k) => k !== "step"))];
  return {step, points, keys};
}

// ── talking to the dashboard ────────────────────────────────────────────────
// Opened in the huggingface.co frame, a private Space gets a signed key in its address
// (`__sign`); the Space also keeps it in a cookie, but a browser that blocks third-party
// cookies drops it, and every request would then be refused. The key goes with each request.
const SIGN = new URLSearchParams(location.search).get("__sign");
function signed(path) {
  return SIGN ? `${path}${path.includes("?") ? "&" : "?"}__sign=${encodeURIComponent(SIGN)}` : path;
}
// Feedback for a click that waits for data: a bar under the header and a busy cursor while
// the answer is on its way (requests made right after a click or a key only, not the
// refreshes in the background).
let waiting = 0, waitTimer = null;
async function call(path, options = {}) {
  const asked = Date.now() - pressedAt < 1500;
  if (asked && ++waiting === 1) waitTimer = setTimeout(() => document.body.classList.add("waiting"), 150);
  try {
    const response = await fetch(signed(path), {credentials: "same-origin", cache: "no-store", ...options});
    if (!response.ok) throw new Error(`${response.status} ${response.statusText || ""}`.trim());
    return await response.json();
  } finally {
    if (asked && --waiting === 0) { clearTimeout(waitTimer); document.body.classList.remove("waiting"); }
  }
}
function post(path, body) {
  return call(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
}
// LIVE: the page asks "what changed after rev N?" (`api/watch`); the dashboard answers as
// soon as a machine sends something, with only the machines that changed. While the page
// asks, the machines' agents run at live pace (a change on disk is here in a second or
// two); when it stops (tab hidden, paused), they slow down to a sign of life a minute.
function merge(answer) {
  const known = new Map((state?.machines || []).map((m) => [m.alias, m.snapshot]));
  const machines = answer.machines.map((m) => (m.snapshot ? m : {...m, snapshot: known.get(m.alias)}));
  state = {...answer, machines: machines.filter((m) => m.snapshot)};
  // A machine the page never received whole (it missed an answer): ask for all again.
  rev = machines.every((m) => m.snapshot) ? answer.rev : 0;
}
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
let watching = null;                              // the AbortController of the loop running
async function follow() {
  if (watching || !following || document.hidden) return;
  const control = watching = new AbortController();
  let backoff = 1000;
  while (following && !document.hidden && !control.signal.aborted) {
    const asked = Date.now();
    try {
      const answer = await call(`api/watch?light=1&since=${rev}`, {signal: control.signal});
      const changed = answer.rev !== rev || answer.since === 0;
      merge(answer);
      lastOk = Date.now(); lastError = null; backoff = 1000;
      if (changed) redrawSoon(); else renderLive();
      // A dashboard that answers at once with nothing new (useml monitor view): pace it.
      if (!changed && Date.now() - asked < 1000) await sleep(1500);
    } catch (error) {
      if (control.signal.aborted) break;
      lastError = error.message; renderLive();
      await sleep(backoff); backoff = Math.min(backoff * 2, 30000);
    }
  }
  if (watching === control) watching = null;
  renderLive();
}
function stopFollowing() {
  if (watching) { watching.abort(); watching = null; }
}
// Changes can come every second: the page is redrawn at most twice a second, and never
// under a pressed button (see `quiet`).
let redrawTimer = null, lastRedraw = 0;
function redrawSoon() {
  if (redrawTimer) return;
  redrawTimer = setTimeout(() => {
    redrawTimer = null; lastRedraw = Date.now();
    if (quiet()) redrawAfterRefresh(false); else redrawLater = true;
  }, Math.max(0, 500 - (Date.now() - lastRedraw)));
}
// Refresh (button, R): every machine sends everything now, heavy parts included.
async function tick(full) {
  if (busy) return;
  busy = true; renderLive(); $("refresh").disabled = full;
  try {
    const answer = await post("api/refresh?light=1", {full});
    merge(answer);
    lastOk = Date.now(); lastError = null;
    if (full) { details = {}; setups = {}; }
    if (full || quiet()) redrawAfterRefresh(full); else redrawLater = true;
  } catch (error) { lastError = error.message; }
  busy = false; $("refresh").disabled = false; renderLive();
}
function redrawAfterRefresh(full) {
  render();
  if (route) loadRoute(full);
  if (view.kind !== "live" && (full || Date.now() - projectsLoaded > 60000)) loadProjectsView();
  else if (view.kind !== "live" && !document.activeElement?.closest?.("#projectsView select, #projectsView input")) renderProjectsView();
}
// A click is lost when the page is redrawn between the press and the release: the element
// pressed is gone. The redraw of a refresh waits while a button is down, and a moment after.
let pressing = false, pressedAt = 0, redrawLater = false;
const quiet = () => !pressing && Date.now() - pressedAt > 600;
addEventListener("pointerdown", () => { pressing = true; pressedAt = Date.now(); }, true);
addEventListener("keydown", () => { pressedAt = Date.now(); }, true);
addEventListener("pointerup", () => {
  pressing = false; pressedAt = Date.now();
  setTimeout(() => { if (redrawLater && quiet()) { redrawLater = false; redrawAfterRefresh(false); } }, 700);
}, true);
addEventListener("pointercancel", () => { pressing = false; }, true);
async function start() {
  try { merge(await call("api/state?light=1")); lastOk = Date.now(); render(); }
  catch (error) { lastError = error.message; renderLive(); }
  readRoute();
  follow();
}

// ── the live indicator and the title ────────────────────────────────────────
function renderLive() {
  const live = $("live");
  live.className = "live";
  const since = lastOk ? ago((Date.now() - lastOk) / 1000) : "never";
  let text;
  if (lastError) { live.classList.add("err"); text = `offline (${lastError}) · retrying · updated ${since}`; }
  else if (busy) { live.classList.add("busy"); text = "updating…"; }
  else if (!following) { text = `paused · updated ${since}`; }
  else if (document.hidden) { text = "paused (tab hidden)"; }
  else { live.classList.add("on"); text = `live · updated ${since}`; }
  $("liveText").textContent = text;
}
setInterval(renderLive, 1000);

