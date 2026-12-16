"use strict";
// ── rendering ───────────────────────────────────────────────────────────────
function render() {
  if (!state) return;
  const all = items();
  const running = all.filter((i) => i.status === "running").length;
  const problems = all.filter((i) => PROBLEM.has(i.status) && (i.updated === null || i.updated < 86400)).length;
  document.title = `${running ? `▶ ${running} · ` : ""}${problems ? `⚠ ${problems} · ` : ""}useml monitor`;
  renderSummary(all);
  renderNow(all);
  if (renaming === null) renderMachines(all);                    // never under the user's typing
  renderTable(all);
}

function renderSummary(all) {
  const machines = state.machines || [];
  const online = machines.filter((m) => m.polled_age <= SILENT_AFTER).length;
  const count = (test) => all.filter(test).length;
  const stat = (value, label, status, target) => el("button", {class: "card stat", onclick: () => {
      setFilter(target); $("allSection").scrollIntoView({behavior: "smooth", block: "start"}); }},
    el("b", {}, value), el("span", {}, status ? el("span", {class: `dot`, style: {background: `var(--${status})`}}) : null, label));
  $("summary").replaceChildren(
    stat(count((i) => i.status === "running"), "running", "run", "running"),
    stat(count((i) => PROBLEM.has(i.status)), "need attention", "bad", "problems"),
    stat(count((i) => i.status === "done"), "done", "ok", "done"),
    stat(`${online}/${machines.length}`, "machines online", null, "all"));
}

function sparkline(points, key) {
  const values = points.map((p) => p[key]).filter((v) => typeof v === "number" && isFinite(v));
  if (values.length < 2) return null;
  const min = Math.min(...values), max = Math.max(...values), w = 72, h = 24;
  const path = values.map((v, i) => `${i ? "L" : "M"}${(i / (values.length - 1) * (w - 2) + 1).toFixed(1)},${(h - 2 - (max === min ? .5 : (v - min) / (max - min)) * (h - 4)).toFixed(1)}`).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML = `<path d="${path}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>`;
  return svg;
}
function lastValue(points, key) {
  for (let i = points.length - 1; i >= 0; i--) if (typeof points[i][key] === "number") return points[i][key];
  return null;
}
// When a running experience should end, as the agent estimated it (the speed of its
// progress bar, and the time its next steps took before). "≥" when a step to come never ran.
function timeLeft(experience, status) {
  const ends = experience.ends;
  if (status !== "running" || !ends || !state || typeof ends.at !== "number") return null;
  const left = ends.at - state.now;
  const at = new Date(ends.at * 1000);
  const sameDay = at.toDateString() === new Date().toDateString();
  const clock = at.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
  const when = sameDay ? clock : `${at.toLocaleDateString([], {weekday: "short"})} ${clock}`;
  const bar = experience.progress, fraction = Array.isArray(bar) && bar[1] ? bar[0] / bar[1] : null;
  if (left < 60 && fraction !== null && fraction < 0.9) return null;      // the bar disagrees: say nothing
  if (left < 60) return {short: "ending", long: "should end any moment", title: `estimated end ${when}`};
  const span = left < 5400 ? `${Math.round(left / 60)} min` : left < 172800 ? `${(left / 3600).toFixed(1)} h` : `${(left / 86400).toFixed(1)} d`;
  const more = ends.sure === false ? "≥ " : "~";
  return {short: `${more}${span} left`, long: `${more}${span} left · ends ${ends.sure === false ? "after" : "around"} ${when}`,
          title: "Estimated from the speed of the progress bar" + (ends.sure === false ? "; a step to come never ran: it will take longer" : " and the time the next steps took before")};
}
function progressBlock(experience, status) {
  const progress = experience.progress;
  const eta = timeLeft(experience, status);
  const etaLine = eta ? el("div", {class: "small muted", style: {marginTop: "5px"}, title: eta.title}, eta.long) : null;
  const color = `var(--${status === "running" ? "run" : PROBLEM.has(status) ? "bad" : status === "done" ? "ok" : "idle"})`;
  if (Array.isArray(progress) && progress[1] && status === "running") {
    const [i, n, label] = progress;
    return el("div", {},
      el("div", {class: "progress-line"}, el("span", {class: "ellipsis"}, el("b", {}, experience.current_step || "step"), label ? ` · ${label}` : ""),
         el("span", {class: "muted"}, `${number(i)} / ${number(n)} · ${Math.floor(i / n * 100)}%`)),
      meter(i / n, color, true), etaLine);
  }
  const total = experience.total || 0, done = experience.done || 0;
  return el("div", {},
    el("div", {class: "progress-line"}, el("span", {class: "ellipsis"}, experience.current_step && status === "running" ? el("b", {}, experience.current_step) : "steps"),
       el("span", {class: "muted"}, `${done} / ${total} steps`)),
    meter(total ? done / total : 0, color, true), etaLine);
}
function pinButton(key) {
  const pinned = pins.has(key);
  const button = el("button", {class: `icon-btn${pinned ? " pinned" : ""}`, title: pinned ? "Unpin" : "Pin to “In progress”",
    "aria-label": pinned ? "Unpin" : "Pin", onclick: (event) => {
      event.stopPropagation();
      pins.has(key) ? pins.delete(key) : pins.add(key);
      prefs.set("pins", [...pins]); render();
    }}, svgIcon(STAR, pinned ? "currentColor" : ""));
  return button;
}
function focusCard(item) {
  const {machine, experience, status, key} = item;
  const card = el("article", {class: `card focus st-${status}`, tabindex: "0",
    onclick: () => openExperience(item), onkeydown: (e) => { if (e.key === "Enter") openExperience(item); }},
    el("div", {class: "head"}, el("div", {class: "name ellipsis", title: experience.name}, experience.name), pill(status), pinButton(key)),
    el("div", {class: "where"}, el("span", {}, machineName(machine)), el("span", {class: "faint"}, "·"),
       el("span", {}, item.updated === null ? "" : `updated ${ago(item.updated)}`)),
    progressBlock(experience, status));
  const metrics = latestMetrics(experience);
  if (metrics && metrics.keys.length) {
    card.append(el("div", {class: "metrics-row"}, metrics.keys.slice(0, 3).map((k) =>
      el("div", {class: "metric"}, el("span", {class: "k"}, k), el("span", {class: "v"}, number(lastValue(metrics.points, k))), sparkline(metrics.points, k)))));
  }
  if (experience.error && (experience.error.meaning || experience.error.message)) {
    const last = (experience.error.message || "").trim().split("\n").pop();
    card.append(el("div", {class: "why ellipsis", title: last}, experience.error.meaning || last));
  } else if (status === "silent") {
    card.append(el("div", {class: "why", style: {color: "var(--warn)"}}, `The machine has not answered for ${ago(machine.polled_age).replace(" ago", "")}.`));
  }
  const log = (experience.log || []).filter((line) => line.trim());
  if (log.length && status === "running") card.append(el("div", {class: "logline ellipsis", title: log[log.length - 1]}, log[log.length - 1]));
  return card;
}
function renderNow(all) {
  const shown = all.filter((i) => i.status === "running" || pins.has(i.key) ||
                                  (PROBLEM.has(i.status) && (i.updated === null || i.updated < 86400))).sort(byActivity);
  $("nowCount").textContent = shown.length ? String(shown.length) : "";
  const grid = $("now");
  if (!shown.length) {
    grid.replaceChildren(el("div", {class: "card empty-now"},
      (state.machines || []).length ? "Nothing is running right now. Pin an experience (☆) to keep it here."
                                     : "No machine yet."));
    return;
  }
  grid.replaceChildren(...shown.map(focusCard));
}

function machineCard(machine, all) {
  const info = machine.snapshot.machine || {};
  const silent = machine.polled_age > SILENT_AFTER;
  const name = machineName(machine);
  const runningHere = all.filter((i) => i.machine === machine && i.status === "running").length;
  const card = el("article", {class: `card machine${silent ? " silent" : ""}`});
  const title = renaming === machine.alias
    ? el("input", {class: "rename", value: name, "aria-label": "Machine name",
        onkeydown: (e) => { if (e.key === "Enter") e.target.blur(); if (e.key === "Escape") { renaming = null; render(); } },
        onblur: (e) => finishRename(machine, e.target.value)})
    : el("div", {class: "title ellipsis", title: name}, name);
  card.append(el("div", {class: "head"},
    el("span", {class: "dot", style: {background: silent ? "var(--warn)" : "var(--ok)"}}), title,
    renaming === machine.alias ? null : el("button", {class: "icon-btn", title: "Rename", "aria-label": "Rename",
      onclick: () => { renaming = machine.alias; renderMachines(items()); const input = $("machines").querySelector("input.rename"); input?.focus(); input?.select(); }}, svgIcon(PEN))));
  card.append(el("div", {class: "small muted"},
    silent ? el("span", {class: "warn"}, `no signal for ${ago(machine.polled_age).replace(" ago", "")}`) : `online · ${runningHere} running`,
    name !== machine.alias ? ` · ${machine.alias}` : "", info.useml ? ` · useml ${info.useml}` : ""));
  if (info.useml && older(info.useml, "1.4.0")) {
    card.append(el("div", {class: "small warn"}, `useml ${info.useml}: update it for live curves and projects (pip install -U "useml[monitor]", then restart the agent)`));
  }
  const res = el("div", {class: "res"});
  for (const gpu of info.gpus || []) {
    const fraction = gpu.mem_total ? gpu.mem_used / gpu.mem_total : 0;
    res.append(el("div", {class: "line"}, el("span", {class: "ellipsis", title: gpu.name || ""}, `GPU ${gpu.index}`),
                  el("span", {}, `${gpu.util}% · ${bytes(gpu.mem_used)} / ${bytes(gpu.mem_total)}`)), meter(fraction, load(fraction)));
  }
  if (info.ram && info.ram.total) {
    const used = info.ram.total - info.ram.available, fraction = used / info.ram.total;
    res.append(el("div", {class: "line"}, el("span", {}, "RAM"), el("span", {}, `${bytes(used)} / ${bytes(info.ram.total)}`)), meter(fraction, load(fraction)));
  }
  for (const disk of info.disks || []) {
    const fraction = disk.total ? 1 - disk.free / disk.total : 0;
    res.append(el("div", {class: "line"}, el("span", {}, `Disk · ${disk.label}`), el("span", {}, `${bytes(disk.free)} free`)), meter(fraction, load(fraction)));
  }
  if (Array.isArray(info.load)) res.append(el("div", {class: "line"}, el("span", {}, "Load"), el("span", {}, info.load.map((v) => v.toFixed(1)).join(" · "))));
  if (res.childElementCount) card.append(res);
  const actions = el("div", {class: "actions"});
  if (hasSetup(machine)) {
    const {label, tone} = setupHealth(machine);
    actions.append(el("button", {class: `btn small health health-${tone}`, title: "useml on this machine: health, state and settings",
      onclick: () => go(`#/setup/${encodeURIComponent(machine.alias)}`)}, `useml setup · ${label}`));
  }
  if (silent) actions.append(el("button", {class: "btn small ghost", title: "Remove it from this dashboard; a running agent reappears",
    onclick: async () => { await post("api/forget", {machine: machine.alias}).catch(() => null); tick(false); }}, "Forget"));
  if (actions.childElementCount) card.append(actions);
  return card;
}
function hasSetup(machine) { return !!(machine.snapshot.has_setup || machine.snapshot.setup); }
function setupHealth(machine) {
  const health = machine.snapshot.health || {};
  return {label: health.fail ? `✕ ${health.fail} to fix` : health.warn ? `! ${health.warn} to look at` : "✓ setup OK",
          tone: health.fail ? "fail" : health.warn ? "warn" : "ok"};
}
function finishRename(machine, value) {
  if (renaming !== machine.alias) return;
  renaming = null;
  const text = value.trim(), info = machine.snapshot.machine || {};
  if (!text || text === (info.label || machine.alias)) delete names[machine.alias];
  else names[machine.alias] = text;
  prefs.set("names", names);
  render();
  if (text && text !== (info.label || "")) {
    toast(`Shown as “${text}” in this browser. To show it on every device, run on the machine:`,
          `useml settings set monitor.label ${quote(text)}`);
  }
}
function renderMachines(all) {
  const machines = state.machines || [];
  $("machineCount").textContent = machines.length ? String(machines.length) : "";
  if (!machines.length) {
    $("machines").replaceChildren(el("div", {class: "card onboard"},
      el("h3", {}, "Connect a first machine"),
      el("div", {class: "muted small"}, "On the machine (no port to open, the agent only makes outgoing requests):"),
      commandLine('pip install -U "useml[monitor]"'),
      commandLine(state.space ? "hf auth login" : "useml monitor serve"),
      state.space ? commandLine("useml monitor start") : null,
      el("div", {class: "muted small"}, "useml docs monitor — the full guide.")));
    return;
  }
  $("machines").replaceChildren(...machines.map((m) => machineCard(m, all)));
}

const FILTERS = [["all", "All"], ["running", "Running"], ["problems", "Need attention"], ["done", "Done"]];
function setFilter(value) { filter = value; prefs.set("filter", value); render(); }
function renderTable(all) {
  $("filters").replaceChildren(...FILTERS.map(([value, label]) =>
    el("button", {class: `chip${filter === value ? " on" : ""}`, onclick: () => setFilter(value)}, label)));
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const rows = all.filter((i) => filter === "all" || (filter === "problems" ? PROBLEM.has(i.status) : i.status === filter))
    .filter((i) => {
      const text = `${i.experience.name} ${i.experience.current_step || ""} ${machineName(i.machine)} ${i.machine.alias} ${LABELS[i.status]}`.toLowerCase();
      return words.every((w) => text.includes(w));
    })
    .sort((a, b) => (pins.has(b.key) - pins.has(a.key)) || byActivity(a, b));
  $("allCount").textContent = all.length ? String(all.length) : "";
  $("rows").replaceChildren(...rows.map((item) => {
    const {experience, status, machine, key} = item;
    const total = experience.total || 0, done = experience.done || 0;
    const progress = Array.isArray(experience.progress) && experience.progress[1] && status === "running" ? experience.progress : null;
    return el("tr", {onclick: () => openExperience(item)},
      el("td", {class: "pin"}, pinButton(key)),
      el("td", {}, el("div", {}, experience.name),
         experience.current_step && status === "running" ? el("div", {class: "sub"}, experience.current_step) : null),
      el("td", {}, pill(status)),
      el("td", {class: "progress-cell"},
         el("div", {class: "sub", style: {marginBottom: "4px"}}, progress ? `step ${done + 1}/${total} · ${Math.floor(progress[0] / progress[1] * 100)}%` : `${done}/${total} steps`,
            timeLeft(experience, status) ? ` · ${timeLeft(experience, status).short}` : ""),
         meter(progress ? progress[0] / progress[1] : total ? done / total : 0,
               `var(--${status === "running" ? "run" : PROBLEM.has(status) ? "bad" : status === "done" ? "ok" : "idle"})`)),
      el("td", {class: "hide-sm"}, machineName(machine)),
      el("td", {class: "hide-sm muted small"}, item.updated === null ? "" : ago(item.updated)));
  }));
  const none = $("noRows");
  none.hidden = rows.length > 0;
  none.textContent = all.length ? "No experience matches." : "No experience reported yet.";
}

// ── the drawer: one experience, or one machine's setup ─────────────────────
function go(hash) { if (location.hash === hash) readRoute(); else location.hash = hash; }
function openExperience(item) {
  go(`#/exp/${encodeURIComponent(item.machine.alias)}/${encodeURIComponent(item.experience.name)}`);
}
function closeDrawer() { history.replaceState(null, "", location.pathname + location.search + viewHash()); readRoute(); }
function readRoute() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const previous = route ? JSON.stringify(route) : null;
  if (parts[0] === "exp" && parts.length >= 3) route = {kind: "exp", alias: parts[1], name: parts.slice(2).join("/")};
  else if (parts[0] === "setup" && parts[1]) route = {kind: "setup", alias: parts[1]};
  else if (parts[0] === "run" && parts[2]) {
    route = {kind: "run", project: parts[1], id: parts[2]};
    if (!PROJECT_KINDS.includes(view.kind)) setView({kind: "project", name: parts[1]});
  } else if (parts[0] === "phase" && parts[2]) {
    route = null;
    setView({kind: "phase", name: parts[1], phase: parts[2]});
  } else if (parts[0] === "model" && parts[2]) {
    route = null;
    setView({kind: "model", name: parts[1], model: parts.slice(2).join("/")});
  } else if (parts[0] === "bench" && parts[2]) {
    route = null;
    setView({kind: "bench", name: parts[1], bench: parts.slice(2).join("/")});
  } else if (parts[0] === "new" && parts[1]) {
    route = {kind: "new", project: parts[1], what: parts[2] || "method"};
    if (!PROJECT_KINDS.includes(view.kind)) setView({kind: "project", name: parts[1]});
  } else {
    route = null;
    if (parts[0] === "projects" && parts[1]) setView(parts[2] ? {kind: "method", name: parts[1], method: parts.slice(2).join("/")} : {kind: "project", name: parts[1]});
    else if (parts[0] === "projects") setView({kind: "projects"});
    else if (parts[0] === "live") setView({kind: "live"});
    else if (parts[0] === "docs") setView({kind: "docs", page: parts[1] || "index", anchor: parts[2] || null});
    else setView({kind: "home"});
  }
  if (JSON.stringify(route) !== previous) activeTab = "overview";
  const open = !!route;
  $("drawer").classList.toggle("open", open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("backdrop").hidden = !open;
  requestAnimationFrame(() => $("backdrop").classList.toggle("open", open));
  document.body.style.overflow = open ? "hidden" : "";
  if (open) loadRoute(false);
}
async function loadRoute(force) {
  if (!route || !state) return;
  if (route.kind === "run" || route.kind === "new") {
    if (!projectPage || projectPage.project.name !== route.project) await loadProject(route.project);
    renderDrawer();
    return;
  }
  renderDrawer();
  try {
    if (route.kind === "exp") {
      const key = `${route.alias}::${route.name}`;
      if (force || !details[key]) {
        details[key] = await call(`api/experience?machine=${encodeURIComponent(route.alias)}&name=${encodeURIComponent(route.name)}`);
      }
    } else if (force || !setups[route.alias]) {
      setups[route.alias] = await call(`api/setup?machine=${encodeURIComponent(route.alias)}`);
    }
  } catch (error) { /* shown as missing */ }
  renderDrawer();
}
function renderDrawer() {
  if (!route || !state) return;
  if (route.kind === "run") return renderRun();
  if (route.kind === "new") return renderComposer();
  const machine = (state.machines || []).find((m) => m.alias === route.alias);
  const body = $("drawerBody");
  if (!machine) {
    $("drawerTitle").textContent = route.name || route.alias; $("drawerPill").replaceChildren(); $("drawerSub").textContent = "";
    $("tabs").replaceChildren(); body.replaceChildren(el("div", {class: "loading"}, "This machine is not connected to the dashboard."));
    return;
  }
  if (route.kind === "setup") return renderSetup(machine);
  const light = (machine.snapshot.experiences || []).find((e) => e.name === route.name);
  if (!light) { body.replaceChildren(el("div", {class: "loading"}, "This experience is no longer reported.")); return; }
  // The light snapshot is fresh (status, steps, log, curves); the heavy parts come from the last full one.
  const experience = {...(details[`${route.alias}::${route.name}`] || {}), ...light};
  const status = statusOf(experience, machine);
  $("drawerTitle").textContent = experience.name;
  $("drawerTitle").title = experience.name;
  $("drawerPill").replaceChildren(pill(status));
  $("drawerSub").textContent = `${machineName(machine)} · updated ${experience.updated ? ago(state.now - experience.updated) : "—"}`;
  const tabs = [["overview", "Overview"]];
  if (Object.keys(experience.metrics || {}).length) tabs.push(["metrics", "Curves"]);
  if (Object.keys(experience.results || {}).length || (experience.figures || []).length) tabs.push(["outputs", "Results"]);
  if ((experience.configs || []).length) tabs.push(["configs", "Configs"]);
  if ((experience.log || []).length) tabs.push(["log", "Log"]);
  if (!tabs.some(([k]) => k === activeTab)) activeTab = "overview";
  $("tabs").replaceChildren(...tabs.map(([key, label]) => el("button", {class: `tab${activeTab === key ? " on" : ""}`,
    onclick: () => { activeTab = key; renderDrawer(); body.scrollTop = 0; }}, label)));
  const logPre = body.querySelector("pre.log");
  const stick = logPre ? logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 8 : true;
  const scroll = body.scrollTop;
  body.replaceChildren(...drawerContent(experience, status, machine));
  body.scrollTop = scroll;
  const newLog = body.querySelector("pre.log");
  if (newLog && stick) newLog.scrollTop = newLog.scrollHeight;
}
function block(title, ...children) { return el("div", {class: "card block"}, title ? el("h4", {}, title) : null, ...children); }
function drawerContent(experience, status, machine) {
  const out = [];
  if (activeTab === "overview") {
    if (experience.error && (experience.error.meaning || experience.error.message)) {
      out.push(el("div", {class: "card block error-box"}, el("h4", {}, "Why it stopped"),
        experience.error.meaning ? el("div", {class: "meaning"}, experience.error.meaning) : null,
        experience.error.message ? el("pre", {}, experience.error.message) : null));
    }
    out.push(block(null, progressBlock(experience, status)));
    const metrics = latestMetrics(experience);
    if (metrics && metrics.keys.length) {
      out.push(block(`Latest values · ${metrics.step}`, el("div", {class: "metrics-row"}, metrics.keys.map((k) =>
        el("div", {class: "metric"}, el("span", {class: "k"}, k), el("span", {class: "v"}, number(lastValue(metrics.points, k))), sparkline(metrics.points, k))))));
    }
    if ((experience.steps || []).length) {
      out.push(block("Steps", el("div", {class: "steps"}, experience.steps.map((step, index) => {
        const here = !step.done && step.name === experience.current_step;
        const current = here && status === "running", broken = here && PROBLEM.has(status);
        return el("div", {class: `step${step.done ? " done" : ""}${current ? " current" : ""}${broken ? " broken" : ""}`},
          el("span", {class: "mark"}, step.done ? "✓" : current ? "▶" : broken ? "!" : String(index + 1)),
          el("span", {}, step.name, step.output ? el("span", {class: "faint small"}, ` · ${step.output}`) : null),
          el("span", {class: "small muted"}, step.done ? duration(step.seconds) : current ? "running" : broken ? "stopped here" : ""),
          step.function ? el("span", {class: "fn"}, step.function) : null);
      }))));
    }
    if ((experience.datasets || []).length) out.push(block("Data read", el("div", {class: "small"}, experience.datasets.join(", "))));
    const log = (experience.log || []).filter((l) => l.trim()).slice(-6);
    if (log.length) out.push(block("Last log lines", el("pre", {}, log.join("\n"))));
  } else if (activeTab === "metrics") {
    for (const [step, points] of Object.entries(experience.metrics || {})) {
      const keys = [...new Set(points.flatMap((p) => Object.keys(p)).filter((k) => k !== "step"))];
      const charts = keys.map((k) => chart(points, k)).filter(Boolean);
      if (charts.length) out.push(block(`Step · ${step}`, el("div", {style: {display: "grid", gap: "18px"}}, charts)));
    }
    if (!out.length) out.push(el("div", {class: "loading"}, "Not enough points to draw a curve yet."));
  } else if (activeTab === "outputs") {
    if (!details[`${machine.alias}::${experience.name}`]) out.push(el("div", {class: "loading"}, "Loading the latest results…"));
    for (const [step, value] of Object.entries(experience.results || {})) {
      const big = value && typeof value === "object" && value.__numbers_of_a_report_of__;
      const numbers = flatten(value);
      const table = Object.keys(numbers).length ? resultsTable(numbers, {title: `Report · ${step}`,
        note: big ? `a report of ${bytes(big)}: its numbers (long lists left out)` : null}) : null;
      out.push(table || block(`Result · ${step}`, el("pre", {}, JSON.stringify(value, null, 2))));
      if (table && !big) out.push(el("details", {class: "small"}, el("summary", {class: "muted"}, `raw JSON of ${step}`), el("pre", {}, JSON.stringify(value, null, 2))));
    }
    if ((experience.figures || []).length) {
      out.push(block("Figures", el("div", {class: "figures"}, experience.figures.map((figure) => {
        const img = el("img", {alt: `${figure.step} ${figure.name}`, loading: "lazy"});
        img.src = `data:image/png;base64,${figure.png}`;
        return el("figure", {style: {margin: 0}}, img, el("figcaption", {class: "tiny muted"}, `${figure.step} · ${figure.name}`));
      }))));
    }
  } else if (activeTab === "configs") {
    for (const config of experience.configs || []) {
      out.push(block(`${config.name} · cfg:${config.hash}`, el("pre", {}, config.yaml || JSON.stringify(config.overrides || {}, null, 2))));
    }
  } else if (activeTab === "log") {
    out.push(el("pre", {class: "log"}, (experience.log || []).join("\n")));
  }
  return out;
}

function chart(points, name) {
  const data = points.filter((p) => typeof p[name] === "number" && isFinite(p[name])).map((p) => [p.step, p[name]]);
  if (data.length < 2) return null;
  const xs = data.map((d) => d[0]), ys = data.map((d) => d[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  // Drawn as a paper's figure: an axis on the left and at the bottom, three ticks on each.
  const w = 640, h = 200, left = 52, right = 12, top = 10, bottom = 26;
  const px = (x) => left + (maxX === minX ? .5 : (x - minX) / (maxX - minX)) * (w - left - right);
  const py = (y) => top + (1 - (maxY === minY ? .5 : (y - minY) / (maxY - minY))) * (h - top - bottom);
  const path = data.map(([x, y], i) => `${i ? "L" : "M"}${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("preserveAspectRatio", "none");
  const ys3 = maxY === minY ? [minY] : [minY, (minY + maxY) / 2, maxY];
  const xs3 = maxX === minX ? [minX] : [minX, (minX + maxX) / 2, maxX];
  const ticks = ys3.map((v) => `<line x1="${left - 4}" x2="${left}" y1="${py(v)}" y2="${py(v)}" stroke="var(--rule)"/>` +
      `<line x1="${left}" x2="${w - right}" y1="${py(v)}" y2="${py(v)}" stroke="var(--line)" stroke-dasharray="2 3"/>`).join("") +
    xs3.map((v) => `<line x1="${px(v)}" x2="${px(v)}" y1="${h - bottom}" y2="${h - bottom + 4}" stroke="var(--rule)"/>`).join("");
  const [lx, ly] = data[data.length - 1];
  svg.innerHTML = ticks +
    `<path d="M${left},${top} V${h - bottom} H${w - right}" fill="none" stroke="var(--rule)" stroke-width="1" vector-effect="non-scaling-stroke"/>` +
    `<path d="${path}" fill="none" stroke="var(--series-1)" stroke-width="1.8" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>` +
    `<circle cx="${px(lx)}" cy="${py(ly)}" r="3.5" fill="var(--series-1)"/>` +
    `<line id="cursor" y1="${top}" y2="${h - bottom}" stroke="var(--faint)" stroke-dasharray="3 3" visibility="hidden"/>`;
  const label = (text, x, y, anchor) => {
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", x); t.setAttribute("y", y); t.setAttribute("font-size", "10.5"); t.setAttribute("text-anchor", anchor);
    t.setAttribute("fill", "var(--muted)"); t.textContent = text; svg.append(t);
  };
  for (const v of ys3) label(number(v), left - 8, py(v) + 3.5, "end");
  xs3.forEach((v, i) => label(i === 0 ? `step ${number(v)}` : number(v), px(v), h - 8, i === 0 ? "start" : i === xs3.length - 1 ? "end" : "middle"));
  const tip = el("div", {class: "tip", hidden: true});
  const box = el("div", {class: "chart"}, svg, tip);
  const cursor = svg.querySelector("#cursor");
  svg.addEventListener("pointermove", (event) => {
    const rect = svg.getBoundingClientRect();
    const x = minX + ((event.clientX - rect.left) / rect.width * w - left) / (w - left - right) * (maxX - minX);
    let best = data[0];
    for (const d of data) if (Math.abs(d[0] - x) < Math.abs(best[0] - x)) best = d;
    cursor.setAttribute("x1", px(best[0])); cursor.setAttribute("x2", px(best[0])); cursor.setAttribute("visibility", "visible");
    tip.hidden = false; tip.textContent = `step ${number(best[0])} · ${number(best[1])}`;
    tip.style.left = `${px(best[0]) / w * rect.width}px`; tip.style.top = `${py(best[1]) / h * rect.height}px`;
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; cursor.setAttribute("visibility", "hidden"); });
  return el("div", {}, el("div", {class: "chart-head"}, el("b", {}, name),
    el("span", {class: "muted"}, `last ${number(ly)} · min ${number(minY)} · max ${number(maxY)}`)), box);
}

// ── setup, and composing a settings command ─────────────────────────────────
function quote(text) { return "'" + String(text).split("'").join("'\\''") + "'"; }
function commandLine(text) {
  const button = el("button", {class: "btn small", onclick: async (event) => {
    event.stopPropagation();
    try { await navigator.clipboard.writeText(text); button.textContent = "copied"; }
    catch (error) { button.textContent = "select it"; }
    setTimeout(() => { button.textContent = "copy"; }, 1500);
  }}, "copy");
  return el("div", {class: "command"}, el("code", {}, text), button);
}
const LEVEL_MARK = {ok: "✓", warn: "!", fail: "✕"}, LEVEL_RANK = {fail: 0, warn: 1, ok: 2};
let showOk = false;
function renderSetup(machine) {
  const body = $("drawerBody");
  const setup = setups[machine.alias];
  $("drawerTitle").textContent = `useml on ${machineName(machine)}`;
  $("drawerPill").replaceChildren();
  $("tabs").replaceChildren();
  if (!setup || !setup.useml) {
    $("drawerSub").textContent = "";
    body.replaceChildren(el("div", {class: "loading"}, setup ? "This machine does not share its setup (group “setup”)." : "Loading…"));
    return;
  }
  $("drawerSub").textContent = `useml ${setup.useml} · Python ${setup.python} · from the last full refresh`;
  if (shownSetup === setup && body.querySelector(".editor")) return;  // unchanged: keep what is typed
  shownSetup = setup;
  const out = [];
  const checks = setup.checks || [];
  if (checks.length) {
    const fail = checks.filter((c) => c.level === "fail").length, warn = checks.filter((c) => c.level === "warn").length;
    const list = el("div", {class: "checks"});
    let area = null;
    for (const entry of [...checks].sort((a, b) => LEVEL_RANK[a.level] - LEVEL_RANK[b.level])) {
      if (entry.level === "ok" && !showOk) continue;
      if (entry.area !== area) { area = entry.area; list.append(el("div", {class: "check-area"}, area)); }
      list.append(el("div", {class: `check check-${entry.level}`}, el("span", {class: "check-mark"}, LEVEL_MARK[entry.level]),
        el("div", {}, el("div", {}, entry.message), entry.fix && entry.level !== "ok" ? commandLine(entry.fix) : null)));
    }
    const ok = checks.length - fail - warn;
    out.push(el("div", {class: `card block${fail ? " error-box" : ""}`},
      el("h4", {}, fail ? `Health · ${fail} to fix, ${warn} to look at` : warn ? `Health · ${warn} to look at` : "Health · everything is in place"),
      list.childElementCount ? list : null,
      el("button", {class: "btn small ghost", style: {marginTop: "6px"}, onclick: () => { showOk = !showOk; shownSetup = null; renderDrawer(); }},
         showOk ? "Hide what is fine" : `Show what is fine (${ok})`),
      el("div", {class: "tiny muted", style: {marginTop: "4px"}}, "From `useml check` at the last full refresh. Each fix is a command to run on the machine.")));
  } else {
    for (const warning of setup.warnings || []) out.push(el("div", {class: "card block warn small"}, `⚠ ${warning}`));
    if ((setup.suggestions || []).length) out.push(block("Suggested commands", ...setup.suggestions.map(commandLine)));
  }
  const facts = el("div", {class: "kv"});
  const fact = (key, value) => facts.append(el("div", {}, key), el("div", {}, value));
  const policy = setup.policy || {};
  fact("Downloads", policy.parallel_allowed ? "parallel allowed" : `sequential (socket guard ${policy.socket_guard ? "on" : "off"}, xet ${policy.xet_disabled ? "off" : "on"})`);
  if (setup.downloads) fact("Recorded downloads", `${setup.downloads.count} · ${bytes(setup.downloads.bytes)}`);
  if (setup.store && !setup.store.error) fact("Cache store", `${bytes(setup.store.bytes)}${setup.store.budget ? ` of ${bytes(setup.store.budget)}` : " (no budget)"} · ${setup.store.spaces} spaces · ${bytes(setup.store.free)} free`);
  if (setup.processed && !setup.processed.error) fact("Processed data", `${setup.processed.tables} tables · ${bytes(setup.processed.bytes)} · ${setup.processed.names} names${setup.processed.unused_tables ? ` · ${setup.processed.unused_tables} unused` : ""}`);
  if (Array.isArray(setup.datasets)) fact("Datasets", setup.datasets.length ? setup.datasets.map((d) => `${d.name} (${d.state}${d.records ? `, ${d.records}` : ""})`).join(", ") : "none registered");
  fact("Experiences", Object.entries(setup.experiences || {}).map(([k, v]) => `${v} ${k}`).join(", ") || "none");
  fact("tmux", setup.tmux ? "available" : "not installed");
  fact("Caches in the home", (setup.home_caches || []).map((c) => c.path).join(", ") || "none");
  fact("Config file", setup.config_file);
  out.push(block("State", facts));

  // Settings: the page only COMPOSES a command; it sends nothing to the machine.
  const settings = setup.settings || [];
  const keyInput = el("input", {list: "setting-keys", placeholder: "monitor.label", autocomplete: "off"});
  const valueInput = el("input", {placeholder: 'GPU lab · 50 · true · ["a", "b"]', autocomplete: "off"});
  const output = el("div");
  const compose = () => {
    output.replaceChildren();
    const key = keyInput.value.trim();
    if (!key) return;
    const value = valueInput.value.trim();
    output.append(commandLine(value ? `useml settings set ${key} ${quote(value)}` : `useml settings unset ${key}`),
      el("div", {class: "tiny muted"}, "Run it on the machine. The dashboard never changes anything by itself; the previous file is kept as config.toml.bak."));
  };
  keyInput.addEventListener("input", compose); valueInput.addEventListener("input", compose);
  const rows = settings.map((entry) => el("tr", {style: {cursor: "pointer"}, onclick: () => {
      keyInput.value = entry.key.replace("<VARIABLE>", "");
      valueInput.value = entry.value === null || entry.value === undefined ? "" : (typeof entry.value === "string" ? entry.value : JSON.stringify(entry.value));
      compose(); valueInput.focus();
    }}, el("td", {}, entry.key), el("td", {}, show(entry.value)), el("td", {class: "hide-sm muted"}, entry.meaning)));
  out.push(block("Change a setting",
    el("div", {class: "small muted", style: {marginBottom: "6px"}}, "On the machine, the guided editor walks every setting, then checks the machine:"),
    commandLine("useml settings edit"),
    el("div", {class: "small muted", style: {margin: "10px 0"}}, "Or change one: pick a row or type a key; an empty value removes it. You get the command to run on the machine."),
    el("div", {class: "editor"}, el("label", {}, "Setting", keyInput), el("label", {}, "New value", valueInput),
       el("datalist", {id: "setting-keys"}, settings.map((s) => el("option", {value: s.key})))),
    output,
    el("table", {class: "settings", style: {marginTop: "12px"}},
       el("thead", {}, el("tr", {}, el("th", {}, "Setting"), el("th", {}, "Value"), el("th", {class: "hide-sm"}, "Meaning"))),
       el("tbody", {}, rows))));
  body.replaceChildren(...out);
}

// ── toast ───────────────────────────────────────────────────────────────────
let toastTimer = null;
function toast(message, command) {
  const node = $("toast");
  node.replaceChildren(el("div", {class: "row"}, el("div", {}, message),
    el("button", {class: "icon-btn", "aria-label": "Close", onclick: () => { node.hidden = true; }}, svgIcon("M6 6l12 12M18 6L6 18"))),
    ...(command ? [commandLine(command)] : []));
  node.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { node.hidden = true; }, 15000);
}

