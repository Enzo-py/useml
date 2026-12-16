"use strict";
// ── the code of a block: read from the dashboard only when it is opened ──
const codeCache = new Map();                        // hash -> promise of {class, source, …}
function blockCode(hash) {
  if (!codeCache.has(hash)) codeCache.set(hash, call(`api/code?hash=${hash}`).catch((error) => { codeCache.delete(hash); throw error; }));
  return codeCache.get(hash);
}
const PY_TOKENS = /(#.*$)|("""|\'\'\'|"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?)|\b(def|class|return|if|else|elif|for|in|while|with|as|import|from|self|None|True|False|and|or|not|lambda|yield|super|try|except|finally|raise|pass|is|assert|break|continue|global|nonlocal|async|await)\b|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)/g;
function pyLine(text) {
  // One line of Python as spans: keywords, strings, comments, numbers. Text nodes only.
  const out = [];
  let at = 0;
  for (const m of text.matchAll(PY_TOKENS)) {
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push(el("span", {class: m[1] ? "tok-c" : m[2] ? "tok-s" : m[3] ? "tok-k" : "tok-n"}, m[0]));
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}
function lineDiff(a, b) {
  // [{kind: "same"|"del"|"add", text, a, b}] — the longest common lines kept.
  const n = a.length, m = b.length;
  if (n * m > 400000) return [...a.map((t, i) => ({kind: "del", text: t, a: i + 1})), ...b.map((t, j) => ({kind: "add", text: t, b: j + 1}))];
  const dp = Array.from({length: n + 1}, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && a[i] === b[j]) { out.push({kind: "same", text: a[i], a: i + 1, b: j + 1}); i++; j++; }
    else if (i < n && (j === m || dp[i + 1][j] >= dp[i][j + 1])) { out.push({kind: "del", text: a[i], a: i + 1}); i++; }
    else { out.push({kind: "add", text: b[j], b: j + 1}); j++; }
  }
  return out;
}
function codeLines(rows, first, folded) {
  // rows: diff rows; long unchanged stretches fold ("… 14 same lines", click to show).
  const out = [];
  let k = 0;
  while (k < rows.length) {
    let end = k;
    while (end < rows.length && rows[end].kind === "same") end++;
    const stretch = end - k;
    if (folded && stretch > 8) {
      const keepHead = k === 0 ? 0 : 3, keepTail = end === rows.length ? 0 : 3;
      for (const r of rows.slice(k, k + keepHead)) out.push(r);
      const hidden = rows.slice(k + keepHead, end - keepTail);
      if (hidden.length) out.push({kind: "skip", hidden});
      for (const r of rows.slice(end - keepTail, end)) out.push(r);
      k = end;
    } else if (stretch) { out.push(...rows.slice(k, end)); k = end; }
    else { out.push(rows[k]); k++; }
  }
  const box = el("div", {class: "code-lines"});
  const draw = (r) => r.kind === "skip"
    ? el("div", {class: "code-line skip", onclick: (e) => e.currentTarget.replaceWith(...r.hidden.map(draw))}, `… ${r.hidden.length} same lines`)
    : el("div", {class: `code-line ${r.kind}${/^\s*def forward\b/.test(r.text) ? " fwd" : ""}`, "data-line": r.b || r.a},
        el("span", {class: "ln"}, String((r.b || r.a) + first - 1)), el("span", {class: "mk"}, r.kind === "add" ? "+" : r.kind === "del" ? "−" : ""),
        el("span", {}, pyLine(r.text)));
  box.append(...out.map(draw));
  return box;
}
function codePanel(view, used, bestHash) {
  // The source of one block, its versions across runs, and what changed from another one.
  // used: [{run, hash, cls}] — the runs that ran this block, and its code in each.
  const main = primaryOf(projectPage.project, used.map((x) => x.run));
  const lower = main ? lowerIsBetter(main) : false;
  const versions = new Map();                       // hash -> runs that ran this version
  for (const {run, hash} of used) if (hash) { if (!versions.has(hash)) versions.set(hash, []); versions.get(hash).push(run); }
  const scoreOf = (r) => typeof r.results?.[main] === "number" ? r.results[main] : null;
  const bestOf = (runs) => runs.filter((r) => scoreOf(r) !== null).sort((x, y) => lower ? scoreOf(x) - scoreOf(y) : scoreOf(y) - scoreOf(x))[0];
  const order = [...versions.entries()].sort((x, y) => Math.min(...x[1].map((r) => r.ended || 0)) - Math.min(...y[1].map((r) => r.ended || 0)));
  const names = new Map(order.map(([h], i) => [h, `v${i + 1}`]));
  const against = view.against === undefined ? (bestHash && bestHash !== view.hash ? bestHash : null) : view.against;
  const known = projectPage.code ? new Set(projectPage.code) : null;
  const body = el("div", {class: "small muted"}, "reading the source…");
  const set = (change) => { mapState.codeView = {...view, ...change}; renderProjectsView(); };
  const chips = el("div", {class: "code-top"}, el("b", {}, `${view.block} · ${short(used.find((x) => x.hash === view.hash)?.cls || "")}`),
    el("span", {class: "small muted"}, `${versions.size} version${versions.size === 1 ? "" : "s"} across ${used.length} runs · click: view · ⇧click: compare with`),
    order.map(([h, runs]) => {
      const top = bestOf(runs);
      return el("span", {class: `chip-note${h === view.hash ? " on" : ""}${h === against ? " against" : ""}`,
          title: `${runs.length} run${runs.length > 1 ? "s" : ""}: ${runs.slice(0, 6).map((r) => shortName(r.experience)).join(", ")}${runs.length > 6 ? "…" : ""}${h === bestHash ? "\nused by the best run" : ""}`,
          onclick: (e) => e.shiftKey ? set({against: h === view.hash || h === against ? null : h}) : set({hash: h, against: undefined})},
        `${names.get(h)} · ${runs.length} run${runs.length > 1 ? "s" : ""}${top ? ` · best ${number(scoreOf(top))}` : ""}${h === bestHash ? " ★" : ""}`);
    }),
    against ? el("span", {class: "small"}, `diff: ${names.get(against) || "?"} → ${names.get(view.hash) || "?"}`, " ",
      el("a", {href: "#", onclick: (e) => { e.preventDefault(); set({against: null}); }}, "hide")) : null);
  const missing = (h) => known && !known.has(h);
  if (missing(view.hash) || (against && missing(against))) {
    body.replaceChildren(el("div", {class: "small"}, "This version's source was not sent. On the machine that ran it: ",
      el("code", {}, "useml monitor code on"), " then ", el("code", {}, "useml monitor resend"), ". Only its hash is known, which is enough to see where it changed."));
  } else {
    Promise.all([blockCode(view.hash), against ? blockCode(against) : null]).then(([block, other]) => {
      const lines = block.source.replace(/\n$/, "").split("\n");
      const methods = lines.map((t, i) => [t.match(/^\s+def (\w+)/)?.[1], i + 1]).filter(([m]) => m);
      const rows = other ? lineDiff(other.source.replace(/\n$/, "").split("\n"), lines) : lines.map((t, i) => ({kind: "same", text: t, b: i + 1}));
      const view_ = codeLines(rows, block.line || 1, Boolean(other));
      const jump = (line) => view_.querySelector(`[data-line="${line}"]`)?.scrollIntoView({block: "center"});
      body.replaceChildren(
        el("div", {class: "code-top"}, el("span", {class: "small mono muted"}, `${block.module}:${block.line} · ${block.lines} lines`),
          methods.map(([m, line]) => el("span", {class: `chip-note mono${m === "forward" ? " on" : ""}`, onclick: () => jump(line)}, m)),
          other ? el("span", {class: "small"}, `${rows.filter((r) => r.kind === "add").length} lines added · ${rows.filter((r) => r.kind === "del").length} removed`) : null),
        view_);
      const forward = methods.find(([m]) => m === "forward");
      if (forward && !other) requestAnimationFrame(() => { const row = view_.querySelector(`[data-line="${forward[1]}"]`); if (row) view_.scrollTop = row.offsetTop - 8; });
    }).catch((error) => body.replaceChildren(el("div", {class: "small"}, `Cannot read the source (${error.message}). On its machine: `, el("code", {}, "useml monitor code on"), ".")));
  }
  return el("div", {class: "code-view"}, chips, body);
}
function countVarying(node) {
  if (node.key !== undefined && !node.children.size) return node.varying ? 1 : 0;
  let n = 0;
  for (const child of node.children.values()) n += countVarying(child);
  return n;
}
function changes(before, after) {
  // What a run changed from another: its factors (old → new), and the steps whose code changed.
  const a = before.factors || {}, b = after.factors || {};
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((k) => !isPlumbing(k, b[k] ?? a[k])).sort();
  const out = keys.filter((k) => JSON.stringify(a[k] ?? null) !== JSON.stringify(b[k] ?? null))
    .map((k) => `${k}: ${show(a[k] ?? "—")} → ${show(b[k] ?? "—")}`);
  const code = Object.fromEntries((before.steps || []).map((s) => [s.name, s.code]));
  const steps = (after.steps || []).filter((s) => s.code && code[s.name] && code[s.name] !== s.code).map((s) => s.name);
  if (steps.length) out.push(`code of ${steps.join(", ")}`);
  const blockCodes = (run) => Object.fromEntries((run.steps || []).flatMap((s) => Object.entries(s.blocks?.blocks || {}).map(([n, b]) => [n, b.code])));
  const was = blockCodes(before), now = blockCodes(after);
  const moved = Object.keys(now).filter((n) => now[n] && was[n] && was[n] !== now[n]);
  if (moved.length) out.push(`code of block ${moved.join(", ")}`);
  return out;
}
function evolutionSection(project, runs) {
  const main = primaryOf(project, runs);
  if (!main) return null;
  const timeline = runs.filter((r) => !r.live && typeof r.results?.[main] === "number").sort((a, b) => (a.ended || 0) - (b.ended || 0));
  if (timeline.length < 2) return null;
  const lower = lowerIsBetter(main);
  let best = null, tried = 0;
  const records = [], frontier = [];
  for (const run of timeline) {
    const value = run.results[main];
    if (best === null || (lower ? value < best.results[main] : value > best.results[main])) {
      records.push({run, previous: best, tried}); best = run; tried = 0;
    } else tried++;
    frontier.push(best.results[main]);
  }
  // The chart: every run in order (x), its result (y); the line is the best so far.
  const versions = [...new Set(timeline.map((r) => r.version))];
  const w = 640, h = 200, left = 48, right = 12, top = 12, bottom = 26;
  const ys = timeline.map((r) => r.results[main]);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const px = (i) => left + (timeline.length === 1 ? .5 : i / (timeline.length - 1)) * (w - left - right);
  const py = (y) => top + (1 - (maxY === minY ? .5 : (y - minY) / (maxY - minY))) * (h - top - bottom);
  const stair = frontier.map((y, i) => `${i ? `L${px(i).toFixed(1)},${py(frontier[i - 1]).toFixed(1)} ` : "M"}${px(i).toFixed(1)},${py(y).toFixed(1)}`).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("class", "scatter");
  const isRecord = new Set(records.map((r) => r.run));
  svg.innerHTML = `<path d="M${left},${top} V${h - bottom} H${w - right}" fill="none" stroke="var(--rule)" stroke-width="1" vector-effect="non-scaling-stroke"/>` + `<path d="${stair}" fill="none" stroke="var(--ok)" stroke-width="2" vector-effect="non-scaling-stroke"/>` +
    timeline.map((r, i) => `<circle cx="${px(i).toFixed(1)}" cy="${py(r.results[main]).toFixed(1)}" r="${isRecord.has(r) ? 6 : 4}" fill="${PALETTE[versions.indexOf(r.version) % PALETTE.length]}" fill-opacity="${isRecord.has(r) ? 1 : .55}" ${isRecord.has(r) ? 'stroke="var(--ok)" stroke-width="2"' : ""}><title></title></circle>`).join("");
  [...svg.querySelectorAll("title")].forEach((t, i) => { const r = timeline[i]; t.textContent = `${shortName(r.experience)} · ${number(r.results[main])} · v${r.version}${r.note ? `\n${r.note}` : ""}`; });
  const label = (text, x, y, anchor) => {
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", x); t.setAttribute("y", y); t.setAttribute("font-size", "11"); t.setAttribute("text-anchor", anchor);
    t.setAttribute("fill", "var(--muted)"); t.textContent = text; svg.append(t);
  };
  label(number(maxY), left - 6, top + 8, "end"); label(number(minY), left - 6, h - bottom, "end");
  const day = (r) => r.ended ? new Date(r.ended * 1000).toLocaleDateString(undefined, {month: "short", day: "numeric"}) : "";
  label(day(timeline[0]), left, h - 8, "start"); label(day(timeline[timeline.length - 1]), w - right, h - 8, "end");
  const list = el("div", {class: "records"}, [...records].reverse().map(({run, previous, tried: before}) => {
    const delta = previous ? run.results[main] - previous.results[main] : null;
    const diff = previous ? changes(previous, run) : [];
    return el("div", {class: "record", onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${run.id}`)},
      el("div", {class: "record-head"},
        el("b", {}, number(run.results[main])),
        delta !== null ? el("span", {class: "gain"}, `${delta > 0 ? "+" : ""}${number(delta)}`) : el("span", {class: "faint small"}, "first"),
        el("span", {}, shortName(run.experience)),
        el("span", {class: "faint small"}, `${day(run)} · v${run.version}${before ? ` · after ${before} other run${before > 1 ? "s" : ""}` : ""}`)),
      diff.length ? el("div", {class: "chips-row"}, diff.slice(0, 6).map((d) => el("span", {class: "chip-note"}, d)),
                       diff.length > 6 ? el("span", {class: "faint small"}, `+${diff.length - 6}`) : null) : null,
      run.note ? el("div", {class: "small muted ellipsis", title: run.note}, run.note) : null);
  }));
  return el("section", {}, el("h2", {}, "Evolution ", el("span", {class: "count"}, `${main} · ${lower ? "lower" : "higher"} is better`)),
    el("div", {class: "card block"}, svg,
      el("div", {class: "legend"}, versions.map((v, i) => el("span", {}, el("i", {style: {background: PALETTE[i % PALETTE.length], height: "8px", width: "8px", borderRadius: "50%"}}),
        `v${v} (${timeline.filter((r) => r.version === v).length})`)),
        el("span", {}, el("i", {style: {background: "var(--ok)"}}), "best so far")),
      el("h4", {style: {margin: "14px 0 6px"}}, `${records.length} new best${records.length > 1 ? "s" : ""}`
        + (tried ? ` · since the last one, ${tried} run${tried > 1 ? "s" : ""}, none better` : "")),
      list));
}
function versionsSection(project, runs) {
  const kept = runs.filter((r) => !r.live);
  if (!kept.length) return null;
  const primary = primaryOf(project, runs);
  const groups = {};
  for (const run of kept) (groups[run.version || "?"] ||= []).push(run);
  const ordered = Object.entries(groups).sort((a, b) => Math.min(...a[1].map((r) => r.ended || 0)) - Math.min(...b[1].map((r) => r.ended || 0)));
  let previous = null;
  const items = ordered.map(([version, group], index) => {
    const steps = group[0].steps || [];
    let changed = [];
    if (previous) {
      const before = Object.fromEntries((previous.steps || []).map((s) => [s.name, s.code]));
      changed = steps.filter((s) => s.code && before[s.name] !== s.code).map((s) => s.name);
      const added = steps.filter((s) => !(s.name in before)).map((s) => `+${s.name}`);
      changed = [...new Set([...changed.filter((n) => n in before), ...added])];
    }
    previous = group[0];
    const commits = [...new Set(group.map((r) => r.git ? `${r.git.commit.slice(0, 7)}${r.git.dirty ? "*" : ""}` : null).filter(Boolean))];
    const top = primary ? best(group, primary) : null;
    const from = Math.min(...group.map((r) => r.ended || Infinity)), to = Math.max(...group.map((r) => r.ended || 0));
    return el("div", {class: "version"},
      el("div", {class: "version-dot"}, String(index + 1)),
      el("div", {},
        el("div", {}, el("b", {class: "mono"}, `v${version}`), el("span", {class: "muted small"}, ` · ${group.length} run${group.length > 1 ? "s" : ""}`),
           top !== null ? el("span", {class: "small"}, ` · best ${primary} `, el("b", {}, number(top))) : null),
        el("div", {class: "tiny muted"}, `${new Date(from * 1000).toLocaleDateString()}${to - from > 86400 ? ` → ${new Date(to * 1000).toLocaleDateString()}` : ""}`,
           commits.length ? ` · commit ${commits.join(", ")}` : "", changed.length ? ` · code changed: ${changed.join(", ")}` : index ? " · code changed" : " · first version")));
  });
  return el("section", {}, el("h2", {}, "Versions ", el("span", {class: "count"}, "the code of the steps, oldest first; * = uncommitted changes")),
    el("div", {class: "card block versions"}, items.reverse()));
}

const MAX_FACTORS = 8;
function family(run) {
  // The first part of the name under the method: "v2/w8" → "v2"; a name alone → "·".
  const parts = shortName(run.experience).split("/");
  return parts.length > 1 ? parts[0] : "·";
}
function shortKey(key) {
  // The end of a long dotted key; the whole key is in the title.
  const parts = key.split(".");
  return parts.length > 2 ? `…${parts.slice(-2).join(".")}` : key;
}
function breakable(text) {
  // Headers wrap after . / _ only, never inside a word.
  return text.replace(/([./_])/g, "$1\u200b");
}
function cell(value) {
  const text = show(value);
  return text.length > 24 ? el("span", {title: text}, `${text.slice(0, 23)}…`) : text;
}
function splitBench(id) {
  // A benchmark and one of its tasks: "photos/detection" → ["photos",
  // "detection"]; "news.search" → ["news", "search"]; "cifar" → ["cifar", null]; with
  // settings, "photos [encoder=x]" → ["photos", "[encoder=x]"].
  const settings = id.match(/^(.*?) (\[.*\])$/);
  if (settings) { const [head, task] = splitBench(settings[1]); return [head, task ? `${task} ${settings[2]}` : settings[2]]; }
  const slash = id.indexOf("/");
  if (slash > 0) return [id.slice(0, slash), id.slice(slash + 1)];
  const dot = id.indexOf(".");
  if (dot > 0) return [id.slice(0, dot), id.slice(dot + 1)];
  return [id, null];
}
function taskLabel(id) { const [head, task] = splitBench(id); return task ? `${head} › ${task}` : head; }
function benchGroups(runs, project = projectPage?.project) {
  // {benchmark: {tasks: {task id: entry}, runs: Set, methods: Set}}: a benchmark holds its
  // tasks (the measures taken on it), whatever their number.
  const ids = benchmarksOf(runs, project), out = {};
  for (const [id, entry] of Object.entries(ids)) {
    const [head] = splitBench(id);
    const group = out[head] ||= {tasks: {}, runs: new Set(), methods: new Set()};
    group.tasks[id] = entry;
    entry.runs.forEach((r) => group.runs.add(r)); entry.methods.forEach((m) => group.methods.add(m));
  }
  return out;
}
function taskMain(project, id, entry) {
  const declared = cardOf(project, id).metric;
  return declared && entry.metrics[declared] ? declared : benchMain(entry);
}
function benchmarksOf(runs, project = projectPage?.project) {
  // {bench: {metrics: {metric: runs count}, runs: Set(experience), methods: Set}} — without
  // the result keys the project says are not benchmarks (not_benchmarks).
  const out = {};
  for (const run of runs.filter((r) => !r.live)) {
    for (const id of Object.keys(columnValues(run))) {
      const [bench, metric] = id.split("|");
      if (project && isNotBenchmark(project, bench)) continue;
      const entry = out[bench] ||= {metrics: {}, runs: new Set(), methods: new Set()};
      entry.metrics[metric] = (entry.metrics[metric] || 0) + 1;
      entry.runs.add(run.experience); entry.methods.add(run.method || "(unassigned)");
    }
  }
  return out;
}
function benchMain(entry) {
  return Object.keys(entry.metrics).sort((a, b) => (MEASURE.test(a) ? 0 : 1) - (MEASURE.test(b) ? 0 : 1)
    || entry.metrics[b] - entry.metrics[a] || a.localeCompare(b))[0];
}
function bestPerModel(runs, bench, metric) {
  // One row per model (experience name): its best run on this benchmark.
  const best = new Map();
  const lower = lowerIsBetter(metric);
  for (const run of runs.filter((r) => !r.live)) {
    const v = columnValues(run)[`${bench}|${metric}`];
    if (typeof v !== "number") continue;
    const kept = best.get(run.experience);
    const keptValue = kept && columnValues(kept)[`${bench}|${metric}`];
    if (!kept || (lower ? v < keptValue : v > keptValue)) best.set(run.experience, run);
  }
  return [...best.values()].sort((a, b) => {
    const va = columnValues(a)[`${bench}|${metric}`], vb = columnValues(b)[`${bench}|${metric}`];
    return lower ? va - vb : vb - va;
  });
}
function benchmarksSection(project, runs) {
  // A bento grid: one tile per benchmark, with its tasks (each with its best score); the
  // most used are wider.
  const groups = benchGroups(runs, project);
  const names = Object.keys(groups).sort((a, b) => groups[b].runs.size - groups[a].runs.size || a.localeCompare(b));
  if (!names.length) return null;
  const limit = mapState.allBenches ? names.length : 12;
  const most = groups[names[0]].runs.size;
  const taskCount = names.reduce((n, g) => n + Object.keys(groups[g].tasks).length, 0);
  const hidden = new Set(runs.filter((r) => !r.live).flatMap((r) => Object.keys(columnValues(r)).map((id) => id.split("|")[0])).filter((b) => isNotBenchmark(project, b)));
  return el("section", {}, el("h2", {}, "Benchmarks ", el("span", {class: "count"}, `${names.length} benchmark${names.length > 1 ? "s" : ""} · ${taskCount} task${taskCount > 1 ? "s" : ""} · a tile opens its sheet${hidden.size ? ` · ${hidden.size} result group${hidden.size > 1 ? "s" : ""} set apart (not_benchmarks)` : ""}`)),
    el("div", {class: "bento"}, names.slice(0, limit).map((name, i) => {
      const group = groups[name], card = cardOf(project, name);
      const data = card.dataset ? (project.cards || {})[card.dataset] || {} : {};
      const kind = kindOf(card.kind ? card : data);
      const tasks = Object.entries(group.tasks).sort((a, b) => b[1].runs.size - a[1].runs.size || a[0].localeCompare(b[0]));
      const href = `#/bench/${encodeURIComponent(project.name)}/${encodeURIComponent(name)}`;
      const wide = (i < 2 && group.runs.size * 2 >= most && names.length > 3) || tasks.length > 3;
      const best = ([id, entry]) => { const metric = taskMain(project, id, entry), top = bestPerModel(runs, id, metric)[0];
        return {metric, top, value: top ? columnValues(top)[`${id}|${metric}`] : null}; };
      const head = [el("div", {class: "tile-kind"}, el("span", {}, KINDS[kind].glyph), card.dataset ? (data.title || card.dataset) : (kind === "data" ? "benchmark" : kind)),
        el("div", {class: "tile-name"}, breakable(card.title || name)),
        card.task || card.description ? el("div", {class: "tile-task"}, richText(card.task || card.description)) : null];
      if (tasks.length === 1 && !splitBench(tasks[0][0])[1]) {           // a benchmark without tasks
        const {metric, top, value} = best(tasks[0]);
        return el("a", {class: `card tile k-${kind}${wide ? " wide" : ""}`, href}, ...head,
          el("div", {class: "tile-value"}, value === null ? "—" : number(value)),
          el("div", {class: "tile-metric"}, metric, lowerIsBetter(metric) ? " ↓" : " ↑"),
          top ? el("div", {class: "tile-model"}, "best: ", el("b", {}, modelName(top, tasks[0][0]))) : null,
          el("div", {class: "tile-foot"}, `${group.runs.size} model${group.runs.size > 1 ? "s" : ""} · ${[...group.methods].join(", ")}`));
      }
      return el("a", {class: `card tile k-${kind}${wide ? " wide" : ""}`, href}, ...head,
        el("div", {class: "tile-tasks"}, tasks.slice(0, 6).map((t) => {
          const {metric, top, value} = best(t);
          return el("div", {class: "tile-taskrow", title: `${t[0]}: best ${metric}${top ? ` by ${modelName(top, t[0])}` : ""}`},
            el("span", {class: "tt-name"}, splitBench(t[0])[1] || t[0]),
            el("span", {class: "tt-metric"}, metric), el("b", {class: "tt-value"}, value === null ? "—" : number(value)));
        }), tasks.length > 6 ? el("div", {class: "tiny faint"}, `+${tasks.length - 6} tasks`) : null),
        el("div", {class: "tile-foot"}, `${tasks.length} task${tasks.length > 1 ? "s" : ""} · ${group.runs.size} model${group.runs.size > 1 ? "s" : ""} · ${[...group.methods].join(", ")}`));
    })),
    names.length > 12 ? el("button", {class: "btn small ghost", onclick: () => { mapState.allBenches = !mapState.allBenches; renderProjectsView(); }},
      mapState.allBenches ? "Fewer" : `All ${names.length} benchmarks`) : null);
}
function modelName(run, bench) {
  // On a benchmark's sheet, a model is its name without its method and the benchmark.
  const method = run.method || "";
  let name = run.experience.startsWith(`${method}/`) ? run.experience.slice(method.length + 1) : run.experience;
  if (name.startsWith(`${bench}/`)) name = name.slice(bench.length + 1);
  return name;
}
function benchCard(project, name) {
  // What this benchmark asks, and the dataset it is measured on.
  const card = cardOf(project, name), data = card.dataset ? (project.cards || {})[card.dataset] || {} : {};
  const kind = kindOf(card.kind ? card : data);
  if (!Object.keys(card).length) return el("div", {class: "card block small muted"}, "Not described yet: ",
    el("code", {}, `useml project card ${name} --task … --dataset … --example …`), " — what the model must do, and on which data.");
  return el("div", {class: `card dcard wide k-${kind}`},
    el("div", {class: "dcard-band"}, el("span", {class: "dcard-glyph"}, KINDS[kind].glyph), el("span", {}, kind === "data" ? "benchmark" : kind),
      card.metric ? el("span", {class: "use-badge"}, `main metric: ${card.metric}`) : null),
    el("div", {class: "dcard-body two"},
      el("div", {}, card.title ? el("div", {class: "dcard-title"}, card.title) : null,
        card.task ? el("p", {class: "dcard-desc"}, el("b", {}, "Task. "), richText(card.task)) : null,
        card.description ? el("p", {class: "dcard-desc"}, richText(card.description)) : null,
        exampleBox(card), cardFacts(card)),
      card.dataset ? el("div", {class: "dcard-side"}, el("span", {class: "ex-label"}, "measured on"),
        el("div", {class: "dcard-title"}, data.title || card.dataset), data.description ? el("p", {class: "dcard-desc"}, richText(data.description)) : null,
        realExamples(card.dataset, data), exampleBox(data), cardFacts(data)) : null));
}
function renderBenchGroup(root, project, runs, name, group) {
  // A benchmark: its card, then one column per task (its main metric), one row per model.
  const base = `#/projects/${encodeURIComponent(project.name)}`;
  const tasks = Object.entries(group.tasks).sort((a, b) => b[1].runs.size - a[1].runs.size || a[0].localeCompare(b[0]));
  const cols = tasks.map(([id, entry]) => ({id, metric: taskMain(project, id, entry)}));
  const rows = new Map();                         // model -> {run (its best on the first task it has), vals}
  for (const col of cols) for (const run of bestPerModel(runs, col.id, col.metric)) {
    const model = modelName(run, name);
    const row = rows.get(model) || {model, run, vals: {}, method: run.method || "(unassigned)"};
    row.vals[col.id] = columnValues(run)[`${col.id}|${col.metric}`];
    rows.set(model, row);
  }
  // Best first: by the mean rank over the tasks a model has (then by how many it has).
  const rankOf = (row, col) => { const vs = [...rows.values()].map((r) => r.vals[col.id]).filter((v) => typeof v === "number").sort((x, y) => lowerIsBetter(col.metric) ? x - y : y - x); return vs.indexOf(row.vals[col.id]); };
  const meanRank = (row) => { const rs = cols.filter((c) => typeof row.vals[c.id] === "number").map((c) => rankOf(row, c)); return rs.length ? rs.reduce((x, y) => x + y) / rs.length : 1e9; };
  const ranked = [...rows.values()].sort((a, b) => Object.keys(b.vals).length - Object.keys(a.vals).length || meanRank(a) - meanRank(b) || a.model.localeCompare(b.model));
  const ranks = {};
  for (const col of cols) ranks[col.id] = [...new Set(ranked.map((r) => r.vals[col.id]).filter((v) => typeof v === "number"))].sort((a, b) => lowerIsBetter(col.metric) ? a - b : b - a).slice(0, 2);
  const taskHref = (id) => `#/bench/${encodeURIComponent(project.name)}/${encodeURIComponent(id)}`;
  const table = el("table", {class: "paper"},
    el("thead", {}, el("tr", {}, el("th", {class: "run-col"}, "Model"), el("th", {}, "Method"),
      cols.map((c) => el("th", {class: "result-col", title: `${c.id} · ${c.metric}\nclick: the task's sheet`},
        el("a", {href: taskHref(c.id)}, breakable(splitBench(c.id)[1] || c.id)), el("div", {class: "tiny faint"}, `${c.metric} ${lowerIsBetter(c.metric) ? "↓" : "↑"}`))))),
    el("tbody", {}, ranked.map((row) => el("tr", {onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${row.run.id}`)},
      el("td", {class: "run-col", title: row.run.experience}, row.model), el("td", {class: "small"}, row.method),
      cols.map((c) => { const v = row.vals[c.id], rank = typeof v === "number" ? ranks[c.id].indexOf(v) : -1;
        return el("td", {class: `num${rank === 0 ? " first" : rank === 1 ? " second" : ""}`}, typeof v === "number" ? number(v) : "—"); })))));
  root.replaceChildren(...[crumbs({label: "Projects", href: "#/projects"}, {label: project.name, href: base}, {label: name}),
    el("div", {class: "page-head"}, el("h1", {class: "mono"}, name), el("span", {class: "chip-note"}, `benchmark · ${tasks.length} task${tasks.length > 1 ? "s" : ""}`)),
    benchCard(project, name),
    el("section", {}, el("h2", {}, "Tasks ", el("span", {class: "count"}, "what is measured on this benchmark; open one for all its metrics")),
      el("div", {class: "task-list"}, tasks.map(([id, entry]) => { const own = (project.cards || {})[id] || {}, metric = taskMain(project, id, entry);
        return el("a", {class: "card task-row", href: taskHref(id)},
          el("div", {class: "task-row-head"}, el("b", {class: "mono"}, splitBench(id)[1] || id),
            el("span", {class: "small muted"}, `${metric} ${lowerIsBetter(metric) ? "↓" : "↑"} · ${entry.runs.size} model${entry.runs.size > 1 ? "s" : ""} · ${Object.keys(entry.metrics).length} metric${Object.keys(entry.metrics).length > 1 ? "s" : ""}`)),
          own.task || own.description ? el("div", {class: "small"}, richText(own.task || own.description))
            : el("div", {class: "tiny faint"}, "not described: ", el("code", {}, `useml project card ${id} --task …`)),
          exampleBox(own)); }))),
    el("section", {}, el("h2", {}, "Leaderboard ", el("span", {class: "count"}, "one row per model, its best run on each task; *best, second underlined")),
      el("div", {class: "card table-wrap map paper-wrap"}, table))].filter(Boolean));
}
function renderBench(root) {
  const project = projectPage.project, runs = pageRuns();
  const groups = benchGroups(runs, project);
  const group = groups[view.bench];
  if (group && !(Object.keys(group.tasks).length === 1 && group.tasks[view.bench])) return renderBenchGroup(root, project, runs, view.bench, group);
  const entry = benchmarksOf(runs)[view.bench];
  const base = `#/projects/${encodeURIComponent(project.name)}`;
  const [headName, taskName] = splitBench(view.bench);
  const out = [crumbs({label: "Projects", href: "#/projects"}, {label: project.name, href: base},
      ...(taskName && groups[headName] ? [{label: headName, href: `#/bench/${encodeURIComponent(project.name)}/${encodeURIComponent(headName)}`}, {label: taskName}] : [{label: view.bench}])),
    el("div", {class: "page-head"}, el("h1", {class: "mono"}, taskName && groups[headName] ? taskName : view.bench),
      el("span", {class: "chip-note"}, taskName && groups[headName] ? `task of ${headName}` : "benchmark")), benchCard(project, view.bench)];
  if (!entry) { out.push(el("div", {class: "card empty-now"}, "No kept run reports a score on this benchmark.")); root.replaceChildren(...out); return; }
  mapState.benchMetrics ||= {};
  const declaredMetric = cardOf(project, view.bench).metric;
  const all = Object.keys(entry.metrics).sort((a, b) => (b === declaredMetric) - (a === declaredMetric) || (MEASURE.test(a) ? 0 : 1) - (MEASURE.test(b) ? 0 : 1) || entry.metrics[b] - entry.metrics[a] || a.localeCompare(b));
  const metrics = (mapState.benchMetrics[view.bench] || all.slice(0, 6)).filter((m) => all.includes(m));
  const main = metrics[0] || benchMain(entry);
  const models = bestPerModel(runs, view.bench, main);
  const cols = metrics.map((m) => ({id: `${view.bench}|${m}`, bench: view.bench, metric: m}));
  const ranks = {};
  for (const c of cols) ranks[c.id] = [...new Set(models.map((r) => columnValues(r)[c.id]).filter((v) => typeof v === "number"))].sort((a, b) => lowerIsBetter(c.metric) ? a - b : b - a).slice(0, 2);
  const byMethod = {};
  for (const run of models) (byMethod[run.method || "(unassigned)"] ||= []).push(run);
  const methods = Object.keys(byMethod).sort((a, b) => (b === project.focus) - (a === project.focus) || a.localeCompare(b));
  const toggle = (m) => {
    const list = mapState.benchMetrics[view.bench] || [...metrics];
    mapState.benchMetrics[view.bench] = list.includes(m) ? list.filter((x) => x !== m) : [...list, m];
    if (!mapState.benchMetrics[view.bench].length) delete mapState.benchMetrics[view.bench];
    renderProjectsView();
  };
  const head = el("tr", {}, el("th", {class: "run-col"}, "Model (its best run)"), el("th", {}, "Method"),
    cols.map((c) => el("th", {class: "result-col", title: `${c.metric} — ${lowerIsBetter(c.metric) ? "lower" : "higher"} is better`}, breakable(c.metric), lowerIsBetter(c.metric) ? " ↓" : " ↑")),
    el("th", {}, "Version"), el("th", {}, "Ended"));
  const bodies = methods.map((m) => el("tbody", {}, byMethod[m].map((run) => el("tr", {class: run === models[0] ? "top-row" : "", onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${run.id}`)},
    el("td", {class: "run-col", title: `${run.experience}${run.note ? `\n${run.note}` : ""}`}, modelName(run, view.bench), run.times > 1 ? el("span", {class: "faint small"}, ` ×${run.times}`) : null),
    el("td", {class: "small"}, m === project.focus ? el("b", {}, m) : m),
    cols.map((c) => { const v = columnValues(run)[c.id], rank = typeof v === "number" ? ranks[c.id].indexOf(v) : -1;
      return el("td", {class: `num${rank === 0 ? " first" : rank === 1 ? " second" : ""}`}, typeof v === "number" ? number(v) : "–"); }),
    el("td", {class: "mono small"}, run.version ? `v${run.version}` : ""),
    el("td", {class: "small muted"}, run.ended ? ago(Date.now() / 1000 - run.ended) : "")))));
  const blocks = methods.map((m) => byMethod[m]);
  const exportText = (format) => paperExport(format, {vary: [], cols, blocks, values: columnValues, ranks});
  const copy = (format) => async (event) => {
    try { await navigator.clipboard.writeText(exportText(format)); event.target.textContent = "copied"; } catch (error) { /* no clipboard */ }
    setTimeout(() => { event.target.textContent = format === "latex" ? "Copy LaTeX" : "Copy Markdown"; }, 1500);
  };
  const datasets = [...new Set(runs.filter((r) => entry.runs.has(r.experience)).flatMap((r) => r.datasets || []))];
  out.push(el("div", {class: "kv small"},
    el("div", {}, "Models"), el("div", {}, `${models.length} (each at its best run on ${main})`),
    el("div", {}, "Methods"), el("div", {}, methods.join(", ")),
    el("div", {}, "Metrics"), el("div", {}, `${all.length}`),
    datasets.length ? el("div", {}, "Data read") : null, datasets.length ? el("div", {class: "mono"}, datasets.join(", ")) : null));
  const rest = all.filter((m) => !metrics.includes(m));
  out.push(el("section", {}, el("h2", {}, "Leaderboard ", el("span", {class: "count"}, "one row per model, at its best run; blocks by method")),
    el("div", {class: "toolbar picker"}, el("span", {class: "small muted"}, "metrics"),
      el("div", {class: "chips wrap"}, [...new Set([...all.slice(0, 10), ...metrics])].map((m) => el("button", {class: `chip${metrics.includes(m) ? " on" : ""}`, onclick: () => toggle(m)}, m))),
      rest.length > 10 ? el("select", {class: "select", onchange: (e) => e.target.value && toggle(e.target.value)}, el("option", {value: ""}, `+ ${rest.length - 10} more…`),
        rest.slice(10).map((m) => el("option", {value: m}, m))) : null),
    el("div", {class: "card table-wrap map paper-wrap"}, el("table", {class: "paper"}, el("thead", {}, head), ...bodies)),
    el("div", {class: "actions", style: {marginTop: "8px"}}, el("button", {class: "btn small", onclick: copy("latex")}, "Copy LaTeX"),
      el("button", {class: "btn small", onclick: copy("markdown")}, "Copy Markdown"))));
  root.replaceChildren(...out.filter(Boolean));
}
function latestRunsSection(project, runs) {
  const kept = runs.filter((r) => !r.live).sort((a, b) => (b.ended || 0) - (a.ended || 0)).slice(0, 10);
  if (!kept.length) return null;
  const mains = {};
  const mainOf = (m) => mains[m] ??= ((project.methods || {})[m]?.result || guessMain(runs.filter((r) => !r.live && (r.method || "(unassigned)") === m)));
  return el("section", {}, el("h2", {}, "Latest runs ", el("span", {class: "count"}, "open a method for its ablation map")),
    el("div", {class: "card table-wrap map"}, el("table", {}, el("tbody", {}, kept.map((run) => {
      // The method's main result; a run without it (recorded by hand, adopted) shows its own.
      const m = run.method || "(unassigned)", shared = mainOf(m);
      const main = typeof run.results?.[shared] === "number" ? shared : guessMain([run]) || shared;
      const value = run.results?.[main];
      return el("tr", {onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${run.id}`)},
        el("td", {}, el("div", {}, run.experience, run.times > 1 ? el("span", {class: "faint small"}, ` ×${run.times}`) : null),
           el("div", {class: "sub"}, `${m} · ${run.machine || ""}`)),
        el("td", {}, pill(run.status)),
        el("td", {class: "num", title: main || ""}, typeof value === "number" ? `${shortKey(main)} ${number(value)}` : ""),
        el("td", {class: "muted small"}, run.ended ? ago(Date.now() / 1000 - run.ended) : ""));
    })))));
}
function currentFamily(project, allRuns) {
  // Families: runs of one method that share nothing (other datasets, other protocols) are
  // compared within their family only. The choice is shared by the schema and the table.
  const families = {};
  for (const run of allRuns) (families[family(run)] ||= []).push(run);
  const names = Object.keys(families).sort((a, b) =>
    Math.max(...families[b].map((r) => r.ended || 0)) - Math.max(...families[a].map((r) => r.ended || 0)));
  const key = `${project.name}/${view.method}`;
  mapState.family ||= {};
  if (!names.includes(mapState.family[key])) {
    mapState.family[key] = names.find((n) => families[n].some((r) => Object.keys(r.results || {}).length)) || names[0];
  }
  const current = mapState.family[key];
  return {families, names, key, current, runs: names.length > 1 ? families[current] : allRuns};
}
function ablationSection(project, allRuns, {scope}) {
  const {families, names, key, current, runs} = currentFamily(project, allRuns);
  const withMethod = runs;
  const all = varying(withMethod);
  const fixed = all.fixed;
  // At most MAX_FACTORS columns: the factors most runs have, with the fewest distinct values.
  const coverage = (k) => withMethod.filter((r) => r.factors?.[k] !== undefined && r.factors?.[k] !== null).length;
  const distinct = (k) => new Set(withMethod.map((r) => JSON.stringify(r.factors?.[k] ?? null))).size;
  // Real changes first (two runs set different values), then a value set or left out.
  const real = (k) => new Set(withMethod.filter((r) => r.factors?.[k] !== undefined && r.factors?.[k] !== null)
    .map((r) => JSON.stringify(r.factors[k]))).size > 1 ? 0 : 1;
  const ranked = [...all.vary].sort((a, b) => real(a) - real(b) || coverage(b) - coverage(a) || distinct(a) - distinct(b) || a.localeCompare(b));
  // Columns that always hold the same values as another are one column ("+1 same").
  const twins = {};
  const unique = [];
  for (const k of ranked) {
    const signature = JSON.stringify(withMethod.map((r) => r.factors?.[k] ?? null));
    const first = unique.find((u) => u.signature === signature);
    if (first) (twins[first.key] ||= []).push(k); else unique.push({key: k, signature});
  }
  const distinctRanked = unique.map((u) => u.key);
  const realOnes = distinctRanked.filter((k) => real(k) === 0);
  const vary = (mapState.allFactors ? distinctRanked : (realOnes.length ? realOnes : distinctRanked).slice(0, MAX_FACTORS)).sort();
  const hiddenFactors = all.vary.length - vary.length;
  // The method's main result when this family has it, else the family's own.
  const methodMain = primaryOf(project, allRuns);
  const primary = runs.some((r) => typeof r.results?.[methodMain] === "number") ? methodMain : primaryOf(project, runs);
  // ── the table: components, then scores by benchmark and metric ──
  const columns = benchColumns(runs, primary);
  const chosen = chooseColumns(columns, `${key}/${current}`, primary);
  const values = (run) => columnValues(run);                      // "bench|metric" → value
  const firstCol = chosen.cols[0];
  const score = (run) => firstCol ? values(run)[firstCol.id] : undefined;
  const lowerCol = (col) => lowerIsBetter(col.metric);
  // Rows in blocks by the main component (the factor with the fewest distinct values).
  const blockKey = vary.filter((k) => distinct(k) > 1).sort((a, b) => distinct(a) - distinct(b) || coverage(b) - coverage(a))[0];
  const better = (a, b) => {
    const va = score(a), vb = score(b);
    if (typeof va !== "number") return 1;
    if (typeof vb !== "number") return -1;
    return firstCol && lowerCol(firstCol) ? va - vb : vb - va;
  };
  const scored = (run) => chosen.cols.some((c) => typeof values(run)[c.id] === "number");
  const unscored = chosen.cols.length ? runs.filter((r) => !r.live && !scored(r)) : [];
  const ordered = [...runs].filter((r) => mapState.showUnscored || !unscored.includes(r))
    .sort((a, b) => (a.live !== b.live ? (a.live ? -1 : 1) : better(a, b)));
  const blocks = [];
  if (blockKey && !mapState.flat) {
    const index = new Map();
    for (const run of ordered) {
      const value = JSON.stringify(run.factors?.[blockKey] ?? null);
      if (!index.has(value)) { index.set(value, []); blocks.push(index.get(value)); }
      index.get(value).push(run);
    }
  } else blocks.push(ordered);
  // Best (bold) and second best (underlined) of each column; the best row is highlighted.
  const ranks = {};
  for (const col of chosen.cols) {
    const sortedValues = [...new Set(runs.map((r) => values(r)[col.id]).filter((v) => typeof v === "number"))]
      .sort((a, b) => lowerCol(col) ? a - b : b - a);
    ranks[col.id] = sortedValues.slice(0, 2);
  }
  const topRun = ordered.find((r) => !r.live && typeof score(r) === "number");
  const oracles = scope === "method" ? oracleRows(project, chosen.cols) : [];
  const benches = [...new Set(chosen.cols.map((c) => c.bench))];
  const head1 = el("tr", {}, el("th", {rowspan: "2", class: "run-col"}, "Run"),
    vary.length ? el("th", {colspan: String(vary.length), class: "group-head group-end"}, "Components") : null,
    benches.map((b) => el("th", {colspan: String(chosen.cols.filter((c) => c.bench === b).length), class: "group-head group-end", title: b}, breakable(taskLabel(b)))));
  const head2 = el("tr", {},
    vary.map((k, i) => el("th", {class: `factor-col${i === vary.length - 1 ? " group-end" : ""}`, title: `${k}${twins[k] ? `\nsame values: ${twins[k].join(", ")}` : ""}`},
      breakable(shortKey(k)), twins[k] ? el("div", {class: "faint tiny"}, `+${twins[k].length} same`) : null)),
    chosen.cols.map((c) => el("th", {class: `result-col${c === chosen.cols.filter((x) => x.bench === c.bench).slice(-1)[0] ? " group-end" : ""}`,
      title: `${c.bench} · ${c.metric} — ${lowerCol(c) ? "lower" : "higher"} is better (click ↑↓ to switch)`},
      breakable(c.metric), el("button", {class: "dir", onclick: (e) => { e.stopPropagation(); flipped[c.metric] = !flipped[c.metric]; prefs.set("flipped", flipped); renderProjectsView(); }}, lowerCol(c) ? "↓" : "↑"))));
  const bodies = blocks.map((rows) => el("tbody", {}, rows.map((run) => {
    const vals = values(run);
    const cells = [el("td", {class: "run-col", title: run.note || run.experience},
      el("div", {}, shortName(run.experience), run.times > 1 ? el("span", {class: "faint small"}, ` ×${run.times}`) : null,
         run.status !== "done" ? el("span", {class: `small st-${run.status}`, style: {color: "var(--c)"}}, ` · ${LABELS[run.status] || run.status}`) : null))];
    vary.forEach((k, i) => cells.push(el("td", {class: `factor${i === vary.length - 1 ? " group-end" : ""}`}, mark(run.factors?.[k]))));
    for (const c of chosen.cols) {
      const v = vals[c.id];
      const rank = typeof v === "number" ? ranks[c.id].indexOf(v) : -1;
      const last = c === chosen.cols.filter((x) => x.bench === c.bench).slice(-1)[0];
      cells.push(el("td", {class: `num${rank === 0 ? " first" : rank === 1 ? " second" : ""}${last ? " group-end" : ""}`}, typeof v === "number" ? number(v) : "–"));
    }
    return el("tr", {class: run === topRun ? "top-row" : "", onclick: () => run.live ? go(`#/exp/${encodeURIComponent(run.alias)}/${encodeURIComponent(run.experience)}`)
      : go(`#/run/${encodeURIComponent(project.name)}/${run.id}`)}, cells);
  })));
  // The oracle of each reference method: its best score per column, from any of its runs.
  const oracleBody = oracles.length ? el("tbody", {class: "oracle"}, oracles.map((o) => el("tr", {},
    el("td", {class: "run-col", title: `the best score of each column among the runs of ${o.method}, whichever run it is`}, `best of ${o.method}`),
    vary.length ? el("td", {colspan: String(vary.length), class: "group-end"}) : null,
    chosen.cols.map((c) => {
      const v = o.best[c.id], ours = ranks[c.id][0];
      const beats = typeof v === "number" && typeof ours === "number" && (lowerCol(c) ? v < ours : v > ours);
      const last = c === chosen.cols.filter((x) => x.bench === c.bench).slice(-1)[0];
      return el("td", {class: `num${beats ? " beats" : ""}${last ? " group-end" : ""}`, title: o.from[c.id] ? o.from[c.id].experience : "",
        style: o.from[c.id] ? {cursor: "pointer"} : null, onclick: o.from[c.id] ? () => go(`#/run/${encodeURIComponent(project.name)}/${o.from[c.id].id}`) : null},
        typeof v === "number" ? number(v) : "–");
    })))) : null;
  const table = el("table", {class: "paper"}, el("thead", {}, head1, head2), ...bodies, oracleBody);
  const fixedText = fixed.filter((k) => !isPlumbing(k, null)).slice(0, 12).map((k) => `${shortKey(k)} = ${show(withMethod.find((r) => r.factors && k in r.factors)?.factors[k])}`).join(" · ");
  const chips = names.length > 1 ? el("div", {class: "toolbar"}, el("span", {class: "small muted"}, "family"),
    el("div", {class: "chips"}, names.map((n) => el("button", {class: `chip${n === current ? " on" : ""}`, title: `runs named ${view.method}/${n}/…`,
      onclick: () => { mapState.family[key] = n; mapState.cell = null; renderProjectsView(); }},
      `${n} · ${families[n].length}`)))) : null;
  const picker = (label, all, on, toggle) => {
    // The 10 most relevant (and those chosen) as chips; the others in a list.
    if (all.length < 2) return null;
    const shown = [...new Set([...all.slice(0, 10), ...on])];
    const rest = all.filter((x) => !shown.includes(x));
    const more = rest.length ? el("select", {class: "select", onchange: (e) => { if (e.target.value) toggle(e.target.value); }},
      el("option", {value: ""}, `+ ${rest.length} more…`), rest.map((x) => el("option", {value: x}, x))) : null;
    return el("div", {class: "toolbar picker"}, el("span", {class: "small muted"}, label),
      el("div", {class: "chips wrap"}, shown.map((x) => el("button", {class: `chip${on.includes(x) ? " on" : ""}`, title: x, onclick: () => toggle(x)}, shortBench(x)))), more);
  };
  const toggle = (field) => (x) => {
    const state = chosen.state;
    const list = state[field] || [...chosen[field]];
    state[field] = list.includes(x) ? list.filter((y) => y !== x) : [...list, x];
    if (!state[field].length) delete state[field];
    renderProjectsView();
  };
  const noResults = !chosen.cols.length;
  const exportText = (format) => paperExport(format, {vary, cols: chosen.cols, blocks, values, ranks, twins, oracles});
  const copy = (format) => async (event) => {
    try { await navigator.clipboard.writeText(exportText(format)); event.target.textContent = "copied"; }
    catch (error) { toast(`The ${format} table:`, null); }
    setTimeout(() => { event.target.textContent = format === "latex" ? "Copy LaTeX" : "Copy Markdown"; }, 1500);
  };
  const section = el("section", {},
    el("h2", {}, "Ablation table", el("span", {class: "count"}, "the components that change, then the scores per benchmark")),
    chips,
    picker("benchmarks", chosen.allBenches, chosen.benches, toggle("benches")),
    picker("metrics", chosen.allMetrics, chosen.metrics, toggle("metrics")),
    noResults ? el("div", {class: "small muted", style: {marginBottom: "8px"}}, "These runs report no score (data preparation?): only their components are compared.") : null,
    el("div", {class: "card table-wrap map paper-wrap"}, table),
    el("div", {class: "map-notes small muted"},
      fixed.length ? el("div", {}, el("b", {}, "Same in every run: "), fixedText, fixed.length > 12 ? ` … (+${fixed.length - 12})` : "") : null,
      el("div", {class: "actions"},
        hiddenFactors > 0 || mapState.allFactors ? el("button", {class: "btn small ghost", onclick: () => { mapState.allFactors = !mapState.allFactors; renderProjectsView(); }},
          mapState.allFactors ? `The ${MAX_FACTORS} main components` : `${hiddenFactors} more components`) : null,
        unscored.length ? el("button", {class: "btn small ghost", onclick: () => { mapState.showUnscored = !mapState.showUnscored; renderProjectsView(); }},
          mapState.showUnscored ? "Hide runs without scores" : `${unscored.length} run${unscored.length > 1 ? "s" : ""} without scores here`) : null,
        blockKey ? el("button", {class: "btn small ghost", onclick: () => { mapState.flat = !mapState.flat; renderProjectsView(); }},
          mapState.flat ? `Group by ${shortKey(blockKey)}` : "One block") : null,
        el("button", {class: "btn small", onclick: copy("latex")}, "Copy LaTeX"),
        el("button", {class: "btn small", onclick: copy("markdown")}, "Copy Markdown")),
      el("div", {}, el("b", {}, "Bold"), ": best per column, ", el("u", {}, "underlined"), ": second best; the highlighted row is the best on the first column.",
        blockKey && !mapState.flat ? ` Blocks: by ${shortKey(blockKey)}.` : "", " Click a row for the run.",
        oracles.length ? ` In italics, under the table: the best score of each reference method (status "reference" or "baseline") on each column, taken from any of its runs; dark when it beats this table's best.` : "")));
  // Correlations on the same columns.
  const tableRuns = runs.map((r) => ({...r, results: Object.fromEntries(chosen.cols.map((c) => [`${shortBench(c.bench)} · ${c.metric}`, values(r)[c.id]]).filter(([, v]) => typeof v === "number"))}));
  const correlations = correlationSection(tableRuns, vary, chosen.cols.slice(0, 6).map((c) => `${shortBench(c.bench)} · ${c.metric}`));
  return el("div", {class: "stack"}, section, correlations);
}

// ── benchmarks: where a score was measured, read from its key or the run's name ──
const GENERIC = new Set(["metrics", "metric", "results", "result", "scores", "score", "eval", "evaluation",
                         "test", "val", "valid", "report", "summary", "final", "output", "outputs"]);
// ── scores declared by the project ([project] scores): the same rule as useml.projects ──
const scoreCache = new Map();                       // the patterns' text -> compiled
function compiledScores(project) {
  const patterns = (project && project.scores) || [];
  const text = JSON.stringify(patterns);
  if (!scoreCache.has(text)) scoreCache.set(text, patterns.map((pattern) => {
    const [keyText, runText] = pattern.split(" @ ").map((x) => x.trim());
    const fixed = {};
    const regex = (t) => {
      const names = [];
      let out = "", at = 0;
      for (const m of t.matchAll(/\{(\w+)=([^}]*)\}|\{(\w+)(\.\.\.)?\}|\*/g)) {
        out += t.slice(at, m.index).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        if (m[1]) { fixed[m[1]] = m[2]; names.push(m[1]); }
        else if (m[0] === "*") out += "[^./]+";
        else { names.push(m[3]); out += `(?<${m[3]}>${m[4] ? ".+?" : "[^./]+"})`; }
        at = m.index + m[0].length;
      }
      return {re: new RegExp(`^${out}${t.slice(at).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`), names};
    };
    try {
      const key = regex(keyText), run = runText ? regex(runText) : null;
      const all = [...key.names, ...(run ? run.names : [])];
      return all.includes("benchmark") && all.includes("metric") ? {key: key.re, run: run && run.re, fixed} : null;
    } catch (error) { return null; }
  }).filter(Boolean));
  return scoreCache.get(text);
}
function matchFields(compiled, key, experience) {
  for (const c of compiled) {
    const found = c.key.exec(key);
    if (!found) continue;
    const fields = {...c.fixed, ...found.groups};
    if (c.run) { const named = c.run.exec(experience || ""); if (!named) continue; Object.assign(fields, named.groups); }
    return fields;
  }
  return null;
}
// One step that scores N models (a pattern with {model}): each model is a row of its own,
// the same rule as useml.projects.by_model.
function byModel(runs, project) {
  const compiled = compiledScores(project);
  if (!compiled.length) return runs;
  const methods = project.methods || {};
  const out = [];
  for (const run of runs) {
    const groups = {};
    for (const [key, value] of Object.entries(run.results || {})) {
      if (typeof value !== "number") continue;
      const fields = matchFields(compiled, key, run.experience);
      if (fields && fields.model) (groups[fields.model] ||= {})[key] = value;
    }
    const models = Object.keys(groups).sort();
    if (!models.length) { out.push(run); continue; }
    const taken = new Set(models.flatMap((m) => Object.keys(groups[m])));
    out.push({...run, results: Object.fromEntries(Object.entries(run.results).filter(([k]) => !taken.has(k))), models});
    for (const model of models) out.push({...run, id: `${run.id}~${model}`, of: run.id, model, label: model,
      method: model in methods ? model : run.method, tags: {...(run.tags || {}), label: model}, results: groups[model]});
  }
  return out;
}
function matchScore(compiled, key, experience) {
  const fields = matchFields(compiled, key, experience);
  if (fields) {
    let bench = fields.benchmark + (fields.task ? `/${fields.task}` : "");
    const settings = Object.entries(fields).filter(([k]) => !["benchmark", "task", "metric", "model", "_"].includes(k)).sort((a, b) => a[0].localeCompare(b[0]));
    if (settings.length) bench += ` [${settings.map(([k, v]) => `${k}=${v}`).join(", ")}]`;
    return {bench, metric: fields.metric};
  }
  return null;
}
function benchOf(run, key) {
  const compiled = compiledScores(projectPage?.project);
  if (compiled.length) return matchScore(compiled, key, run.experience);   // declared: only these
  // `step.<benchmark…>.metric`; when the middle says nothing ("metrics"), the benchmark is the
  // run's name without its method and its last part (the model): "flowers/classify/knn" → "flowers/classify".
  if (key.endsWith(".last") || key.endsWith(".best")) return null;      // training curves
  const parts = key.split(".");
  if (parts.length < 2) return null;
  const metric = parts[parts.length - 1];
  if (COUNT.test(metric)) return null;
  const middle = parts.slice(1, -1).filter((p) => !GENERIC.has(p.toLowerCase()));
  if (middle.length) return {bench: middle.join("."), metric};
  const method = run.method || "";
  const short = run.experience.startsWith(`${method}/`) ? run.experience.slice(method.length + 1) : run.experience;
  const names = short.split("/");
  return {bench: names.length > 1 ? names.slice(0, -1).join("/") : (parts[0] || "·"), metric};
}
function oracleRows(project, cols) {
  // The methods declared as references (their status says "reference" or "baseline"), other
  // than the one shown: for each, its best value on each column, and the run it comes from.
  if (!cols.length) return [];
  const methods = Object.entries(project.methods || {})
    .filter(([name, m]) => name !== view.method && /reference|baseline/i.test(String(m.status || ""))).map(([name]) => name);
  const runs = pageRuns().filter((r) => !r.live);
  return methods.map((method) => {
    const best = {}, from = {};
    for (const run of runs.filter((r) => r.method === method)) {
      const vals = columnValues(run);
      for (const c of cols) {
        const v = vals[c.id];
        if (typeof v !== "number") continue;
        if (best[c.id] === undefined || (lowerIsBetter(c.metric) ? v < best[c.id] : v > best[c.id])) { best[c.id] = v; from[c.id] = run; }
      }
    }
    return {method, best, from};
  }).filter((o) => Object.keys(o.best).length);
}
function columnValues(run) {
  if (run._columns) return run._columns;
  const out = {};
  for (const [key, value] of Object.entries(run.results || {})) {
    if (typeof value !== "number") continue;
    const where = benchOf(run, key);
    if (where) out[`${where.bench}|${where.metric}`] = value;
  }
  Object.defineProperty(run, "_columns", {value: out, enumerable: false});
  return out;
}
function benchColumns(runs) {
  const count = {};
  for (const run of runs) for (const id of Object.keys(columnValues(run))) count[id] = (count[id] || 0) + 1;
  return Object.entries(count).map(([id, n]) => { const [bench, metric] = id.split("|"); return {id, bench, metric, n}; });
}
function chooseColumns(columns, stateKey, primary) {
  // Default: the main result's metric on every benchmark that has it (a paper's main table);
  // a single benchmark: its metrics. Chips change both.
  mapState.columns ||= {};
  const state = mapState.columns[stateKey] ||= {};
  const coverage = (field, value) => columns.filter((c) => c[field] === value).reduce((a, c) => a + c.n, 0);
  const allBenches = [...new Set(columns.map((c) => c.bench))].sort((a, b) => coverage("bench", b) - coverage("bench", a) || a.localeCompare(b));
  const allMetrics = [...new Set(columns.map((c) => c.metric))].sort((a, b) =>
    (MEASURE.test(a) ? 0 : 1) - (MEASURE.test(b) ? 0 : 1) || coverage("metric", b) - coverage("metric", a) || a.localeCompare(b));
  const mainMetric = primary ? primary.split(".").pop() : null;
  let metrics = state.metrics?.filter((m) => allMetrics.includes(m));
  let benches = state.benches?.filter((b) => allBenches.includes(b));
  if (!metrics?.length) {
    metrics = allBenches.length === 1 ? allMetrics.slice(0, 6)
      : [allMetrics.includes(mainMetric) ? mainMetric : allMetrics[0]].filter(Boolean);
  }
  if (!benches?.length) benches = allBenches.filter((b) => columns.some((c) => c.bench === b && metrics.includes(c.metric))).slice(0, 8);
  const cols = [];
  for (const bench of benches) for (const metric of metrics) {
    const found = columns.find((c) => c.bench === bench && c.metric === metric);
    if (found) cols.push(found);
  }
  return {cols, benches, metrics, allBenches, allMetrics, state};
}
function shortBench(name) {
  const parts = name.split(".");
  return parts.length > 2 ? `…${parts.slice(-2).join(".")}` : name;
}
function mark(value) {
  if (value === true) return el("span", {class: "yes"}, "✓");
  if (value === false) return el("span", {class: "no"}, "×");
  if (value === null || value === undefined) return el("span", {class: "faint"}, "–");
  return cell(value);
}
function paperExport(format, {vary, cols, blocks, values, ranks, oracles = []}) {
  const text = (v) => v === true ? (format === "latex" ? "\\checkmark" : "✓") : v === false ? (format === "latex" ? "$\\times$" : "×")
    : v === null || v === undefined ? (format === "latex" ? "--" : "–") : show(v);
  const esc = (t) => format === "latex" ? String(t).replace(/([_%&#$])/g, "\\$1") : String(t).replace(/\|/g, "\\|");
  const score = (col, run) => {
    const v = values(run)[col.id];
    if (typeof v !== "number") return format === "latex" ? "--" : "–";
    const rank = ranks[col.id].indexOf(v), shown = number(v);
    if (format === "latex") return rank === 0 ? `\\textbf{${shown}}` : rank === 1 ? `\\underline{${shown}}` : shown;
    return rank === 0 ? `**${shown}**` : rank === 1 ? `_${shown}_` : shown;
  };
  const benches = [...new Set(cols.map((c) => c.bench))];
  if (format === "markdown") {
    const name = (run) => view.kind === "bench" ? modelName(run, view.bench) : shortName(run.experience);
    const header = [view.kind === "bench" ? "Model" : "Run", ...vary.map(shortKey), ...cols.map((c) => `${shortBench(c.bench)} ${c.metric}`)];
    const lines = [`| ${header.map(esc).join(" | ")} |`, `|${header.map(() => "---").join("|")}|`];
    for (const rows of blocks) for (const run of rows) lines.push(`| ${[esc(name(run)), ...vary.map((k) => esc(text(run.factors?.[k]))), ...cols.map((c) => score(c, run))].join(" | ")} |`);
    for (const o of oracles) lines.push(`| ${[`_${esc(o.label || `best of ${o.method}`)}_`, ...vary.map(() => ""), ...cols.map((c) => typeof o.best[c.id] === "number" ? `_${number(o.best[c.id])}_` : "–")].join(" | ")} |`);
    return lines.join("\n") + "\n";
  }
  const spec = `l${"c".repeat(vary.length)}${benches.map((b) => "c".repeat(cols.filter((c) => c.bench === b).length)).join("")}`;
  const lines = ["\\begin{tabular}{" + spec + "}", "\\toprule"];
  const top = ["", vary.length ? `\\multicolumn{${vary.length}}{c}{Components}` : null,
               ...benches.map((b) => `\\multicolumn{${cols.filter((c) => c.bench === b).length}}{c}{${esc(shortBench(b))}}`)].filter((x) => x !== null);
  lines.push(top.join(" & ") + " \\\\");
  const name = (run) => view.kind === "bench" ? modelName(run, view.bench) : shortName(run.experience);
  lines.push([view.kind === "bench" ? "Model" : "Run", ...vary.map((k) => esc(shortKey(k))), ...cols.map((c) => esc(c.metric))].join(" & ") + " \\\\");
  blocks.forEach((rows, i) => {
    lines.push("\\midrule");
    for (const run of rows) lines.push([esc(name(run)), ...vary.map((k) => esc(text(run.factors?.[k]))), ...cols.map((c) => score(c, run))].join(" & ") + " \\\\");
  });
  if (oracles.length) {
    lines.push("\\midrule");
    for (const o of oracles) lines.push([`\\textit{${esc(o.label || `best of ${o.method}`)}}`, ...vary.map(() => ""),
      ...cols.map((c) => typeof o.best[c.id] === "number" ? `\\textit{${number(o.best[c.id])}}` : "--")].join(" & ") + " \\\\");
  }
  lines.push("\\bottomrule", "\\end{tabular}");
  return lines.join("\n") + "\n";
}

function correlationSection(runs, factors, results) {
  const kept = runs.filter((r) => !r.live);
  if (kept.length < 3 || !factors.length || !results.length) {
    return kept.length && factors.length ? el("div", {class: "small muted"}, "Correlations appear from 3 runs that differ by a factor.") : null;
  }
  const head = el("tr", {}, el("th", {}, "factor ↓ · result →"), results.map((k) => el("th", {class: "result-col", title: k}, k)));
  factors = factors.filter((factor) => results.some((result) => association(kept, factor, result)));
  if (!factors.length) return el("div", {class: "small muted"}, "No factor varies over 3 runs with results yet: no correlation to show.");
  const rows = factors.map((factor) => el("tr", {}, el("td", {class: "factor-name"}, factor), results.map((result) => {
    const link = association(kept, factor, result);
    if (!link) return el("td", {class: "num faint"}, "·");
    const better = link.kind === "r" ? (lowerIsBetter(result) ? -link.value : link.value) : null;
    const td = el("td", {class: "num corr", title: link.kind === "r"
        ? `r = ${link.value.toFixed(2)} over ${link.n} runs: when ${factor} grows, ${result} ${link.value > 0 ? "grows" : "shrinks"} (${better > 0 ? "better" : "worse"})`
        : `η = ${link.value.toFixed(2)} over ${link.n} runs: how much the choice of ${factor} explains ${result} (0: not at all, 1: entirely)`,
      onclick: () => { mapState.cell = {factor, result}; renderProjectsView(); }},
      link.kind === "r" ? `${link.value > 0 ? "+" : "−"}${Math.abs(link.value).toFixed(2)}` : `η ${link.value.toFixed(2)}`);
    const strength = Math.round(Math.abs(link.value) * 55);
    td.style.background = link.kind === "r" ? `color-mix(in srgb, var(${better > 0 ? "--ok" : "--bad"}) ${strength}%, transparent)`
                                            : `color-mix(in srgb, var(--accent) ${strength}%, transparent)`;
    if (mapState.cell && mapState.cell.factor === factor && mapState.cell.result === result) td.classList.add("on");
    return td;
  })));
  const out = el("section", {}, el("h2", {}, "Correlations ", el("span", {class: "count"}, "how each factor goes with each result")),
    el("div", {class: "card table-wrap map"}, el("table", {}, el("thead", {}, head), el("tbody", {}, rows))),
    el("div", {class: "small muted map-notes"}, "r: from −1 to +1, for numbers (green: more of the factor, better result). η: from 0 to 1, for choices among names. A few runs only give a hint, not a proof. Click a cell to see the runs."));
  if (mapState.cell) {
    const link = association(kept, mapState.cell.factor, mapState.cell.result);
    if (link) out.append(el("div", {class: "card block"}, el("h4", {}, `${mapState.cell.result} against ${mapState.cell.factor} · ${link.n} runs`), scatter(link, mapState.cell)));
  }
  return out;
}
function scatter(link, cell) {
  const w = 640, h = 220, left = 46, right = 12, top = 10, bottom = 30;
  const numeric = link.kind === "r";
  const levels = numeric ? null : Object.keys(link.groups);
  const xs = link.pairs.map((p) => numeric ? Number(p[0]) : levels.indexOf(JSON.stringify(p[0])));
  const ys = link.pairs.map((p) => p[1]);
  const [minX, maxX] = numeric ? [Math.min(...xs), Math.max(...xs)] : [-.5, levels.length - .5];
  const [minY, maxY] = [Math.min(...ys), Math.max(...ys)];
  const px = (x) => left + (maxX === minX ? .5 : (x - minX) / (maxX - minX)) * (w - left - right);
  const py = (y) => top + (1 - (maxY === minY ? .5 : (y - minY) / (maxY - minY))) * (h - top - bottom);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("class", "scatter");
  let html = `<path d="M${left},${top} V${h - bottom} H${w - right}" fill="none" stroke="var(--rule)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
  if (!numeric) {
    levels.forEach((level, i) => {
      const group = link.groups[level], mean = group.reduce((a, b) => a + b, 0) / group.length;
      html += `<line x1="${px(i) - 26}" x2="${px(i) + 26}" y1="${py(mean)}" y2="${py(mean)}" stroke="var(--text)" stroke-width="2"/>`;
    });
  }
  link.pairs.forEach((p, i) => {
    const jitter = numeric ? 0 : ((i * 37) % 17 - 8);
    html += `<circle cx="${px(xs[i]) + jitter}" cy="${py(ys[i])}" r="5" fill="var(--accent)" fill-opacity=".75"><title></title></circle>`;
  });
  svg.innerHTML = html;
  [...svg.querySelectorAll("title")].forEach((t, i) => { t.textContent = `${shortName(link.pairs[i][2].experience)}: ${show(link.pairs[i][0])} → ${number(ys[i])}`; });
  const label = (text, x, y, anchor) => {
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", x); t.setAttribute("y", y); t.setAttribute("font-size", "11"); t.setAttribute("text-anchor", anchor);
    t.setAttribute("fill", "var(--muted)"); t.textContent = text; svg.append(t);
  };
  label(number(maxY), left - 6, top + 8, "end"); label(number(minY), left - 6, h - bottom, "end");
  if (numeric) { label(number(minX), left, h - 10, "start"); label(number(maxX), w - right, h - 10, "end"); }
  else levels.forEach((level, i) => label(show(JSON.parse(level)).slice(0, 22), px(i), h - 10, "middle"));
  return svg;
}

function curvesSection(runs) {
  // Running runs first (drawn thicker, "live"), then the most recent kept ones.
  const withCurves = runs.filter((r) => r.curves && Object.keys(r.curves).length);
  const keys = new Set();
  for (const run of withCurves) for (const [step, points] of Object.entries(run.curves)) for (const p of points) for (const k of Object.keys(p)) if (k !== "step") keys.add(`${step}::${k}`);
  if (!keys.size) return null;
  const list = [...keys].sort();
  const current = list.includes(mapState.curve) ? mapState.curve : list[0];
  const [step, metric] = current.split("::");
  const series = withCurves.map((run) => ({run, points: (run.curves[step] || []).filter((p) => typeof p[metric] === "number").map((p) => [p.step, p[metric]])}))
    .filter((s) => s.points.length > 1).slice(0, 8);
  const select = el("select", {class: "select", onchange: (e) => { mapState.curve = e.target.value; renderProjectsView(); }},
    list.map((k) => el("option", {value: k, selected: k === current ? "selected" : null}, k.replace("::", " · "))));
  const live = series.filter((s) => s.run.live).length;
  const box = el("div", {class: "card block"}, el("div", {class: "toolbar"}, el("label", {class: "inline-label"}, "curve", select),
    el("span", {class: "small muted"}, [live ? `${live} running (updated every refresh)` : null,
      series.length < withCurves.length ? `the ${series.length} most recent runs that have it` : null].filter(Boolean).join(" · "))));
  if (series.length) {
    const all = series.flatMap((s) => s.points);
    const minX = Math.min(...all.map((p) => p[0])), maxX = Math.max(...all.map((p) => p[0]));
    const minY = Math.min(...all.map((p) => p[1])), maxY = Math.max(...all.map((p) => p[1]));
    const w = 640, h = 220, left = 52, right = 12, top = 10, bottom = 26;
    const px = (x) => left + (maxX === minX ? .5 : (x - minX) / (maxX - minX)) * (w - left - right);
    const py = (y) => top + (1 - (maxY === minY ? .5 : (y - minY) / (maxY - minY))) * (h - top - bottom);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("class", "scatter");
    const tick = (text, x, y, anchor) => `<text x="${x}" y="${y}" font-size="11" text-anchor="${anchor}" fill="var(--muted)">${esc(text)}</text>`;
    svg.innerHTML = `<path d="M${left},${top} V${h - bottom} H${w - right}" fill="none" stroke="var(--rule)" stroke-width="1" vector-effect="non-scaling-stroke"/>` + tick(number(maxY), left - 6, top + 8, "end") + tick(number(minY), left - 6, h - bottom, "end") +
      tick(`step ${number(minX)}`, left, h - 8, "start") + tick(number(maxX), w - right, h - 8, "end") + series.map((s, i) => {
      const path = s.points.map(([x, y], j) => `${j ? "L" : "M"}${px(x).toFixed(1)},${py(y).toFixed(1)}`).join(" ");
      const [lx, ly] = s.points[s.points.length - 1];
      return `<path d="${path}" fill="none" stroke="${PALETTE[i % PALETTE.length]}" stroke-width="${s.run.live ? 3 : 1.8}" vector-effect="non-scaling-stroke"/>` +
        (s.run.live ? `<circle cx="${px(lx).toFixed(1)}" cy="${py(ly).toFixed(1)}" r="4" fill="${PALETTE[i % PALETTE.length]}"/>` : "");
    }).join("");
    box.append(svg, el("div", {class: "legend"}, series.map((s, i) => el("span", {}, el("i", {style: {background: PALETTE[i % PALETTE.length]}}),
      `${shortName(s.run.experience)}${s.run.live ? " · live" : ""} · ${number(s.points[s.points.length - 1][1])}`))),
      el("div", {class: "tiny muted"}, `${metric}: ${number(minY)} to ${number(maxY)} · step ${number(minX)} to ${number(maxX)}`));
  }
  return el("section", {}, el("h2", {}, "Curves ", el("span", {class: "count"}, "the runs side by side")), box);
}


// ── paper tables: the runs tagged paper="tab3" (useml.projects._paper) ────────────────
function paperTags(run) {
  const value = (run.tags || {}).paper;
  if (value === undefined || value === null) return [];
  return (Array.isArray(value) ? value : String(value).split(",")).map((t) => String(t).trim()).filter(Boolean);
}
function paperTables(runs) {
  const out = {};
  for (const run of [...runs].filter((r) => !r.live).sort((a, b) => (b.ended || 0) - (a.ended || 0)))
    for (const tag of paperTags(run)) {
      out[tag] ||= [];
      if (!out[tag].some((r) => r.experience === run.experience)) out[tag].push(run);
    }
  return out;
}
const OURS_STATUS = /ours|active|idea|proposed|main/i;
function paperRows(project, rows, anonymous) {
  // The same rules as `useml project paper`: columns most rows have, best in bold.
  const leaf = (k) => (k.endsWith(".last") || k.endsWith(".best") ? k.slice(0, -5) : k).split(".").pop();
  const seen = [];
  for (const r of rows) for (const k of Object.keys(r.results || {})) if (!seen.includes(k)) seen.push(k);
  const cols = seen.filter((k) => rows.filter((r) => k in (r.results || {})).length * 2 >= rows.length && !COUNT.test(leaf(k))
    && !(k.endsWith(".last") && seen.includes(k.slice(0, -5) + ".best"))).slice(0, 12);
  const ours = (r) => r.method && (r.method === project.focus || OURS_STATUS.test(((project.methods || {})[r.method] || {}).status || ""));
  let nOurs = 0, nBase = 0;
  const labelled = rows.map((r) => {
    const tags = r.tags || {};
    let label;
    if (anonymous && ours(r)) { nOurs++; label = tags.anonymous_label || (nOurs === 1 ? "Ours" : `Ours (${nOurs})`); }
    else if (anonymous) { if (!(tags.anonymous_label || tags.label)) nBase++; label = tags.anonymous_label || tags.label || `Baseline ${String.fromCharCode(64 + nBase)}`; }
    else label = tags.label || r.experience;
    return {run: r, label, cite: anonymous ? null : tags.cite};
  });
  const ranks = {};
  for (const k of cols) ranks[k] = [...new Set(rows.map((r) => r.results?.[k]).filter((v) => typeof v === "number"))]
    .sort((a, b) => lowerIsBetter(k) ? a - b : b - a).slice(0, 2);
  return {cols, rows: labelled, ranks};
}
function paperText(format, name, table, anonymous) {
  const short = (k) => k.split(".").slice(-2).join(".");
  const cell = (k, r) => {
    const v = r.run.results?.[k];
    if (typeof v !== "number") return format === "latex" ? "--" : "–";
    const rank = table.ranks[k].indexOf(v), text = number(v);
    if (format === "latex") return rank === 0 ? `\\textbf{${text}}` : rank === 1 ? `\\underline{${text}}` : text;
    return rank === 0 ? `**${text}**` : rank === 1 ? `_${text}_` : text;
  };
  if (format === "markdown") {
    const header = ["Method", ...table.cols.map(short)];
    return [`| ${header.join(" | ")} |`, `|${header.map(() => "---").join("|")}|`,
      ...table.rows.map((r) => `| ${[r.label + (r.cite ? ` [${r.cite}]` : ""), ...table.cols.map((k) => cell(k, r))].join(" | ")} |`)].join("\n") + "\n";
  }
  const esc = (t) => String(t).replace(/([_%&#$])/g, "\\$1");
  return [`% useml paper table ${name}${anonymous ? " (anonymous)" : ""}`, `\\begin{tabular}{l${"c".repeat(table.cols.length)}}`, "\\toprule",
    ["Method", ...table.cols.map((k) => esc(short(k)))].join(" & ") + " \\\\", "\\midrule",
    ...table.rows.map((r) => [esc(r.label) + (r.cite ? `~\\cite{${r.cite}}` : ""), ...table.cols.map((k) => cell(k, r))].join(" & ") + " \\\\"),
    "\\bottomrule", "\\end{tabular}"].join("\n") + "\n";
}
function paperSection(project, runs) {
  const tables = paperTables(runs), names = Object.keys(tables).sort();
  if (!names.length) return null;
  mapState.paper ||= names[0];
  const name = names.includes(mapState.paper) ? mapState.paper : names[0];
  const anonymous = !!mapState.paperAnonymous;
  const table = paperRows(project, tables[name], anonymous);
  const copy = (format) => async (event) => {
    try { await navigator.clipboard.writeText(paperText(format, name, table, anonymous)); event.target.textContent = "copied"; } catch (error) { /* no clipboard */ }
  };
  return el("section", {}, el("h2", {}, "Paper tables ", el("span", {class: "count"}, "runs tagged paper=…: every number goes back to its run")),
    el("div", {class: "toolbar"}, el("div", {class: "chips"}, names.map((n) => el("a", {class: `chip${n === name ? " on" : ""}`, href: "javascript:void 0",
        onclick: () => { mapState.paper = n; renderProjectsView(); }}, `${n} (${tables[n].length})`))), el("div", {class: "spacer"}),
      el("label", {class: "small muted"}, el("input", {type: "checkbox", checked: anonymous, onchange: (e) => { mapState.paperAnonymous = e.target.checked; renderProjectsView(); }}), " anonymous")),
    el("div", {class: "card table-wrap map paper-wrap"}, el("table", {class: "paper"},
      el("thead", {}, el("tr", {}, el("th", {}, "Method"), table.cols.map((k) => el("th", {title: k}, breakable(shortKey(k)))))),
      el("tbody", {}, table.rows.map((r) => el("tr", {onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${r.run.id}`), title: anonymous ? "" : r.run.experience},
        el("td", {}, r.label, r.cite ? el("span", {class: "faint small"}, ` [${r.cite}]`) : null),
        table.cols.map((k) => { const v = r.run.results?.[k], rank = typeof v === "number" ? table.ranks[k].indexOf(v) : -1;
          return el("td", {class: "num"}, typeof v === "number" ? (rank === 0 ? el("b", {}, number(v)) : rank === 1 ? el("u", {}, number(v)) : number(v)) : "–"); })))))),
    el("div", {class: "actions", style: {marginTop: "8px"}}, el("button", {class: "btn small", onclick: copy("latex")}, "Copy LaTeX"),
      el("button", {class: "btn small", onclick: copy("markdown")}, "Copy Markdown")));
}
