"use strict";
// ── projects: components, versions, ablation map, correlations ──────────────
//
// Vocabulary shown on the page:
//   run      one execution of an experience (one declaration). Ended runs are kept.
//   factor   a choice that can differ between runs: a step argument, a config and its
//            overrides, a dataset, a tag.
//   result   a number a run produced (JSON outputs, last / best value of each curve).
//   version  the code of the steps; two runs of one version differ only by their factors.
let view = {kind: "none"};                         // set by readRoute; "none" so that the first view loads (Home was blank)
const PROJECT_KINDS = ["project", "method", "bench", "phase", "model"];
function tabOf(kind) { return ["home", "live", "docs"].includes(kind) ? kind : "projects"; }
let projectsList = null, projectPage = null, projectsLoaded = 0, projectsError = null;
let flipped = prefs.get("flipped", {});            // result key -> true: lower is better ⇄ higher
let primaries = prefs.get("primary", {});          // project -> result key
let mapState = {sort: null, desc: true, reference: null, all: false, cell: null, curve: null};
const LOWER_BETTER = /(loss|error|err\b|perplexity|ppl|mse|mae|rmse|wer|cer|fid|time|seconds|latency|memory|regret|distance)/i;
// The series of a figure: blue and orange first (as in the papers' plots), then hues told apart by lightness too.
const PALETTE = ["#1f5fa8", "#e8812c", "#2e8b57", "#8e5bb5", "#17a2b8", "#b8860b", "#d6609e", "#6b7a90"];

function setView(next) {
  const changed = JSON.stringify(next) !== JSON.stringify(view);
  view = next;
  $("liveView").hidden = view.kind !== "live";
  $("projectsView").hidden = view.kind === "live";
  for (const link of document.querySelectorAll("#views a")) link.classList.toggle("on", link.dataset.view === tabOf(view.kind));
  if (changed) {
    mapState = {...mapState, sort: null, reference: null, cell: null, curve: null, all: false};
    if (!(view.kind === "docs" && view.anchor)) window.scrollTo(0, 0);
    if (view.kind !== "live") loadProjectsView();
  }
}
function viewHash() {
  if (view.kind === "projects") return "#/projects";
  if (view.kind === "project") return `#/projects/${encodeURIComponent(view.name)}`;
  if (view.kind === "method") return `#/projects/${encodeURIComponent(view.name)}/${encodeURIComponent(view.method)}`;
  if (view.kind === "bench") return `#/bench/${encodeURIComponent(view.name)}/${encodeURIComponent(view.bench)}`;
  if (view.kind === "phase") return `#/phase/${encodeURIComponent(view.name)}/${view.phase}`;
  if (view.kind === "model") return `#/model/${encodeURIComponent(view.name)}/${encodeURIComponent(view.model)}`;
  if (view.kind === "live") return "#/live";
  if (view.kind === "docs") return `#/docs/${encodeURIComponent(view.page)}${view.anchor ? `/${encodeURIComponent(view.anchor)}` : ""}`;
  return "#/";
}
let projectLoading = null;                          // {name, promise}: one request at a time
async function loadProject(name) {
  if (projectLoading && projectLoading.name === name) return projectLoading.promise;
  const promise = call(`api/project?name=${encodeURIComponent(name)}`).then((page) => {
    if (page && page.project) page.runs = byModel(page.runs || [], page.project);   // {model}: a row per model
    projectPage = page; projectsLoaded = Date.now(); return page;
  }).finally(() => { if (projectLoading && projectLoading.promise === promise) projectLoading = null; });
  projectLoading = {name, promise};
  return promise;
}
async function loadProjectsView() {
  try {
    if (view.kind === "projects" || view.kind === "home") { projectsList = await call("api/projects"); projectsLoaded = Date.now(); }
    else if (PROJECT_KINDS.includes(view.kind)) await loadProject(view.name);
    else if (view.kind === "docs") await loadDoc(view.page);
    projectsError = null;
  } catch (error) { projectsError = error.message; }
  renderProjectsView();
}

// ── the runs of a page: kept records + experiences running now ──────────────
const ENDED = ["done", "failed", "died", "stopped"];
function curveResults(curves) {
  // The same keys as a kept run's results: "<step>.<name>.last" and ".best".
  const results = {};
  for (const [step, points] of Object.entries(curves || {})) {
    const names = new Set(points.flatMap((p) => Object.keys(p)).filter((k) => k !== "step"));
    for (const name of names) {
      const values = points.map((p) => p[name]).filter((v) => typeof v === "number");
      if (!values.length) continue;
      results[`${step}.${name}.last`] = values[values.length - 1];
      results[`${step}.${name}.best`] = (LOWER_BETTER.test(name) ? Math.min : Math.max)(...values);
    }
  }
  return results;
}
function liveRuns(name) {
  // Runs going on now, from what the Live tab already received (refreshed at every tick).
  const out = [];
  for (const machine of state?.machines || []) {
    for (const experience of machine.snapshot.experiences || []) {
      if (experience.project !== name || ENDED.includes(experience.status)) continue;
      const status = statusOf(experience, machine);
      out.push({key: `live:${machine.alias}:${experience.name}`, live: true, alias: machine.alias,
                experience: experience.name, method: experience.method, status, factors: experience.factors || {},
                results: curveResults(experience.metrics), curves: experience.metrics || {}, version: experience.version,
                machine: machineName(machine), ended: experience.updated,
                item: {key: `${machine.alias}::${experience.name}`, machine, experience, status,
                       updated: experience.updated ? state.now - experience.updated : null}});
    }
  }
  return out;
}
function pageRuns() {
  if (!projectPage) return [];
  // One row per (experience, declaration): identical repeats are counted ("×3").
  const groups = new Map();
  for (const r of [...projectPage.runs].sort((a, b) => (a.ended || 0) - (b.ended || 0))) {
    // Same declaration but other code in its blocks: not a repeat (the code changed).
    const codes = [...new Set((r.steps || []).flatMap((st) => Object.values(st.blocks?.blocks || {}).map((b) => b.code).filter(Boolean)))].sort().join(",");
    const id = `${r.experience}|${r.run || r.id}|${codes}`;
    groups.set(id, {...r, key: r.id, times: (groups.get(id)?.times || 0) + 1});
  }
  const kept = [...groups.values()].sort((a, b) => (b.ended || 0) - (a.ended || 0));
  return [...liveRuns(projectPage.project.name), ...kept];
}
function runningSection(runs) {
  const live = runs.filter((r) => r.live && r.item);
  if (!live.length) return null;
  return el("section", {}, el("h2", {}, "Running now ", el("span", {class: "count"}, String(live.length))),
    el("div", {class: "focus-grid"}, live.map((r) => focusCard(r.item))));
}
function methodsOf(project, runs) {
  const names = new Set(Object.keys(project.methods || {}));
  for (const run of runs) names.add(run.method || "(unassigned)");
  return [...names].sort((a, b) => (b === project.focus) - (a === project.focus) || a.localeCompare(b));
}
const HIGHER_BETTER = /(acc|accuracy|f1|auc|auroc|map\b|mrr|hits|ndcg|bleu|rouge|meteor|score|r2|corr|pearson|spearman|precision|recall|iou|dice|reward|win)/i;
function trusted(key) {
  // A curve's "best" whose direction is unknown is not shown (runs kept before 1.6 took the max).
  if (!key.endsWith(".best")) return true;
  const leaf = key.slice(0, -5).split(".").pop();
  return LOWER_BETTER.test(leaf) || HIGHER_BETTER.test(leaf);
}
function shortName(name) {
  // On a method's page, its experiences are named without the method: "wide/v2/w8" → "v2/w8".
  return view.kind === "method" && name.startsWith(`${view.method}/`) ? name.slice(view.method.length + 1) : name;
}
function resultKeys(runs) {
  const keys = new Set();
  for (const run of runs) for (const key of Object.keys(run.results || {})) if (trusted(key)) keys.add(key);
  return [...keys].sort((a, b) => (a.endsWith(".last") - b.endsWith(".last")) || a.localeCompare(b));
}
function lowerIsBetter(key) { return LOWER_BETTER.test(key.split(".").slice(-2).join(".")) !== !!flipped[key]; }
// The same rules as useml.projects: plumbing is not a factor; the main result is the one
// the method declares (`result = …`), else a quality measure, never a count or a label.
const PLUMBING_KEY = /(fingerprint|checksum|digest|hash|_?path|_?dir|_?file|_?root|_?url|_?folder|cache)$/i;
const PLUMBING_VALUE = /^(?:[\/~]|<(?:project|useml|data|datasets|redacted)>|[0-9a-f]{12,}$|[a-z]+:\/\/)/i;
const MEASURE = /(acc|accuracy|f1|auc|auroc|map\b|mrr|hits|ndcg|bleu|rouge|meteor|score|r2|corr|pearson|spearman|precision|recall|iou|dice|loss|error|perplexity|ppl|wer|cer|fid|rmse|mae|mse|reward|win)/i;
const COUNT = /(^|[._\/])(n|num|count|size|total|len|samples?|items?|rows?|version|seed|id|epoch|epochs|step|steps|index|year)([._]|$)|(^|[._\/])n_\w+$|_version$|_count$/i;
function isPlumbing(key, value) {
  return PLUMBING_KEY.test(key.split(".").pop()) || (typeof value === "string" && PLUMBING_VALUE.test(value));
}
function guessMain(runs) {
  // Never a count or a label if anything else exists; only keys a quarter of the runs have;
  // then a quality measure, the most frequent, a curve's best before its last.
  const leaf = (k) => (k.endsWith(".last") || k.endsWith(".best") ? k.slice(0, -5) : k).split(".").pop();
  let all = runs.flatMap((r) => Object.keys(r.results || {})).filter(trusted);
  if (!all.length) return null;
  const notCounts = all.filter((k) => !COUNT.test(leaf(k)));
  if (notCounts.length) all = notCounts;
  const count = {};
  for (const k of all) count[k] = (count[k] || 0) + 1;
  const most = Math.max(...Object.values(count));
  const rank = (k) => [MEASURE.test(leaf(k)) ? 0 : 1, -count[k], k.endsWith(".last") ? 1 : 0, k];
  return Object.keys(count).filter((k) => count[k] * 4 >= most)
    .sort((a, b) => { const x = rank(a), y = rank(b); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return x[i] < y[i] ? -1 : 1; return 0; })[0];
}
function primaryOf(project, runs) {
  const keys = resultKeys(runs);
  const chosen = primaries[project.name];
  if (chosen && keys.includes(chosen)) return chosen;
  const declared = view.kind === "method" ? (project.methods || {})[view.method]?.result : null;
  if (declared && keys.includes(declared)) return declared;
  return guessMain(runs.filter((r) => !r.live));
}
function best(runs, key) {
  const values = runs.map((r) => r.results?.[key]).filter((v) => typeof v === "number");
  if (!values.length) return null;
  return lowerIsBetter(key) ? Math.min(...values) : Math.max(...values);
}
function varying(runs) {
  const keys = new Set();
  for (const run of runs) for (const [key, value] of Object.entries(run.factors || {})) if (!isPlumbing(key, value)) keys.add(key);
  const vary = [], fixed = [];
  for (const key of [...keys].sort()) {
    // Compared among the runs that have this factor's step: a run without the step at all
    // (another kind of experience) says nothing; a run with the step but not the factor
    // used its default — "—", a value like another.
    const step = key.split(".")[0] + ".";
    const values = new Set(runs.filter((r) => Object.keys(r.factors || {}).some((k) => k.startsWith(step)))
      .map((r) => JSON.stringify(r.factors?.[key] ?? null)));
    (values.size > 1 ? vary : fixed).push(key);
  }
  return {vary, fixed};
}
function flatten(value, prefix = "", out = {}) {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    for (const [k, v] of Object.entries(value)) if (k !== "__numbers_of_a_report_of__") flatten(v, prefix ? `${prefix}.${k}` : k, out);
  } else if (Array.isArray(value) && value.length <= 20) {
    value.forEach((v, i) => flatten(v, `${prefix}[${i}]`, out));
  } else if (typeof value === "number" || typeof value === "boolean" || (typeof value === "string" && value.length <= 80)) {
    out[prefix] = value;
  }
  return out;
}
function resultsTable(entries, {title = "Results", note = null} = {}) {
  // A report as a table: grouped by its first part, searchable when long.
  const order = {};
  const rows = Object.entries(entries).filter(([k]) => trusted(k))
    .map(([k, v], i) => { const head = k.split(".")[0]; order[head] ??= i; return [k, v]; })
    .sort((a, b) => order[a[0].split(".")[0]] - order[b[0].split(".")[0]]);   // one block per group
  if (!rows.length) return null;
  const body = el("tbody");
  const search = rows.length > 30 ? el("input", {class: "search", type: "search", placeholder: `Filter ${rows.length} values…`}) : null;
  const draw = () => {
    const words = (search?.value || "").toLowerCase().split(/\s+/).filter(Boolean);
    let group = null;
    const out = [];
    for (const [key, value] of rows) {
      if (words.length && !words.every((w) => key.toLowerCase().includes(w))) continue;
      const [head, ...rest] = key.split(".");
      if (head !== group) { group = head; out.push(el("tr", {class: "group"}, el("td", {colspan: "2"}, head))); }
      out.push(el("tr", {}, el("td", {class: "mono small"}, rest.join(".") || head), el("td", {class: "num mono"}, typeof value === "number" ? number(value) : String(value))));
    }
    body.replaceChildren(...out);
  };
  search?.addEventListener("input", draw); draw();
  return block(title, note ? el("div", {class: "tiny muted", style: {marginBottom: "6px"}}, note) : null, search,
    el("div", {class: "report-wrap"}, el("table", {class: "report"}, body)));
}
function show(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return number(value);
  return typeof value === "string" ? value : JSON.stringify(value);
}

// ── statistics: how a factor goes with a result ─────────────────────────────
function association(runs, factor, result) {
  const pairs = runs.filter((r) => typeof r.results?.[result] === "number" && r.factors && factor in r.factors && r.factors[factor] !== null)
    .map((r) => [r.factors[factor], r.results[result], r]);
  if (pairs.length < 3) return null;
  const ys = pairs.map((p) => p[1]);
  const numeric = pairs.every((p) => typeof p[0] === "number" || typeof p[0] === "boolean");
  if (numeric) {
    const xs = pairs.map((p) => Number(p[0]));
    if (new Set(xs).size < 2) return null;
    const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
    let sxy = 0, sxx = 0, syy = 0;
    xs.forEach((x, i) => { sxy += (x - mx) * (ys[i] - my); sxx += (x - mx) ** 2; syy += (ys[i] - my) ** 2; });
    if (!sxx || !syy) return null;
    return {kind: "r", value: sxy / Math.sqrt(sxx * syy), n: pairs.length, pairs};
  }
  // A choice among names: the correlation ratio η, 0 (no link) to 1 (the choice decides).
  const groups = {};
  for (const [x, y] of pairs) (groups[JSON.stringify(x)] ||= []).push(y);
  if (Object.keys(groups).length < 2) return null;
  const mean = ys.reduce((a, b) => a + b) / ys.length;
  const total = ys.reduce((a, y) => a + (y - mean) ** 2, 0);
  if (!total) return null;
  const between = Object.values(groups).reduce((a, g) => a + g.length * ((g.reduce((s, y) => s + y, 0) / g.length) - mean) ** 2, 0);
  return {kind: "eta", value: Math.sqrt(between / total), n: pairs.length, pairs, groups};
}

// ── rendering ───────────────────────────────────────────────────────────────
function renderProjectsView() {
  const root = $("projectsView");
  if (view.kind === "live") return;
  if (view.kind !== "docs") docsShown = null;
  if (view.kind === "home") return renderHome(root);              // the machines need no request
  if (projectsError) { docsShown = null; root.replaceChildren(el("div", {class: "card onboard"}, el("h3", {}, "Cannot load"), el("div", {class: "muted"}, projectsError))); return; }
  if (view.kind === "projects") return renderProjectList(root);
  if (view.kind === "docs") return renderDocs(root);
  if (!projectPage || projectPage.project.name !== view.name) { root.replaceChildren(el("div", {class: "loading"}, "Loading…")); return; }
  if (view.kind === "project") renderProject(root);
  else if (view.kind === "bench") renderBench(root);
  else if (view.kind === "phase") renderPhase(root);
  else if (view.kind === "model") renderModelCard(root);
  else renderMethod(root);
  // A link asked to show one panel of the new page (the figure of a step's blocks).
  const target = mapState.scrollTo && document.getElementById(mapState.scrollTo);
  if (target) {                                        // again once the figures are drawn
    mapState.scrollTo = null;
    const id = target.id, show = () => document.getElementById(id)?.scrollIntoView({block: "start"});
    requestAnimationFrame(show); setTimeout(show, 400);
  }
}
function historyNote(history) {
  if (!history) return null;
  if (history.error) return el("span", {class: "chip-note bad", title: history.error}, "history: error");
  if (history.kept) return el("span", {class: "chip-note ok", title: history.repo || "a folder of this machine"}, `history kept · ${history.runs} runs`);
  return el("span", {class: "chip-note warn", title: "Runs are kept until the Space restarts. See useml docs projects."}, "history not kept");
}
function older(version, than) {
  const a = String(version || "0").split(".").map(Number), b = than.split(".").map(Number);
  for (let i = 0; i < 3; i++) if ((a[i] || 0) !== (b[i] || 0)) return (a[i] || 0) < (b[i] || 0);
  return false;
}
function projectDiagnostics() {
  // Why a machine sends no project (or no curve): the fix to run on it.
  const out = [];
  for (const machine of state?.machines || []) {
    const snapshot = machine.snapshot, version = snapshot.machine?.useml, name = machineName(machine);
    const experiences = snapshot.experiences || [];
    const share = snapshot.share || [];
    if (older(version, "1.4.0")) {
      out.push({name, text: `runs useml ${version || "?"}: projects need 1.3, curves read from tqdm and printed lines need 1.4. On it:`,
                commands: ['pip install -U "useml[monitor]"', "useml monitor stop", "useml monitor start"]});
    } else if (!share.includes("projects")) {
      out.push({name, text: "does not share the group “projects”. On it:",
                commands: [`useml settings set monitor.share ${quote(JSON.stringify([...share, "projects"]))}`]});
    } else if (experiences.length && !experiences.some((e) => e.project)) {
      out.push({name, text: `reports ${experiences.length} experiences, none in a project: declare one in the repository they run from. On it:`,
                commands: ["useml project init", "useml project init --yes"]});
    }
  }
  return out;
}
function diagnosticsBlock() {
  const found = projectDiagnostics();
  if (!found.length) return null;
  return el("div", {class: "card block"}, el("h4", {}, "Why some runs are missing here"),
    found.map((d) => el("div", {style: {marginBottom: "10px"}}, el("div", {class: "small"}, el("b", {}, d.name), ` ${d.text}`), d.commands.map(commandLine))));
}
function renderProjectList(root) {
  const list = projectsList?.projects || [];
  const head = el("div", {class: "page-head"}, el("h1", {}, "Projects"), historyNote(projectsList?.history));
  if (!list.length) {
    root.replaceChildren(...[head, diagnosticsBlock(), el("div", {class: "card onboard"},
      el("h3", {}, "Declare a project"),
      el("div", {class: "muted small"}, "In the repository, useml proposes one from the experiences that exist (a method per group of names, the datasets they read, the focus); --yes writes it:"),
      commandLine("useml project init"),
      el("div", {class: "muted small"}, "Then change it with commands: useml project describe, focus, method add, dataset add. Every machine running this repository reports to the same project."),
      commandLine("useml docs projects"))].filter(Boolean));
    return;
  }
  root.replaceChildren(...[head, diagnosticsBlock()].filter(Boolean), el("div", {class: "focus-grid"}, list.map((p) => el("article", {class: "card focus project-card", tabindex: "0",
      onclick: () => go(`#/projects/${encodeURIComponent(p.name)}`)},
    el("div", {class: "head"}, el("div", {class: "name ellipsis"}, p.name), p.running ? pill("running") : null),
    p.description ? el("div", {class: "small muted"}, p.description) : null,
    el("div", {class: "where"}, p.focus ? el("span", {}, "working on ", el("b", {}, p.focus)) : null,
       el("span", {}, `${p.methods} methods`), el("span", {}, `${p.runs} runs`),
       p.last ? el("span", {}, `last ${ago(Date.now() / 1000 - p.last)}`) : null)))));
}
// ── home: the latest projects, the runs that need attention, the machines ───
const HOME_PROJECTS = 3, HOME_PROBLEMS = 6;
function renderHome(root) {
  const all = state ? items() : [];
  const machines = state?.machines || [];
  const online = machines.filter((m) => m.polled_age <= SILENT_AFTER).length;
  const running = all.filter((i) => i.status === "running").length;
  const problems = all.filter((i) => PROBLEM.has(i.status))
    .sort((a, b) => (a.updated ?? 1e12) - (b.updated ?? 1e12));
  const head = el("div", {class: "page-head"}, el("h1", {}, "Home"),
    state ? el("span", {class: "muted small"}, `${running} running · ${problems.length} need attention · ${online}/${machines.length} machines online`) : null);
  const more = (href, text) => el("a", {class: "more", href}, text);

  const projects = (projectsList?.projects || []).slice().sort((a, b) => (b.last || 0) - (a.last || 0)).slice(0, HOME_PROJECTS);
  const projectRows = projects.map((p) => el("a", {class: "row", href: `#/projects/${encodeURIComponent(p.name)}`},
    p.running ? pill("running") : el("span", {class: "dot", style: {background: "var(--idle)"}}),
    el("div", {class: "ellipsis"}, el("b", {}, p.name),
      el("div", {class: "small muted ellipsis"}, [p.focus ? `working on ${p.focus}` : null, `${p.methods} methods`, `${p.runs} runs`].filter(Boolean).join(" · "))),
    el("span", {class: "small muted"}, p.last ? ago(Date.now() / 1000 - p.last) : "")));
  const projectsSection = el("section", {},
    el("h2", {}, "Latest projects", (projectsList?.projects || []).length > HOME_PROJECTS ? el("span", {class: "count"}, String(projectsList.projects.length)) : null, more("#/projects", "All projects →")),
    el("div", {class: "card list"}, projectRows.length ? projectRows
      : el("div", {class: "empty"}, projectsError ? `Cannot load the projects: ${projectsError}`
        : projectsList ? ["No project yet. ", el("a", {href: "#/docs/projects"}, "How to declare one")] : "Loading…")));

  const problemRows = problems.slice(0, HOME_PROBLEMS).map((i) => {
    const error = i.experience.error || {};
    const why = error.meaning || (error.message || "").trim().split("\n").pop();
    return el("a", {class: "row", href: `#/exp/${encodeURIComponent(i.machine.alias)}/${encodeURIComponent(i.experience.name)}`},
      pill(i.status),
      el("div", {class: "ellipsis"}, el("b", {}, i.experience.name), el("span", {class: "small muted"}, ` · ${machineName(i.machine)}`)),
      el("span", {class: "small muted"}, ago(i.updated)),
      i.status === "silent" ? el("div", {class: "why small", style: {color: "var(--warn)"}}, "The machine stopped answering while it ran.")
        : why ? el("div", {class: "why small ellipsis", title: why}, why) : null);
  });
  const problemsSection = el("section", {},
    el("h2", {}, "Need attention", problems.length ? el("span", {class: "count"}, String(problems.length)) : null,
      problems.length > HOME_PROBLEMS ? el("a", {class: "more", href: "#/live", onclick: () => setFilter("problems")}, "All in Live →") : null),
    el("div", {class: "card list"}, problemRows.length ? problemRows
      : el("div", {class: "empty"}, state ? "Nothing needs attention." : "Loading…")));

  const machineCards = machines.map((machine) => {
    const info = machine.snapshot.machine || {};
    const silent = machine.polled_age > SILENT_AFTER;
    const runningHere = all.filter((i) => i.machine === machine && i.status === "running").length;
    const gpus = info.gpus || [];
    const card = el("a", {class: "card mini-machine", style: {color: "inherit", textDecoration: "none"},
      href: hasSetup(machine) ? `#/setup/${encodeURIComponent(machine.alias)}` : "#/live", title: hasSetup(machine) ? "useml on this machine" : "Live view"},
      el("div", {class: "head"}, el("span", {class: "dot", style: {background: silent ? "var(--warn)" : "var(--ok)"}}),
        el("span", {class: "title ellipsis"}, machineName(machine)),
        el("span", {class: "small muted"}, silent ? `no signal · ${ago(machine.polled_age)}` : `${runningHere} running`)));
    for (const gpu of gpus.slice(0, 4)) {
      const fraction = gpu.mem_total ? gpu.mem_used / gpu.mem_total : 0;
      card.append(el("div", {}, el("div", {class: "line"}, el("span", {}, `GPU ${gpu.index}`), el("span", {}, `${gpu.util}% · ${bytes(gpu.mem_used)} / ${bytes(gpu.mem_total)}`)), meter(fraction, load(fraction))));
    }
    if (gpus.length > 4) card.append(el("div", {class: "line"}, `+ ${gpus.length - 4} GPUs`));
    if (!gpus.length && info.ram?.total) {
      const fraction = 1 - info.ram.available / info.ram.total;
      card.append(el("div", {}, el("div", {class: "line"}, el("span", {}, "RAM"), el("span", {}, `${Math.round(fraction * 100)}%`)), meter(fraction, load(fraction))));
    }
    if (hasSetup(machine)) {
      const {label, tone} = setupHealth(machine);
      card.append(el("div", {class: `small health-${tone}`}, label));
    }
    return card;
  });
  const machinesSection = el("section", {},
    el("h2", {}, "Machines", machines.length ? el("span", {class: "count"}, String(machines.length)) : null, more("#/live", "Live →")),
    machineCards.length ? el("div", {class: "home-machines"}, machineCards)
      : el("div", {class: "card list"}, el("div", {class: "empty"}, state ? ["No machine yet. ", el("a", {href: "#/docs/monitor"}, "Connect a first machine")] : "Loading…")));

  root.replaceChildren(head, el("div", {class: "home-grid"}, el("div", {class: "stack"}, problemsSection, projectsSection), machinesSection));
}

