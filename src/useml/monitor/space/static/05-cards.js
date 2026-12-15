"use strict";
// ── cards: what a dataset or a benchmark is ([project.cards."<name>"] of useml.toml) ──
const KINDS = {
  image: {glyph: "▧", words: /image|photo|picture|vision|pixel/},
  text: {glyph: "¶", words: /text|language|nlp|sentence|caption|token/},
  audio: {glyph: "♪", words: /audio|sound|speech|music/},
  video: {glyph: "▶", words: /video|clip|frame/},
  graph: {glyph: "◇", words: /graph|network|relation|knowledge/},
  molecule: {glyph: "⬡", words: /molecule|chem|smiles|compound/},
  protein: {glyph: "≋", words: /protein|amino|sequence|bio/},
  table: {glyph: "▤", words: /table|tabular|csv|feature/},
  "time-series": {glyph: "∿", words: /time|series|signal|sensor/},
  synthetic: {glyph: "✶", words: /synth|simulat|generated|toy/},
  data: {glyph: "◫", words: /$^/},
};
const USES = {training: "for training", evaluation: "for evaluation", both: "training + evaluation"};
function kindOf(card) {
  const text = (card.kind || "").toLowerCase();
  if (!text) return "data";
  if (KINDS[text]) return text;
  return Object.keys(KINDS).find((k) => KINDS[k].words.test(text)) || "data";
}
function cardOf(project, name) {
  // Its card; a benchmark borrows the dataset its name starts with (photos/detection → photos).
  const cards = project.cards || {};
  const card = {...(cards[name] || {})};
  if (!card.dataset) { const head = name.split(/[/.]/)[0]; if (head !== name && cards[head]) card.dataset = head; }
  return card;
}
function isNotBenchmark(project, name) { return (project.not_benchmarks || []).some((g) => globMatch(name, g)); }
function richText(text) {
  // `code` in a card's text, as code.
  return (text || "").split("`").map((part, i) => i % 2 ? el("code", {}, part) : part);
}
function exampleBox(card) {
  if (!card.example && !card.image) return null;
  return el("div", {class: "dcard-example"}, el("span", {class: "ex-label"}, "example"),
    card.image ? el("img", {src: card.image, alt: "an example", loading: "lazy", referrerpolicy: "no-referrer", onerror: (e) => e.target.remove()}) : null,
    card.example ? el("div", {class: "ex-text"}, richText(card.example)) : null);
}
const exampleCache = new Map();                   // hash -> promise of {fields}
function datasetExample(hash) {
  if (!exampleCache.has(hash)) exampleCache.set(hash, call(`api/example?hash=${hash}`).catch((error) => { exampleCache.delete(hash); throw error; }));
  return exampleCache.get(hash);
}
function exampleField(f) {
  // One field of a real record: a thumbnail, a text, a list, or a short value.
  const head = el("div", {class: "exf-name", title: f.meaning || ""}, f.name, f.meaning ? el("span", {class: "exf-meaning"}, ` — ${f.meaning}`) : null);
  if (f.kind === "image") return el("figure", {class: "exf exf-image"}, el("img", {src: f.data, alt: f.name, loading: "lazy"}),
    el("figcaption", {}, head, f.size ? el("span", {class: "tiny faint"}, `${f.size[0]}×${f.size[1]}${f.file ? ` · ${f.file}` : ""}`) : null));
  if (f.kind === "list") return el("div", {class: "exf"}, head, el("ul", {class: "exf-list"}, f.items.map((i) => el("li", {}, i))),
    f.count > f.items.length ? el("div", {class: "tiny faint"}, `… ${f.count} in all`) : null);
  if (f.kind === "text") return el("div", {class: "exf"}, head, el("div", {class: `ex-text${f.json ? " json" : ""}`}, f.text));
  return el("div", {class: "exf exf-value"}, head, el("code", {}, f.text));
}
function realExamples(name, card) {
  // The real records the driver's card shows, read from the dashboard only when drawn.
  const hashes = card.examples || [];
  if (!hashes.length) return null;
  mapState.exampleAt ||= {};
  const at = (mapState.exampleAt[name] || 0) % hashes.length, hash = hashes[at];
  const known = new Set(projectPage?.examples || []);
  const body = el("div", {class: "exf-grid"}, el("span", {class: "tiny faint"}, "reading…"));
  const step = (d) => (e) => { e.preventDefault(); e.stopPropagation(); mapState.exampleAt[name] = (at + d + hashes.length) % hashes.length; renderProjectsView(); };
  const box = el("div", {class: "dcard-example real"},
    el("div", {class: "ex-head"}, el("span", {class: "ex-label"}, `real example${hashes.length > 1 ? ` ${at + 1}/${hashes.length}` : ""}`),
      hashes.length > 1 ? el("span", {class: "ex-nav"}, el("button", {onclick: step(-1), title: "previous"}, "‹"), el("button", {onclick: step(1), title: "next"}, "›")) : null),
    body);
  if (!known.has(hash)) {
    body.replaceChildren(el("div", {class: "small muted"}, "Real records of this dataset are on its machine, not shared. There: ",
      el("code", {}, "useml monitor examples on"), "."));
  } else {
    datasetExample(hash).then((example) => body.replaceChildren(...example.fields.map(exampleField)))
      .catch((error) => body.replaceChildren(el("div", {class: "small muted"}, `cannot read it (${error.message})`)));
  }
  return box;
}
function fieldMeanings(card) {
  const entries = Object.entries(card.fields || {});
  if (!entries.length) return null;
  return el("details", {class: "dcard-fields"}, el("summary", {}, `${entries.length} field${entries.length > 1 ? "s" : ""}`),
    el("dl", {}, entries.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])));
}
function cardFacts(card) {
  const facts = [card.size ? el("span", {class: "chip-note"}, card.size) : null,
    card.license ? el("span", {class: "chip-note"}, card.license) : null,
    card.url ? el("a", {class: "chip-note", href: card.url, target: "_blank", rel: "noopener noreferrer"}, "page ↗") : null].filter(Boolean);
  return facts.length ? el("div", {class: "chips-row"}, facts) : null;
}
function datasetsSection(project, runs) {
  const datasets = {};
  const cards = project.cards || {};
  const isDatasetCard = (c) => !(c.task || c.metric || c.dataset);
  for (const name of project.datasets || []) datasets[name] = {runs: 0, methods: new Set()};
  for (const [name, c] of Object.entries(cards)) if (isDatasetCard(c)) datasets[name] ||= {runs: 0, methods: new Set()};
  for (const run of runs.filter((r) => !r.live)) for (const d of run.datasets || []) {
    const base = d.split("[")[0];
    (datasets[base] ||= {runs: 0, methods: new Set()});
    datasets[base].runs++; datasets[base].methods.add(run.method || "(unassigned)");
  }
  const benches = benchmarksOf(runs, project);
  const described = Object.keys(datasets).filter((n) => cards[n]).length;
  const order = Object.keys(datasets).sort((a, b) => (!cards[a]) - (!cards[b]) || (USES[cards[a]?.use] ? 0 : 1) - (USES[cards[b]?.use] ? 0 : 1) || a.localeCompare(b));
  const card = (name) => {
    const c = cards[name] || {}, info = datasets[name], kind = kindOf(c);
    const on = Object.keys(benches).filter((b) => cardOf(project, b).dataset === name || splitBench(b)[0] === name);
    // A run's scores on it, by benchmark: the best value of each benchmark's main metric.
    const measured = on.slice(0, 6).map((b) => { const m = cardOf(project, b).metric && benches[b].metrics[cardOf(project, b).metric] ? cardOf(project, b).metric : benchMain(benches[b]); const top = bestPerModel(runs, b, m)[0];
      return el("a", {class: "chip-note", href: `#/bench/${encodeURIComponent(project.name)}/${encodeURIComponent(b)}`, title: `${b}: best ${m}${top ? ` by ${modelName(top, b)}` : ""}`},
        splitBench(b)[0] === name ? (splitBench(b)[1] || b) : taskLabel(b), top ? el("b", {}, ` ${number(columnValues(top)[`${b}|${m}`])}`) : null); });
    return el("div", {class: `card dcard k-${kind}${cards[name] ? "" : " bare"}`},
      el("div", {class: "dcard-band"}, el("span", {class: "dcard-glyph"}, KINDS[kind].glyph), el("span", {}, kind === "data" ? (c.kind || "dataset") : kind),
        c.use ? el("span", {class: `use-badge use-${c.use}`}, USES[c.use] || c.use) : null),
      el("div", {class: "dcard-body"},
        el("div", {class: "dcard-title"}, c.title || name), c.title ? el("div", {class: "tiny mono faint"}, name) : null,
        c.description ? el("p", {class: "dcard-desc"}, richText(c.description))
          : el("p", {class: "dcard-desc faint small"}, "Not described yet: ", el("code", {}, `useml project card ${name} --description … --example …`)),
        realExamples(name, c), exampleBox(c), fieldMeanings(c), cardFacts(c),
        measured.length ? el("div", {class: "dcard-benches"}, el("span", {class: "ex-label"}, `measured on it · ${on.length} task${on.length > 1 ? "s" : ""}`), el("div", {class: "chips-row"}, measured)) : null,
        info.runs ? el("div", {class: "tiny faint"}, `read by ${info.runs} runs · ${[...info.methods].join(", ")}`) : null));
  };
  return [el("section", {}, el("h2", {}, "Datasets ", el("span", {class: "count"}, `what you learn and measure on · ${described}/${Object.keys(datasets).length} described`)),
    order.length ? el("div", {class: "dcards"}, order.map(card))
      : el("div", {class: "card empty-now"}, "No dataset declared or read yet. Declare them: useml project dataset add <name>, then describe each: useml project card <name> --description … --example …"))];
}
// ── the phases of a project ──
const PHASES = [
  ["datasets", "Datasets & benchmarks", /download|fetch|ingest|dataset|load_data|scrape/i],
  ["processing", "Data processing", /prep|process|extract|tokeni[sz]|encod|embed|feature|clean|split|augment|index|cache|convert/i],
  ["modeling", "Modeling", /model|build|arch|network|net\b|init|construct|define/i],
  ["training", "Training", /train|fit|finetune|fine_tune|optimi[sz]|learn|pretrain/i],
  ["evaluation", "Evaluation on benchmarks", /eval|test|score|bench|report|metric|validat|predict|infer|leaderboard/i],
  ["custom", "Custom evaluation", /plot|visual|figure|viz|tsne|t_sne|umap|pca|analy|inspect|explain|attention|probe|cluster|embedding_map|qualitative/i],
];
const CHECK_ORDER = ["custom", "evaluation", "training", "modeling", "processing", "datasets"];
const DATA_OUTPUTS = new Set(["npz", "numpy", "array", "arrays", "table", "parquet", "data", "dataset", "processed"]);
function globMatch(text, glob) {
  return new RegExp(`^${glob.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".")}$`).test(text || "");
}
function phaseOf(step, project) {
  // The same rule as useml.projects.phase_of: a protocol's kind; the project's globs; the
  // word found first in the function's name; data outputs → processing; the step's name.
  if (["evaluation", "processing"].includes(step.protocol?.kind)) return step.protocol.kind;
  for (const [key, globs] of Object.entries(project.phases || {})) {
    if (globs.some((g) => globMatch(step.name, g) || globMatch(step.function, g))) return key;
  }
  const texts = [(step.function || "").split(":").pop(), step.name];
  for (let i = 0; i < texts.length; i++) {
    if (i === 1 && DATA_OUTPUTS.has((step.output || "").toLowerCase())) return "processing";
    const found = PHASES.map(([key, , word]) => { const m = word.exec(texts[i] || ""); return m ? [m.index, CHECK_ORDER.indexOf(key), key] : null; }).filter(Boolean);
    if (found.length) return found.sort((a, b) => a[0] - b[0] || a[1] - b[1])[0][2];
  }
  return "other";
}
function phaseSteps(runs, phase, project) {
  // [{run, step}] of the kept runs whose steps are in this phase, newest first.
  const out = [];
  for (const run of runs.filter((r) => !r.live).sort((a, b) => (b.ended || 0) - (a.ended || 0))) {
    for (const step of run.steps || []) if (phaseOf(step, project) === phase) out.push({run, step});
  }
  return out;
}
function architecturesOf(runs) {
  // {class: {params, runs, method, step, run}} of the models the runs returned.
  const out = {};
  for (const run of runs.filter((r) => !r.live)) for (const step of run.steps || []) for (const tree of Object.values(step.architecture || {})) {
    const name = short(tree.class);
    const entry = out[name] ||= {params: tree.params || 0, runs: 0, method: run.method, step: step.name, run};
    entry.runs++;
    if ((run.ended || 0) > (entry.run.ended || 0)) Object.assign(entry, {run, step: step.name, method: run.method, params: tree.params || 0});
  }
  return out;
}
function pipelineSection(project, runs) {
  // Six tiles, one per phase, in the order work flows; a tile opens its phase.
  const kept = runs.filter((r) => !r.live);
  const benches = benchmarksOf(runs);
  const datasets = new Set([...(project.datasets || []), ...kept.flatMap((r) => (r.steps || []).flatMap((s) => (s.inputs || []).map((d) => d.split("[")[0]))), ...kept.flatMap((r) => (r.datasets || []).map((d) => d.split("[")[0]))]);
  const models = architecturesOf(runs);
  const live = runs.filter((r) => r.live && r.status === "running");
  const hours = (entries) => entries.reduce((a, e) => a + (e.step.seconds || 0), 0) / 3600;
  const tile = (key, title, big, label, lines, extra = "") => el("a", {class: `card tile phase-tile ${extra}`, href: `#/phase/${encodeURIComponent(project.name)}/${key}`},
    el("div", {class: "phase-num"}, `${PHASES.findIndex(([k]) => k === key) + 1}`), el("div", {class: "tile-name"}, title),
    el("div", {class: "tile-value"}, big), el("div", {class: "tile-metric"}, label), ...lines.filter(Boolean).map((l) => el("div", {class: "tile-foot"}, l)));
  const tiles = PHASES.map(([key, title]) => {
    const entries = phaseSteps(runs, key, project);
    const runsCount = new Set(entries.map((e) => e.run.experience)).size;
    const stepNames = [...new Set(entries.map((e) => e.step.name))];
    if (key === "datasets") return tile(key, title, `${datasets.size}`, `dataset${datasets.size === 1 ? "" : "s"} · ${Object.keys(benchGroups(runs)).length} benchmarks`,
      [[...datasets].slice(0, 3).join(", ") || "none declared yet", runsCount ? `${runsCount} runs fetch data` : null]);
    if (key === "modeling") return tile(key, title, `${Object.keys(models).length}`, `model${Object.keys(models).length === 1 ? "" : "s"} recorded`,
      [Object.entries(models).slice(0, 3).map(([c, m]) => `${c} ${params(m.params)}`).join(" · ") || "returned PyTorch modules appear here", runsCount ? `${runsCount} runs build models` : null]);
    if (key === "training") return tile(key, title, `${runsCount}`, `run${runsCount === 1 ? "" : "s"}${live.length ? ` · ${live.length} running now` : ""}`,
      [stepNames.slice(0, 3).join(", ") || "no training step yet", entries.length ? `${hours(entries).toFixed(1)} h of compute` : null], live.length ? "running" : "");
    if (key === "evaluation") {
      const top = Object.keys(benchGroups(runs)).length, taskCount = Object.keys(benches).length;
      return tile(key, title, `${top}`, `benchmark${top === 1 ? "" : "s"} scored${taskCount > top ? ` (${taskCount} tasks)` : ""} · ${runsCount} runs`, [stepNames.slice(0, 3).join(", ") || "no evaluation step yet"]);
    }
    return tile(key, title, `${runsCount}`, `run${runsCount === 1 ? "" : "s"}`, [stepNames.slice(0, 3).join(", ") || (key === "custom" ? "plots, embeddings, analyses appear here" : "nothing yet"),
      entries.length ? `${hours(entries).toFixed(1)} h of compute` : null]);
  });
  const other = phaseSteps(runs, "other", project);
  return el("section", {}, el("h2", {}, "Pipeline ", el("span", {class: "count"}, "the project by phase; a tile opens it")),
    el("div", {class: "pipeline"}, tiles),
    other.length ? el("div", {class: "small muted", style: {marginTop: "8px"}}, `Not classified: ${[...new Set(other.map((e) => e.step.name))].slice(0, 6).join(", ")} — `,
      el("code", {}, "useml project phase <phase> <step or module:function>")) : null);
}
function stepsTable(project, entries, limitKey) {
  mapState.stepsAll ||= {};
  const all = mapState.stepsAll[limitKey];
  const shown = all ? entries : entries.slice(0, 30);
  if (!entries.length) return el("div", {class: "card empty-now"}, "No step in this phase yet.");
  return el("div", {}, el("div", {class: "card table-wrap map"}, el("table", {}, el("tbody", {}, shown.map(({run, step}) =>
    el("tr", {onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${run.id}`)},
      el("td", {}, el("div", {}, run.experience, run.times > 1 ? el("span", {class: "faint small"}, ` ×${run.times}`) : null), el("div", {class: "sub"}, `${run.method || "(unassigned)"} · ${run.machine || ""}`)),
      el("td", {}, el("div", {class: "mono small"}, step.name), el("div", {class: "sub mono"}, (step.function || "").split(":").pop())),
      el("td", {}, step.done ? el("span", {class: "yes"}, "✓") : pill(run.status)),
      el("td", {class: "num small"}, step.seconds ? duration(step.seconds) : ""),
      el("td", {class: "small muted"}, run.ended ? ago(Date.now() / 1000 - run.ended) : "")))))),
    entries.length > 30 ? el("button", {class: "btn small ghost", onclick: () => { mapState.stepsAll[limitKey] = !all; renderProjectsView(); }}, all ? "Fewer" : `All ${entries.length}`) : null);
}
function catalogueSection(project, runs) {
  // Every config of the project, run or not (useml.config.catalogue): what it builds,
  // what it reads, who reads it, and how many runs used it.
  const models = project.models || [];
  if (!models.length) return null;
  const used = {};
  for (const run of runs) for (const c of run.configs || []) used[c.name] = (used[c.name] || 0) + 1;
  const kinds = [...new Set(models.map((m) => m.kind))];
  mapState.catalogueKind ||= kinds.includes("models") ? "models" : kinds[0];
  const kind = kinds.includes(mapState.catalogueKind) ? mapState.catalogueKind : kinds[0];
  const shown = models.filter((m) => m.kind === kind);
  const reads = (m) => [...(m.refs || []).map((r) => `ref ${r}`), ...(m.experiences || []).map((x) => `exp ${x}`)];
  return el("section", {}, el("h2", {}, "Catalogue ", el("span", {class: "count"}, `${models.length} configs, run or not`)),
    kinds.length > 1 ? el("div", {class: "chips"}, kinds.map((k) => el("a", {class: `chip${k === kind ? " on" : ""}`, href: "javascript:void 0", onclick: () => { mapState.catalogueKind = k; renderProjectsView(); }}, `${k} (${models.filter((m) => m.kind === k).length})`))) : null,
    el("div", {class: "card table-wrap map"}, el("table", {}, el("tbody", {}, shown.map((m) => {
      const meta = m.meta || {};
      return el("tr", {},
        el("td", {}, el("a", {class: "mono small", href: modelHref(project, m)}, m.name), meta.display_name ? el("div", {class: "sub"}, meta.display_name) : null),
        el("td", {}, m.error ? el("span", {class: "bad small"}, m.error) : el("div", {class: "mono small"}, m.type || ""),
          meta.role ? el("div", {class: "sub"}, meta.role) : null),
        el("td", {class: "small"}, reads(m).map((r) => el("div", {class: "sub mono"}, r))),
        el("td", {class: "small muted"}, (m.used_by || []).length ? `used by ${m.used_by.join(", ")}` : ""),
        el("td", {class: "small"}, meta.paper || meta.url ? el("a", {href: meta.url || meta.paper, target: "_blank", rel: "noopener"}, meta.paper ? "paper" : "page") : (meta.note || "")),
        el("td", {class: "num small"}, used[m.name] ? `${used[m.name]} run${used[m.name] > 1 ? "s" : ""}` : el("span", {class: "faint"}, "never run")));
    })))));
}
// ── a model's card: what it is (its meta), what it is built from, the runs that used it ──
function modelHref(project, m) { return `#/model/${encodeURIComponent(project.name)}/${encodeURIComponent(m.name)}`; }
function roleTag(role) {
  if (!role) return null;
  const ours = /^(ours|method|proposed)$/i.test(role);
  return el("span", {class: `role-tag${ours ? " ours" : ""}`}, role);
}
function renderModelCard(root) {
  const project = projectPage.project, runs = pageRuns().filter((r) => !r.live);
  const base = `#/projects/${encodeURIComponent(project.name)}`;
  const models = project.models || [];
  const found = models.filter((m) => m.name === view.model);
  const m = found.find((x) => x.kind === "models") || found[0];
  const head = [crumbs({label: "Projects", href: "#/projects"}, {label: project.name, href: base},
                       {label: "Modeling", href: `#/phase/${encodeURIComponent(project.name)}/modeling`}, {label: view.model})];
  if (!m) {
    root.replaceChildren(...head, el("div", {class: "card onboard"}, el("h3", {}, `No config ${view.model}`),
      el("div", {class: "muted"}, "The machines of this project do not report it: is it in its configs folder?")));
    return;
  }
  const meta = m.meta || {};
  const facts = [["kind", m.kind], ["type", m.type], ["config hash", m.hash], ["short name", meta.short_name],
                 ["license", meta.license], ["tags", Array.isArray(meta.tags) ? meta.tags.join(", ") : meta.tags], ["note", meta.note]]
    .filter(([, v]) => v !== undefined && v !== null && v !== "");
  const link = (href, text) => el("a", {href, target: "_blank", rel: "noopener"}, text);
  const byName = new Map(models.map((x) => [x.name, x]));
  const refLinks = (names) => names.map((n, i) => [i ? ", " : "", byName.has(n) ? el("a", {class: "mono", href: modelHref(project, byName.get(n))}, n) : el("span", {class: "mono"}, n)]);
  // Its runs: those whose configs name it, and the rows of a step that scored it ({model}).
  const used = runs.filter((r) => r.model ? r.model === m.name : ((r.configs || []).some((c) => c.name === m.name) || r.method === m.name));
  const runName = (r) => r.model ? `${r.experience} · ${r.model}` : r.experience;
  const scores = {};
  for (const run of used) for (const [id, v] of Object.entries(columnValues(run))) {
    const [bench, metric] = id.split("|");
    const better = scores[id] === undefined || (lowerIsBetter(metric) ? v < scores[id].v : v > scores[id].v);
    if (better) scores[id] = {bench, metric, v, run};
  }
  const best = Object.values(scores).sort((a, b) => a.bench.localeCompare(b.bench) || a.metric.localeCompare(b.metric));
  const runHref = (r) => `#/run/${encodeURIComponent(project.name)}/${encodeURIComponent(r.id)}`;
  const out = [...head,
    el("div", {class: "model-card"},
      el("div", {class: "model-card-main"},
        el("div", {class: "page-head"}, el("h1", {}, meta.display_name || m.name), roleTag(meta.role)),
        meta.display_name ? el("div", {class: "mono small muted"}, m.name) : null,
        meta.description ? el("p", {class: "model-desc"}, meta.description) : el("p", {class: "model-desc faint"}, "No description: add description: to its config's meta."),
        el("div", {class: "actions"},
          meta.paper ? link(meta.paper, "Paper ↗") : null, meta.url ? link(meta.url, "Page ↗") : null),
        m.error ? el("div", {class: "card block error-box"}, el("div", {class: "meaning"}, "This config does not load"), el("pre", {}, m.error)) : null),
      el("div", {class: "card block model-facts"}, el("h4", {}, "Card"),
        el("div", {class: "kv small"}, facts.flatMap(([k, v]) => [el("div", {}, k), el("div", {class: k === "type" || k === "config hash" ? "mono" : ""}, String(v))])),
        meta.cite ? el("div", {class: "code-block", style: {marginTop: "12px"}}, el("pre", {}, meta.cite),
          el("button", {class: "btn small", onclick: async (e) => { try { await navigator.clipboard.writeText(meta.cite); e.target.textContent = "copied"; } catch (error) { e.target.textContent = "select it"; } }}, "copy")) : null))];
  const built = [["reads", m.refs || []], ["experiences it loads", m.experiences || []], ["used by", m.used_by || []], ["methods it calls", m.calls || []]].filter(([, v]) => v.length);
  if (built.length) out.push(el("section", {}, el("h2", {}, "Built from"),
    el("div", {class: "card block"}, el("div", {class: "kv small"}, built.flatMap(([k, v]) => [el("div", {}, k), el("div", {}, k === "methods it calls" || k === "experiences it loads" ? v.map((x) => el("div", {class: "mono"}, x)) : refLinks(v))])))));
  out.push(el("section", {}, el("h2", {}, "Best scores ", el("span", {class: "count"}, best.length ? `over ${used.length} run${used.length > 1 ? "s" : ""}` : "")),
    best.length ? el("div", {class: "card table-wrap"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Benchmark"), el("th", {}, "Metric"), el("th", {class: "num"}, "Best"), el("th", {}, "Run"))),
      el("tbody", {}, best.map((x) => el("tr", {onclick: () => go(runHref(x.run))}, el("td", {}, x.bench), el("td", {class: "muted"}, x.metric),
        el("td", {class: "num mono"}, number(x.v)), el("td", {class: "small"}, runName(x.run)))))))
      : el("div", {class: "card empty-now"}, used.length ? "Its runs have no benchmark score." : "Never run: no kept run used this config.")));
  if (used.length) out.push(el("section", {}, el("h2", {}, "Runs ", el("span", {class: "count"}, String(used.length))),
    el("div", {class: "card table-wrap"}, el("table", {}, el("tbody", {}, used.slice().sort((a, b) => (b.ended || 0) - (a.ended || 0)).map((r) => el("tr", {onclick: () => go(runHref(r))},
      el("td", {}, runName(r), el("div", {class: "sub"}, [r.method, r.machine].filter(Boolean).join(" · "))), el("td", {}, pill(r.status)),
      el("td", {class: "small muted"}, r.ended ? ago(Date.now() / 1000 - r.ended) : ""))))))));
  root.replaceChildren(...out);
}
function figuresGallery(project, entries) {
  // Figures live on the machines (they are not kept in the history): those of runs a machine
  // still reports are fetched when this page opens.
  mapState.figures ||= {};
  const byRun = [];
  const seen = new Set();
  for (const {run} of entries) if (!seen.has(run.experience)) { seen.add(run.experience); byRun.push(run); }
  const located = byRun.slice(0, 12).map((run) => {
    const machine = (state?.machines || []).find((m) => (m.snapshot.experiences || []).some((e) => e.name === run.experience));
    return {run, alias: machine?.alias};
  });
  for (const {run, alias} of located) {
    const key = `${alias}::${run.experience}`;
    if (alias && !(key in mapState.figures)) {
      mapState.figures[key] = null;
      call(`api/experience?machine=${encodeURIComponent(alias)}&name=${encodeURIComponent(run.experience)}`)
        .then((exp) => { mapState.figures[key] = exp.figures || []; renderProjectsView(); }).catch(() => { mapState.figures[key] = []; });
    }
  }
  const cards = [];
  for (const {run, alias} of located) {
    const figures = alias ? mapState.figures[`${alias}::${run.experience}`] : undefined;
    for (const f of figures || []) {
      const img = el("img", {alt: `${run.experience} ${f.name}`, loading: "lazy"}); img.src = `data:image/png;base64,${f.png}`;
      cards.push(el("figure", {class: "card figure-tile"}, img, el("figcaption", {class: "tiny muted"}, `${shortName(run.experience)} · ${f.step} · ${f.name}`)));
    }
  }
  const missing = located.filter((x) => !x.alias).length;
  return el("section", {}, el("h2", {}, "Figures ", el("span", {class: "count"}, "PNG files the steps wrote; from the machines that still have them")),
    cards.length ? el("div", {class: "bento figures-bento"}, cards) : el("div", {class: "card empty-now"}, located.some((x) => x.alias && mapState.figures[`${x.alias}::${x.run.experience}`] === null) ? "Loading figures…" : "No figure yet: save PNG files in the step's folder (ctx.dir)."),
    missing ? el("div", {class: "small muted"}, `${missing} run${missing > 1 ? "s are" : " is"} on machines that no longer report them: their figures are not here.`) : null);
}
// ── protocols: every model evaluated the same way, in one table ──
function protocolRuns(runs, name) {
  // [{run, step}] of kept runs that ran this protocol, newest first.
  const out = [];
  for (const run of runs.filter((r) => !r.live).sort((a, b) => (b.ended || 0) - (a.ended || 0))) {
    for (const step of run.steps || []) if (step.protocol?.name === name) out.push({run, step});
  }
  return out;
}
function protocolTable(project, runs, name, declared) {
  const used = protocolRuns(runs, name);
  if (!used.length) return el("div", {class: "card empty-now"}, `No run has used “${name}” yet: e.step(projects.protocol("${name}"), model).`);
  // Comparable: the protocol as declared now (its newest definition and code), unchanged.
  const reference = used.find((u) => !(u.step.protocol.changed || []).length) || used[0];
  const reason = (u) => (u.step.protocol.changed || []).length ? `changed ${u.step.protocol.changed.join(", ")}`
    : u.step.protocol.hash !== reference.step.protocol.hash ? "another definition of the protocol"
    : u.step.code && reference.step.code && u.step.code !== reference.step.code ? "another version of its code" : null;
  const comparable = used.filter((u) => !reason(u)), apart = used.filter((u) => reason(u));
  const inBench = (bench) => !declared.benchmarks?.length || declared.benchmarks.some((g) => globMatch(bench, g));
  const scoresOf = (u) => {
    const out = {};
    for (const [key, value] of Object.entries(u.run.results || {})) {
      if (!key.startsWith(`${u.step.name}.`) || typeof value !== "number") continue;
      const where = benchOf(u.run, key);
      if (where && inBench(where.bench) && (!declared.metrics?.length || declared.metrics.includes(where.metric))) out[`${where.bench}|${where.metric}`] = value;
    }
    return out;
  };
  const count = {};
  for (const u of comparable) for (const id of Object.keys(scoresOf(u))) count[id] = (count[id] || 0) + 1;
  const metrics = declared.metrics?.length ? declared.metrics.filter((m) => Object.keys(count).some((id) => id.endsWith(`|${m}`)))
    : [...new Set(Object.keys(count).map((id) => id.split("|")[1]))].sort((a, b) => (MEASURE.test(a) ? 0 : 1) - (MEASURE.test(b) ? 0 : 1) || a.localeCompare(b)).slice(0, 2);
  const main = metrics[0];
  const benches = [...new Set(Object.keys(count).map((id) => id.split("|")[0]))].sort((a, b) =>
    Object.entries(count).filter(([id]) => id.startsWith(`${b}|`)).reduce((x, [, n]) => x + n, 0) - Object.entries(count).filter(([id]) => id.startsWith(`${a}|`)).reduce((x, [, n]) => x + n, 0) || a.localeCompare(b));
  // One row per model at its best run (on the average of the main metric).
  const lower = main ? lowerIsBetter(main) : false;
  const avg = (vals) => { const xs = benches.map((b) => vals[`${b}|${main}`]).filter((v) => typeof v === "number"); return xs.length ? xs.reduce((a, b) => a + b) / xs.length : null; };
  const bestOf = new Map();
  for (const u of comparable) {
    const vals = scoresOf(u), a = avg(vals);
    const kept = bestOf.get(u.run.experience);
    if (!kept || (a !== null && (kept.avg === null || (lower ? a < kept.avg : a > kept.avg)))) bestOf.set(u.run.experience, {...u, vals, avg: a});
  }
  const rows = [...bestOf.values()].sort((a, b) => (a.avg === null) - (b.avg === null) || (lower ? a.avg - b.avg : b.avg - a.avg));
  const values = (row) => ({...row.vals, [`__avg|${main}`]: row.avg});
  const cols = [{id: `__avg|${main}`, bench: "Average", metric: main}, ...benches.flatMap((b) => metrics.map((m) => ({id: `${b}|${m}`, bench: b, metric: m}))).filter((c) => count[c.id])];
  const ranks = {};
  for (const c of cols) ranks[c.id] = [...new Set(rows.map((r) => values(r)[c.id]).filter((v) => typeof v === "number"))].sort((a, b) => lowerIsBetter(c.metric) ? a - b : b - a).slice(0, 2);
  const byMethod = {};
  for (const r of rows) (byMethod[r.run.method || "(unassigned)"] ||= []).push(r);
  const methods = Object.keys(byMethod).sort((a, b) => (a === "(unassigned)") - (b === "(unassigned)")
    || (b === project.focus) - (a === project.focus) || a.localeCompare(b));
  const groups = [...new Set(cols.map((c) => c.bench))];
  const head1 = el("tr", {}, el("th", {rowspan: "2", class: "run-col"}, "Model (its best run)"), el("th", {rowspan: "2"}, "Coverage"),
    groups.map((g) => el("th", {colspan: String(cols.filter((c) => c.bench === g).length), class: "group-head group-end", title: g}, breakable(shortBench(g)))));
  const head2 = el("tr", {}, cols.map((c) => el("th", {class: "result-col group-end", title: `${c.metric} — ${lowerIsBetter(c.metric) ? "lower" : "higher"} is better`}, breakable(c.metric))));
  const bodies = methods.map((m) => el("tbody", {}, byMethod[m].map((row) => {
    const covered = benches.filter((b) => typeof row.vals[`${b}|${main}`] === "number").length;
    return el("tr", {class: row === rows[0] ? "top-row" : "", onclick: () => go(`#/run/${encodeURIComponent(project.name)}/${row.run.id}`)},
      el("td", {class: "run-col", title: row.run.note || row.run.experience}, row.run.experience, el("div", {class: "sub"}, `${m}${m === project.focus ? " · focus" : ""} · v${row.run.version}`)),
      el("td", {class: `num small${covered < benches.length ? " warn" : ""}`}, `${covered}/${benches.length}`),
      cols.map((c) => { const v = values(row)[c.id], rank = typeof v === "number" ? ranks[c.id].indexOf(v) : -1;
        return el("td", {class: `num${rank === 0 ? " first" : rank === 1 ? " second" : ""}`}, typeof v === "number" ? number(v) : "–"); }));
  })));
  // The oracle baseline: on each column, the best score of the reference methods (status
  // "reference" or "baseline"), from any of their comparable runs: what the project aims
  // to reach or to beat. Dark where it beats the best of the other models.
  const isReference = (m) => /reference|baseline/i.test(String(project.methods?.[m]?.status || ""));
  const oracle = {method: "baselines", label: "oracle baseline", best: {}, from: {}};
  for (const u of comparable.filter((u) => isReference(u.run.method))) {
    const vals = scoresOf(u), all = {...vals, [`__avg|${main}`]: avg(vals)};
    for (const c of cols) {
      const v = all[c.id];
      if (typeof v !== "number") continue;
      if (oracle.best[c.id] === undefined || (lowerIsBetter(c.metric) ? v < oracle.best[c.id] : v > oracle.best[c.id])) { oracle.best[c.id] = v; oracle.from[c.id] = u.run; }
    }
  }
  const others = rows.filter((r) => !isReference(r.run.method));
  const oracles = Object.keys(oracle.best).length ? [oracle] : [];
  const oracleBody = oracles.length ? el("tbody", {class: "oracle"}, el("tr", {},
    el("td", {class: "run-col", title: "the best score of each column among the runs of the reference methods, whichever run it is"}, "oracle baseline",
      el("div", {class: "sub"}, `best of ${[...new Set(comparable.filter((u) => isReference(u.run.method)).map((u) => u.run.method))].join(", ")}, per column`)),
    el("td", {}),
    cols.map((c) => {
      const v = oracle.best[c.id];
      const ours = others.map((r) => values(r)[c.id]).filter((x) => typeof x === "number").sort((a, b) => lowerIsBetter(c.metric) ? a - b : b - a)[0];
      const beats = typeof v === "number" && typeof ours === "number" && (lowerIsBetter(c.metric) ? v < ours : v > ours);
      const run = oracle.from[c.id];
      return el("td", {class: `num${beats ? " beats" : ""}`, title: run ? run.experience : "", style: run ? {cursor: "pointer"} : null,
        onclick: run ? () => go(`#/run/${encodeURIComponent(project.name)}/${run.id}`) : null}, typeof v === "number" ? number(v) : "–");
    }))) : null;
  const exportText = (format) => paperExport(format, {vary: [], cols, blocks: methods.map((m) => byMethod[m]).map((rs) => rs.map((r) => ({...r.run, _protocolValues: values(r)}))),
    values: (run) => run._protocolValues, ranks, oracles});
  const copy = (format) => async (event) => {
    try { await navigator.clipboard.writeText(exportText(format)); event.target.textContent = "copied"; } catch (error) { /* no clipboard */ }
    setTimeout(() => { event.target.textContent = format === "latex" ? "Copy LaTeX" : "Copy Markdown"; }, 1500);
  };
  return el("div", {class: "stack"},
    el("div", {class: "card table-wrap map paper-wrap"}, el("table", {class: "paper"}, el("thead", {}, head1, head2), ...bodies, oracleBody)),
    el("div", {class: "map-notes small muted"},
      el("div", {}, `${rows.length} models · ${benches.length} benchmarks · average of ${main || "—"} over the benchmarks a model covers. `,
        el("b", {}, "Bold"), ": best, ", el("u", {}, "underlined"), ": second; coverage in orange when a model misses benchmarks.",
        oracles.length ? " In italics, under the table: the oracle baseline, the best score of the reference methods on each column; dark when no other model beats it." : ""),
      el("div", {class: "actions"}, el("button", {class: "btn small", onclick: copy("latex")}, "Copy LaTeX"), el("button", {class: "btn small", onclick: copy("markdown")}, "Copy Markdown"))),
    apart.length ? el("details", {class: "card block"}, el("summary", {class: "small"}, `${apart.length} run${apart.length > 1 ? "s" : ""} kept apart: not comparable`),
      el("div", {class: "small", style: {marginTop: "6px"}}, apart.slice(0, 30).map((u) => el("div", {}, el("a", {href: `#/run/${encodeURIComponent(project.name)}/${u.run.id}`}, u.run.experience), ` — ${reason(u)}`)))) : null);
}
function protocolsSection(project, runs, kind) {
  const protocols = Object.entries(project.protocols || {}).filter(([, p]) => p.kind === kind);
  if (!protocols.length) {
    return kind === "evaluation" ? el("section", {}, el("h2", {}, "Evaluation protocols"),
      el("div", {class: "card onboard"}, el("h3", {}, "Evaluate every model the same way"),
        el("div", {class: "small muted"}, "Declare the protocol once (its function, its fixed arguments, the metrics of its table), then use it as a step in every experience: all models land in one table, compared alike."),
        commandLine("useml project protocol add standard -f mypkg.eval:evaluate -a split='\"test\"' -m accuracy"),
        codeBlock(`from useml import projects\n\nwith exp.experience("wide/w4", method="wide") as e:\n    model = e.step(train, width=4)\n    e.step(projects.protocol("standard"), model)`))) : null;
  }
  return protocols.map(([name, declared]) => {
    if (kind === "evaluation") {
      return el("section", {}, el("h2", {}, `Protocol · ${name} `, el("span", {class: "count"}, declared.description || "every model evaluated the same way")),
        el("div", {class: "small muted mono", style: {marginBottom: "8px"}}, `${declared.function}(${Object.entries(declared.args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`),
        protocolTable(project, runs, name, declared));
    }
    const used = protocolRuns(runs, name);
    const codes = new Set(used.map((u) => u.step.code).filter(Boolean));
    return el("section", {}, el("h2", {}, `Protocol · ${name} `, el("span", {class: "count"}, declared.description || "data processed the same way")),
      el("div", {class: "small muted mono", style: {marginBottom: "8px"}}, `${declared.function}(${Object.entries(declared.args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`),
      el("div", {class: "bento"}, el("div", {class: "card tile"}, el("div", {class: "tile-name"}, "runs"), el("div", {class: "tile-value"}, `${new Set(used.map((u) => u.run.experience)).size}`),
          el("div", {class: "tile-metric"}, `${codes.size || 1} code version${codes.size > 1 ? "s" : ""}`)),
        el("div", {class: "card tile"}, el("div", {class: "tile-name"}, "changed by a run"), el("div", {class: "tile-value"}, `${used.filter((u) => (u.step.protocol.changed || []).length).length}`),
          el("div", {class: "tile-metric"}, "runs that did not follow it"))),
      stepsTable(project, used, `protocol-${name}`));
  });
}
function renderPhase(root) {
  const project = projectPage.project, runs = pageRuns();
  const phase = PHASES.find(([k]) => k === view.phase) || ["other", "Not classified"];
  const base = `#/projects/${encodeURIComponent(project.name)}`;
  const entries = phaseSteps(runs, phase[0], project);
  const out = [crumbs({label: "Projects", href: "#/projects"}, {label: project.name, href: base}, {label: phase[1]}),
    el("div", {class: "page-head"}, el("h1", {}, phase[1])),
    el("div", {class: "chips phase-nav"}, PHASES.map(([k, t], i) => el("a", {class: `chip${k === phase[0] ? " on" : ""}`, href: `#/phase/${encodeURIComponent(project.name)}/${k}`}, `${i + 1} · ${t}`)))];
  if (phase[0] === "datasets") {
    out.push(...datasetsSection(project, runs));
    mapState.allBenches = true;
    out.push(benchmarksSection(project, runs));
  } else if (phase[0] === "modeling") {
    const models = architecturesOf(runs);
    out.push(el("section", {}, el("h2", {}, "Models ", el("span", {class: "count"}, "the PyTorch modules steps returned, as blocks")),
      Object.keys(models).length ? el("div", {class: "stack"}, Object.entries(models).map(([cls, info]) => {
        const methodRuns = runs.filter((r) => (r.method || "(unassigned)") === (info.method || "(unassigned)"));
        const model = schemaModel(methodRuns.filter((r) => (r.steps || []).some((s) => s.name === info.step)));
        // The figure of the model: the step where data goes through its blocks (the step
        // that builds it only creates them), drawn first; the PyTorch modules under it.
        const flowStep = (info.run.steps || []).find((s) => (s.blocks?.flow || []).length)?.name;
        const flowModel = flowStep ? schemaModel(methodRuns.filter((r) => (r.steps || []).some((s) => s.name === flowStep))) : null;
        return el("div", {class: "stack"}, el("div", {class: "small muted", style: {margin: "0 0 4px"}}, `${info.method || "(unassigned)"} · step ${info.step} · in ${info.runs} run${info.runs > 1 ? "s" : ""}`),
          ...(flowModel ? blockPanels(flowStep, flowModel, info.run, info.run, modelScope(info.run, flowStep)) : []),
          ...(model ? modelPanels(info.step, model, info.run, info.run) : []));
      })) : el("div", {class: "card empty-now"}, "No model recorded yet: a step that returns a PyTorch module (useml ≥ 1.9) shows it here.")));
    out.push(catalogueSection(project, runs));
  } else if (phase[0] === "training") {
    const liveRunsNow = runs.filter((r) => r.live && r.status === "running");
    if (liveRunsNow.length) out.push(runningSection(liveRunsNow));
    const trainingRuns = [...new Set(entries.map((e) => e.run))];
    out.push(curvesSection(trainingRuns));
  } else if (phase[0] === "evaluation") {
    out.push(...[protocolsSection(project, runs, "evaluation")].flat());
    mapState.allBenches = false;
    out.push(benchmarksSection(project, runs));
  } else if (phase[0] === "processing") {
    out.push(...[protocolsSection(project, runs, "processing")].flat());
  } else if (phase[0] === "custom") {
    out.push(figuresGallery(project, entries));
  }
  out.push(el("section", {}, el("h2", {}, "Steps ", el("span", {class: "count"}, `${entries.length} in this phase, newest first`)), stepsTable(project, entries, phase[0])));
  root.replaceChildren(...out.filter(Boolean));
}
function renderMethod(root) {
  const project = projectPage.project;
  const all = pageRuns();
  const runs = all.filter((r) => (r.method || "(unassigned)") === view.method);
  const declared = (project.methods || {})[view.method] || {};
  const base = `#/projects/${encodeURIComponent(project.name)}`;
  const out = [crumbs({label: "Projects", href: "#/projects"}, {label: project.name, href: base}, {label: view.method}),
    el("div", {class: "page-head"}, el("h1", {}, view.method),
       view.method === project.focus ? el("span", {class: "focus-tag"}, "focus") : null,
       declared.status ? el("span", {class: "chip-note"}, declared.status) : null),
    declared.description ? el("p", {class: "lead"}, declared.description) : null,
    el("div", {class: "toolbar"}, primarySelect(project, runs), el("div", {class: "spacer"}),
      view.method !== project.focus && view.method !== "(unassigned)" ? el("button", {class: "btn small", onclick: () =>
        toast(`To work on “${view.method}”, run in the repository:`, `useml project focus ${view.method}`)}, "Set as focus") : null)];
  if (!runs.length) out.push(el("div", {class: "card empty-now"}, "No run of this method yet. ",
    el("a", {href: `#/new/${encodeURIComponent(project.name)}/method`}, "How to start one")));
  else {
    out.push(runningSection(runs));
    out.push(schemaSection(project, runs));
    out.push(evolutionSection(project, runs));
    out.push(ablationSection(project, runs, {scope: "method"}));
    out.push(curvesSection(runs));
    out.push(versionsSection(project, runs));          // at the bottom: rarely read first
  }
  root.replaceChildren(...out.filter(Boolean));
}

// ── the method's schema: data → steps (their components) → benchmarks ──
function schemaModel(runs) {
  const kept = runs.filter((r) => !r.live && (r.steps || []).length).sort((a, b) => (b.ended || 0) - (a.ended || 0));
  if (!kept.length) return null;
  const order = [];
  for (const run of kept) for (const step of run.steps) if (!order.includes(step.name)) order.push(step.name);
  const steps = {};
  for (const name of order) steps[name] = {name, function: null, reads: new Set(), inputs: new Set(), codes: new Set(), known: false};
  for (const run of [...kept].reverse()) for (const step of run.steps) {
    const entry = steps[step.name];
    entry.function = step.function;
    if (step.code) entry.codes.add(step.code);
    if (step.reads) { entry.known = true; step.reads.forEach((r) => entry.reads.add(r)); }
    (step.inputs || []).forEach((d) => entry.inputs.add(d));
  }
  // Records kept before 1.8 do not say which steps a step reads: then, one after the other.
  if (!order.some((n) => steps[n].known)) order.forEach((n, i) => { if (i) steps[n].reads.add(order[i - 1]); });
  const level = {};
  const depth = (n, seen = new Set()) => {
    if (level[n] !== undefined) return level[n];
    if (seen.has(n)) return 0;
    seen.add(n);
    const parents = [...steps[n].reads].filter((r) => steps[r]);
    return level[n] = parents.length ? 1 + Math.max(...parents.map((r) => depth(r, seen))) : 0;
  };
  order.forEach((n) => depth(n));
  // The components of each step: its factors as a tree (`model.config.arch` → config › arch).
  const trees = {};
  for (const name of order) {
    const having = kept.filter((r) => Object.keys(r.factors || {}).some((k) => k.startsWith(`${name}.`)));
    const keys = [...new Set(having.flatMap((r) => Object.keys(r.factors || {})))].filter((k) => k.startsWith(`${name}.`) && !isPlumbing(k, null)).sort();
    const root = {name, children: new Map(), varying: false};
    for (const key of keys) {
      const path = key.slice(name.length + 1).split(".");
      let node = root;
      for (const part of path) {
        if (!node.children.has(part)) node.children.set(part, {name: part, children: new Map(), varying: false});
        node = node.children.get(part);
      }
      const tried = new Map();
      for (const run of having) { const v = JSON.stringify(run.factors?.[key] ?? null); tried.set(v, (tried.get(v) || 0) + 1); }
      // Varies: two runs set different values. Only present in some runs: said apart.
      const set = [...tried.keys()].filter((v) => v !== "null");
      node.key = key; node.tried = tried; node.varying = set.length > 1; node.partial = !node.varying && tried.has("null") && set.length > 0;
    }
    const mark = (node) => { for (const child of node.children.values()) if (mark(child)) node.varying = true; return node.varying; };
    mark(root);
    trees[name] = root;
  }
  return {order, steps, level, trees, kept};
}
function familyChips(project, allRuns) {
  // The family of runs shown by the schema and the table (one choice for both).
  const {families, names, key, current} = currentFamily(project, allRuns);
  return names.length > 1 ? el("div", {class: "toolbar"}, el("span", {class: "small muted"}, "family"),
    el("div", {class: "chips"}, names.map((n) => el("button", {class: `chip${n === current ? " on" : ""}`, title: `runs named ${view.method}/${n}/…`,
      onclick: () => { mapState.family[key] = n; mapState.cell = null; renderProjectsView(); }},
      `${n} · ${families[n].length}`)))) : null;
}
function schemaSection(project, allRuns) {
  const {runs} = currentFamily(project, allRuns);
  const model = schemaModel(runs);
  if (!model) return null;
  // 1. The runs that have settings for these steps (a reference run without them would show
  //    "—" everywhere). 2. Their main result: the method's if they have it, else their own.
  // 3. The default run: the best on it, else one with benchmark scores.
  const settings = (r) => Object.keys(r.factors || {}).filter((k) => model.order.some((n) => k.startsWith(`${n}.`))).length;
  const complete = (r) => settings(r) > 0;
  const pool = model.kept.filter(complete);
  const has = (key) => key && pool.some((r) => typeof r.results?.[key] === "number");
  const candidates = [primaryOf(project, allRuns), primaryOf(project, runs), primaryOf(project, pool.length ? pool : runs)];
  const main = candidates.find(has) || candidates[0];
  const scored = model.kept.filter((r) => typeof r.results?.[main] === "number")
    .sort((a, b) => lowerIsBetter(main) ? a.results[main] - b.results[main] : b.results[main] - a.results[main]);
  const bestRun = scored.find(complete) || pool.find((r) => Object.keys(columnValues(r)).length)
    || pool[0] || scored[0] || model.kept[0];
  mapState.schemaRun ||= {};
  const stateKey = `${project.name}/${view.method}/${family(bestRun)}`;
  const selected = model.kept.find((r) => r.key === mapState.schemaRun[stateKey]) || bestRun;
  const select = el("select", {class: "select", onchange: (e) => { mapState.schemaRun[stateKey] = e.target.value; renderProjectsView(); }},
    [...scored, ...model.kept.filter((r) => !scored.includes(r))].map((r) => el("option", {value: r.key, selected: r === selected ? "selected" : null},
      `${shortName(r.experience)} · v${r.version}${typeof r.results?.[main] === "number" ? ` · ${number(r.results[main])}` : ""}${r === bestRun ? " (best)" : ""}`)));
  const leafValue = (node, run) => run.factors?.[node.key];
  mapState.argOpen ||= new Set();
  const renderNode = (node, depth, path = node.name) => {
    if (node.key !== undefined && !node.children.size) {
      const value = leafValue(node, selected);
      const changed = selected !== bestRun && JSON.stringify(value ?? null) !== JSON.stringify(leafValue(node, bestRun) ?? null);
      const triedText = [...node.tried.entries()].map(([v, n]) => `${show(JSON.parse(v))} ×${n}`).join(" · ");
      return el("div", {class: `atile${node.varying ? " varies" : ""}${node.partial ? " partial" : ""}${changed ? " changed" : ""}`,
          title: `${node.key}\ntried: ${triedText}${node.partial ? "\n(set in some runs only)" : ""}${changed ? `\nbest run: ${show(leafValue(node, bestRun) ?? "—")}` : ""}`},
        el("span", {class: "atile-name"}, node.name), el("span", {class: "atile-value"}, mark(value)),
        node.varying ? el("span", {class: "tried"}, `${[...node.tried.keys()].filter((v) => v !== "null").length} tried`) : null);
    }
    const children = [...node.children.values()];
    const varying = children.filter((c) => c.varying).length;
    const key = `${view.method}/${path}`;
    const open = node.varying || mapState.argOpen.has(key);
    return el("div", {class: `agroup${node.varying ? " varies" : ""}`},
      el("div", {class: "agroup-head", onclick: () => { open ? mapState.argOpen.delete(key) : mapState.argOpen.add(key); renderProjectsView(); }},
        el("span", {class: "group-name"}, node.name), el("span", {class: "faint tiny"}, `${children.length}${varying ? ` · ${varying} vary` : ""} ${open ? "▾" : "▸"}`)),
      open ? el("div", {class: "agrid"}, children.map((c) => renderNode(c, depth + 1, `${path}/${c.name}`))) : null);
  };
  const columns = [];
  for (const name of model.order) (columns[model.level[name]] ||= []).push(name);
  const datasets = [...new Set(model.order.flatMap((n) => [...model.steps[n].inputs]))];
  const scores = Object.entries(columnValues(selected)).map(([id, v]) => { const [bench, metric] = id.split("|"); return {bench, metric, v}; });
  const mainMetric = main ? main.split(".").pop() : null;
  const shownScores = scores.filter((x) => !mainMetric || x.metric === mainMetric).slice(0, 8);
  const benchCount = new Set(scores.map((x) => x.bench)).size;
  const card = (id, title, sub, body, extra = "") => el("div", {class: `schema-card ${extra}`, "data-node": id}, el("div", {class: "schema-title"}, title), sub ? el("div", {class: "tiny muted mono"}, sub) : null, body);
  const stepCard = (name) => {
    const step = model.steps[name], tree = model.trees[name];
    const selectedCode = selected.steps.find((s) => s.name === name)?.code, bestCode = bestRun.steps.find((s) => s.name === name)?.code;
    const badges = [step.codes.size > 1 ? el("span", {class: "chip-note", title: "different code of this step across runs"}, `${step.codes.size} code versions`) : null,
                    selected !== bestRun && selectedCode && bestCode && selectedCode !== bestCode ? el("span", {class: "chip-note warn"}, "code ≠ best run") : null].filter(Boolean);
    const body = tree.children.size ? [...tree.children.values()].map((c) => renderNode(c, 1)) : [el("div", {class: "tiny faint"}, "no plain argument")];
    const archTrees = selected.steps.find((s) => s.name === name)?.architecture;
    const arch = archTrees ? el("div", {class: "chips-row", style: {marginTop: "8px"}}, Object.entries(archTrees).map(([m, t]) =>
      el("span", {class: "chip-note", title: "drawn below the schema"}, `model ${short(t.class)} · ${params(t.params || 0)} ↓`))) : null;
    return card(`step:${name}`, name, step.function, el("div", {}, badges.length ? el("div", {class: "chips-row", style: {margin: "4px 0"}}, badges) : null, el("div", {class: "agrid"}, body), arch), tree.varying ? "varies" : "");
  };
  const flow = el("div", {class: "schema-flow"},
    datasets.length ? el("div", {class: "schema-col"}, card("data", "Data", null, el("div", {class: "chips-row"}, datasets.map((d) => el("span", {class: "chip-note mono"}, d))), "io")) : null,
    columns.map((names) => el("div", {class: "schema-col"}, names.map(stepCard))),
    scores.length ? el("div", {class: "schema-col"}, card("out", "Benchmarks", `${benchCount} measured${mainMetric ? ` · ${mainMetric}` : ""}`,
      el("div", {class: "outs"}, shownScores.map((x) => el("div", {class: "leaf"}, el("span", {class: "leaf-name", title: x.bench}, shortBench(x.bench)), el("span", {class: "leaf-value"}, number(x.v)))),
        benchCount > shownScores.length ? el("a", {class: "tiny", href: `#/projects/${encodeURIComponent(project.name)}`}, `all ${benchCount} benchmarks →`) : null), "io")) : null);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "schema-links");
  const wrap = el("div", {class: "card schema"}, svg, flow);
  // The arrows, once the boxes are laid out: data → steps that load it, step → step it feeds.
  const edges = [];
  for (const name of model.order) {
    for (const from of model.steps[name].reads) if (model.steps[from]) edges.push([`step:${from}`, `step:${name}`]);
    if (model.steps[name].inputs.size) edges.push(["data", `step:${name}`]);
  }
  const producers = new Set(Object.keys(selected.results || {}).map((k) => k.split(".")[0]));
  for (const name of model.order) if (producers.has(name) && scores.length) edges.push([`step:${name}`, "out"]);
  requestAnimationFrame(() => {
    const box = wrap.getBoundingClientRect();
    svg.setAttribute("width", wrap.scrollWidth); svg.setAttribute("height", wrap.scrollHeight);
    svg.innerHTML = `<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--faint)"/></marker></defs>` +
      edges.map(([a, b]) => {
        const from = wrap.querySelector(`[data-node="${CSS.escape(a)}"]`)?.getBoundingClientRect(), to = wrap.querySelector(`[data-node="${CSS.escape(b)}"]`)?.getBoundingClientRect();
        if (!from || !to) return "";
        const x1 = from.right - box.left + wrap.scrollLeft, y1 = from.top - box.top + Math.min(28, from.height / 2);
        const x2 = to.left - box.left + wrap.scrollLeft - 2, y2 = to.top - box.top + Math.min(28, to.height / 2);
        const mid = (x1 + x2) / 2;
        return `<path d="M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}" fill="none" stroke="var(--faint)" stroke-width="1.5" marker-end="url(#arrow)"/>`;
      }).join("");
  });
  const varyingCount = model.order.reduce((n, name) => n + countVarying(model.trees[name]), 0);
  return el("section", {}, el("h2", {}, "Schema ", el("span", {class: "count"}, `data → steps and their components → benchmarks · ${varyingCount} component${varyingCount === 1 ? "" : "s"} vary`)),
    familyChips(project, allRuns),
    el("div", {class: "toolbar"}, el("label", {class: "inline-label"}, "values of", select),
      el("span", {class: "small muted"}, "colored: varies across runs (hover: values tried) · outlined: differs from the best run")),
    wrap, ...model.order.flatMap((name) => [...blockPanels(name, model, selected, bestRun), ...modelPanels(name, model, selected, bestRun)]));
}
