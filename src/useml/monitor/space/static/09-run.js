"use strict";
// ── one run, and composing new components ───────────────────────────────────
function renderRun() {
  const body = $("drawerBody");
  const run = projectPage?.runs.find((r) => r.id === route.id);
  if (!run) { $("drawerTitle").textContent = "Run"; $("tabs").replaceChildren(); body.replaceChildren(el("div", {class: "loading"}, projectPage ? "This run is not kept." : "Loading…")); return; }
  $("drawerTitle").textContent = run.experience;
  $("drawerPill").replaceChildren(pill(run.status));
  const origin = {recorded: "recorded by hand", adopted: "adopted from the former system", imported: "imported"}[run.origin];
  $("drawerSub").textContent = [origin, run.method || "(unassigned)", run.machine, run.ended ? new Date(run.ended * 1000).toLocaleString() : null,
                                run.seconds ? duration(run.seconds) : null, `v${run.version}`].filter(Boolean).join(" · ");
  const tabs = [["overview", "Overview"]];
  if (Object.keys(run.curves || {}).length) tabs.push(["metrics", "Curves"]);
  if ((run.configs || []).length) tabs.push(["configs", "Configs"]);
  tabs.push(["alternative", "New alternative"]);
  if (!tabs.some(([k]) => k === activeTab)) activeTab = "overview";
  $("tabs").replaceChildren(...tabs.map(([key, label]) => el("button", {class: `tab${activeTab === key ? " on" : ""}`, onclick: () => { activeTab = key; renderDrawer(); }}, label)));
  const out = [];
  if (activeTab === "overview") {
    if (run.error && (run.error.meaning || run.error.message)) out.push(el("div", {class: "card block error-box"}, el("h4", {}, "Why it stopped"),
      run.error.meaning ? el("div", {class: "meaning"}, run.error.meaning) : null, run.error.message ? el("pre", {}, run.error.message) : null));
    const facts = (entries) => { const kv = el("div", {class: "kv small"}); for (const [k, v] of entries) kv.append(el("div", {}, k), el("div", {class: "mono"}, show(v))); return kv; };
    const runLink = (id, text) => el("a", {href: `#/run/${encodeURIComponent(run.project)}/${encodeURIComponent(id)}`}, text);
    if (run.of) out.push(el("div", {class: "small muted"}, `The scores of the model ${run.model}, measured by the run `, runLink(run.of, run.experience), " (one step scored several models)."));
    if ((run.models || []).length) out.push(el("div", {class: "small muted"}, `This run scored ${run.models.length} models, each a row of its own: `,
      run.models.map((m, i) => [i ? ", " : "", runLink(`${run.id}~${m}`, m)])));
    const table = resultsTable(run.results || {});
    if (table) out.push(table);
    const cached = (run.steps || []).flatMap((s) => (s.cached || []).map((c) => ({...c, by_step: s.name})));
    if (cached.length) out.push(block("Read from the store",
      el("div", {class: "small muted", style: {marginBottom: "8px"}}, "Values these steps did not compute: they were read from the machine's cache. Where each comes from:"),
      el("div", {class: "table-wrap"}, el("table", {class: "settings"}, el("thead", {}, el("tr", {}, ["step", "space", "computed", "by", "commit"].map((h) => el("th", {}, h)))),
        el("tbody", {}, cached.map((c) => el("tr", {},
          el("td", {}, c.by_step), el("td", {class: "mono"}, c.space),
          el("td", {}, c.created ? new Date(c.created * 1000).toLocaleString() : "?"),
          el("td", {}, c.by ? `${c.by.experience || "?"} · ${c.by.step || "?"}` : el("span", {class: "faint"}, "outside a step")),
          el("td", {class: "mono"}, (c.by && c.by.commit) || c.version || "—"))))))));
    if (run.results_dropped) out.push(el("div", {class: "small muted"}, `${run.results_dropped} more numbers in this run's reports were not kept (at most 5 000 per run).`));
    if (Object.keys(run.factors || {}).length) out.push(block("Factors", facts(Object.entries(run.factors))));
    out.push(block("Steps", el("div", {class: "steps"}, (run.steps || []).map((s, i) => el("div", {class: `step${s.done ? " done" : ""}`},
      el("span", {class: "mark"}, s.done ? "✓" : String(i + 1)), el("span", {}, s.name), el("span", {class: "small muted"}, s.done ? duration(s.seconds) : ""),
      el("span", {class: "fn"}, s.function))))));
    const more = [["datasets", (run.datasets || []).join(", ")], ["commit", run.git ? `${run.git.commit}${run.git.dirty ? " (uncommitted changes)" : ""}` : null],
                  ["tags", Object.keys(run.tags || {}).length ? JSON.stringify(run.tags) : null], ["note", run.note],
                  ["source", run.source && run.source.kind !== "unknown" ? `${run.source.kind} ${run.source.path || ""} (${run.source.sha || "?"})` : null],
                  ["imported from", run.imported ? `${run.imported.name || ""}, ${run.imported.date ? new Date(run.imported.date * 1000).toLocaleDateString() : "?"}` : null],
                  ["useml", run.useml]].filter(([, v]) => v);
    if (more.length) out.push(block("Context", facts(more)));
  } else if (activeTab === "metrics") {
    for (const [step, points] of Object.entries(run.curves || {})) {
      const keys = [...new Set(points.flatMap((p) => Object.keys(p)).filter((k) => k !== "step"))];
      out.push(block(`Step · ${step}`, el("div", {style: {display: "grid", gap: "18px"}}, keys.map((k) => chart(points, k)).filter(Boolean))));
    }
  } else if (activeTab === "configs") {
    for (const config of run.configs) out.push(block(`${config.name} · cfg:${config.hash}`, el("pre", {}, config.yaml || JSON.stringify(config.overrides || {}, null, 2))));
  } else if (activeTab === "alternative") {
    const name = `${run.experience}-b`;
    const code = (run.declaration || "").replace(`exp.experience(${JSON.stringify(run.experience).replace(/"/g, "'")}`, `exp.experience('${name}'`);
    const area = el("textarea", {class: "code", spellcheck: "false", rows: String(Math.min(24, code.split("\n").length + 2))});
    area.value = code;
    out.push(block("Declare an alternative",
      el("div", {class: "small muted", style: {marginBottom: "8px"}}, "This run's declaration, under a new name. Change a value (an argument, an override, a tag), copy it into your script and run it on a machine: it appears here as a new row of the ablation map."),
      area,
      el("div", {class: "actions", style: {marginTop: "8px"}}, el("button", {class: "btn small", onclick: async (e) => {
        try { await navigator.clipboard.writeText(area.value); e.target.textContent = "copied"; } catch (error) { area.select(); e.target.textContent = "select it"; }
        setTimeout(() => { e.target.textContent = "copy"; }, 1500); }}, "copy"))));
  }
  const scroll = body.scrollTop;
  if (activeTab === "alternative" && body.querySelector("textarea")) return;     // keep what is typed
  body.replaceChildren(...out); body.scrollTop = scroll;
}

function renderComposer() {
  const body = $("drawerBody");
  const project = projectPage?.project || {name: route.project, methods: {}};
  $("drawerTitle").textContent = "Add a component";
  $("drawerPill").replaceChildren();
  $("drawerSub").textContent = `${project.name} · the page writes what to add; nothing is sent`;
  const kinds = [["method", "Method"], ["dataset", "Dataset"], ["focus", "Focus"]];
  $("tabs").replaceChildren(...kinds.map(([key, label]) => el("button", {class: `tab${route.what === key ? " on" : ""}`,
    onclick: () => go(`#/new/${encodeURIComponent(project.name)}/${key}`)}, label)));
  if (body.dataset.composer === route.what && body.querySelector("input")) return;
  body.dataset.composer = route.what;
  const field = (label, placeholder, value = "") => { const input = el("input", {placeholder, autocomplete: "off"}); input.value = value; return [el("label", {}, label, input), input]; };
  const output = el("div");
  const out = [];
  const run = (command) => el("div", {}, el("div", {class: "small muted", style: {margin: "10px 0 4px"}}, "Run in the repository, on any machine:"), commandLine(command));
  if (route.what === "method") {
    const [l1, name] = field("Name", "wide"), [l2, description] = field("What it tries", "Wider blocks, same budget"),
          [l3, status] = field("Status", "idea, active, reference…", "idea"), [l4, globs] = field("Its experiences (glob, optional)", "wide/*");
    const compose = () => {
      const n = name.value.trim() || "my-method";
      const parts = ["useml project method add", n];
      if (description.value.trim()) parts.push("-d", quote(description.value.trim()));
      if (status.value.trim()) parts.push("-s", quote(status.value.trim()));
      if (globs.value.trim()) parts.push("-e", ...globs.value.split(",").map((g) => quote(g.trim())).filter((g) => g !== "''"));
      output.replaceChildren(...[run(parts.join(" ")),
        /^[A-Za-z0-9_-]+$/.test(n) ? null : el("div", {class: "small", style: {color: "var(--bad)"}}, "A name uses letters, digits, - and _ only."),
        el("div", {class: "small muted", style: {margin: "10px 0 4px"}}, "Then declare its experiences with the method (or match the glob):"),
        codeBlock(`from useml import exp\n\nwith exp.experience(${JSON.stringify(`${n}/first`)}, method=${JSON.stringify(n)}) as e:\n    ...`)].filter(Boolean));
    };
    [name, description, status, globs].forEach((i) => i.addEventListener("input", compose)); compose();
    out.push(block("A new method", el("div", {class: "editor"}, l1, l3), el("div", {class: "editor", style: {marginTop: "10px"}}, l2, l4), output));
  } else if (route.what === "dataset") {
    const [l1, name] = field("Name of its driver", "cifar10-c");
    const compose = () => {
      output.replaceChildren(run(`useml project dataset add ${name.value.trim() || "my-dataset"}`),
        el("div", {class: "small muted", style: {margin: "10px 0 4px"}}, "A dataset is loaded by its driver; to write one:"), commandLine("useml docs datasets"));
    };
    name.addEventListener("input", compose); compose();
    out.push(block("A new dataset", l1, output));
  } else {
    const select = el("select", {class: "select"}, methodsOf(project, pageRuns()).filter((m) => m !== "(unassigned)").map((m) =>
      el("option", {value: m, selected: m === project.focus ? "selected" : null}, m)));
    const compose = () => output.replaceChildren(run(`useml project focus ${select.value}`));
    select.addEventListener("change", compose); compose();
    out.push(block("The method you work on", el("label", {class: "inline-label"}, "focus", select), output));
  }
  out.push(el("div", {class: "small muted"}, "From what exists: ", el("code", {}, "useml project init"), " proposes a method for each group of experience names, the datasets they read and the focus."));
  out.push(el("div", {class: "tiny muted"}, "The project lives in the repository: commit the change, and every machine running it reports it at its next snapshot."));
  body.replaceChildren(...out);
}
function codeBlock(text) {
  const button = el("button", {class: "btn small", onclick: async () => {
    try { await navigator.clipboard.writeText(text); button.textContent = "copied"; } catch (error) { button.textContent = "select it"; }
    setTimeout(() => { button.textContent = "copy"; }, 1500); }}, "copy");
  return el("div", {class: "code-block"}, el("pre", {}, text), button);
}

function markdown(project, runs) {
  const lines = [`# ${project.name}`, ""];
  if (project.description) lines.push(project.description, "");
  if (project.focus) lines.push(`Working on: **${project.focus}**`, "");
  lines.push("## Datasets", "");
  const datasets = new Set([...(project.datasets || []), ...runs.flatMap((r) => (r.datasets || []).map((d) => d.split("[")[0]))]);
  for (const d of [...datasets].sort()) lines.push(`- ${d}: ${runs.filter((r) => (r.datasets || []).some((x) => x.split("[")[0] === d)).length} runs`);
  lines.push("", "## Methods", "");
  for (const m of methodsOf(project, runs)) {
    const info = (project.methods || {})[m] || {}, mine = runs.filter((r) => (r.method || "(unassigned)") === m);
    lines.push(`- **${m}**${info.status ? ` (${info.status})` : ""}: ${info.description || ""} — ${mine.length} runs, ${new Set(mine.map((r) => r.version)).size} versions`);
  }
  if (runs.length) {
    const {vary} = varying(runs), results = resultKeys(runs).slice(0, 8);
    lines.push("", "## Runs", "", `| method | run | status | ${[...vary, ...results].join(" | ")} |`, `|${"---|".repeat(3 + vary.length + results.length)}`);
    for (const r of runs) lines.push(`| ${r.method || ""} | ${r.experience} | ${r.status} | ${[...vary.map((k) => show(r.factors?.[k])), ...results.map((k) => typeof r.results?.[k] === "number" ? number(r.results[k]) : "")].join(" | ")} |`);
  }
  return lines.join("\n") + "\n";
}

