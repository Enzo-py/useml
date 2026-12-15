"use strict";
// ── docs: the package's markdown, one copy, turned into HTML here ───────────
let docsList = null, docPages = {}, docsShown = null;
async function loadDoc(page) {
  if (!docsList) docsList = (await call("api/docs")).docs;
  if (!docPages[page] && docsList.some((d) => d.name === page)) docPages[page] = await call(`api/doc?name=${encodeURIComponent(page)}`);
}
function renderDocs(root) {
  if (!docsList) { root.replaceChildren(el("div", {class: "loading"}, "Loading…")); return; }
  const page = docPages[view.page];
  const key = `${view.page}#${view.anchor || ""}`;
  if (docsShown === key) return;                   // a refresh: the page is already there
  const samePage = docsShown && docsShown.split("#")[0] === view.page && page;
  docsShown = key;
  if (!samePage) {
    const nav = el("nav", {class: "docs-nav", "aria-label": "Documentation pages"}, docsList.map((d) =>
      el("a", {href: `#/docs/${encodeURIComponent(d.name)}`, class: d.name === view.page ? "on" : null}, d.name === "index" ? "Overview" : d.title.replace(/`/g, ""))));
    const body = el("article", {class: "card md"});
    if (page) body.innerHTML = mdToHtml(page.text, view.page);
    else body.append(el("p", {}, `No page named “${view.page}”. `), el("a", {href: "#/docs"}, "Back to the overview"));
    root.replaceChildren(el("div", {class: "docs-layout"}, nav, body));
  }
  const target = view.anchor && document.getElementById(`doc-${view.anchor}`);
  if (target) target.scrollIntoView({block: "start"});
  else if (!samePage) window.scrollTo(0, 0);
}

// A small markdown reader for the docs: headings, paragraphs, lists (nested), fenced
// code, tables, quotes, rules, and inline code, bold, links. Everything is escaped.
function escapeHtml(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function docSlug(text) {
  // As GitHub does: lower case, punctuation dropped, spaces to dashes.
  return text.replace(/`/g, "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1").toLowerCase()
    .replace(/[^\p{L}\p{N} _-]/gu, "").trim().replace(/ /g, "-");
}
function docHref(href, page) {
  if (/^https?:\/\//.test(href)) return {href, external: true};
  const m = href.match(/^(?:\.\/)?([\w-]+)\.md(?:#(.*))?$/) || href.match(/^#(.*)$/);
  if (!m) return null;
  const [name, anchor] = m.length === 3 ? [m[1], m[2]] : [page, m[1]];
  return {href: `#/docs/${encodeURIComponent(name)}${anchor ? `/${encodeURIComponent(anchor)}` : ""}`};
}
function mdInline(text, page) {
  const codes = [];
  let out = text.replace(/(`+)([\s\S]*?[^`])\1(?!`)/g, (_, ticks, code) => `\u0000${codes.push(code.trim()) - 1}\u0000`);
  out = escapeHtml(out);
  out = out.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (whole, label, href) => {
    const target = docHref(href.replace(/&amp;/g, "&"), page);
    if (!target) return label;
    return `<a href="${escapeHtml(target.href)}"${target.external ? ' target="_blank" rel="noopener noreferrer"' : ""}>${label}</a>`;
  });
  out = out.replace(/(^|[^\w])(https?:\/\/[^\s<)]+[^\s<).,;:])/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return out.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${escapeHtml(codes[+i])}</code>`);
}
function mdToHtml(text, page) {
  let lines = text.replace(/\r/g, "").split("\n");
  if (lines[0] === "---") {                              // front matter (SKILL.md): not shown
    const end = lines.indexOf("---", 1);
    if (end > 0) lines = lines.slice(end + 1);
  }
  return mdBlocks(lines, {page, ids: new Map()});
}
const LIST_ITEM = /^(\s*)([-*+]|\d+[.)])(\s+)(.*)$/;
function startsBlock(line) {
  return /^\s*(#{1,6}\s|```|~~~|>|\|)/.test(line) || LIST_ITEM.test(line) || /^\s*(-{3,}|\*{3,})\s*$/.test(line);
}
function mdBlocks(lines, ctx) {
  const html = [], inline = (t) => mdInline(t, ctx.page);
  let i = 0, m;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if ((m = line.match(/^(\s*)(```+|~~~+)/))) {                     // fenced code
      const body = [];
      for (i++; i < lines.length && !lines[i].trim().startsWith(m[2]); i++) body.push(lines[i].slice(Math.min(m[1].length, lines[i].match(/^\s*/)[0].length)));
      i++;
      html.push(`<pre><code>${escapeHtml(body.join("\n"))}</code></pre>`);
    } else if ((m = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/))) {     // heading
      const base = docSlug(m[2]) || "section", n = ctx.ids.get(base) || 0;
      ctx.ids.set(base, n + 1);
      const id = n ? `${base}-${n}` : base;
      html.push(`<h${m[1].length} id="doc-${escapeHtml(id)}">${inline(m[2])}</h${m[1].length}>`);
      i++;
    } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
      html.push("<hr>"); i++;
    } else if (line.trim().startsWith("|") && /^\s*\|?\s*:?-+/.test(lines[i + 1] || "")) {   // table
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|(?=(?:[^`]*`[^`]*`)*[^`]*$)/).map((c) => inline(c.trim().replace(/\\\|/g, "|")));
      const head = cells(line), rows = [];
      for (i += 2; i < lines.length && lines[i].trim().startsWith("|"); i++) rows.push(cells(lines[i]));
      html.push(`<div class="table-scroll"><table><thead><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${
        rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
    } else if (line.startsWith(">")) {                                 // quote
      const body = [];
      for (; i < lines.length && lines[i].startsWith(">"); i++) body.push(lines[i].replace(/^>\s?/, ""));
      html.push(`<blockquote>${mdBlocks(body, ctx)}</blockquote>`);
    } else if (LIST_ITEM.test(line)) {
      i = mdList(lines, i, ctx, html);
    } else {                                                           // paragraph
      const body = [line.trim()];
      for (i++; i < lines.length && lines[i].trim() && !startsBlock(lines[i]); i++) body.push(lines[i].trim());
      html.push(`<p>${inline(body.join(" "))}</p>`);
    }
  }
  return html.join("\n");
}
function mdList(lines, start, ctx, html) {
  const first = lines[start].match(LIST_ITEM);
  const indent = first[1].length, ordered = /\d/.test(first[2]);
  const items = [];
  let i = start;
  while (i < lines.length) {
    const line = lines[i], m = line.match(LIST_ITEM);
    const lead = line.match(/^\s*/)[0].length;
    if (m && lead === indent && /\d/.test(m[2]) === ordered) {         // the next item
      items.push({inner: indent + m[2].length + m[3].length, lines: [m[4]]});
      i++;
    } else if (!line.trim()) {                                         // a blank: the list goes on?
      let j = i + 1;
      while (j < lines.length && !lines[j].trim()) j++;
      const next = lines[j] || "", nextLead = next.match(/^\s*/)[0].length, nm = next.match(LIST_ITEM);
      if (j >= lines.length || !(nextLead > indent || (nm && nextLead === indent && /\d/.test(nm[2]) === ordered))) break;
      items[items.length - 1].lines.push("");
      i++;
    } else if (lead > indent) {                                        // inside the item
      const item = items[items.length - 1];
      item.lines.push(line.slice(Math.min(lead, item.inner)));
      i++;
    } else if (!m && !startsBlock(line) && items[items.length - 1].lines.at(-1) !== "") {
      items[items.length - 1].lines.push(line.trim());                 // a wrapped line
      i++;
    } else break;
  }
  const start1 = ordered ? parseInt(first[2], 10) : 1;
  html.push(`<${ordered ? "ol" : "ul"}${ordered && start1 !== 1 ? ` start="${start1}"` : ""}>${items.map((item) => {
    let body = mdBlocks(item.lines, ctx);
    const loose = item.lines.slice(0, -1).includes("");
    if (!loose) body = body.replace(/^<p>([\s\S]*?)<\/p>/, "$1");   // a tight item: no paragraph
    return `<li>${body}</li>`;
  }).join("")}</${ordered ? "ol" : "ul"}>`);
  return i;
}
function crumbs(...parts) {
  return el("div", {class: "crumbs"}, parts.map((part, i) => [i ? el("span", {class: "faint"}, " / ") : null,
    part.href ? el("a", {href: part.href}, part.label) : el("span", {}, part.label)]));
}
function primarySelect(project, runs) {
  const keys = resultKeys(runs.filter((r) => !r.live));
  if (!keys.length) return null;
  const current = primaryOf(project, runs);
  const select = el("select", {class: "select", "aria-label": "Main result", onchange: (e) => {
    primaries[project.name] = e.target.value; prefs.set("primary", primaries); renderProjectsView(); }},
    keys.map((k) => el("option", {value: k, selected: k === current ? "selected" : null}, k)));
  return el("label", {class: "inline-label"}, "main result", select);
}
function exportMenu(project, runs) {
  const kept = runs.filter((r) => !r.live);
  const save = (name, text, type) => {
    const link = el("a", {href: URL.createObjectURL(new Blob([text], {type})), download: name});
    document.body.append(link); link.click(); link.remove();
  };
  return el("div", {class: "actions"},
    el("button", {class: "btn small", onclick: () => save(`${project.name}.md`, markdown(project, kept), "text/markdown")}, "Export · Markdown"),
    el("button", {class: "btn small", onclick: () => save(`${project.name}.json`, JSON.stringify({project, runs: kept}, null, 1), "application/json")}, "Export · JSON"));
}
function renderProject(root) {
  const project = projectPage.project, runs = pageRuns();
  const primary = primaryOf(project, runs);
  const out = [crumbs({label: "Projects", href: "#/projects"}, {label: project.name}),
    el("div", {class: "page-head"}, el("h1", {}, project.name), historyNote(projectPage.history)),
    project.description ? el("p", {class: "lead"}, project.description) : null,
    el("div", {class: "toolbar"},
      project.focus ? el("span", {class: "focus-tag"}, "Working on ", el("a", {href: `#/projects/${encodeURIComponent(project.name)}/${encodeURIComponent(project.focus)}`}, project.focus)) : null,
      primarySelect(project, runs), el("div", {class: "spacer"}),
      el("button", {class: "btn small", onclick: () => go(`#/new/${encodeURIComponent(project.name)}/method`)}, "+ Add a component"),
      exportMenu(project, runs))];
  out.push(runningSection(runs));
  // methods
  out.push(el("section", {}, el("h2", {}, "Methods ", el("span", {class: "count"}, "what you try")),
    el("div", {class: "method-grid"}, methodsOf(project, runs).map((name) => {
      const declared = (project.methods || {})[name] || {};
      const mine = runs.filter((r) => (r.method || "(unassigned)") === name);
      const kept = mine.filter((r) => !r.live);
      const versions = new Set(kept.map((r) => r.version)).size;
      const own = declared.result && kept.some((r) => declared.result in (r.results || {})) ? declared.result : guessMain(kept);
      const top = own ? best(kept, own) : null;
      const running = mine.filter((r) => r.status === "running").length;
      const last = Math.max(0, ...kept.map((r) => r.ended || 0));
      return el("article", {class: `card method${name === project.focus ? " is-focus" : ""}`, tabindex: "0",
          onclick: () => go(`#/projects/${encodeURIComponent(project.name)}/${encodeURIComponent(name)}`)},
        el("div", {class: "head"}, el("div", {class: "name ellipsis"}, name),
           name === project.focus ? el("span", {class: "focus-tag small"}, "focus") : null,
           declared.status ? el("span", {class: "chip-note"}, declared.status) : null),
        declared.description ? el("div", {class: "small muted"}, declared.description) : null,
        el("div", {class: "method-stats"},
          el("div", {}, el("b", {}, kept.length), el("span", {}, "runs")),
          el("div", {}, el("b", {}, versions), el("span", {}, "versions")),
          el("div", {}, el("b", {}, top === null ? "—" : number(top)), el("span", {class: "ellipsis", title: own || ""}, own ? `best ${own}` : "best")),
          running ? el("div", {}, el("b", {style: {color: "var(--run)"}}, running), el("span", {}, "running")) : null),
        last ? el("div", {class: "tiny faint"}, `last run ${ago(Date.now() / 1000 - last)}`) : el("div", {class: "tiny faint"}, "no run kept yet"));
    }))));
  out.splice(out.length - 1, 0, pipelineSection(project, runs));    // before the methods
  out.push(paperSection(project, runs));
  out.push(latestRunsSection(project, runs));
  root.replaceChildren(...out.filter(Boolean));
}
