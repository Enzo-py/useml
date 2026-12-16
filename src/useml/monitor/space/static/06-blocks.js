"use strict";
// ── a model's blocks (captured when a step returns a PyTorch module) ──
function archPathName(name) {
  // Folded repeats are compared by kind, not by count: "0–5" and "0–11" are the same place.
  return name.replace(/^\d+–\d+$/, "*").replace(/….*$/, "…");
}
function archIndex(tree, path = "", out = {}) {
  // {path: node} of one run's tree.
  out[path] = tree;
  for (const child of tree.children || []) archIndex(child, `${path}/${archPathName(child.name)}`, out);
  return out;
}
function short(cls) { return (cls || "").split(".").pop(); }
function params(n) { return n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n); }
function dims(extra) {
  // What PyTorch prints, made short: "in_features=64, out_features=10" → "64→10".
  if (!extra) return "";
  const io = extra.match(/in_(?:features|channels)=(\d+).*?out_(?:features|channels)=(\d+)/);
  if (io) {
    const kernel = extra.match(/kernel_size=\(?(\d+)/);
    return `${io[1]}→${io[2]}${kernel ? ` k${kernel[1]}` : ""}`;
  }
  // Convolutions print their channels first: "3, 32, kernel_size=(8, 8)" → "3→32 k8".
  const conv = extra.match(/^(\d+), (\d+), kernel_size=\(?(\d+)/);
  if (conv) return `${conv[1]}→${conv[2]} k${conv[3]}`;
  const tuple = extra.match(/^\(?\s*([\d, ]+?)\s*,?\s*\)?(?:,|$)/);
  if (tuple) return tuple[1].replace(/\s+/g, "");
  return extra.length > 28 ? `${extra.slice(0, 27)}…` : extra;
}
function modelPanels(stepName, model, selected, bestRun) {
  // The models a step returned, drawn as nested blocks: a block holds its sub-blocks; its
  // width follows its parameter count; a repeated block is a stack ("×12").
  const withArch = model.kept.filter((r) => r.steps.find((s) => s.name === stepName)?.architecture);
  const mine = selected.steps.find((s) => s.name === stepName)?.architecture;
  if (!mine) return [];
  const best = bestRun.steps.find((s) => s.name === stepName)?.architecture || {};
  mapState.archOpen ||= new Set();
  // The blocks declared with @useml.block, found by their class in any step of the run: a
  // module that is one is drawn under the block's name, with its role, doc, repeat and
  // shared; the plain PyTorch modules under it stay folded until clicked.
  const declaredBy = {};
  for (const s of selected.steps || []) for (const b of Object.values(s.blocks?.blocks || {})) {
    if (!b.class || b.op) continue;
    const seen = declaredBy[b.class];
    if (!seen) declaredBy[b.class] = {...b};
    else for (const k of ["role", "doc", "repeat", "shared", "tools", "settings", "inside"]) if (seen[k] === undefined && b[k] !== undefined) seen[k] = b[k];
    // What it takes and gives: from a step where it ran (the build step only creates it).
    const target = declaredBy[b.class];
    for (const k of ["inputs", "outputs"]) if (!Object.keys(target[k] || {}).length && Object.keys(b[k] || {}).length) target[k] = b[k];
  }
  const declared = (node) => declaredBy[node.class] || null;
  // Declared blocks that are not modules of the tree (functions: tools, helpers), by the
  // block they are called inside.
  const treeClasses = new Set();
  const collect = (n) => { treeClasses.add(n.class); (n.children || []).forEach(collect); };
  Object.values(mine).forEach(collect);
  const calledInside = {};
  for (const b of Object.values(declaredBy)) if (b.inside && !treeClasses.has(b.class)) (calledInside[b.inside] ||= []).push(b);
  const anyDeclared = (node) => !!declared(node) || (node.children || []).some(anyDeclared);
  // Where the blocks are drawn as a figure: the steps of this run whose blocks have a flow.
  const figureSteps = (selected.steps || []).filter((s) => (s.blocks?.flow || []).length).map((s) => s.name);
  return Object.entries(mine).map(([name, tree]) => {
    const indexes = withArch.map((r) => archIndex(r.steps.find((s) => s.name === stepName).architecture[name] || {children: []}));
    const bestIndex = best[name] ? archIndex(best[name]) : {};
    const sig = (n) => `${short(n.class)}×${n.repeat || 1} ${n.extra || ""} ${n.params}`;
    const variants = (path) => { const m = new Map(); for (const ix of indexes) { const t = ix[path] ? sig(ix[path]) : "absent"; m.set(t, (m.get(t) || 0) + 1); } return m; };
    const varies = {};
    const mark = (node, path) => {
      let any = variants(path).size > 1;
      for (const c of node.children || []) if (mark(c, `${path}/${archPathName(c.name)}`)) any = true;
      return varies[path] = any;
    };
    mark(tree, "");
    const someDeclared = anyDeclared(tree);
    const box = (node, path, depth) => {
      const own = variants(path);
      const decl = declared(node);
      const other = bestIndex[path];
      const changed = selected !== bestRun && (!other || sig(other) !== sig(node));
      const kids = node.children || [];
      const key = `${stepName}/${name}${path}`;
      const open = kids.length && (mapState.archOpen.has(key) || (someDeclared
        ? depth === 0 || kids.some(anyDeclared)              // down to the declared blocks only
        : depth < 2 || varies[path]));
      // A list of N identical layers (folded as one child "0–2 ×3") is itself "×3".
      const repeat = decl?.repeat || node.repeat || (kids.length === 1 && kids[0].repeat ? kids[0].repeat : null);
      const colors = decl ? roleColors(decl.role) : null;
      const grow = Math.max(1, Math.log10((node.params || 0) + 10) - 1);
      const title = `${decl ? `${decl.name}${decl.role ? ` (${decl.role})` : ""}${decl.doc ? `\n${decl.doc}` : ""}\n\n` : ""}${node.class}${node.extra ? `\n${node.extra}` : ""}\n${(node.params || 0).toLocaleString()} parameters`
        + (own.size > 1 ? `\nacross runs: ${[...own.entries()].map(([t, n]) => `${t.split(" ")[0]} ×${n}`).join(" · ")}` : "")
        + (changed ? `\nbest run: ${other ? sig(other).split(" ")[0] : "absent"}` : "");
      const style = {flex: `${grow.toFixed(2)} 1 ${kids.length ? 200 : 96}px`};
      if (colors) Object.assign(style, {"--role-fill": colors[0], "--role-stroke": colors[1], "--role-text": colors[2]});
      return el("div", {class: `abox depth-${Math.min(depth, 4)}${own.size > 1 ? " varies" : varies[path] ? " varies-inside" : ""}${changed ? " changed" : ""}${repeat ? " stacked" : ""}${kids.length ? "" : " leaf"}${decl ? " declared" : ""}`,
          style, title},
        el("div", {class: "abox-head"}, el("span", {class: "abox-name"}, decl ? decl.name : depth ? node.name : name),
          decl?.role ? el("span", {class: "abox-role"}, decl.role) : null,
          repeat ? el("span", {class: "abox-repeat"}, `×${repeat}`) : null,
          decl?.shared ? el("span", {class: "abox-shared", title: "the same weights, applied again"}, "shared") : null),
        el("div", {class: "abox-class"}, short(node.class)),
        el("div", {class: "abox-meta"}, [params(node.params || 0), dims(node.extra)].filter(Boolean).join(" · ")),
        decl ? blockDetails(decl, calledInside[decl.name] || []) : null,
        kids.length ? (open
          ? el("div", {class: "abox-kids"}, kids.map((c) => box(c, `${path}/${archPathName(c.name)}`, depth + 1)))
          : someDeclared
            ? moduleList(kids, () => { mapState.archOpen.add(key); renderProjectsView(); })
            : el("button", {class: "abox-more", onclick: (e) => { e.stopPropagation(); mapState.archOpen.add(key); renderProjectsView(); }},
                `${kids.length} block${kids.length > 1 ? "s" : ""} inside`)) : null);
    };
    return el("div", {class: "card block model-panel"},
      el("h4", {}, `Model of step “${stepName}”${name !== "model" ? ` (${name})` : ""} · ${declared(tree)?.name || short(tree.class)} · ${params(tree.params || 0)} parameters`,
        withArch.length > 1 ? el("span", {class: "faint small"}, ` · compared over ${withArch.length} runs`) : null,
        figureSteps.length && selected.method ? el("a", {class: "figure-link", href: `#/projects/${encodeURIComponent(projectPage.project.name)}/${encodeURIComponent(selected.method)}`,
          onclick: () => { mapState.scrollTo = `blocks-${figureSteps[0]}`; }}, `figure of its blocks (step “${figureSteps[0]}”) →`) : null),
      el("div", {class: "abox-root"}, box(tree, "", 0)),
      el("div", {class: "tiny muted", style: {marginTop: "6px"}}, someDeclared
        ? "Each block declared with @useml.block shows its name, role (left border and tag), ×N and shared, its doc, what it takes (→) and gives (←) with their shapes, its settings, its tools and the functions it calls; then its PyTorch modules as a list (click it to draw them as boxes). A box's width follows its size. Colored: differs across runs; light: something inside does; outlined: differs from the best run."
        : "A block holds its sub-blocks; its width follows its size. Colored: differs across runs; light: something inside does; outlined: differs from the best run. Hover a block for its class and dimensions. The parts of the method and their code: declare them with @useml.block."));
  });
}
function blockDetails(decl, called) {
  // What the code declared about a block: doc, inputs and outputs with their shapes,
  // settings (the other blocks it holds are drawn, not listed), tools, functions it calls.
  const io = (items, arrow) => Object.entries(items || {}).map(([k, t]) =>
    el("div", {class: "abox-io", title: `${k}: ${t.type || ""}${t.hint ? ` (declared ${t.hint})` : ""}`}, el("span", {class: "faint"}, arrow), ` ${k} `, el("span", {class: "mono"}, shortType(t.type || t.hint || ""))));
  const settings = Object.entries(decl.settings || {}).filter(([, v]) => !(v && typeof v === "object" && "$block" in v));
  const tools = Array.isArray(decl.tools) ? decl.tools.map((t) => [t, ""]) : Object.entries(decl.tools || {});
  const parts = [
    decl.doc ? el("div", {class: "abox-doc", title: decl.doc}, decl.doc.replace(/`/g, "")) : null,
    ...io(decl.inputs, "→"), ...io(decl.outputs, "←"),
    settings.length ? el("div", {class: "abox-settings"}, settings.map(([k, v]) => el("span", {class: "abox-set", title: `${k} = ${JSON.stringify(v)}`}, `${k} `, el("b", {}, show(v))))) : null,
    tools.length || called.length ? el("div", {class: "abox-tools"},
      tools.map(([t, doc]) => el("span", {class: "abox-tool", title: doc || t}, `🔧 ${t}`)),
      called.map((b) => el("span", {class: "abox-tool", title: `${b.name}${b.role ? ` (${b.role})` : ""}${b.doc ? `\n${b.doc}` : ""}`},
        `${b.role === "tool" ? "🔧" : "ƒ"} ${b.name}`))) : null,
  ].filter(Boolean);
  return parts.length ? el("div", {class: "abox-details"}, parts) : null;
}
function moduleList(kids, openAsBoxes) {
  // The plain PyTorch modules under a declared block, as short lines three levels deep:
  // "embed  Sequential · 8.6K", then its parts indented. A click draws them as boxes.
  const lines = [];
  const add = (node, depth) => {
    lines.push(el("div", {class: "abox-mod", style: {paddingLeft: `${depth * 12}px`}},
      el("span", {class: "abox-mod-name"}, node.name), " ", el("span", {class: "mono"}, short(node.class)),
      node.repeat ? el("span", {class: "abox-repeat"}, ` ×${node.repeat}`) : null,
      el("span", {class: "faint"}, ` · ${[node.params ? params(node.params) : null, dims(node.extra)].filter(Boolean).join(" · ") || "no weight"}`)));
    if (depth < 2) for (const c of node.children || []) add(c, depth + 1);
    else if ((node.children || []).length) lines.push(el("div", {class: "abox-mod faint", style: {paddingLeft: `${(depth + 1) * 12}px`}}, `${node.children.length} inside`));
  };
  for (const k of kids) add(k, 0);
  const shown = lines.slice(0, 14);
  return el("div", {class: "abox-mods", title: "click: draw them as boxes", onclick: (e) => { e.stopPropagation(); openAsBoxes(); }},
    el("div", {class: "abox-mods-head"}, `PyTorch modules (${kids.length})`), shown,
    lines.length > shown.length ? el("div", {class: "abox-mod faint"}, `… ${lines.length - shown.length} more lines`) : null);
}
// ── the blocks declared in the code (@useml.block): how values flow between them ──
function shownType(t) {
  // The hint written in the code, completed by what was seen when it says more (a count, a
  // shape): "list[int]" seen as "list[int]×3" → "list[int]×3"; "Tensor" → "Tensor · Tensor[float32, 8×512]".
  if (!t.hint || t.type.startsWith(t.hint)) return t.type;
  return /\d/.test(t.type) && t.type.includes("[") ? `${t.hint} · ${t.type}` : t.hint;
}
// ── the figure of a step's blocks: a drawing for a paper ──
// Built as one SVG string from the blocks and their flow (sizes measured, not laid out by
// the page), so what is exported is exactly what is drawn. Light colours always: paper.
const FIG_FONT = "Helvetica, Arial, sans-serif";
const FIG_MONO = "Menlo, Consolas, monospace";
const ROLE_COLORS = {                                // fill, stroke, text
  input: ["#f3f4f6", "#6b7280", "#374151"], encoder: ["#e8effd", "#3b6fd6", "#1e3a8a"],
  decoder: ["#f1e9fd", "#8b5cf6", "#4c1d95"], fusion: ["#fdf3d7", "#d08a0b", "#78350f"],
  head: ["#e1f7e8", "#1f9d55", "#14532d"], tool: ["#ffeedd", "#e8650f", "#7c2d12"],
  memory: ["#d9f6f1", "#0d9488", "#134e4a"], router: ["#fce8f3", "#d63384", "#831843"],
  loss: ["#fde4e4", "#dc2626", "#7f1d1d"], module: ["#eef2f7", "#64748b", "#1e293b"],
};
const EXTRA_COLORS = [["#e0f2fe", "#0284c7", "#0c4a6e"], ["#ecfccb", "#65a30d", "#365314"], ["#e0e7ff", "#4f46e5", "#312e81"], ["#fae8ff", "#c026d3", "#701a75"]];
function roleColors(role) {
  if (!role) return ROLE_COLORS.module;
  if (ROLE_COLORS[role]) return ROLE_COLORS[role];
  let h = 0;
  for (const c of role) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return EXTRA_COLORS[h % EXTRA_COLORS.length];
}
const measureCtx = document.createElement("canvas").getContext("2d");
function textWidth(text, size, weight = 400, family = FIG_FONT) { measureCtx.font = `${weight} ${size}px ${family}`; return measureCtx.measureText(String(text)).width; }
function wrapText(text, size, width, maxLines, family = FIG_FONT) {
  const words = String(text || "").replace(/`/g, "").split(/\s+/).filter(Boolean), lines = [];
  let line = "";
  for (const w of words) {
    const next = line ? `${line} ${w}` : w;
    if (textWidth(next, size, 400, family) <= width || !line) line = next;
    else { lines.push(line); line = w; }
    if (lines.length === maxLines) break;
  }
  if (line && lines.length < maxLines) lines.push(line);
  const used = lines.join(" ").split(/\s+/).length;
  if (used < words.length && lines.length) {
    let last = lines[lines.length - 1];
    while (last && textWidth(`${last}…`, size, 400, family) > width) last = last.slice(0, -1);
    lines[lines.length - 1] = `${last.trimEnd()}…`;
  }
  return lines;
}
function esc(text) { return String(text ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c])); }
function safeImage(data) { return typeof data === "string" && /^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(data) ? data : null; }
function shortType(t) {
  // "Tensor[float32, 8×512]" → "8×512"; "list[str]×4" → "list[str]×4"; else the type, short.
  if (!t) return "";
  const m = t.match(/^\w+\[\w+, ([\d×]+|scalar)\]$/);
  const text = m ? m[1] : t;
  return text.length > 22 ? `${text.slice(0, 21)}…` : text;
}
function figureVisual(f) {
  // An example field as {w, h, draw(x, y)}: a thumbnail, a note of text, a small graph.
  const W = 150;
  if (f.kind === "image" && safeImage(f.data)) {
    const [iw, ih] = f.size && f.size[0] ? f.size : [1, 1];
    const w = ih > iw ? Math.round(W * .8 * iw / ih) : W, h = Math.min(Math.round(w * ih / iw), 150);
    return {w, h, draw: (x, y) => `<image href="${f.data}" x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="xMidYMid slice"/><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="#d1d5db"/>`};
  }
  if (f.kind === "graph") {
    const n = f.nodes.length, w = W + 30, h = n > 6 ? 150 : 115, cx = w / 2, cy = h / 2, rx = w / 2 - 24, ry = h / 2 - 14;
    const at = f.nodes.map((_, i) => n === 1 ? [cx, cy] : [cx + rx * Math.cos(2 * Math.PI * i / n - Math.PI / 2), cy + ry * Math.sin(2 * Math.PI * i / n - Math.PI / 2)]);
    return {w, h, draw: (x, y) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="#fafafa" stroke="#e5e7eb"/>` +
      f.edges.map(([a, b, label, ok]) => {
        const [x1, y1] = at[a], [x2, y2] = at[b];
        const color = ok === true ? "#16a34a" : ok === false ? "#dc2626" : "#9ca3af";
        return `<line x1="${x + x1}" y1="${y + y1}" x2="${x + x2}" y2="${y + y2}" stroke="${color}" stroke-width="${ok === undefined ? 1 : 1.6}"${ok === false ? ' stroke-dasharray="3 2"' : ""}/>` +
          (label ? `<text x="${x + (x1 + x2) / 2}" y="${y + (y1 + y2) / 2 - 2}" font-size="8" text-anchor="middle" fill="#6b7280" stroke="#fafafa" stroke-width="3" paint-order="stroke">${esc(label)}</text>` : "");
      }).join("") +
      at.map(([px, py], i) => `<circle cx="${x + px}" cy="${y + py}" r="4" fill="${f.marks?.[i] === true ? "#16a34a" : f.marks?.[i] === false ? "#dc2626" : "#4f46e5"}"/><text x="${x + px}" y="${y + py - 7}" font-size="9" text-anchor="middle" fill="#111827" stroke="#fafafa" stroke-width="3" paint-order="stroke">${esc(f.nodes[i])}</text>`).join("") +
      (f.count && f.count[0] > n ? `<text x="${x + w - 4}" y="${y + h - 4}" font-size="8" text-anchor="end" fill="#9ca3af">${n} of ${f.count[0]} nodes</text>` : "") +
      (f.marks || f.edges.some((e) => e.length > 3) ? `<text x="${x + 4}" y="${y + h - 4}" font-size="8"><tspan fill="#16a34a">● right</tspan><tspan fill="#dc2626">  ● wrong</tspan></text>` : "")};
  }
  const lines = f.kind === "list" ? f.items.slice(0, 4).flatMap((i) => wrapText(`• ${i}`, 10.5, W - 14, 2)).slice(0, 6).concat(f.count > 4 ? [`… ${f.count} in all`] : [])
    : wrapText(f.text || "", 10.5, W - 14, f.kind === "value" ? 2 : 5, f.kind === "value" ? FIG_MONO : FIG_FONT);
  const mono = f.kind === "value" || f.json;
  const w = Math.min(W, Math.max(40, ...lines.map((l) => textWidth(l, 10.5, 400, mono ? FIG_MONO : FIG_FONT) + 14))), h = lines.length * 14 + 10;
  return {w, h, draw: (x, y) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="5" fill="#fffdf5" stroke="#e7dcb8"/>` +
    lines.map((l, i) => `<text x="${x + 7}" y="${y + 17 + i * 14}" font-size="10.5" font-family="${mono ? FIG_MONO : FIG_FONT}" fill="#374151">${esc(l)}</text>`).join("")};
}
// What configures a call rather than flows through the model: a random generator, a
// device, a dtype, a plain number or word, a list of numbers. Left out of the figure unless
// "all inputs" is on (a text the model reads comes as list[str], and is kept).
const TECHNICAL = /^(Generator|device|dtype|str|int|float|bool|NoneType|None|(list|tuple)\[(int|float|bool)\](×\d+)?)$/;
function isTechnical(type) { return TECHNICAL.test(String(type || "").trim()); }
function modelBlocks(mine) {
  // The blocks that hold other blocks (a model and its parts), largest first.
  const kids = (n) => Object.keys(mine.blocks).filter((k) => mine.blocks[k].inside === n && mine.blocks[k].role !== "tool" && !mine.blocks[k].op).length;
  return Object.keys(mine.blocks).filter((n) => kids(n) >= 2).sort((a, b) => kids(b) - kids(a));
}
function figureScope(mine, scope) {
  // A block that holds all the others (a model wrapping its parts) is opened: the figure
  // shows its inside, in a frame named after it. Returns {scope, frame}.
  let frame = null;
  for (let k = 0; k < 4; k++) {
    const here = Object.keys(mine.blocks).filter((n) => (mine.blocks[n].inside ?? null) === scope && mine.blocks[n].figure !== false);
    const kids = here.length === 1 ? Object.keys(mine.blocks).filter((n) => mine.blocks[n].inside === here[0] && mine.blocks[n].role !== "tool" && !mine.blocks[n].op) : [];
    if (kids.length < 2) break;
    frame = scope = here[0];
  }
  if (scope !== null && frame === null) frame = scope;     // a block opened: drawn in its frame
  return {scope, frame};
}
// A value given to this many blocks or more (a mask, positions) is not drawn as one arrow
// per block: it is named once under the figure, as a paper says "the mask is given to
// every layer". It stays drawn into a block that takes nothing else: that block processes it.
const SHARED_MIN = 3;
function listed(names, most) {
  // "a", "a and b", "a, b and c", "a, b, c and 3 more"
  const shown = names.length > most ? [...names.slice(0, most - 1), `${names.length - most + 1} more`] : names;
  return shown.length > 1 ? `${shown.slice(0, -1).join(", ")} and ${shown[shown.length - 1]}` : shown[0] || "";
}
function sharedInputs(edges, blocks, here, frame = null) {
  // Removes from `edges` the arrows not drawn; returns the notes [{label, text}]. What the
  // opened block hides (`hidden=("mask",)`) stays hidden inside it.
  const declared = (e) => (blocks[e.to]?.hidden || []).includes(e.label) ||
    (frame !== null && e.from === `input:${e.label}` && (blocks[frame]?.hidden || []).includes(e.label));
  const takers = new Map();
  for (const e of edges) if (e.from.startsWith("input:") && !e.to.startsWith("output:")) {
    if (!takers.has(e.from)) takers.set(e.from, new Set());
    takers.get(e.from).add(e.to);
  }
  const shared = new Set([...takers].filter(([, to]) => to.size >= SHARED_MIN).map(([id]) => id));
  const others = (to) => edges.filter((e) => e.to === to && !shared.has(e.from) && !declared(e)).length;
  const cut = edges.filter((e) => declared(e) || (shared.has(e.from) && others(e.to) > 0));
  if (!cut.length) return [];
  const byLabel = new Map();
  for (const e of cut) {
    if (!byLabel.has(e.label)) byLabel.set(e.label, {type: e.type, to: new Set(), drawn: false});
    byLabel.get(e.label).to.add(e.to);
  }
  for (const e of cut) edges.splice(edges.indexOf(e), 1);
  for (const e of edges) if (byLabel.has(e.label) && e.from === `input:${e.label}`) byLabel.get(e.label).drawn = true;
  const all = here.filter((n) => blocks[n]?.role !== "tool" && !blocks[n]?.op);
  return [...byLabel].map(([label, x]) => {
    const kind = (String(x.type || "").match(/^\w+\[(\w+), /) || [])[1];
    const whom = !x.drawn && all.length > 1 && all.every((n) => x.to.has(n)) ? "every block"
      : listed([...x.to], 6);
    return {label, text: `${label}${kind ? ` (${kind})` : ""} is ${x.drawn ? "also " : ""}given to ${whom}.`};
  });
}
