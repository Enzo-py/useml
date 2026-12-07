"use strict";
// ── the operations between blocks (useml.figure), drawn as in a paper ──
// A tensor is a slab (a box seen in relief); its parts are coloured, and the arrow that
// carries a part has its colour.
const PART_COLORS = [["#e0e7ff", "#4f46e5"], ["#fef3c7", "#d97706"], ["#dcfce7", "#16a34a"],
  ["#fce7f3", "#db2777"], ["#e0f2fe", "#0284c7"], ["#f3e8ff", "#9333ea"]];
const OP_SYMBOLS = {add: "+", sub: "−", mul: "×", matmul: "@"};
function slabSvg(x, y, w, h, d, parts, grey = false) {
  // parts: [{frac, i}] along the width (i: the colour), or [] for one plain slab
  const list = parts.length ? parts : [{frac: 1, i: -1}];
  const out = [];
  let px = x;
  list.forEach((p, k) => {
    const pw = w * p.frac;
    const [f, st] = p.i < 0 || grey ? ["#f3f4f6", "#9ca3af"] : PART_COLORS[p.i % PART_COLORS.length];
    out.push(`<polygon points="${px},${y + d} ${px + d},${y} ${px + pw + d},${y} ${px + pw},${y + d}" fill="${f}" stroke="${st}" stroke-width=".9"/>`);
    out.push(`<rect x="${px}" y="${y + d}" width="${pw}" height="${h}" fill="${f}" stroke="${st}" stroke-width=".9"/>`);
    if (k === list.length - 1) out.push(`<polygon points="${px + pw},${y + d} ${px + pw + d},${y} ${px + pw + d},${y + h} ${px + pw},${y + d + h}" fill="${st}" fill-opacity=".22" stroke="${st}" stroke-width=".9"/>`);
    px += pw;
  });
  return out.join("");
}
function sliceRange(index, shape) {
  // "[:, :64]" on a shape [8, 128] -> {from: 0, to: .5}: the part taken along the cut dim
  const items = String(index || "").replace(/^\[|\]$/g, "").split(",").map((t) => t.trim());
  for (let i = items.length - 1; i >= 0; i--) {
    const m = items[i].match(/^(-?\d*):(-?\d*)$/);
    if (!m || (m[1] === "" && m[2] === "")) continue;
    const dim = items[0] === "…" ? (shape?.length || items.length) - (items.length - i) : i;
    const n = shape?.[dim];
    if (!n) return null;
    const at = (t, dflt) => t === "" ? dflt : (Number(t) < 0 ? n + Number(t) : Number(t));
    const from = Math.max(0, at(m[1], 0)), to = Math.min(n, at(m[2], n));
    return {from: from / n, to: to / n, kept: Math.max(0, to - from), of: n};
  }
  return null;
}
function opGlyph(b, name, fields) {
  // {w, h, opDraw(x, y), colors: {out label: colour}, inColors: {in label: colour}, outColor}
  const p = b.params || {}, kind = b.op;
  const outs = Object.keys(b.outputs || {}), ins = Object.keys(b.inputs || {});
  const colors = {}, inColors = {};
  let outColor = null;
  const caption = (lines) => lines.filter(Boolean);
  const defaultName = [kind, `${p.how || "mean"} pool`].includes(name.replace(/ #\d+$/, "")) && kind !== "tensor";
  const title = defaultName ? null : name;
  let w, h, body, cap;
  if (OP_SYMBOLS[kind] || ["add", "sub", "mul"].includes(kind)) {
    w = 28; h = 28;
    body = (x, y) => `<circle cx="${x + 14}" cy="${y + 14}" r="13" fill="#ffffff" stroke="#374151" stroke-width="1.4"/>` +
      `<text x="${x + 14}" y="${y + 19}" font-size="15" font-weight="600" text-anchor="middle" fill="#111827">${OP_SYMBOLS[kind]}</text>`;
    cap = caption([kind === "matmul" ? "matmul" : null]);
  } else if (kind === "split" || kind === "concat") {
    const sizes = (kind === "split" ? p.sizes : p.sizes) || [];
    const total = sizes.reduce((a, c) => a + (c || 0), 0);
    const parts = sizes.length && total ? sizes.map((sz, i) => ({frac: (sz || 0) / total, i})) : [];
    (kind === "split" ? outs : ins).forEach((label, i) => { (kind === "split" ? colors : inColors)[label] = PART_COLORS[i % PART_COLORS.length][1]; });
    w = 74; h = 46;
    body = (x, y) => slabSvg(x, y, 62, 34, 10, parts);
    cap = caption([`${kind}${p.dim !== undefined ? ` · dim ${p.dim}` : ""}`, sizes.length ? sizes.join(" | ") : null]);
  } else if (kind === "slice") {
    const r = sliceRange(p.index, p.shape);
    // the part kept, coloured; the parts left, grey. Each one at least 15 % wide: one
    // column of 25 left out is still seen.
    let parts = r ? [{frac: r.from, i: -1}, {frac: r.to - r.from, i: 0}, {frac: 1 - r.to, i: -1}].filter((q) => q.frac > 0.001) : [];
    if (parts.length > 1) {
      parts = parts.map((q) => ({...q, frac: Math.max(q.frac, 0.15)}));
      const total = parts.reduce((t, q) => t + q.frac, 0);
      parts = parts.map((q) => ({...q, frac: q.frac / total}));
    }
    outColor = PART_COLORS[0][1];
    w = 74; h = 46;
    body = (x, y) => slabSvg(x, y, 62, 34, 10, parts);
    cap = caption([p.index || "slice", r && r.kept < r.of ? `keeps ${r.kept} of ${r.of}` : null]);
  } else if (kind === "tensor") {
    outColor = PART_COLORS[0][1];
    w = 64; h = 46;
    body = (x, y) => slabSvg(x, y, 52, 34, 10, [{frac: 1, i: 0}]);
    cap = caption([(p.shape || []).join("×") || null]);
  } else if (kind === "pool") {
    w = 92; h = 46;
    body = (x, y) => slabSvg(x, y, 40, 34, 10, []) +
      `<path d="M${x + 54},${y + 27} L${x + 66},${y + 27}" stroke="#6b7280" stroke-width="1.2" marker-end="url(#fig-side)"/>` +
      slabSvg(x + 70, y, 8, 34, 10, [{frac: 1, i: 0}]);
    cap = caption([`${p.how || "mean"} pool`, p.dim !== undefined ? `over dim ${p.dim}` : null]);
  } else if (kind === "stack") {
    w = 74; h = 50;
    body = (x, y) => [8, 4, 0].map((d, i) => slabSvg(x + d, y + d, 50, 30, 8, [{frac: 1, i}])).join("");
    cap = caption([`stack${p.dim !== undefined ? ` · dim ${p.dim}` : ""}`]);
  } else if (kind === "regions") {
    const [W, H] = p.size || [4, 3];
    const iw = 120, ih = Math.max(40, Math.min(110, iw * H / W));
    const img = fields.find((f) => f.kind === "image" && safeImage(f.data));
    const boxes = Object.entries(p.boxes || {});
    boxes.forEach(([label], i) => { colors[label] = PART_COLORS[i % PART_COLORS.length][1]; });
    w = iw; h = ih;
    body = (x, y) => (img ? `<image href="${img.data}" x="${x}" y="${y}" width="${iw}" height="${ih}" preserveAspectRatio="none"/>`
        : `<rect x="${x}" y="${y}" width="${iw}" height="${ih}" fill="#f3f4f6"/><text x="${x + iw / 2}" y="${y + ih / 2 + 4}" font-size="10" text-anchor="middle" fill="#9ca3af">image</text>`) +
      `<rect x="${x}" y="${y}" width="${iw}" height="${ih}" fill="none" stroke="#d1d5db"/>` +
      boxes.map(([label, bx], i) => {
        const c = PART_COLORS[i % PART_COLORS.length][1];
        const rx = x + bx[0] / W * iw, ry = y + bx[1] / H * ih, rw = (bx[2] - bx[0]) / W * iw, rh = (bx[3] - bx[1]) / H * ih;
        return `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="${c}" fill-opacity=".12" stroke="${c}" stroke-width="2"/>` +
          `<text x="${rx + 3}" y="${ry + 11}" font-size="10" font-weight="700" fill="${c}" stroke="#ffffff" stroke-width="3" paint-order="stroke">${esc(label)}</text>`;
      }).join("");
    cap = caption(["regions"]);
  } else {
    const t = kind;
    w = textWidth(t, 11, 600, FIG_MONO) + 20; h = 24;
    body = (x, y) => `<rect x="${x}" y="${y}" width="${w}" height="24" rx="12" fill="#f9fafb" stroke="#6b7280"/>` +
      `<text x="${x + w / 2}" y="${y + 16}" font-size="11" font-weight="600" font-family="${FIG_MONO}" text-anchor="middle" fill="#111827">${esc(t)}</text>`;
    cap = [];
  }
  const capW = Math.max(0, ...cap.map((c) => textWidth(c, 10, 400, FIG_MONO)));
  const titleH = title ? 15 : 0;
  const W = Math.max(w, capW, title ? textWidth(title, 11, 700) : 0);
  const H = titleH + h + cap.length * 12 + (cap.length ? 4 : 0);
  return {w: W, h: H, colors, inColors, outColor, opDraw: (x, y) => {
    const ox = x + (W - w) / 2;
    const parts = [`<g><title>${esc(`${name}${b.site ? ` · ${b.site}` : ""}${b.doc ? `\n${b.doc}` : ""}`)}</title>`];
    if (title) parts.push(`<text x="${x + W / 2}" y="${y + 11}" font-size="11" font-weight="700" text-anchor="middle" fill="#111827">${esc(title)}</text>`);
    parts.push(body(ox, y + titleH));
    cap.forEach((c, i) => parts.push(`<text x="${x + W / 2}" y="${y + titleH + h + 13 + i * 12}" font-size="10" font-family="${FIG_MONO}" text-anchor="middle" fill="#4b5563">${esc(c)}</text>`));
    parts.push("</g>");
    return parts.join("");
  }};
}
function roundedPath(points) {
  // A line through these points, its corners rounded (an arrow that goes around boxes).
  const pts = points.filter((p, i) => !i || p[0] !== points[i - 1][0] || p[1] !== points[i - 1][1]);
  let d = `M${pts[0][0]},${pts[0][1]}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const [px, py] = pts[i - 1], [cx, cy] = pts[i], [nx, ny] = pts[i + 1];
    const r = Math.min(10, Math.hypot(cx - px, cy - py) / 2, Math.hypot(nx - cx, ny - cy) / 2);
    d += ` L${cx - Math.sign(cx - px) * r},${cy - Math.sign(cy - py) * r} Q${cx},${cy} ${cx + Math.sign(nx - cx) * r},${cy + Math.sign(ny - cy) * r}`;
  }
  const [lx, ly] = pts[pts.length - 1];
  return `${d} L${lx},${ly}`;
}
function figureSvg(mine, scope, opts, shown, frame = null, sizes = {}) {
  // shown: {"input:x"|"output:y": [example fields]}; frame: the block whose inside this is
  // (drawn around the blocks). Returns {svg, width, height, order}.
  const blocks = mine.blocks, visible = (n) => blocks[n] && blocks[n].figure !== false;
  const toolOf = (n) => blocks[n]?.role === "tool" && (blocks[n].inside ?? null) !== scope;
  const here = Object.keys(blocks).filter((n) => (blocks[n].inside ?? null) === scope && visible(n));
  // Inside an opened block, what comes from outside it (the step's other blocks) is one of
  // its inputs, named by the value: the block drawn alone, as in a paper.
  const outside = (id) => scope !== null && !/^(input|output):/.test(id) && (blocks[id]?.inside ?? null) !== scope;
  const edges = [];
  const seenEdge = new Set();
  // Inside an opened block, a value drawn outside it (a tensor named, a part of a split)
  // keeps its drawing at the input: the slab under its name.
  const parentScope = scope === null ? undefined : (blocks[scope]?.inside ?? null);
  const parentFlow = (mine.flow || []).filter((e) => (e.inside ?? null) === parentScope);
  const drawnFrom = {};
  for (const e of parentFlow) if (e.to === scope && blocks[e.from]?.op) drawnFrom[`input:${e.label}`] ??= {op: e.from, type: e.type};
  for (const e0 of mine.flow || []) {
    if ((e0.inside ?? null) !== scope) continue;
    if (outside(e0.from) && blocks[e0.from]?.op) drawnFrom[`input:${e0.label}`] = {op: e0.from, type: e0.type};
    const e = outside(e0.from) ? {...e0, from: `input:${e0.label}`} : e0;
    if (e.from.startsWith("input:") && !opts.technical && isTechnical(e.type)) continue;
    if (!(e.from.startsWith("input:") || visible(e.from)) || !(e.to.startsWith("output:") || visible(e.to))) continue;
    const id = `${e.from}>${e.to}>${e.label}`;
    if (!seenEdge.has(id)) { seenEdge.add(id); edges.push(e); }
  }
  const notes = opts.technical ? [] : sharedInputs(edges, blocks, here, scope);
  // Several values from one block to the same block (or output): one arrow, its fields
  // listed, not one arrow per field drawn over each other.
  {
    const byPair = new Map();
    for (const e of edges.splice(0)) {
      const key = `${e.from}>${e.to}`;
      if (!byPair.has(key)) { byPair.set(key, {...e, fields: [e.label]}); edges.push(byPair.get(key)); }
      else if (!byPair.get(key).fields.includes(e.label)) byPair.get(key).fields.push(e.label);
    }
  }
  // An opened block that returns an object (a dict) with fields it only passes on: those
  // fields are known one level up (`block → output:graph`, labelled by field). They are
  // listed in the object too, and come straight from the input of the same name.
  const passed = {};
  if (scope !== null) {
    for (const e of parentFlow) {
      if (e.from !== scope || !e.to.startsWith("output:")) continue;
      (passed[e.to] ||= []).includes(e.label) || passed[e.to].push(e.label);
    }
    for (const [out, labels] of Object.entries(passed)) {
      if (labels.length < 2 || !edges.some((e) => e.to === out)) { delete passed[out]; continue; }
      for (const f of labels) {
        if (edges.some((e) => e.to === out && e.fields.includes(f))) continue;
        const from = `input:${f}`;
        // given to the block (an arrow inside, or one into it one level up): it goes through
        const given = edges.find((e) => e.from === from) || parentFlow.find((e) => e.to === scope && e.label === f);
        if (given) edges.push({from, to: out, label: f, fields: [f], inside: scope, type: given.type});
      }
    }
  }
  const nodes = new Map();
  for (const e of edges) for (const id of [e.from, e.to]) if (!nodes.has(id)) nodes.set(id, {id, kind: id.startsWith("input:") ? "input" : id.startsWith("output:") ? "output" : "block", name: id.replace(/^(input|output):/, "")});
  for (const n of here) if (!nodes.has(n)) nodes.set(n, {id: n, kind: "block", name: n});
  // An output made of several fields (a dict: the graph = nodes, edges, labels…) is one
  // object: its fields listed in one box, the arrows come into their row.
  for (const n of nodes.values()) {
    if (n.kind !== "output") continue;
    const coming = [...new Set(edges.filter((e) => e.to === n.id).flatMap((e) => e.fields))];
    const fields = [...(passed[n.id] || []), ...coming.filter((f) => !(passed[n.id] || []).includes(f))].filter((f) => f !== n.name);
    if (fields.length >= 2) n.fields = fields;
  }
  const level = {};
  for (const id of nodes.keys()) level[id] = 0;
  for (let k = 0; k < nodes.size; k++) for (const e of edges) if (nodes.get(e.to)?.kind !== "input") level[e.to] = Math.max(level[e.to], level[e.from] + 1);
  const blockLevels = [...nodes.values()].filter((n) => n.kind === "block").map((n) => level[n.id]);
  const last = (blockLevels.length ? Math.max(...blockLevels) : 0) + 1;
  for (const [id, n] of nodes) { if (n.kind === "output") level[id] = last; if (n.kind === "input") level[id] = 0; }
  // ── each node's box ──
  for (const n of nodes.values()) {
    if (n.kind !== "block") {
      const fields = opts.example ? (shown[n.id] || []) : [];
      n.visuals = fields.map((f) => ({f, v: figureVisual(f)}));
      const src = n.kind === "input" && !n.visuals.length && drawnFrom[n.id];
      if (src) {
        const b = blocks[src.op] || {}, label = n.name;
        const part = opGlyph(b, src.op, []);
        const color = part.colors?.[label] || part.outColor || PART_COLORS[0][1];
        const ci = Math.max(0, PART_COLORS.findIndex((c) => c[1] === color));
        const shape = (String(src.type || "").match(/,\s*([\d×]+)\]$/) || [])[1] || (b.op === "tensor" ? (b.params?.shape || []).join("×") : "");
        const w = Math.max(64, textWidth(shape, 10, 400, FIG_MONO) + 4);
        n.visuals.push({f: {name: label}, v: {w, h: 46 + (shape ? 12 : 0), draw: (x, y) => slabSvg(x + w - 62, y, 52, 32, 10, [{frac: 1, i: ci}]) +
          (shape ? `<text x="${x + w}" y="${y + 56}" font-size="10" font-family="${FIG_MONO}" text-anchor="end" fill="#4b5563">${esc(shape)}</text>` : "")}});
      }
      const labelW = textWidth(n.name, 12, 600, FIG_MONO);
      n.rowsH = n.fields ? n.fields.length * 15 + 6 : 0;
      n.w = Math.max(labelW, ...n.visuals.map((x) => x.v.w), 30, ...(n.fields || []).map((f) => textWidth(f, 10.5, 500, FIG_MONO) + 16));
      n.h = 18 + n.rowsH + (n.rowsH ? 6 : 0) + n.visuals.reduce((s, x) => s + x.v.h + (n.visuals.length > 1 ? 14 : 4) + 2, 0);
      n.total = n.h;
      continue;
    }
    const b = blocks[n.name] || {};
    if (b.op) { Object.assign(n, opGlyph(b, n.name, shown[`op:${n.name}`] || [])); n.total = n.h; n.above = 0; continue; }
    const kids = Object.keys(blocks).filter((k) => blocks[k].inside === n.name && visible(k) && blocks[k].role !== "tool" && !blocks[k].op);
    const tools = {...(b.tools || {})};
    for (const k of Object.keys(blocks)) if (blocks[k].inside === n.name && blocks[k].role === "tool" && visible(k)) tools[k] = blocks[k].doc || "";
    n.kids = kids.map((k) => ({name: k, b: blocks[k], w: Math.max(textWidth(k, 11, 600) + 18, 64), inner: Object.values(blocks).filter((x) => x.inside === k && !x.op).length}));
    n.tools = Object.entries(tools).map(([name, doc]) => ({name, doc, w: textWidth(name, 10.5, 500) + 16}));
    // the blocks inside: in columns, in the order values flow between them
    n.inner = (mine.flow || []).filter((e) => e.inside === n.name && kids.includes(e.from) && kids.includes(e.to));
    const lv = {};
    for (const k of kids) lv[k] = 0;
    for (let r = 0; r < kids.length; r++) for (const e of n.inner) lv[e.to] = Math.max(lv[e.to], lv[e.from] + 1);
    n.kidCols = [];
    for (const k of n.kids) (n.kidCols[lv[k.name]] ||= []).push(k);
    n.kidCols = n.kidCols.filter(Boolean);
    const kidsW = n.kidCols.reduce((s, c) => s + Math.max(...c.map((k) => k.w)), 0) + Math.max(0, n.kidCols.length - 1) * 22 + 24;
    n.kidsH = n.kidCols.length ? Math.max(...n.kidCols.map((c) => c.length * 32 + (c.length - 1) * 8)) : 0;
    n.w = Math.max(200, textWidth(n.name, 14, 700) + 40, n.kids.length ? kidsW : 0);
    n.docLines = opts.docs && b.doc ? wrapText(b.doc, 11, n.w - 24, 3) : [];
    const settings = Object.entries(b.settings || {}).filter(([, v]) => !(v && typeof v === "object" && v.$block));
    n.setLines = opts.settings ? settings.slice(0, 4).map(([k, v]) => { const t = `${k} = ${typeof v === "object" ? JSON.stringify(v) : v}`; return t.length > 34 ? `${t.slice(0, 33)}…` : t; }) : [];
    // its size and its layers, from the PyTorch module of the same class
    const size = opts.sizes ? sizes[n.name] : null;
    n.sizeLines = size ? [`${params(size.params)} parameters`] : [];
    // its layers (the PyTorch modules of its class), drawn as small boxes in rows, in the
    // order the code defines them; not when it holds declared blocks (those are drawn).
    n.layerRows = [];
    if (size && !n.kids.length && size.layers.length) {
      const items = size.layers.map((l) => ({...l, w: textWidth(l.label, 10, 500, FIG_MONO) + 14 + (l.rep ? 4 : 0)}));
      if (size.more) items.push({label: `+${size.more}`, w: textWidth(`+${size.more}`, 10, 500, FIG_MONO) + 14, more: true});
      let row = [], rowW = 0;
      for (const it of items) { if (row.length && rowW + it.w + 14 > n.w - 24) { n.layerRows.push(row); row = []; rowW = 0; } row.push(it); rowW += it.w + 14; }
      if (row.length) n.layerRows.push(row);
    }
    n.layersH = n.layerRows.length ? n.layerRows.length * 26 + 4 : 0;
    n.h = 46 + (n.sizeLines.length ? n.sizeLines.length * 13 + 4 : 0) + n.docLines.length * 14 + (n.setLines.length ? n.setLines.length * 13 + 6 : 0) + n.layersH + (n.kids.length ? n.kidsH + 18 : 0) + 8;
    // the tools: pills in rows under the box
    n.toolRows = [];
    let row = [], rowW = 0;
    for (const t of n.tools) { if (row.length && rowW + t.w + 6 > n.w - 16) { n.toolRows.push(row); row = []; rowW = 0; } row.push(t); rowW += t.w + 6; }
    if (row.length) n.toolRows.push(row);
    n.trayH = n.toolRows.length ? 22 + n.toolRows.length * 24 : 0;
    n.total = n.h + (n.trayH ? n.trayH + 22 : 0) + (b.repeat ? 6 : 0) + (b.repeat && b.shared ? 18 : 0);
    n.above = b.repeat && b.shared ? 18 : 0;
  }
  // ── columns, left to right; the gap fits the labels of the arrows between them ──
  const columns = [];
  for (const [id, n] of nodes) (columns[level[id]] ||= []).push(n);
  const cols = columns.filter(Boolean);
  const labelOf = (e) => {
    if (e.fields?.length > 1) {
      // into an object listed (its rows say it), or the names one per line
      const into = nodes.get(e.to);
      return {name: "", lines: into?.fields ? [] : e.fields, type: ""};
    }
    const named = e.from === `input:${e.label}` || e.to === `output:${e.label}` || nodes.get(e.to)?.fields ||
      (blocks[e.from]?.op === "tensor" && e.label === e.from) || blocks[e.to]?.op === "tensor";   // the slab says it
    return {name: named ? "" : e.label || "", lines: [], type: opts.types ? shortType(e.type) : ""};
  };
  let x = 24, height = 0;
  const colX = [];                 // [left, right] of each column
  cols.forEach((col, i) => {
    const into = edges.filter((e) => col.some((n) => n.id === e.to));
    const gap = i === 0 ? 0 : Math.max(70, ...into.map((e) => { const l = labelOf(e); return Math.max(textWidth(l.name, 11, 500), textWidth(l.type, 10, 400, FIG_MONO), ...l.lines.map((t) => textWidth(t, 10, 500, FIG_MONO) + 12)) + 44; }));
    x += gap;
    const w = Math.max(...col.map((n) => n.w));
    col.forEach((n) => { n.x = x + (n.kind === "input" ? w - n.w : n.kind === "output" ? 0 : (w - n.w) / 2); n.col = i; });
    colX[i] = [x, x + w];
    x += w;
    height = Math.max(height, col.reduce((s, n) => s + n.total, 0) + (col.length - 1) * 34);
  });
  const top = frame ? 58 : 20;
  cols.forEach((col) => {
    let y = top + (height - (col.reduce((s, n) => s + n.total, 0) + (col.length - 1) * 34)) / 2;
    for (const n of col) { n.y = y + (n.above || 0); y += n.total + 34; }
  });
  // ── the main path: the longest from an input to an output, through the most blocks ──
  const order = [...nodes.values()].sort((a, b) => level[a.id] - level[b.id]);
  const best = {}, via = {};
  for (const n of order) best[n.id] = n.kind === "input" ? 0 : -Infinity;
  for (const n of order) for (const e of edges.filter((e) => e.from === n.id)) {
    const gain = best[n.id] + (nodes.get(e.to)?.kind === "block" ? 1 : 0);
    if (gain > best[e.to]) { best[e.to] = gain; via[e.to] = e; }
  }
  const main = new Set();
  const ends = order.filter((n) => n.kind === "output" && best[n.id] > -Infinity).sort((a, b) => best[b.id] - best[a.id]);
  for (let at = ends[0]?.id; at && via[at]; at = via[at].from) main.add(via[at]);
  // ── drawing ──
  const out = [];
  const anchor = (n) => n.kind === "block" ? n.y + n.h / 2 : n.fields ? n.y + 18 + n.rowsH / 2 : n.y + (n.visuals.length ? 18 + n.visuals[0].v.h / 2 : 8);
  const incoming = {}, outgoing = {};
  for (const e of edges) { (incoming[e.to] ||= []).push(e); (outgoing[e.from] ||= []).push(e); }
  const rowY = (n, f) => n.y + 18 + 3 + n.fields.indexOf(f) * 15 + 7.5;
  const spreadY = (n, list, e) => {
    if (n.fields && e) {                                  // into the row(s) of its field(s)
      const ys = e.fields.filter((f) => n.fields.includes(f)).map((f) => rowY(n, f));
      if (ys.length) return (Math.min(...ys) + Math.max(...ys)) / 2;
    }
    if (n.kind !== "block" || list.length < 2) return anchor(n);
    const k = list.indexOf(e);
    return n.y + n.h * (k + 1) / (list.length + 1);
  };
  // An arrow that skips columns would cross the boxes between: it goes around them, in a
  // lane above or below (the side nearer its ends), one lane per arrow.
  const lanes = () => {
    const found = new Map(), count = {above: 0, below: 0}, wanted = [];
    for (const e of edges) {
      const a = nodes.get(e.from), b = nodes.get(e.to);
      if (a === b) continue;
      const y1 = spreadY(a, outgoing[e.from], e), y2 = spreadY(b, incoming[e.to], e);
      if (b.col <= a.col) {
        // backwards (a value given back to a block on its left, a loop): never through the
        // boxes; out to the right, over everything between, down into the target's left
        const span = [...nodes.values()].filter((n) => n.col >= b.col && n.col <= a.col);
        const topY = Math.min(...span.map((n) => n.y - (n.above || 0)));
        wanted.push({e, side: "above", edge: topY, back: true, y2});
        continue;
      }
      if (b.col - a.col < 2) continue;
      const between = [...nodes.values()].filter((n) => n.col > a.col && n.col < b.col);
      const lo = Math.min(y1, y2) - 8, hi = Math.max(y1, y2) + 8;
      if (!between.some((n) => n.y - (n.above || 0) < hi && n.y + n.total > lo)) continue;   // nothing in the way
      const topY = Math.min(...between.map((n) => n.y - (n.above || 0))), lowY = Math.max(...between.map((n) => n.y + n.total));
      const side = Math.abs(y1 - topY) + Math.abs(y2 - topY) <= Math.abs(y1 - lowY) + Math.abs(y2 - lowY) ? "above" : "below";
      wanted.push({e, side, edge: side === "above" ? topY : lowY, y2});
    }
    // The lane nearest the boxes goes to the target nearest them: above, the lowest target
    // first; below, the highest. An outer lane turns closer to its ends than an inner one.
    // Then no two arrows cross.
    const ordered = [...wanted.filter((w) => !w.back).sort((a, b) => a.side === "above" ? b.y2 - a.y2 : a.y2 - b.y2), ...wanted.filter((w) => w.back)];
    const n = {above: wanted.filter((w) => w.side === "above").length, below: wanted.filter((w) => w.side === "below").length};
    for (const w of ordered) {
      const k = count[w.side]++;
      found.set(w.e, {side: w.side, y: w.side === "above" ? w.edge - 16 - k * 16 : w.edge + 16 + k * 16, k, off: Math.min(3, n[w.side] - 1 - k)});
    }
    return found;
  };
  let route = lanes();
  const highest = Math.min(Infinity, ...[...route.values()].map((r) => r.y));
  const shift = Math.max(0, top + 4 - highest);
  if (shift) { for (const n of nodes.values()) n.y += shift; height += shift; route = lanes(); }
  for (const r of route.values()) height = Math.max(height, r.y + 10 - top);
  const edgeSvg = edges.map((e) => {
    const a = nodes.get(e.from), b = nodes.get(e.to);
    const x1 = a.x + a.w + (a.kind === "input" ? 6 : 0), y1 = spreadY(a, outgoing[e.from], e);
    const x2 = b.x - (b.kind === "output" ? 8 : 2), y2 = spreadY(b, incoming[e.to], e);
    const mid = (x1 + x2) / 2, isMain = main.has(e);
    const lane = route.get(e);
    // the arrow of a coloured part (a split, a region…) has its colour
    const tint = !isMain && (a.colors?.[e.label] || a.outColor || b.inColors?.[e.label]);
    const tintMarker = tint ? `fig-part-${PART_COLORS.findIndex((c) => c[1] === tint)}` : null;
    const l = labelOf(e), lx = mid, ly = (y1 + y2) / 2; let d = `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`;
    if (lane) {
      // out into the gap after its column, along the lane, down into the gap before the target
      const ta = colX[a.col][1] + 16 + Math.max(0, lane.off) * 6, tb = colX[b.col][0] - 16 - Math.max(0, lane.off) * 6, cy = lane.y;
      d = roundedPath([[x1, y1], [ta, y1], [ta, cy], [tb, cy], [tb, y2], [x2, y2]]);
      // the label sits on its lane, in one line (lanes are close: two lines would overlap)
      const text = [l.name || l.lines.join(", "), l.type].filter(Boolean).join(" · ");
      return `<path d="${d}" fill="none" stroke="${isMain ? "#111827" : tint || "#9ca3af"}" stroke-width="${isMain ? 2.2 : 1.3}" marker-end="url(#${isMain ? "fig-main" : tintMarker || "fig-side"})"/>` +
        (text ? `<text x="${(ta + tb) / 2}" y="${cy + 3.5}" font-size="10" font-family="${FIG_MONO}" text-anchor="middle" fill="${isMain ? "#111827" : "#4b5563"}" stroke="#ffffff" stroke-width="5" paint-order="stroke">${esc(text)}</text>` : "");
    }
    // several values at once: a small box of their names on the arrow (one object passed)
    const boxW = Math.max(0, ...l.lines.map((t) => textWidth(t, 10, 500, FIG_MONO))) + 12, boxH = l.lines.length * 13 + 6;
    const many = l.lines.length ? `<rect x="${lx - boxW / 2}" y="${ly - boxH / 2}" width="${boxW}" height="${boxH}" rx="4" fill="#ffffff" stroke="${isMain ? "#111827" : "#9ca3af"}"/>` +
      `<text font-size="10" font-weight="500" font-family="${FIG_MONO}" text-anchor="middle" fill="#374151">` +
      l.lines.map((t, i) => `<tspan x="${lx}" y="${ly - boxH / 2 + 3 + i * 13 + 10}">${esc(t)}</tspan>`).join("") + `</text>` : "";
    return `<path d="${d}" fill="none" stroke="${isMain ? "#111827" : tint || "#9ca3af"}" stroke-width="${isMain ? 2.2 : 1.3}" marker-end="url(#${isMain ? "fig-main" : tintMarker || "fig-side"})"/>` + many +
      (l.name ? `<text x="${lx}" y="${ly - (l.type ? 9 : 5)}" font-size="11" font-weight="500" text-anchor="middle" fill="${isMain ? "#111827" : "#4b5563"}" stroke="#ffffff" stroke-width="4" paint-order="stroke">${esc(l.name)}</text>` : "") +
      (l.type ? `<text x="${lx}" y="${ly + 5}" font-size="10" font-family="${FIG_MONO}" text-anchor="middle" fill="#6b7280" stroke="#ffffff" stroke-width="4" paint-order="stroke">${esc(l.type)}</text>` : "");
  });
  for (const n of nodes.values()) {
    if (n.kind !== "block") {
      const right = n.kind === "input";
      out.push(`<text x="${right ? n.x + n.w : n.x}" y="${n.y + 12}" font-size="12" font-weight="600" font-family="${FIG_MONO}" text-anchor="${right ? "end" : "start"}" fill="#111827">${esc(n.name)}</text>`);
      let y = n.y + 18;
      if (n.fields) {
        const rw = Math.max(...n.fields.map((f) => textWidth(f, 10.5, 500, FIG_MONO) + 16));
        out.push(`<rect x="${n.x}" y="${y}" width="${rw}" height="${n.rowsH}" rx="5" fill="#f9fafb" stroke="#9ca3af"/>`);
        n.fields.forEach((f, i) => {
          if (i) out.push(`<path d="M${n.x},${y + 3 + i * 15} L${n.x + rw},${y + 3 + i * 15}" stroke="#e5e7eb"/>`);
          out.push(`<text x="${n.x + 8}" y="${y + 3 + i * 15 + 11}" font-size="10.5" font-weight="500" font-family="${FIG_MONO}" fill="#374151">${esc(f)}</text>`);
        });
        y += n.rowsH + 6;
      }
      for (const {f, v} of n.visuals) {
        const vx = right ? n.x + n.w - v.w : n.x;
        out.push(v.draw(vx, y));
        if (n.visuals.length > 1) out.push(`<text x="${vx}" y="${y + v.h + 11}" font-size="9" fill="#9ca3af">${esc(f.name)}</text>`);
        y += v.h + (n.visuals.length > 1 ? 14 : 4) + 2;
      }
      continue;
    }
    if (n.opDraw) { out.push(n.opDraw(n.x, n.y)); continue; }
    const b = blocks[n.name] || {}, [fill, stroke, ink] = roleColors(b.role);
    const g = [];
    if (b.repeat && !b.shared) for (const d of [8, 4]) g.push(`<rect x="${n.x + d}" y="${n.y + d}" width="${n.w}" height="${n.h}" rx="10" fill="${fill}" stroke="${stroke}" stroke-opacity=".5"/>`);
    g.push(`<rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="10" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>`);
    if (b.role) g.push(`<text x="${n.x + 12}" y="${n.y + 17}" font-size="9" font-weight="700" letter-spacing=".08em" fill="${stroke}">${esc(b.role.toUpperCase())}</text>`);
    g.push(`<text x="${n.x + 12}" y="${n.y + 36}" font-size="14" font-weight="700" fill="${ink}">${esc(n.name)}</text>`);
    if (b.repeat && b.shared) {
      // the same weights again: an arrow that leaves the box and comes back into it
      const lx = n.x + n.w - 34, ty = n.y;
      g.push(`<path d="M${lx + 18},${ty} C${lx + 18},${ty - 22} ${lx - 6},${ty - 22} ${lx - 6},${ty - 1}" fill="none" stroke="${stroke}" stroke-width="1.5" marker-end="url(#fig-side)"/>`);
    }
    if (b.repeat) {
      const t = `×${b.repeat}${b.shared ? " shared" : ""}`, w = textWidth(t, 11, 700) + 12;
      g.push(`<rect x="${n.x + n.w - w - 8}" y="${n.y + 7}" width="${w}" height="18" rx="9" fill="${stroke}"/><text x="${n.x + n.w - 8 - w / 2}" y="${n.y + 20}" font-size="11" font-weight="700" text-anchor="middle" fill="#ffffff">${esc(t)}</text>`);
    }
    let y = n.y + 52;
    n.sizeLines.forEach((line, i) => { g.push(`<text x="${n.x + 12}" y="${y + 1}" font-size="10" font-family="${FIG_MONO}" fill="${i ? "#4b5563" : stroke}"${i ? "" : ' font-weight="700"'}>${esc(line)}</text>`); y += 13; });
    if (n.sizeLines.length) y += 4;
    for (const line of n.docLines) { g.push(`<text x="${n.x + 12}" y="${y + 2}" font-size="11" fill="#4b5563">${esc(line)}</text>`); y += 14; }
    if (n.setLines.length) { y += 4; for (const line of n.setLines) { g.push(`<text x="${n.x + 12}" y="${y + 2}" font-size="10" font-family="${FIG_MONO}" fill="#374151">${esc(line)}</text>`); y += 13; } }
    if (n.layerRows.length) {
      y += 4;
      for (const row of n.layerRows) {
        let lx = n.x + 12;
        row.forEach((it, i) => {
          if (i) g.push(`<path d="M${lx - 12},${y + 10} L${lx - 3},${y + 10}" stroke="${stroke}" stroke-width="1" marker-end="url(#fig-side)"/>`);
          if (it.rep) g.push(`<rect x="${lx + 3}" y="${y + 3}" width="${it.w}" height="20" rx="4" fill="#ffffff" stroke="${stroke}" stroke-opacity=".45"/>`);
          g.push(`<rect x="${lx}" y="${y}" width="${it.w}" height="20" rx="4" fill="#ffffff" stroke="${stroke}" stroke-opacity="${it.more ? ".4" : ".9"}"${it.more ? ' stroke-dasharray="2 2"' : ""}><title>${esc(it.name || "")}</title></rect>` +
            `<text x="${lx + 7}" y="${y + 14}" font-size="10" font-family="${FIG_MONO}" fill="${ink}">${esc(it.label)}</text>`);
          if (it.rep) g.push(`<text x="${lx + it.w + 2}" y="${y - 1}" font-size="9" font-weight="700" text-anchor="end" fill="${stroke}">×${esc(it.rep)}</text>`);
          lx += it.w + 14;
        });
        y += 26;
      }
    }
    if (n.kids.length) {
      const where = {};
      const totalW = n.kidCols.reduce((t, c) => t + Math.max(...c.map((k) => k.w)), 0) + (n.kidCols.length - 1) * 22;
      let kx = n.x + (n.w - totalW) / 2;
      const kidsTop = y + 8;
      for (const [ci, col] of n.kidCols.entries()) {
        const cw = Math.max(...col.map((k) => k.w)), ch = col.length * 32 + (col.length - 1) * 8;
        let ky = y + 8 + (n.kidsH - ch) / 2;
        for (const k of col) {
          const [kf, ks, ki] = roleColors(k.b.role), x0 = kx + (cw - k.w) / 2;
          where[k.name] = [x0, ky, k.w, ci];
          g.push(`<g data-scope="${esc(k.name)}" style="cursor:pointer"><title>${esc(`${k.name}${k.b.doc ? ` · ${k.b.doc}` : ""}${k.inner ? `\n${k.inner} inside: click to open` : ""}`)}</title>` +
            (k.b.repeat && !k.b.shared ? `<rect x="${x0 + 3}" y="${ky + 3}" width="${k.w}" height="32" rx="7" fill="${kf}" stroke="${ks}" stroke-opacity=".5"/>` : "") +
            `<rect x="${x0}" y="${ky}" width="${k.w}" height="32" rx="7" fill="${kf}" stroke="${ks}"/><text x="${x0 + k.w / 2}" y="${ky + 20}" font-size="11" font-weight="600" text-anchor="middle" fill="${ki}">${esc(k.name)}</text>` +
            (k.b.repeat ? `<text x="${x0 + k.w - 4}" y="${ky + 10}" font-size="8" font-weight="700" text-anchor="end" fill="${ks}">${k.b.shared ? "↻" : ""}×${esc(k.b.repeat)}</text>` : "") + `</g>`);
          ky += 40;
        }
        kx += cw + 22;
      }
      let under = 0;
      for (const e of n.inner) {
        const [ax, ay, aw, ac] = where[e.from], [bx, by, , bc] = where[e.to];
        if (bx <= ax) continue;
        const x1 = ax + aw + 1, y1 = ay + 16, x2 = bx - 2, y2 = by + 16, m = (x1 + x2) / 2;
        // over a column of small boxes: under them, never across their names
        const d = bc - ac >= 2
          ? roundedPath([[x1, y1], [x1 + 7, y1], [x1 + 7, kidsTop + n.kidsH + 5 + (under % 3) * 4], [x2 - 7, kidsTop + n.kidsH + 5 + (under++ % 3) * 4], [x2 - 7, y2], [x2, y2]])
          : `M${x1},${y1} C${m},${y1} ${m},${y2} ${x2},${y2}`;
        g.push(`<path d="${d}" fill="none" stroke="${stroke}" stroke-width="1.1" marker-end="url(#fig-side)"/>`);
      }
    }
    if (n.trayH) {
      const ty = n.y + n.h + (b.repeat ? 6 : 0) + 22, [tf, ts, ti] = ROLE_COLORS.tool;
      const cx = n.x + n.w / 2;
      g.push(`<path d="M${cx},${n.y + n.h + (b.repeat ? 8 : 1)} L${cx},${ty - 1}" stroke="${ts}" stroke-width="1.3" stroke-dasharray="3 3" marker-end="url(#fig-tool)" marker-start="url(#fig-tool-back)"/>`);
      g.push(`<text x="${cx + 6}" y="${ty - 8}" font-size="9" fill="${ts}">calls</text>`);
      g.push(`<rect x="${n.x}" y="${ty}" width="${n.w}" height="${n.trayH}" rx="8" fill="#fffaf5" stroke="${ts}" stroke-dasharray="4 3"/>`);
      g.push(`<text x="${n.x + 10}" y="${ty + 14}" font-size="9" font-weight="700" letter-spacing=".08em" fill="${ts}">TOOLS</text>`);
      n.toolRows.forEach((r, i) => {
        let px = n.x + 8;
        for (const t of r) {
          g.push(`<g><title>${esc(t.doc || t.name)}</title><rect x="${px}" y="${ty + 20 + i * 24}" width="${t.w}" height="19" rx="9.5" fill="${tf}" stroke="${ts}"/><text x="${px + t.w / 2}" y="${ty + 33 + i * 24}" font-size="10.5" font-weight="500" text-anchor="middle" fill="${ti}">${esc(t.name)}</text></g>`);
          px += t.w + 6;
        }
      });
    }
    out.push(`<g><title>${esc(`${n.name} · ${b.class || ""}${b.doc ? `\n${b.doc}` : ""}`)}</title>${g.join("")}</g>`);
  }
  let width = x + 24, bottom = top + height + (frame ? 34 : 16);
  if (frame) {
    // the block that holds them: a frame around its parts, its name on top
    const inner = [...nodes.values()].filter((n) => n.kind === "block");
    const fb = blocks[frame] || {}, [, fs, fi] = roleColors(fb.role);
    const x0 = Math.min(...inner.map((n) => n.x)) - 18, x1 = Math.max(...inner.map((n) => n.x + n.w + (blocks[n.name]?.repeat ? 8 : 0))) + 18;
    const y0 = top - 40, y1 = Math.max(...inner.map((n) => n.y + n.total)) + 18;
    const tag = fb.role ? `${fb.role.toUpperCase()}  ` : "";
    const doc = opts.docs && fb.doc ? wrapText(fb.doc, 11, Math.max(120, x1 - x0 - textWidth(frame, 13, 700) - 60), 1)[0] || "" : "";
    edgeSvg.unshift(`<g data-scope="${esc(frame)}" style="cursor:pointer"><title>${esc(`${frame} · ${fb.class || ""}`)}</title>` +
      `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="14" fill="#fcfcfd" stroke="${fs}" stroke-width="1.2" stroke-dasharray="6 4"/>` +
      `<text x="${x0 + 14}" y="${y0 + 21}" font-size="13" font-weight="700" fill="${fi}"><tspan font-size="9" letter-spacing=".08em" fill="${fs}">${esc(tag)}</tspan>${esc(frame)}` +
      (doc ? `<tspan font-size="11" font-weight="400" fill="#6b7280">  —  ${esc(doc)}</tspan>` : "") + `</text>` +
      (fb.repeat ? `<text x="${x1 - 12}" y="${y0 + 21}" font-size="11" font-weight="700" text-anchor="end" fill="${fs}">×${esc(fb.repeat)}</text>` : "") + `</g>`);
    bottom = Math.max(bottom, y1 + 16);
  }
  // ── what the task asks for (useml.example(truth=…)): under the outputs, outside the model ──
  const truth = opts.example ? (shown.truth || []).map((f) => ({f, v: figureVisual(f)})) : [];
  if (truth.length) {
    const outs = [...nodes.values()].filter((n) => n.kind === "output");
    const tx = outs.length ? Math.min(...outs.map((n) => n.x)) : x - 120;
    const above = outs.length ? Math.max(...outs.map((n) => n.y + n.h)) : bottom - 30;
    const ty = Math.max(bottom, above + 24) + 22;
    const ink = "#047857";
    out.push(`<path d="M${tx + 10},${above + 4} L${tx + 10},${ty - 6}" stroke="${ink}" stroke-width="1.2" stroke-dasharray="4 3"/>` +
      `<text x="${tx + 16}" y="${(above + ty) / 2 + 3}" font-size="10" font-style="italic" fill="${ink}">should match</text>` +
      `<text x="${tx}" y="${ty + 12}" font-size="9" font-weight="700" letter-spacing=".08em" fill="${ink}">THE TASK · GROUND TRUTH</text>`);
    let y = ty + 18, tw = textWidth("THE TASK · GROUND TRUTH", 9, 700) + 10;
    for (const {f, v} of truth) {
      out.push(v.draw(tx, y));
      if (truth.length > 1 || f.name !== "truth") out.push(`<text x="${tx}" y="${y + v.h + 11}" font-size="9" fill="#9ca3af">${esc(f.name)}</text>`);
      y += v.h + 16; tw = Math.max(tw, v.w);
    }
    bottom = y + 4;
    width = Math.max(width, tx + tw + 24);
  }
  // ── what is given to many blocks, named once ──
  const legend = [];
  if (notes.length) {
    const lines = notes.map((n) => n.text);
    lines.forEach((line, i) => legend.push(`<text x="24" y="${bottom + 8 + i * 15}" font-size="10.5" fill="#374151">${esc(line)}</text>`));
    width = Math.max(width, 24 + Math.max(...lines.map((l) => textWidth(l, 10.5))) + 16);
    bottom += lines.length * 15 + 6;
  }
  // ── legend: the roles drawn, and the main path ──
  if (opts.legend) {
    const roles = [...new Set([...nodes.values()].filter((n) => n.kind === "block").flatMap((n) => [blocks[n.name]?.role, ...(n.kids || []).map((k) => k.b.role)]).filter((r) => r && r !== "op"))];
    if ([...nodes.values()].some((n) => n.tools?.length) && !roles.includes("tool")) roles.push("tool");
    let lx = 24;
    const ly = bottom + 6;
    if (main.size) { legend.push(`<path d="M${lx},${ly} L${lx + 26},${ly}" stroke="#111827" stroke-width="2.2" marker-end="url(#fig-main)"/><text x="${lx + 34}" y="${ly + 4}" font-size="10.5" fill="#374151">main path of the data</text>`); lx += 34 + textWidth("main path of the data", 10.5) + 20; }
    for (const r of roles) {
      const [f, s] = roleColors(r);
      legend.push(`<rect x="${lx}" y="${ly - 6}" width="14" height="12" rx="3" fill="${f}" stroke="${s}"/><text x="${lx + 20}" y="${ly + 4}" font-size="10.5" fill="#374151">${esc(r)}</text>`);
      lx += 20 + textWidth(r, 10.5) + 16;
    }
    if (legend.length) { bottom += 22; width = Math.max(width, lx + 8); }
  }
  const marker = (id, color, back = false) => `<marker id="${id}" viewBox="0 0 10 10" refX="${back ? 1 : 9}" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="${back ? "M10,0 L0,5 L10,10 z" : "M0,0 L10,5 L0,10 z"}" fill="${color}"/></marker>`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${Math.ceil(width)}" height="${Math.ceil(bottom)}" viewBox="0 0 ${Math.ceil(width)} ${Math.ceil(bottom)}" font-family="${FIG_FONT}">` +
    `<defs>${marker("fig-main", "#111827")}${marker("fig-side", "#9ca3af")}${PART_COLORS.map((c, i) => marker(`fig-part-${i}`, c[1])).join("")}${marker("fig-tool", ROLE_COLORS.tool[1])}${marker("fig-tool-back", ROLE_COLORS.tool[1], true)}</defs>` +
    `<rect width="100%" height="100%" fill="#ffffff"/>${edgeSvg.join("")}${out.join("")}${legend.join("")}</svg>`;
  return {svg, width, height: bottom, notes: notes.map((n) => n.text), order: order.filter((n) => n.kind === "block").map((n) => n.name)};
}
function figureExamples(mine, scope, frame = null) {
  // {"input:x"|"output:y": [hash, field name or null]} — where each example field goes:
  // a field named like an input (output) of the figure goes there; the others of that
  // block, to its first input (output).
  const blocks = mine.blocks, edges = (mine.flow || []).filter((e) => (e.inside ?? null) === scope);
  const wanted = [];
  // The step's example (useml.example) shows the ends of the step: the whole step, or the
  // model that holds it all; not an inner block opened.
  const stepEnds = scope === null || scope === figureScope(mine, null).scope;
  // A field without a name of its own goes to the first input drawn: not one hidden, not a
  // mask nor a technical value (the photo, not the mask that pads the batch).
  const rank = (id) => {
    if (!id.startsWith("input:")) return 0;
    const label = id.slice(6), into = edges.filter((e) => e.from === id);
    if (into.length && into.every((e) => (blocks[e.to]?.hidden || []).includes(label))) return 3;
    const type = String(into[0]?.type || "");
    return isTechnical(type) ? 2 : /^\w+\[bool/.test(type) ? 1 : 0;
  };
  const ranked = (ids) => ids.map((id, i) => [rank(id), i, id]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
  for (const side of ["input", "output"]) {
    const io = edges.filter((e) => side === "input" ? e.from.startsWith("input:") : e.to.startsWith("output:"));
    const byBlock = new Map();
    for (const e of io) {
      const name = side === "input" ? e.to : e.from, id = side === "input" ? e.from : e.to;
      const hash = blocks[name]?.example?.[side];
      if (!hash || blocks[name]?.op) continue;           // an operation shows its example itself
      if (!byBlock.has(name)) byBlock.set(name, {hash, ids: []});
      if (!byBlock.get(name).ids.includes(id)) byBlock.get(name).ids.push(id);
    }
    const all = ranked([...new Set(io.map((e) => side === "input" ? e.from : e.to))]);
    const step = stepEnds && mine.example?.[side];    // useml.example(...) in the step: first
    if (step && all.length) { wanted.push({side, hash: step, ids: all}); continue; }
    for (const {hash, ids} of byBlock.values()) wanted.push({side, hash, ids: ranked(ids)});
    const own = frame && blocks[frame]?.example?.[side];
    if (own && all.length && !byBlock.size) wanted.push({side, hash: own, ids: all});
  }
  // what the task asks for (useml.example(truth=...)): under the outputs, outside the model
  if (stepEnds && mine.example?.truth) wanted.push({side: "truth", hash: mine.example.truth, ids: ["truth"]});
  // an operation that keeps an example (useml.figure.regions): its image, drawn in it
  for (const [name, b] of Object.entries(blocks)) {
    if (b.op && b.example?.input && (b.inside ?? null) === scope) wanted.push({side: "op", hash: b.example.input, ids: [`op:${name}`]});
  }
  return wanted;
}
async function figureFields(wanted, known) {
  const shown = {};
  for (const {hash, ids} of wanted) {
    if (!known.has(hash)) continue;
    let example;
    try { example = await datasetExample(hash); } catch { continue; }
    const names = new Set(ids.map((id) => id.replace(/^(input|output):/, "")));
    for (const f of example.fields || []) {
      const id = ids.find((i) => i.replace(/^(input|output):/, "") === f.name) || (names.has(f.name) ? null : ids[0]);
      if (id) (shown[id] ||= []).push(f);
    }
  }
  return shown;
}
function download(name, blob) {
  const a = el("a", {href: URL.createObjectURL(blob), download: name});
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function layerLabel(node) {
  // A layer as a paper names it. A container (Sequential…) says what it holds, under the
  // attribute's name: "embed · MLP 64→128→128", "head · Linear 64→1 · LayerNorm".
  const cls = short(node.class);
  if (!/^(Sequential|ModuleList|ModuleDict)$/.test(cls) || !(node.children || []).length) {
    return `${cls}${dims(node.extra) ? ` ${dims(node.extra)}` : ""}`;
  }
  const weighted = node.children.filter((c) => c.params);
  const linear = weighted.length && weighted.every((c) => short(c.class) === "Linear" && /→/.test(dims(c.extra)));
  if (linear) {
    const chain = weighted.map((c) => dims(c.extra).split("→"));
    return `${node.name} · ${weighted.length > 1 ? "MLP" : "Linear"} ${[chain[0][0], ...chain.map((d) => d[1])].join("→")}`;
  }
  const parts = (weighted.length ? weighted : node.children).slice(0, 3).map((c) => `${short(c.class)}${c.repeat ? ` ×${c.repeat}` : ""}`);
  return `${node.name} · ${parts.join(" → ")}${(weighted.length || node.children.length) > 3 ? " …" : ""}`;
}
function blockSizes(run, blocks) {
  // {block: {params, parts}}: the PyTorch module of a block's class, found in the models the
  // run's steps returned — its parameter count and its layers ("ModuleList ×3", "Linear 64→10").
  const byClass = {};
  const walk = (node) => { if (node.class && !(node.class in byClass)) byClass[node.class] = node; (node.children || []).forEach(walk); };
  for (const step of run?.steps || []) for (const tree of Object.values(step.architecture || {})) walk(tree);
  const declaredClasses = new Set(Object.values(blocks).map((b) => b.class));
  const out = {};
  for (const [name, b] of Object.entries(blocks)) {
    const node = byClass[b.class];
    if (!node) continue;
    const layers = [];
    for (const c of node.children || []) {
      if (declaredClasses.has(c.class)) continue;                 // drawn as a block of its own
      if (!c.params && !(c.children || []).length) continue;      // dropout, activations: no weight
      // a list of N identical layers is that layer, ×N
      // (down a chain of single children: TransformerEncoder › ModuleList › 0–5 ×6)
      let only = null;
      for (let at = c, k = 0; k < 3 && (at.children || []).length === 1; k++) { at = at.children[0]; if (at.repeat) { only = at; break; } }
      const label = only ? `${short(only.class)}${dims(only.extra) ? ` ${dims(only.extra)}` : ""}` : layerLabel(c);
      layers.push({label, rep: only ? only.repeat : c.repeat || null, name: c.name});
    }
    out[name] = {params: node.params || 0, layers: layers.slice(0, 8), more: Math.max(0, layers.length - 8)};
  }
  return out;
}
function figurePanel(stepName, mine, scope, setScope, source = null, run = null) {
  // The figure of the blocks of one step (at the scope opened), its options and its exports.
  mapState.figure ||= {docs: true, types: true, settings: false, example: true, legend: true};
  const opts = mapState.figure;
  if (opts.sizes === undefined) opts.sizes = true;
  if (opts.technical === undefined) opts.technical = false;
  const sizes = blockSizes(run, mine.blocks || {});
  if (!(mine.flow || []).length) return el("div", {class: "small muted"},
    "These blocks are built in this step but not called: no data goes through them here. The figure is drawn in the step that calls them; their settings are in “versions and settings”.");
  const box = el("div", {class: "figure-box"}, el("span", {class: "tiny faint"}, "drawing…"));
  const caption = el("p", {class: "figure-caption"});
  const known = new Set(projectPage?.examples || []);
  const {scope: drawn, frame} = figureScope(mine, scope);
  const wanted = figureExamples(mine, drawn, frame);
  const missing = wanted.filter((w) => !known.has(w.hash)).length;
  let current = null;
  const draw = async () => {
    const shown = opts.example ? await figureFields(wanted, known) : {};
    current = figureSvg(mine, drawn, opts, shown, frame, sizes);
    box.innerHTML = current.svg;
    box.querySelector("svg").style.maxWidth = `${Math.ceil(current.width)}px`;   // fits the page; never larger than drawn
    box.querySelectorAll("[data-scope]").forEach((g) => g.addEventListener("click", () => setScope(g.getAttribute("data-scope"))));
    const docs = [...(frame ? [frame] : []), ...current.order].filter((n) => mine.blocks[n]?.doc).map((n) => `${n}: ${mine.blocks[n].doc.replace(/`/g, "").replace(/\.$/, "")}.`);
    caption.textContent = `${drawn ? `Inside “${drawn}”` : `The blocks of step “${stepName}”`}, from the inputs (left) to the outputs (right); the bold arrows follow the main path of the data. ${current.notes.join(" ")} ${docs.join(" ")}`.replace(/\s+/g, " ").trim();
  };
  draw();
  const toggle = (key, text, title) => el("label", {class: "inline-label", title},
    el("input", {type: "checkbox", ...(opts[key] ? {checked: ""} : {}), onchange: (e) => { opts[key] = e.target.checked; draw(); }}), text);
  const file = `figure-${(drawn || stepName).replace(/[^\w.-]+/g, "-")}`;
  const svgBlob = () => new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${current.svg}`], {type: "image/svg+xml"});
  const png = () => {
    const image = new Image(), scale = 3;
    image.onload = () => {
      const canvas = el("canvas", {width: Math.ceil(current.width * scale), height: Math.ceil(current.height * scale)});
      const ctx = canvas.getContext("2d");
      ctx.scale(scale, scale); ctx.drawImage(image, 0, 0);
      canvas.toBlob((blob) => download(`${file}.png`, blob), "image/png");
    };
    image.src = URL.createObjectURL(svgBlob());
  };
  // What is drawn: the whole step, or one model opened alone (its inputs and outputs).
  const models = modelBlocks(mine);
  const drawPick = models.length ? el("div", {class: "toolbar"}, el("span", {class: "small muted"}, "draw"),
    el("div", {class: "chips"}, [[null, "the whole step"], ...models.map((m) => [m, `the model “${m}” alone`])].map(([value, text]) =>
      el("button", {class: `chip${(scope ?? null) === value ? " on" : ""}`, onclick: () => setScope(value)}, text)))) : null;
  return el("div", {},
    drawPick,
    el("div", {class: "toolbar figure-tools"},
      toggle("docs", "docs", "the doc of each block, under its name"), toggle("types", "types", "the type or shape of what each arrow carries"),
      toggle("settings", "settings", "the first settings of each block"),
      Object.keys(sizes).length ? toggle("sizes", "layers", "the parameters and the layers of each block, from the PyTorch module of its class") : null, toggle("example", "example", "a real input and output, kept with @useml.block(example=True)"),
      toggle("legend", "legend", "the roles and the main path"),
      toggle("technical", "all inputs", "every arrow: also the inputs that configure a call (a random generator, a device, a plain number or word, a list of numbers), and the ones given to many blocks, which are otherwise named once under the figure"),
      el("span", {class: "grow"}),
      el("button", {class: "btn small", onclick: () => current && download(`${file}.svg`, svgBlob())}, "SVG"),
      el("button", {class: "btn small", onclick: () => current && png()}, "PNG"),
      el("button", {class: "btn small", onclick: (e) => { navigator.clipboard?.writeText(caption.textContent); e.target.textContent = "copied"; }}, "copy caption")),
    box, caption,
    source ? el("div", {class: "tiny faint"}, source) : null,
    missing ? el("div", {class: "tiny muted"}, `${missing} example${missing > 1 ? "s" : ""} kept on the machine, not shared: `, el("code", {}, "useml monitor examples on"), " there.") : null,
    !Object.values(mine.blocks).some((b) => b.role || b.tools || b.repeat || b.example) ? el("div", {class: "tiny muted", style: {marginTop: "4px"}},
      "More in the figure: ", el("code", {}, '@useml.block("name", role="encoder", tools=[…], repeat="layers", example=True)'), " — see “The figure” in the docs (projects.md).") : null);
}
function modelScope(run, stepName) {
  // The block of `stepName` that is the model a step returned (same class as its PyTorch
  // root), else the largest block holding others: the Modeling page draws it alone.
  const mine = blocksOf(run, stepName);
  if (!mine) return null;
  const roots = new Set((run.steps || []).flatMap((s) => Object.values(s.architecture || {}).map((t) => t.class)));
  const models = modelBlocks(mine);
  return models.find((n) => roots.has(mine.blocks[n].class)) || models[0] || null;
}
function blocksOf(run, stepName) { return run.steps.find((s) => s.name === stepName)?.blocks || null; }
function throughOps(flow, blocks) {
  // The arrows with the operations (useml.figure) taken out: A → split → B becomes A → B,
  // labelled as it reaches B.
  const isOp = (id) => !!blocks[id]?.op;
  if (!flow.some((e) => isOp(e.from) || isOp(e.to))) return flow;
  const out = [], seen = new Set();
  const origins = (id, depth = 0) => depth > 8 ? [] : flow.filter((e) => e.to === id).flatMap((e) => isOp(e.from) ? origins(e.from, depth + 1) : [e]);
  for (const e of flow) {
    if (isOp(e.to)) continue;
    const starts = isOp(e.from) ? origins(e.from) : [e];
    for (const s0 of starts) {
      const joined = {...e, from: s0.from};
      const id = `${joined.from}>${joined.to}>${joined.label}>${joined.inside}`;
      if (!seen.has(id)) { seen.add(id); out.push(joined); }
    }
  }
  return out;
}
function blockPanels(stepName, model, selected, bestRun, defaultScope = null) {
  // One panel per step whose code declares blocks: inputs → blocks → outputs, with arrows
  // labelled by the value they carry. A block that calls other blocks opens on its inside.
  // VERSIONS PICKED PER BLOCK: choose a version of each block (for the whole method); the
  // panel then shows the best run that used that mix, and its score — or says it never ran.
  if (!blocksOf(selected, stepName) && !model.kept.some((r) => blocksOf(r, stepName))) return [];
  const withBlocks = model.kept.filter((r) => blocksOf(r, stepName));
  mapState.blockPick ||= {};
  const picks = mapState.blockPick[view.method] ||= {};
  const main = primaryOf(projectPage.project, model.kept);
  const lower = main ? lowerIsBetter(main) : false;
  const scoreOf = (r) => typeof r.results?.[main] === "number" ? r.results[main] : null;
  const bestAmong = (runs) => runs.filter((r) => scoreOf(r) !== null).sort((a, b) => lower ? scoreOf(a) - scoreOf(b) : scoreOf(b) - scoreOf(a))[0] || null;
  const codesOf = (run) => { const out = {}; for (const st of run.steps || []) for (const [n, b] of Object.entries(st.blocks?.blocks || {})) if (b.code && !(n in out)) out[n] = b.code; return out; };
  const matches = (run, mix) => { const codes = codesOf(run); return Object.entries(mix).every(([n, h]) => codes[n] === h); };
  const picked = Object.keys(picks).length ? model.kept.filter((r) => matches(r, picks)) : [];
  const shown = Object.keys(picks).length ? (bestAmong(picked) || picked.find((r) => blocksOf(r, stepName)) || selected) : selected;
  const mine = blocksOf(shown, stepName) || blocksOf(selected, stepName) || blocksOf(withBlocks[0], stepName);
  if (!mine || !Object.keys(mine.blocks || {}).length) return [];
  const best = blocksOf(bestRun, stepName) || {blocks: {}};
  mapState.blockScope ||= {};
  const scopeKey = `${view.method}/${stepName}`;
  let scope = scopeKey in mapState.blockScope ? mapState.blockScope[scopeKey] : defaultScope;
  if (scope !== null && !mine.blocks[scope]) scope = null;
  // The details list the declared blocks; an operation between two (useml.figure) is
  // looked through: its arrows join the blocks on each side. The figure draws it.
  const blocks = Object.fromEntries(Object.entries(mine.blocks).filter(([, b]) => !b.op)), flow = throughOps(mine.flow || [], mine.blocks);
  const here = Object.keys(blocks).filter((n) => (blocks[n].inside ?? null) === scope);
  const edges = flow.filter((e) => (e.inside ?? null) === scope);
  const nodes = new Map();                          // id -> {id, kind, name}
  for (const e of edges) for (const id of [e.from, e.to]) if (!nodes.has(id)) nodes.set(id, {id, kind: id.startsWith("input:") ? "input" : id.startsWith("output:") ? "output" : "block", name: id.replace(/^(input|output):/, "")});
  for (const n of here) if (!nodes.has(n)) nodes.set(n, {id: n, kind: "block", name: n});
  // Columns: the longest path from an input; the outputs last.
  const level = {};
  for (const [id, n] of nodes) level[id] = 0;
  for (let k = 0; k < nodes.size; k++) for (const e of edges) if (nodes.get(e.to)?.kind !== "input") level[e.to] = Math.max(level[e.to], level[e.from] + 1);
  const blockLevels = [...nodes.values()].filter((n) => n.kind === "block").map((n) => level[n.id]);
  const last = (blockLevels.length ? Math.max(...blockLevels) : 0) + 1;
  for (const [id, n] of nodes) { if (n.kind === "output") level[id] = last; if (n.kind === "input") level[id] = 0; }
  const columns = [];
  for (const [id, n] of nodes) (columns[level[id]] ||= []).push(n);
  // Across runs: the versions of each block's code, the values tried for each setting.
  const across = {};
  for (const run of withBlocks) for (const [name, b] of Object.entries(blocksOf(run, stepName).blocks || {})) {
    if (b.op) continue;
    const entry = across[name] ||= {codes: new Map(), settings: {}, used: []};
    entry.used.push({run, hash: b.code, cls: b.class});
    if (b.code && !entry.codes.has(b.code)) entry.codes.set(b.code, run.ended || 0);
    for (const [k, v] of Object.entries(b.settings || {})) (entry.settings[k] ||= new Set()).add(JSON.stringify(v));
  }
  const versionName = (name, hash) => {
    const ordered = [...(across[name]?.codes.entries() || [])].sort((a, b) => a[1] - b[1]).map(([h]) => h);
    return ordered.includes(hash) ? `v${ordered.indexOf(hash) + 1}` : "";
  };
  const view_ = mapState.codeView;
  const isOpen = (name) => view_ && view_.step === stepName && view_.block === name;
  const versionChips = (name, b) => {
    // One chip per version of this block: the best score of the runs that used it together
    // with the versions picked for the other blocks ("—": that mix never ran).
    const ordered = [...(across[name]?.codes.entries() || [])].sort((x, y) => x[1] - y[1]).map(([h]) => h);
    if (ordered.length < 2) return null;
    return el("div", {class: "vchips"}, ordered.map((h) => {
      const trial = {...picks, [name]: h};
      const top = bestAmong(model.kept.filter((r) => matches(r, trial)));
      const isPicked = picks[name] === h;
      return el("button", {class: `vchip${b.code === h ? " cur" : ""}${isPicked ? " on" : ""}${top ? "" : " none"}`,
          title: top ? `best ${main} with ${versionName(name, h)}${Object.keys(picks).filter((k) => k !== name).length ? " and the other picks" : ""}: ${number(scoreOf(top))} (${shortName(top.experience)})\nclick: pick this version`
                     : "never run with this version and the other picks: nothing measured",
          onclick: (e) => { e.stopPropagation(); if (isPicked) delete picks[name]; else picks[name] = h; renderProjectsView(); }},
        `${versionName(name, h)} ${top ? number(scoreOf(top)) : "—"}`);
    }));
  };
  const typeRows = (b) => {
    const rows = [...Object.entries(b.inputs || {}).map(([k, t]) => ["in", k, t]), ...Object.entries(b.outputs || {}).map(([k, t]) => ["out", k, t])];
    if (!rows.length) return null;
    return el("div", {class: "flow-types"}, rows.slice(0, 10).map(([dir, k, t]) =>
      el("div", {class: `flow-type ${dir}`, title: `${dir === "in" ? "argument" : "returns"} ${k}\nseen: ${t.type}${t.hint ? `\nhint in the code: ${t.hint}` : ""}`},
        el("span", {class: "dir"}, dir === "in" ? "→" : "←"), el("span", {class: "k"}, k), el("code", {}, shownType(t)))));
  };
  const card = (n) => {
    if (n.kind !== "block") return el("div", {class: `flow-io ${n.kind}`, "data-node": n.id}, n.name);
    const b = blocks[n.name] || {}, other = best.blocks?.[n.name], entry = across[n.name] || {codes: new Map(), settings: {}};
    const varies = entry.codes.size > 1;
    const inside = Object.values(blocks).filter((x) => x.inside === n.name && !x.op).length;
    const settings = Object.entries(b.settings || {}).filter(([, v]) => !(v && typeof v === "object" && v.$block));
    const changedCode = shown !== bestRun && other && other.code !== b.code;
    const row = ([k, v]) => {
      const tried = entry.settings[k] || new Set();
      const differs = shown !== bestRun && other && JSON.stringify(other.settings?.[k]) !== JSON.stringify(v);
      return el("div", {class: `flow-set${tried.size > 1 ? " varies" : ""}${differs ? " changed" : ""}`,
          title: `${k}\ntried: ${[...tried].map((t) => show(JSON.parse(t))).join(" · ")}${differs ? `\nbest run: ${show(other.settings?.[k] ?? "—")}` : ""}`},
        el("span", {class: "atile-name"}, k), el("span", {class: "atile-value"}, show(v)));
    };
    return el("div", {class: `flow-block${varies || settings.some(([k]) => (entry.settings[k] || new Set()).size > 1) ? " varies" : ""}${changedCode ? " changed" : ""}`, "data-node": n.id,
        title: `${b.class || ""}${b.calls ? `\n${b.calls.toLocaleString()} calls in this run` : ""}`},
      el("div", {class: "flow-head"}, el("b", {}, n.name),
        b.code ? el("button", {class: `abox-code${isOpen(n.name) ? " on" : ""}${varies ? " code-changed" : ""}`,
          title: varies ? `${entry.codes.size} versions of its code across runs: open to compare` : "open its code",
          onclick: (e) => { e.stopPropagation(); mapState.codeView = isOpen(n.name) ? null : {step: stepName, block: n.name, hash: b.code}; renderProjectsView(); }},
          `code ${versionName(n.name, b.code)}${varies ? ` / ${entry.codes.size}` : ""}`) : null),
      el("div", {class: "abox-class"}, short(b.class)),
      b.doc ? el("div", {class: "flow-doc", title: b.doc}, b.doc.split("`").map((part, i) => i % 2 ? el("code", {}, part) : part)) : null,
      versionChips(n.name, b),
      typeRows(b),
      settings.length ? el("div", {class: "flow-sets"}, settings.slice(0, 12).map(row),
        settings.length > 12 ? el("span", {class: "tiny faint"}, `+${settings.length - 12} settings`) : null) : null,
      inside ? el("button", {class: "abox-more", onclick: (e) => { e.stopPropagation(); mapState.blockScope[scopeKey] = n.name; renderProjectsView(); }}, `${inside} block${inside > 1 ? "s" : ""} inside ▸`) : null);
  };
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "schema-links");
  const lanes = el("div", {class: "flow-lanes"}, columns.filter(Boolean).map((col) => el("div", {class: "flow-col"}, col.map(card))));
  const wrap = el("div", {class: "flow-wrap"}, svg, lanes);
  requestAnimationFrame(() => {
    const box = wrap.getBoundingClientRect();
    svg.setAttribute("width", wrap.scrollWidth); svg.setAttribute("height", wrap.scrollHeight);
    const pos = (id) => wrap.querySelector(`[data-node="${CSS.escape(id)}"]`)?.getBoundingClientRect();
    const incoming = {};
    for (const e of edges) (incoming[e.to] ||= []).push(e);
    svg.innerHTML = `<defs><marker id="flow-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--muted)"/></marker></defs>` +
      edges.map((e) => {
        const a = pos(e.from), b = pos(e.to);
        if (!a || !b) return "";
        const siblings = incoming[e.to], k = siblings.indexOf(e), spread = (k + 1) / (siblings.length + 1);
        const x1 = a.right - box.left + wrap.scrollLeft, y1 = a.top - box.top + a.height / 2;
        const x2 = b.left - box.left + wrap.scrollLeft - 2, y2 = b.top - box.top + Math.min(b.height * spread, 24 + 18 * k);
        const mid = (x1 + x2) / 2;
        const text = (e.label || "").replace(/[&<>]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
        const tx = x1 + (x2 - x1) * .5, ty = y1 + (y2 - y1) * .5 - 5;
        return `<path d="M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}" fill="none" stroke="var(--muted)" stroke-width="1.4" marker-end="url(#flow-arrow)"/>` +
          `<text x="${tx}" y="${ty}" text-anchor="middle" class="flow-label">${text}</text>`;
      }).join("");
  });
  const crumbs = [];
  for (let at = scope; at !== null; at = blocks[at]?.inside ?? null) crumbs.unshift(at);
  const open = view_ && view_.step === stepName && blocks[view_.block] ? view_ : null;
  const label = (n, h) => `${n} ${versionName(n, h)}`;
  const mixBar = Object.keys(picks).length ? el("div", {class: "mix-bar"},
    el("span", {}, "versions picked: ", el("b", {}, Object.entries(picks).map(([n, h]) => label(n, h)).join(" · "))),
    picked.length
      ? el("span", {}, ` → ${picked.length} run${picked.length > 1 ? "s" : ""} with this mix`,
          bestAmong(picked) ? [`, best ${main} `, el("b", {}, number(scoreOf(bestAmong(picked)))), " (", el("a", {href: `#/run/${encodeURIComponent(projectPage.project.name)}/${bestAmong(picked).id}`}, shortName(bestAmong(picked).experience)), ")"] : ", no score yet")
      : el("span", {class: "warn-text"}, " → never run: no score for this mix yet"),
    el("a", {href: "#", onclick: (e) => { e.preventDefault(); mapState.blockPick[view.method] = {}; renderProjectsView(); }}, "clear")) : null;
  // The figure shows the method as it is now: the latest run (or the mix of versions picked).
  const figureRun = Object.keys(picks).length ? null : [...withBlocks].sort((a, b) => (b.ended || 0) - (a.ended || 0))[0] || null;
  mapState.blockMode ||= {};
  const mode = mapState.blockMode[stepName] || "figure";
  const modeTabs = el("span", {class: "seg"}, [["figure", "figure"], ["details", "versions and settings"]].map(([m, text]) =>
    el("button", {class: `seg-btn${mode === m ? " on" : ""}`, onclick: () => { mapState.blockMode[stepName] = m; renderProjectsView(); }}, text)));
  return [el("div", {class: "card block model-panel", id: `blocks-${stepName}`},
    el("h4", {class: "blocks-head"}, el("span", {}, `Blocks of step “${stepName}”`, el("span", {class: "faint small"}, ` · ${Object.keys(blocks).length} declared with @useml.block${withBlocks.length > 1 ? ` · compared over ${withBlocks.length} runs` : ""}`)), modeTabs),
    mode === "details" ? mixBar : null,
    crumbs.length ? el("div", {class: "toolbar"}, el("a", {href: "#", onclick: (e) => { e.preventDefault(); mapState.blockScope[scopeKey] = null; renderProjectsView(); }}, stepName),
      crumbs.map((c) => [" › ", el("a", {href: "#", onclick: (e) => { e.preventDefault(); mapState.blockScope[scopeKey] = c; renderProjectsView(); }}, c)])) : null,
    mode === "figure" ? figurePanel(stepName, figureRun ? blocksOf(figureRun, stepName) : mine, scope, (name) => { mapState.blockScope[scopeKey] = name; renderProjectsView(); },
      figureRun ? `drawn from the latest run, ${shortName(figureRun.experience)}${figureRun.ended ? `, ${ago(Date.now() / 1000 - figureRun.ended)}` : ""}` : null,
      figureRun || selected) : [wrap,
    el("div", {class: "tiny muted", style: {marginTop: "6px"}}, "An arrow carries a value from the block that made it to the argument that took it; → in, ← out, with their types. Colored: a setting or the code differs across runs (hover: values tried); outlined: differs from the best run. The chips v1, v2… pick a version of a block, with the best score of the runs that used it with your other picks (— never run). “code vN”: its source and what changed."),
    open ? codePanel(open, (across[open.block]?.used) || [], best.blocks?.[open.block]?.code) : null])];
}
