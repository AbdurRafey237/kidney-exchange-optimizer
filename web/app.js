import loader from "./vendor/highs.mjs";
import * as E from "./engine.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const SVGNS = "http://www.w3.org/2000/svg";
const W = 1000, H = 680;
const GROUP = ["O", "A", "B", "AB"];
const GCOL = ["var(--O)", "var(--A)", "var(--B)", "var(--AB)"];
const svg = $("#graph");

let highs = null;
const highsReady = loader().then((h) => (highs = h));

const S = {
  scenario: "families", n: 40, m: 0, pop: "PK1", L: 3, seed: 7, fam3: false, famAlt: false,
  pool: null, removed: new Set(), pos: [], altPos: [], cols: null, res: null,
  view: "best", playing: false, queue: [], stepIdx: 0, token: 0,
};

// ------------------------------------------------------------------ helpers
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const speed = () => [0.35, 0.6, 1, 1.7, 3][+$("#speed").value - 1];
const fmt = (x) => (Math.abs(x - Math.round(x)) < 1e-6 ? String(Math.round(x)) : x.toFixed(2));
const plural = (k, w) => `${k.toLocaleString("en-US")} ${w}${k === 1 ? "" : "s"}`;

function activePool() {
  // removed families keep their place on screen but lose every arc
  const P = S.pool;
  const A = P.A.map((row, i) => row.map((v, j) => v && !S.removed.has(i) && !S.removed.has(j)));
  const B = P.B.map((row) => row.map((v, j) => v && !S.removed.has(j)));
  return { ...P, A, B };
}
const currentL = () => (S.scenario === "families" ? (S.fam3 ? 3 : 2) : S.L);

// ------------------------------------------------------------------ pool + layout
function newPool() {
  S.removed = new Set();
  if (S.scenario === "families") {
    S.pool = E.classroomPool(S.famAlt);
    const ang = [150, 90, 30, -90, -30, 210];
    S.pos = ang.map((a) => [560 + 245 * Math.cos((a * Math.PI) / 180), 340 - 245 * Math.sin((a * Math.PI) / 180)]);
    S.altPos = S.pool.alts.map(() => [130, 220]);
  } else {
    const [pop, rel] = [S.pop.slice(0, 2), S.pop[2] === "1"];
    S.pool = E.generatePool({ n: S.n, m: S.m, pop, related: rel, seed: S.seed });
    layout();
  }
  resetSolve();
  draw();
}

function layout() {
  // Fruchterman-Reingold inside the drawing box
  const P = S.pool, n = P.pairs.length, m = P.alts.length, N = n + m;
  const r = E.rng(S.seed + 99);
  const X0 = 50, X1 = W - 50, Y0 = 45, Y1 = H - 55;
  const p = Array.from({ length: N }, () => [X0 + r() * (X1 - X0), Y0 + r() * (Y1 - Y0)]);
  const edges = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (P.A[i][j] || P.A[j][i]) edges.push([i, j, P.A[i][j] && P.A[j][i] ? 2 : 1]);
  P.B.forEach((row, a) => row.forEach((v, j) => v && edges.push([n + a, j, 1])));
  const k = 0.95 * Math.sqrt(((X1 - X0) * (Y1 - Y0)) / N);
  let temp = (X1 - X0) / 8;
  for (let it = 0; it < 350; it++) {
    const f = p.map(() => [0, 0]);
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) {
      const dx = p[i][0] - p[j][0], dy = p[i][1] - p[j][1], d = Math.max(1, Math.hypot(dx, dy));
      const rep = (k * k) / d;
      f[i][0] += (dx / d) * rep; f[i][1] += (dy / d) * rep; f[j][0] -= (dx / d) * rep; f[j][1] -= (dy / d) * rep;
    }
    for (const [a, b, w] of edges) {
      const dx = p[a][0] - p[b][0], dy = p[a][1] - p[b][1], d = Math.max(1, Math.hypot(dx, dy));
      const att = ((d * d) / k) * 0.35 * w;
      f[a][0] -= (dx / d) * att; f[a][1] -= (dy / d) * att; f[b][0] += (dx / d) * att; f[b][1] += (dy / d) * att;
    }
    for (let i = 0; i < N; i++) {
      f[i][0] += (W / 2 - p[i][0]) * 0.12; f[i][1] += (H / 2 - p[i][1]) * 0.16;
      const L = Math.max(1e-9, Math.hypot(f[i][0], f[i][1])), st = Math.min(L, temp);
      p[i][0] = Math.min(X1, Math.max(X0, p[i][0] + (f[i][0] / L) * st));
      p[i][1] = Math.min(Y1, Math.max(Y0, p[i][1] + (f[i][1] / L) * st));
    }
    temp = Math.max(1, temp * 0.985);
  }
  S.pos = p.slice(0, n);
  S.altPos = p.slice(n);
}

// ------------------------------------------------------------------ drawing
let gArcs, gHl, gNodes, defs;
const nodeR = () => (S.scenario === "families" ? 30 : Math.max(9, Math.min(17, 260 / Math.sqrt(S.pool.pairs.length + 4))));

function curve(a, b, r1, r2, bend = 0.14) {
  const [x1, y1] = a, [x2, y2] = b;
  const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1;
  const mx = (x1 + x2) / 2 + (-dy / d) * d * bend, my = (y1 + y2) / 2 + (dx / d) * d * bend;
  const s = (px, py, qx, qy, r) => { const L = Math.hypot(qx - px, qy - py) || 1; return [px + ((qx - px) / L) * r, py + ((qy - py) / L) * r]; };
  const [sx, sy] = s(x1, y1, mx, my, r1), [ex, ey] = s(x2, y2, mx, my, r2 + 3);
  return `M${sx.toFixed(1)},${sy.toFixed(1)} Q${mx.toFixed(1)},${my.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}`;
}

function draw() {
  svg.innerHTML = "";
  defs = el("defs", {}, svg);
  for (const [id, c] of [["ah", "#4a5676"], ["ahR", "#ff4d6d"], ["ahT", "#2ee6c5"], ["ahA", "#f6b93b"], ["ahG", "#9fb0d0"]]) {
    const mk = el("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: c }, mk);
  }
  const glow = el("filter", { id: "glow", x: "-50%", y: "-50%", width: "200%", height: "200%" }, defs);
  el("feGaussianBlur", { stdDeviation: 3, result: "b" }, glow);
  const fm = el("feMerge", {}, glow); el("feMergeNode", { in: "b" }, fm); el("feMergeNode", { in: "SourceGraphic" }, fm);

  gArcs = el("g", {}, svg); gHl = el("g", {}, svg); gNodes = el("g", {}, svg);
  const P = activePool(), n = P.pairs.length, R = nodeR(), fam = S.scenario === "families";
  let arcs = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (P.A[i][j]) {
    arcs++;
    el("path", { d: curve(S.pos[i], S.pos[j], R, R), class: "arc", "marker-end": fam ? "url(#ah)" : "" }, gArcs);
  }
  P.B.forEach((row, a) => row.forEach((v, j) => {
    if (!v) return;
    arcs++;
    el("path", { d: curve(S.altPos[a], S.pos[j], R * 0.9, R), class: "arc", "stroke-dasharray": "4 4", "marker-end": fam ? "url(#ah)" : "" }, gArcs);
  }));
  S.arcCount = arcs;
  // pairs
  P.pairs.forEach((pr, i) => {
    const g = el("g", { class: "node" + (S.removed.has(i) ? " out" : ""), "data-i": i, transform: `translate(${S.pos[i][0]},${S.pos[i][1]})` }, gNodes);
    el("circle", { r: R + 4, fill: "none", stroke: "#ff4d6d", "stroke-width": 3, class: "halo", opacity: 0, filter: "url(#glow)" }, g);
    el("circle", { r: R, fill: GCOL[pr.p], class: "fill" }, g);
    el("circle", { r: R - Math.max(2.5, R * 0.18), fill: "none", stroke: GCOL[pr.d], "stroke-width": Math.max(2.5, R * 0.22), opacity: 0.95 }, g);
    el("circle", { r: R - Math.max(2.5, R * 0.18) - Math.max(1.5, R * 0.11), fill: GCOL[pr.p] }, g);
    if (R >= 12) el("text", { y: 1, style: `font-size:${Math.round(R * 0.62)}px` }, g).textContent = GROUP[pr.p];
    if (fam) el("text", { y: R + 16, class: "name" }, g).textContent = pr.name;
    g.addEventListener("mouseenter", (ev) => showTip(ev, i));
    g.addEventListener("mousemove", moveTip);
    g.addEventListener("mouseleave", hideTip);
    g.addEventListener("click", () => toggleFamily(i));
  });
  // altruists
  P.alts.forEach((a, k) => {
    const [x, y] = S.altPos[k];
    const g = el("g", { class: "node", transform: `translate(${x},${y})` }, gNodes);
    const r = R * 0.95;
    el("rect", { x: -r * 0.75, y: -r * 0.75, width: r * 1.5, height: r * 1.5, transform: "rotate(45)", fill: "#0d111b", stroke: GCOL[a.d], "stroke-width": 3 }, g);
    if (R >= 12) el("text", { y: 1, style: `font-size:${Math.round(R * 0.55)}px;fill:${GCOL[a.d]}` }, g).textContent = GROUP[a.d];
    if (fam) el("text", { y: R + 16, class: "name" }, g).textContent = a.name + " (stranger)";
    g.addEventListener("mouseenter", (ev) => { tip.hidden = false; tip.innerHTML = `<b>${a.name}</b><br>A stranger who wants to donate<br>Blood group ${GROUP[a.d]}`; moveTip(ev); });
    g.addEventListener("mousemove", moveTip);
    g.addEventListener("mouseleave", hideTip);
  });
  $("#poolLabel").textContent = S.pool.label;
  updateStats();
}

function updateStats(extra = {}) {
  const P = S.pool, live = P.pairs.length - S.removed.size;
  const parts = [`<span><b>${live}</b> families</span>`, `<span><b>${S.arcCount}</b> possible donations</span>`];
  if (P.alts.length) parts.splice(1, 0, `<span><b>${P.alts.length}</b> stranger${P.alts.length > 1 ? "s" : ""}</span>`);
  if (extra.swaps != null) parts.push(`<span><b>${extra.swaps.toLocaleString("en-US")}</b> swaps listed</span>`);
  if (extra.ms != null) parts.push(`<span>solved in <b>${extra.ms < 1 ? "<1" : Math.round(extra.ms)} ms</b></span>`);
  $("#stats").innerHTML = parts.join("");
}

const tip = $("#tip");
function showTip(ev, i) {
  const p = S.pool.pairs[i];
  const rel = p.rel ? p.rel : "relative";
  tip.innerHTML = `<b>${p.name}</b> needs a kidney<br>Patient: blood group <b>${GROUP[p.p]}</b><br>Donor (${rel}): <b>${GROUP[p.d]}</b><br>` +
    `Antibodies: ${E.praLabel(p.band)}${p.xOwn ? " (rejects own donor)" : ""}<br><span style="color:var(--muted)">Click to ${S.removed.has(i) ? "bring back" : "remove"}</span>`;
  tip.hidden = false; moveTip(ev);
}
function moveTip(ev) {
  const b = svg.parentElement.getBoundingClientRect();
  tip.style.left = ev.clientX - b.left + 14 + "px"; tip.style.top = ev.clientY - b.top + 10 + "px";
}
const hideTip = () => (tip.hidden = true);

// highlight a set of columns on the graph
function colPaths(c) {
  const R = nodeR(), segs = [];
  if (c.kind === "cycle") for (let k = 0; k < c.verts.length; k++) segs.push([S.pos[c.verts[k]], S.pos[c.verts[(k + 1) % c.verts.length]], R, R]);
  else {
    segs.push([S.altPos[c.alt], S.pos[c.verts[0]], R * 0.9, R]);
    for (let k = 0; k + 1 < c.verts.length; k++) segs.push([S.pos[c.verts[k]], S.pos[c.verts[k + 1]], R, R]);
  }
  return segs;
}
function drawCols(idx, { color = "#ff4d6d", marker = "ahR", width = 4, animate = true, cls = "", dur = 700, glow = true } = {}) {
  const g = el("g", { class: cls }, gHl);
  for (const i of idx) {
    const c = S.cols[i];
    const col = c.kind === "chain" ? "#2ee6c5" : color, mk = c.kind === "chain" ? "ahT" : marker;
    for (const [a, b, r1, r2] of colPaths(c)) {
      const p = el("path", { d: curve(a, b, r1, r2), class: "hl", stroke: col, "stroke-width": width, "marker-end": `url(#${mk})`, filter: glow ? "url(#glow)" : "" }, g);
      if (animate) {
        const L = p.getTotalLength();
        p.style.strokeDasharray = L; p.style.strokeDashoffset = L;
        p.getBoundingClientRect();
        p.style.transition = `stroke-dashoffset ${dur}ms ease`;
        p.style.strokeDashoffset = 0;
      }
    }
    if (c.kind === "chain") {
      const v = S.pos[c.verts[c.verts.length - 1]];
      const dx = v[0] - W / 2, dy = v[1] - H / 2, d = Math.hypot(dx, dy) || 1;
      const end = [v[0] + (dx / d) * 70, v[1] + (dy / d) * 70];
      el("path", { d: `M${v[0] + (dx / d) * nodeR()},${v[1] + (dy / d) * nodeR()} L${end[0]},${end[1]}`, stroke: "#2ee6c5", "stroke-width": 2, "stroke-dasharray": "5 5", fill: "none", "marker-end": "url(#ahT)" }, g);
      const t = el("text", { x: end[0], y: end[1] + (dy >= 0 ? 16 : -8), fill: "#2ee6c5", "font-size": 12, "text-anchor": "middle" }, g);
      t.textContent = "waiting list";
    }
  }
  return g;
}
function markMatched(idx) {
  const m = new Set(idx.flatMap((i) => S.cols[i].verts));
  $$(".node[data-i]").forEach((g) => {
    const i = +g.dataset.i;
    g.querySelector(".halo").setAttribute("opacity", m.has(i) ? 1 : 0);
    if (!S.removed.has(i)) g.style.opacity = idx.length && !m.has(i) ? 0.5 : 1;
  });
}
const clearHl = () => { gHl.innerHTML = ""; markMatched([]); };
const fadeArcs = (on) => $$(".arc").forEach((a) => a.classList.toggle("faded", on));

function banner(html) { const b = $("#banner"); if (!html) { b.hidden = true; return; } b.innerHTML = html; b.hidden = false; }

// ------------------------------------------------------------------ log + chart + compare
function log(html, cls = "") {
  const li = document.createElement("li");
  li.className = cls; li.innerHTML = html;
  $("#log").appendChild(li);
  li.parentElement.scrollTo({ top: li.parentElement.scrollHeight, behavior: "smooth" });
  $$("#log li").forEach((x) => x !== li && x.classList.add("done"));
  return li;
}
function chart(points, ceiling) {
  const c = $("#chart"); c.innerHTML = ""; $("#chartWrap").hidden = false;
  if (!points.length) return;
  const lo = Math.min(...points, ceiling ?? Infinity) * 0.9, hi = Math.max(...points) * 1.05 + 0.01;
  const X = (i) => 20 + (points.length === 1 ? 130 : (i * 260) / (points.length - 1));
  const Y = (v) => 95 - ((v - lo) / (hi - lo || 1)) * 80;
  el("line", { x1: 18, x2: 292, y1: 97, y2: 97, stroke: "#2a3347" }, c);
  const d = points.map((v, i) => `${i ? "L" : "M"}${X(i)},${Y(v)}`).join(" ");
  el("path", { d, fill: "none", stroke: "#f6b93b", "stroke-width": 2.2 }, c);
  points.forEach((v, i) => {
    el("circle", { cx: X(i), cy: Y(v), r: 3.2, fill: "#f6b93b" }, c);
    if (i === points.length - 1) el("text", { x: X(i), y: Y(v) - 8, fill: "#e8ecf4", "font-size": 11, "text-anchor": i ? "end" : "middle" }, c).textContent = fmt(v);
  });
  if (ceiling != null) {
    el("line", { x1: 18, x2: 292, y1: Y(ceiling), y2: Y(ceiling), stroke: "#ff4d6d", "stroke-dasharray": "4 3" }, c);
    el("text", { x: 22, y: Y(ceiling) + 12, fill: "#ff4d6d", "font-size": 10.5 }, c).textContent = `best possible: ${ceiling}`;
  }
}
function compare() {
  const { pf, greedy, two } = S.res, n = S.pool.pairs.length - S.removed.size;
  const rows = [
    ["2-way swaps only", two.value, "#7f8aa3"],
    ["Quick guess (greedy)", greedy.value, "#f6b93b"],
    ["Silsila: proven best", pf.value, "#ff4d6d"],
  ];
  const box = $("#compare"); box.hidden = false;
  box.innerHTML = `<div class="charttitle">Patients who get a kidney <span>(out of ${n})</span></div>` +
    rows.map(([l, v, c]) => `<div class="bar"><div class="lab"><span>${l}</span><b>${v}</b></div><div class="track"><div class="fill" style="background:${c}" data-w="${n ? (100 * v) / n : 0}"></div></div></div>`).join("") +
    `<p class="hint">${pf.value > greedy.value ? `The quick guess misses <b>${pf.value - greedy.value}</b> transplant${pf.value - greedy.value > 1 ? "s" : ""} that the exact method finds.` : "Here the quick guess happens to be optimal too, but only the exact method can prove it."}` +
    `${pf.value > two.value ? ` Loops of three${S.pool.alts.length ? " and chains" : ""} add <b>${pf.value - two.value}</b> more.` : ""}</p>`;
  requestAnimationFrame(() => box.querySelectorAll(".fill").forEach((f) => (f.style.width = f.dataset.w + "%")));
}

// ------------------------------------------------------------------ solving
function resetSolve() {
  S.token++; S.playing = false; S.res = null; S.queue = []; S.stepIdx = 0;
  $("#log").innerHTML = ""; $("#chartWrap").hidden = true; $("#compare").hidden = true; banner("");
  setView("best", false);
  setButtons();
}
function setButtons() {
  $("#run").textContent = S.playing ? "⏸ Pause" : S.res && S.stepIdx >= S.queue.length ? "↻ Watch again" : S.stepIdx > 0 ? "▶ Continue" : "▶ Watch it solve";
  $("#step").disabled = S.playing || (S.res && S.stepIdx >= S.queue.length);
  $("#skip").disabled = S.res && S.stepIdx >= S.queue.length;
}

async function compute() {
  await highsReady;
  const P = activePool(), L = currentL();
  const cols = E.enumerate(P, L, 3);
  S.cols = cols;
  const pf = E.priceAndFix(highs, P, cols, { batch: Math.max(3, Math.min(40, Math.round(cols.length / 12))) });
  if (!E.validate(P, cols, pf.chosen, L, 3)) throw new Error("validation failed");
  const two = E.exactOver(highs, P, cols, cols.map((_, i) => i).filter((i) => cols[i].kind === "cycle" && cols[i].w === 2));
  const greedy = E.greedy(P, cols);
  S.res = { pf, two, greedy, L };
  buildQueue();
}

function buildQueue() {
  const { pf } = S.res, cols = S.cols;
  const n2 = cols.filter((c) => c.kind === "cycle" && c.w === 2).length, n3 = cols.filter((c) => c.kind === "cycle" && c.w === 3).length;
  const nc = cols.filter((c) => c.kind === "chain").length;
  const q = [];
  q.push({ t: "graph" });
  q.push({ t: "enum", n2, n3, nc });
  const rounds = pf.steps.filter((s) => s.type === "round");
  const seed = pf.steps.find((s) => s.type === "seed");
  q.push({ t: "seed", s: seed });
  rounds.forEach((s, k) => q.push({ t: "round", s, k, of: rounds.length, zs: rounds.slice(0, k + 1).map((r) => r.z) }));
  q.push({ t: "bound", s: pf.steps.find((s) => s.type === "bound"), zs: rounds.map((r) => r.z) });
  q.push({ t: "plan", s: pf.steps.find((s) => s.type === "incumbent") });
  const fx = pf.steps.find((s) => s.type === "fixing");
  if (fx) q.push({ t: "fix", s: fx });
  q.push({ t: "proof", s: pf.steps.find((s) => s.type === "proof") });
  q.push({ t: "compare" });
  S.queue = q; S.stepIdx = 0;
}

async function doStep(st, instant = false) {
  const my = S.token, d = (ms) => (instant ? Promise.resolve() : sleep(ms / speed()));
  const cols = S.cols, total = cols.length;
  switch (st.t) {
    case "graph": {
      clearHl(); fadeArcs(false);
      if (!instant) { const arcs = $$(".arc"); arcs.forEach((a) => (a.style.opacity = 0)); arcs.forEach((a, i) => setTimeout(() => (a.style.opacity = ""), (i * 600) / arcs.length / speed())); }
      log(`<b>Mapping who can give to whom.</b> An arrow means a donor's kidney suits another family's patient.<span class="sub">${plural(S.arcCount, "possible donation")} among ${S.pool.pairs.length - S.removed.size} families</span>`);
      await d(900); break;
    }
    case "enum": {
      const parts = [plural(st.n2, "two-way swap")];
      if (st.n3) parts.push(plural(st.n3, "three-way loop"));
      if (st.nc) parts.push(plural(st.nc, "chain"));
      log(`<b>Listing every possible swap</b>, each exactly once.<span class="sub">${parts.join(" · ")} = ${total.toLocaleString("en-US")} options</span>`);
      updateStats({ swaps: total });
      if (!instant && total) {
        fadeArcs(true);
        const show = Math.min(14, total);
        for (let k = 0; k < show && my === S.token; k++) {
          const g = drawCols([Math.floor(Math.random() * total)], { color: "#9fb0d0", marker: "ahG", width: 2.5, dur: 220, glow: false });
          await d(140); g.remove();
        }
        fadeArcs(false);
      }
      await d(300); break;
    }
    case "seed": {
      log(`<b>Starting small.</b> Instead of handing all ${total.toLocaleString("en-US")} options to a solver, it plans with just ${st.s.master}.`);
      if (!instant) { fadeArcs(true); const g = drawCols(st.s.added, { color: "#f6b93b", marker: "ahA", width: 2, dur: 400, glow: false }); await d(900); g.remove(); fadeArcs(false); }
      break;
    }
    case "round": {
      const s = st.s;
      const msg = s.added.length
        ? `checked all ${total.toLocaleString("en-US")} in one pass; ${plural(s.improving, "option")} could improve the plan, added the best ${s.added.length}`
        : `checked all ${total.toLocaleString("en-US")}: nothing can improve the plan any more`;
      log(`<b>Round ${st.k + 1}:</b> relaxed plan scores ${fmt(s.z)}.${st.k === 0 ? " <i>(A relaxed plan may use fractions of swaps, which makes it quick to solve.)</i>" : ""}<span class="sub">${msg}</span>`);
      chart(st.zs);
      if (!instant && s.added.length) { fadeArcs(true); const g = drawCols(s.added, { color: "#f6b93b", marker: "ahA", width: 2.2, dur: 350, glow: false }); await d(750); g.remove(); fadeArcs(false); }
      else await d(350);
      break;
    }
    case "bound": {
      const s = st.s;
      log(`<b>Ceiling found: ${fmt(s.z)}.</b> Since no swap can improve the relaxed plan, duality proves no real plan can beat this score, so at most <b>${s.ceiling}</b> transplants are possible.<span class="sub">Only ${s.tight} of ${total.toLocaleString("en-US")} options can still reach the ceiling (${total ? ((100 * s.master) / total).toFixed(1) : 0}% were ever looked at closely)</span>`);
      chart(st.zs, s.ceiling);
      banner(`Ceiling: at most <b>${s.ceiling}</b> transplants`);
      await d(1200); break;
    }
    case "plan": {
      const s = st.s;
      clearHl(); fadeArcs(true);
      drawCols(s.chosen, { dur: instant ? 0 : 900 }); markMatched(s.chosen);
      log(`<b>Building the plan</b> from those ${s.tight} options: <b>${s.value}</b> transplants.`);
      await d(1100); break;
    }
    case "fix": {
      const s = st.s;
      log(`<b>One targeted step.</b> The plan fell short of the ceiling, so the duality rule removes ${plural(s.removed, "option")} that cannot help and solves once more: <b>${s.value}</b>.`);
      clearHl(); drawCols(S.res.pf.chosen, { dur: instant ? 0 : 700 }); markMatched(S.res.pf.chosen);
      await d(1000); break;
    }
    case "proof": {
      const s = st.s;
      log(`<b>Proof ✓</b> The plan gives <b>${s.value}</b> transplants and the ceiling allows at most ${s.ceiling}. ${s.value === s.ceiling ? "It reaches the ceiling, so" : "Reduced-cost fixing guarantees"} no better plan exists.`, "proof");
      banner(`<b>${s.value}</b> patients get a kidney · proven best`);
      updateStats({ swaps: total, ms: S.res.pf.ms });
      await d(600); break;
    }
    case "compare": {
      compare();
      log(`<b>Compare.</b> Switch between <i>Best plan</i>, <i>Quick guess</i> and <i>2-way only</i> on the left, or remove a family and solve again.`);
      break;
    }
  }
}

async function runNext(instant) {
  if (!S.res) await compute();
  if (S.stepIdx >= S.queue.length) return false;
  const st = S.queue[S.stepIdx++];
  await doStep(st, instant);
  return S.stepIdx < S.queue.length;
}

async function play() {
  if (S.playing) { S.playing = false; setButtons(); return; }
  if (S.res && S.stepIdx >= S.queue.length) { const keep = S.res; resetSolve(); S.res = keep; buildQueue(); draw(); }
  S.playing = true; setButtons();
  const my = S.token;
  try {
    while (S.playing && my === S.token) { const more = await runNext(false); if (!more) break; }
  } catch (e) { console.error(e); log(`<b>Something went wrong:</b> ${e.message}. Reload the page to try again.`); }
  if (my === S.token) { S.playing = false; setButtons(); }
}
async function step() { if (S.playing) return; try { await runNext(false); } catch (e) { console.error(e); } setButtons(); }
async function skip() {
  S.playing = false;
  try {
    if (!S.res) await compute();
    const my = ++S.token;
    while (S.stepIdx < S.queue.length && my === S.token) await doStep(S.queue[S.stepIdx++], true);
  } catch (e) { console.error(e); }
  setButtons();
}

function setView(v, redraw = true) {
  S.view = v;
  $$("#viewSeg button").forEach((b) => b.classList.toggle("on", b.dataset.v === v));
  if (!redraw || !S.res || S.stepIdx < S.queue.length) return;
  const r = v === "best" ? S.res.pf : v === "greedy" ? S.res.greedy : S.res.two;
  clearHl(); fadeArcs(true);
  drawCols(r.chosen, v === "greedy" ? { color: "#f6b93b", marker: "ahA" } : v === "two" ? { color: "#9fb0d0", marker: "ahG" } : {});
  markMatched(r.chosen);
  const name = v === "best" ? "proven best" : v === "greedy" ? "quick guess" : "2-way swaps only";
  banner(`<b>${r.value}</b> patients get a kidney · ${name}`);
}

function toggleFamily(i) {
  if (S.removed.has(i)) S.removed.delete(i); else S.removed.add(i);
  const p = S.pool.pairs[i];
  resetSolve(); draw();
  banner(`${p.name}'s family ${S.removed.has(i) ? "dropped out" : "is back"}. Press <b style="font-size:15px">▶</b> to solve again.`);
}

// ------------------------------------------------------------------ controls
function seg(id, cb) {
  $$(`#${id} button`).forEach((b) => b.addEventListener("click", () => {
    $$(`#${id} button`).forEach((x) => x.classList.toggle("on", x === b)); cb(b.dataset.v);
  }));
}
seg("scenario", (v) => { S.scenario = v; $("#famOpts").hidden = v !== "families"; $("#rndOpts").hidden = v === "families"; newPool(); });
seg("Lseg", (v) => { S.L = +v; resetSolve(); draw(); });
$$("#viewSeg button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.v)));
$("#fam3").addEventListener("change", (e) => { S.fam3 = e.target.checked; resetSolve(); draw(); });
$("#famAlt").addEventListener("change", (e) => { S.famAlt = e.target.checked; newPool(); });
$("#n").addEventListener("input", (e) => ($("#nVal").textContent = e.target.value));
$("#n").addEventListener("change", (e) => { S.n = +e.target.value; newPool(); });
$("#m").addEventListener("input", (e) => ($("#mVal").textContent = e.target.value));
$("#m").addEventListener("change", (e) => { S.m = +e.target.value; newPool(); });
$("#pop").addEventListener("change", (e) => { S.pop = e.target.value; newPool(); });
$("#dice").addEventListener("click", () => { S.seed = Math.floor(Math.random() * 1e6); newPool(); });
$("#run").addEventListener("click", play);
$("#step").addEventListener("click", step);
$("#skip").addEventListener("click", skip);
$("#howBtn").addEventListener("click", () => $("#how").showModal());

newPool();
highsReady.catch((e) => log(`<b>Could not load the solver:</b> ${e.message}`));
