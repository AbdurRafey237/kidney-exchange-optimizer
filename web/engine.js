// Kidney exchange engine for the browser: pool generator, cycle/chain enumeration,
// price-and-fix (column generation + reduced-cost fixing) and baselines.
// Mirrors the Python package in ../kidney_exchange at playground scale.

export const ABO = ["O", "A", "B", "AB"];
// donor group (row) can give to patient group (column)
export const COMPAT = [
  [true, true, true, true],    // O donor
  [false, true, false, true],  // A donor
  [false, false, true, true],  // B donor
  [false, false, false, true], // AB donor
];

// ------------------------------------------------------------------ random numbers (seeded)
export function rng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}
const pick = (r, probs) => {
  let u = r(), acc = 0;
  for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (u < acc) return i; }
  return probs.length - 1;
};

// ------------------------------------------------------------------ populations
const POP = {
  PK: { name: "Pakistan", abo: [0.310, 0.242, 0.348, 0.100] },
  US: { name: "US (Saidman)", abo: [0.4814, 0.3373, 0.1428, 0.0385] },
};
// Bernstein allele frequencies (o, a, b) from phenotype frequencies
function alleles(f) {
  const [O, A, B] = f;
  let o = Math.sqrt(O), a = 1 - Math.sqrt(B + O), b = 1 - Math.sqrt(A + O);
  const t = o + a + b;
  return [o / t, a / t, b / t];
}
const phenotype = (g) => {
  const has = (x) => g[0] === x || g[1] === x;
  if (has(1) && has(2)) return 3;
  if (has(1)) return 1;
  if (has(2)) return 2;
  return 0;
};
const PRA = [[0.702, 0.05], [0.2, 0.45], [0.098, 0.9]]; // band share, P(positive crossmatch)
const PRA_LABEL = ["low", "medium", "high"];

const FIRST = ["Bilal", "Farah", "Ayesha", "Saima", "Nadeem", "Zainab", "Hamza", "Iqra", "Usman", "Maryam", "Ali", "Hina",
  "Omar", "Sana", "Fatima", "Hassan", "Amna", "Imran", "Rabia", "Kashif", "Nida", "Faisal", "Mehwish", "Tariq", "Sadia",
  "Zubair", "Asma", "Junaid", "Kiran", "Adnan", "Mahnoor", "Shahid", "Laiba", "Rizwan", "Areeba", "Waqas", "Hafsa",
  "Salman", "Anam", "Danish", "Bushra", "Fahad", "Uzma", "Naveed", "Sidra", "Kamal", "Noor", "Yasir", "Shazia", "Arif"];

// Generate n incompatible pairs (+ m altruists). related=true samples blood groups genetically for relatives.
export function generatePool({ n = 30, m = 0, pop = "PK", related = true, seed = 1 }) {
  const r = rng(seed * 2654435761);
  const P = POP[pop];
  const al = alleles(P.abo);
  const geno = () => [pick(r, al), pick(r, al)];
  const pairs = [];
  let guard = 0;
  while (pairs.length < n && guard++ < 100000) {
    const band = pick(r, PRA.map((x) => x[0]));
    let p, d, rel;
    if (related) {
      const mom = geno(), dad = geno();
      const child = () => [mom[r() < 0.5 ? 0 : 1], dad[r() < 0.5 ? 0 : 1]];
      const pg = child();
      const u = r();
      if (u < 0.35) { d = phenotype(child()); rel = "sibling"; }
      else if (u < 0.70) { d = phenotype(r() < 0.5 ? mom : dad); rel = "parent"; }
      else { d = pick(r, P.abo); rel = "spouse"; }
      p = phenotype(pg);
    } else {
      p = pick(r, P.abo); d = pick(r, P.abo); rel = "unrelated";
    }
    const ownPositive = r() < PRA[band][1];
    // only incompatible pairs enter the exchange
    if (COMPAT[d][p] && !ownPositive) continue;
    pairs.push({ id: pairs.length, name: FIRST[pairs.length % FIRST.length], p, d, rel, band });
  }
  const alts = [];
  for (let i = 0; i < m; i++) alts.push({ id: i, name: "Altruist " + (i + 1), d: pick(r, P.abo) });
  // arcs: donor of i -> patient of j, ABO-compatible and crossmatch-negative
  const A = pairs.map(() => new Array(pairs.length).fill(false));
  for (const a of pairs) for (const b of pairs) {
    if (a.id === b.id || !COMPAT[a.d][b.p]) continue;
    A[a.id][b.id] = r() >= PRA[b.band][1];
  }
  const B = alts.map((x) => pairs.map((b) => COMPAT[x.d][b.p] && r() >= PRA[b.band][1]));
  return { pairs, alts, A, B, label: `${n} pairs · ${P.name}${related ? " (related donors)" : ""}` };
}

// The six families of the classroom demo (report Fig. 1, slides 4-7)
export function classroomPool(withAltruist) {
  const fam = [
    ["Saima", "O", "A", "husband Asad", false],
    ["Bilal", "A", "B", "sister Hira", false],
    ["Farah", "B", "A", "brother Usman", false],
    ["Nadeem", "A", "AB", "wife Sana", false],
    ["Ayesha", "A", "A", "mother Rukhsana", true],
    ["Zainab", "O", "O", "father Tariq", true],
  ];
  const T = { O: 0, A: 1, B: 2, AB: 3 };
  const pairs = fam.map(([name, p, d, rel, x], i) => ({ id: i, name, p: T[p], d: T[d], rel, band: x ? 2 : 0, xOwn: x }));
  const A = pairs.map((a) => pairs.map((b) => a.id !== b.id && COMPAT[a.d][b.p]));
  const alts = withAltruist ? [{ id: 0, name: "Kamran", d: 0 }] : [];
  const B = alts.map((x) => pairs.map((b) => COMPAT[x.d][b.p]));
  return { pairs, alts, A, B, label: "The six families (classroom demo)" + (withAltruist ? " + Kamran" : "") };
}

export const praLabel = (b) => PRA_LABEL[b];

// ------------------------------------------------------------------ enumeration
// Columns: { kind: "cycle"|"chain", verts: [pair ids in order], alt: altruist id|null, w: transplants }
export function enumerate(pool, L = 3, K = 3) {
  const n = pool.pairs.length, A = pool.A;
  const cols = [];
  for (let s = 0; s < n; s++) {
    for (let j = s + 1; j < n; j++) {
      if (!A[s][j]) continue;
      if (A[j][s]) cols.push({ kind: "cycle", verts: [s, j], alt: null, w: 2 });
      if (L >= 3) for (let k = s + 1; k < n; k++) {
        if (k !== j && A[j][k] && A[k][s]) cols.push({ kind: "cycle", verts: [s, j, k], alt: null, w: 3 });
      }
    }
  }
  // chains: altruist -> v1 -> ... -> vk (k <= K), the last donor gives to the waiting list
  pool.alts.forEach((alt, a) => {
    const dfs = (path) => {
      cols.push({ kind: "chain", verts: path.slice(), alt: a, w: path.length });
      if (path.length >= K) return;
      const last = path[path.length - 1];
      for (let v = 0; v < n; v++) if (A[last][v] && !path.includes(v)) { path.push(v); dfs(path); path.pop(); }
    };
    for (let v = 0; v < n; v++) if (pool.B[a][v]) dfs([v]);
  });
  return cols;
}

// ------------------------------------------------------------------ LP / MIP via HiGHS
function lpString(cols, idx, pool, integer) {
  const terms = idx.map((i) => `${cols[i].w} c${i}`).join(" + ") || "0 c0";
  const rows = [];
  const byPair = new Map(), byAlt = new Map();
  for (const i of idx) {
    for (const v of cols[i].verts) { if (!byPair.has(v)) byPair.set(v, []); byPair.get(v).push(i); }
    if (cols[i].alt !== null) { const a = cols[i].alt; if (!byAlt.has(a)) byAlt.set(a, []); byAlt.get(a).push(i); }
  }
  for (const [v, l] of byPair) rows.push(` p${v}: ${l.map((i) => "c" + i).join(" + ")} <= 1`);
  for (const [a, l] of byAlt) rows.push(` a${a}: ${l.map((i) => "c" + i).join(" + ")} <= 1`);
  let s = `Maximize\n obj: ${terms}\nSubject To\n${rows.join("\n") || " dummy: c0 >= 0"}\nBounds\n`;
  s += idx.map((i) => ` 0 <= c${i} <= 1`).join("\n") + "\n";
  if (integer && idx.length) s += "Binary\n " + idx.map((i) => "c" + i).join(" ") + "\n";
  return s + "End\n";
}

function solveLP(highs, cols, idx, pool, integer) {
  if (!idx.length) return { z: 0, x: new Map(), pi: new Map(), mu: new Map() };
  const sol = highs.solve(lpString(cols, idx, pool, integer));
  if (sol.Status !== "Optimal") throw new Error("HiGHS: " + sol.Status);
  const x = new Map();
  for (const i of idx) { const c = sol.Columns["c" + i]; x.set(i, c ? c.Primal : 0); }
  const pi = new Map(), mu = new Map();
  if (!integer) for (const row of sol.Rows) {
    if (row.Name[0] === "p") pi.set(+row.Name.slice(1), Math.max(0, row.Dual));
    else if (row.Name[0] === "a") mu.set(+row.Name.slice(1), Math.max(0, row.Dual));
  }
  return { z: sol.ObjectiveValue, x, pi, mu };
}

const reducedCost = (col, pi, mu) =>
  col.w - col.verts.reduce((s, v) => s + (pi.get(v) || 0), 0) - (col.alt !== null ? mu.get(col.alt) || 0 : 0);

// Price-and-fix with a step log. Returns { plan, steps, lp, ... }
export function priceAndFix(highs, pool, cols, { batch = 25 } = {}) {
  const t0 = performance.now();
  const steps = [];
  const n = pool.pairs.length;
  // seed: one cycle per (start vertex, length) and one chain per (altruist, length)
  const inMaster = new Set();
  const seen = new Set();
  cols.forEach((c, i) => {
    const key = (c.kind === "chain" ? "a" + c.alt : c.verts[0]) + ":" + c.w;
    if (!seen.has(key)) { seen.add(key); inMaster.add(i); }
  });
  steps.push({ type: "seed", master: inMaster.size, total: cols.length, added: [...inMaster] });
  let lp;
  for (let round = 1; round <= 500; round++) {
    lp = solveLP(highs, cols, [...inMaster], pool, false);
    // price every column in one pass
    const cand = [];
    cols.forEach((c, i) => {
      if (inMaster.has(i)) return;
      const rc = reducedCost(c, lp.pi, lp.mu);
      if (rc > 1e-9) cand.push([rc, i]);
    });
    cand.sort((a, b) => b[0] - a[0]);
    const add = cand.slice(0, batch).map((x) => x[1]);
    steps.push({ type: "round", round, z: lp.z, improving: cand.length, added: add, master: inMaster.size + add.length,
      total: cols.length, bestRc: cand.length ? cand[0][0] : 0 });
    if (!add.length) break;
    add.forEach((i) => inMaster.add(i));
  }
  const zLP = lp.z;
  const rc = cols.map((c) => reducedCost(c, lp.pi, lp.mu));
  const tight = [...inMaster].filter((i) => rc[i] >= -1e-9);
  steps.push({ type: "bound", z: zLP, ceiling: Math.floor(zLP + 1e-7), tight: tight.length, master: inMaster.size });
  const inc = solveLP(highs, cols, tight, pool, true);
  let chosen = tight.filter((i) => inc.x.get(i) > 0.5);
  let value = Math.round(inc.z);
  steps.push({ type: "incumbent", value, chosen: chosen.slice(), tight: tight.length });
  const ceiling = Math.floor(zLP + 1e-7);
  let fixed = null;
  if (value < ceiling) {
    // reduced-cost fixing: only columns with z_LP + rc >= value + 1 can be in a better plan
    const tau = value + 1;
    const keep = cols.map((_, i) => i).filter((i) => zLP + rc[i] >= tau - 1e-7 || tight.includes(i));
    const fx = solveLP(highs, cols, keep, pool, true);
    const ch2 = keep.filter((i) => fx.x.get(i) > 0.5);
    fixed = { kept: keep.length, removed: cols.length - keep.length, value: Math.round(fx.z) };
    if (Math.round(fx.z) > value) { chosen = ch2; value = Math.round(fx.z); }
    steps.push({ type: "fixing", ...fixed });
  }
  steps.push({ type: "proof", value, zLP, ceiling, viaFixing: !!fixed });
  return { chosen, value, zLP, steps, masterSize: inMaster.size, tight: tight.length, ms: performance.now() - t0 };
}

// Exact optimum over a column subset (used for the 2-way-only baseline)
export function exactOver(highs, pool, cols, idx) {
  const s = solveLP(highs, cols, idx, pool, true);
  const chosen = idx.filter((i) => s.x.get(i) > 0.5);
  return { chosen, value: Math.round(s.z) };
}

// Scarcity greedy: heaviest first, ties broken by lowest total degree (scarce patients first)
export function greedy(pool, cols) {
  const n = pool.pairs.length;
  const deg = pool.pairs.map((_, v) => pool.A[v].filter(Boolean).length + pool.A.reduce((s, row) => s + (row[v] ? 1 : 0), 0));
  const order = cols.map((_, i) => i).sort((a, b) =>
    cols[b].w - cols[a].w || cols[a].verts.reduce((s, v) => s + deg[v], 0) - cols[b].verts.reduce((s, v) => s + deg[v], 0));
  const used = new Set(), usedAlt = new Set(), chosen = [];
  for (const i of order) {
    const c = cols[i];
    if (c.verts.some((v) => used.has(v)) || (c.alt !== null && usedAlt.has(c.alt))) continue;
    chosen.push(i); c.verts.forEach((v) => used.add(v)); if (c.alt !== null) usedAlt.add(c.alt);
  }
  return { chosen, value: chosen.reduce((s, i) => s + cols[i].w, 0) };
}

// Independent check that a plan is feasible
export function validate(pool, cols, chosen, L, K) {
  const used = new Set(), usedAlt = new Set();
  for (const i of chosen) {
    const c = cols[i];
    for (const v of c.verts) { if (used.has(v)) return false; used.add(v); }
    if (c.kind === "cycle") {
      if (c.verts.length > L) return false;
      for (let k = 0; k < c.verts.length; k++) if (!pool.A[c.verts[k]][c.verts[(k + 1) % c.verts.length]]) return false;
    } else {
      if (c.verts.length > K || usedAlt.has(c.alt)) return false;
      usedAlt.add(c.alt);
      if (!pool.B[c.alt][c.verts[0]]) return false;
      for (let k = 0; k + 1 < c.verts.length; k++) if (!pool.A[c.verts[k]][c.verts[k + 1]]) return false;
    }
  }
  return true;
}
