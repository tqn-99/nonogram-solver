// Nonogram solver (original implementation).
// Line solving by exact forward/backward DP over block placements, propagation to a
// fixed point, probing, and depth-first search. All budgets are counted in line
// solves (work), never in wall-clock time, so two runs write identical bytes.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt; defaults /input and /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const U = 0, F = 1, E = 2;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Line solver
// ---------------------------------------------------------------------------
// Scratch buffers, reused by every line solve (single-threaded, sequential).
let S = null;
function scratch(L, K) {
  if (!S || S.L < L || S.K < K) {
    S = {
      L, K,
      emp: new Int32Array(L + 1),
      fil: new Int32Array(L + 1),
      fwd: new Uint8Array((K + 1) * (L + 1)),
      bwd: new Uint8Array((K + 1) * (L + 2)),
      canE: new Uint8Array(L),
      mark: new Int32Array(L + 1),
    };
  }
  return S;
}

// Solve one line exactly: `line` (U/F/E) against `clue` (block lengths).
// Writes the cells every consistent placement agrees on into `out` and returns
// true, or returns false when no placement fits (contradiction).
// `out` may alias `line` (in-place use is fine).
function solveLine(line, clue, out) {
  const L = line.length, K = clue.length;
  const s = scratch(L, K);
  const { emp, fil, fwd, bwd, canE, mark } = s;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === E ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => emp[b] - emp[a] === 0;
  const noF = (a, b) => fil[b] - fil[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  // The scratch buffers are reused across calls with different strides, so
  // zero the regions this call uses: slots the DP never writes (fwd[j][0],
  // bwd[j][L]) must read 0, never a stale value from an earlier line.
  fwd.fill(0, 0, (K + 1) * W1);
  bwd.fill(0, 0, (K + 1) * W2);
  // fwd[j*W1+i]: first j blocks fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= K; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && noE(st, i)) {
          if (j === 1) ok = fwd[st] === 1;
          else ok = st >= 1 && line[st - 1] !== F && fwd[prev + st - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[K * W1 + L] !== 1) return false;
  // bwd[j*W2+i]: blocks j..K-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[K * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === K - 1) ok = bwd[K * W2 + e] === 1;
          else ok = e < L && line[e] !== F && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some split leaves cell c empty.
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === F) continue;
    for (let j = 0; j <= K; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  // fillMark: for every block and every legal start, mark the covered span.
  mark.fill(0);
  for (let j = 0; j < K; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!noE(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== F && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === K - 1 ? bwd[K * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[st]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle + propagation
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, g) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const tmp = [];
  for (let y = 0; y < p.H; y++) {
    if (!same(lineClueOf(g.subarray(y * p.W, (y + 1) * p.W)), p.rows[y])) return false;
  }
  for (let x = 0; x < p.W; x++) {
    for (let y = 0; y < p.H; y++) tmp[y] = g[y * p.W + x];
    if (!same(lineClueOf(tmp), p.cols[x])) return false;
  }
  return true;
}

// Solver state for one puzzle: grid + reusable line buffers + work counter.
class Solver {
  constructor(p, counter) {
    this.p = p;
    this.counter = counter; // shared {n} across phases and instances
    this.budget = Infinity;
    this.rowBuf = new Int8Array(p.W);
    this.rowOut = new Int8Array(p.W);
    this.colBuf = new Int8Array(p.H);
    this.colOut = new Int8Array(p.H);
  }
  get work() { return this.counter.n; }
  set work(v) { this.counter.n = v; }

  // Propagate `g` to a fixed point. `dr`/`dc` are dirty flags (null = all dirty).
  // Returns 'solved' | 'stuck' | 'contradiction' | 'out' (budget exhausted).
  propagate(g, dr, dc) {
    const { p } = this;
    const rowDirty = dr ?? new Uint8Array(p.H).fill(1);
    const colDirty = dc ?? new Uint8Array(p.W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < p.H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < p.W; x++) {
          this.rowBuf[x] = g[y * p.W + x];
          if (this.rowBuf[x] === U) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.budget) return 'out';
        if (!solveLine(this.rowBuf, p.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < p.W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            g[y * p.W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < p.W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < p.H; y++) {
          this.colBuf[y] = g[y * p.W + x];
          if (this.colBuf[y] === U) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.budget) return 'out';
        if (!solveLine(this.colBuf, p.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < p.H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            g[y * p.W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
    return verify(p, g) ? 'solved' : 'contradiction';
  }

  // One trial: copy g, set cell, propagate only the affected lines.
  trial(g, cell, v) {
    const { p } = this;
    const g2 = g.slice();
    g2[cell] = v;
    const dr = new Uint8Array(p.H), dc = new Uint8Array(p.W);
    dr[(cell / p.W) | 0] = 1;
    dc[cell % p.W] = 1;
    const st = this.propagate(g2, dr, dc);
    return { grid: g2, status: st };
  }

  // Full probing on g (in place): every unknown cell tried both ways; a value
  // that contradicts is ruled out, cells both trials agree on are set.
  // Returns status after probing. Only worth it when unknowns are few.
  probe(g) {
    let st = this.propagate(g);
    if (st !== 'stuck') return st;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== U) continue;
        const a = this.trial(g, cell, F);
        if (this.work > this.budget) return 'out';
        if (a.status === 'solved') { g.set(a.grid); return 'solved'; }
        const b = this.trial(g, cell, E);
        if (this.work > this.budget) return 'out';
        if (b.status === 'solved' && a.status === 'contradiction') { g.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { g.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { g.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < g.length; i++) {
            if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            st = this.propagate(g);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // Branch cell: first unknown cell of the line with the fewest unknowns.
  branchCell(g) {
    const { p } = this;
    let best = -1, bestN = Infinity;
    for (let y = 0; y < p.H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < p.W; x++) if (g[y * p.W + x] === U) { n++; if (first < 0) first = y * p.W + x; }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    for (let x = 0; x < p.W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < p.H; y++) if (g[y * p.W + x] === U) { n++; if (first < 0) first = y * p.W + x; }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    return best;
  }

  // Iterative DFS. `useProbe` runs full probing at every node. Returns the
  // solved grid, or null (contradiction everywhere / budget exhausted).
  search(g0, useProbe) {
    const frames = [{ g: g0, cell: -1, next: 0 }];
    while (frames.length > 0) {
      const fr = frames[frames.length - 1];
      if (fr.cell === -1) {
        const st = useProbe ? this.probe(fr.g) : this.propagate(fr.g);
        if (st === 'solved') return fr.g;
        if (st === 'contradiction' || st === 'out') { frames.pop(); continue; }
        fr.cell = this.branchCell(fr.g);
        fr.next = 0;
      }
      if (fr.next < 2) {
        const v = fr.next === 0 ? F : E;
        fr.next++;
        const g2 = fr.g.slice();
        g2[fr.cell] = v;
        frames.push({ g: g2, cell: -1, next: 0 });
      } else {
        frames.pop();
      }
    }
    return null;
  }
}

// ---------------------------------------------------------------------------
// Per-instance driver
// ---------------------------------------------------------------------------
// Solve one puzzle within `budget` work units (line solves), counted on the
// shared counter `counter` (absolute cap). Returns {grid, solved}.
function solvePuzzle(p, budget, counter) {
  const sv = new Solver(p, counter);
  const start = counter.n;
  const cap = start + budget;
  // Phase 1: plain DFS with propagation.
  const g1 = new Int8Array(p.W * p.H);
  sv.budget = Math.min(cap, start + 50000);
  let r = sv.search(g1, false);
  if (r) return { grid: r, solved: true };
  // Phase 2: DFS with probing at every node. Probing only pays when the
  // propagated grid is already mostly known; on near-empty grids (the big
  // random puzzles) a full probe pass removes ~1 cell per ~40k work, so skip
  // it there and keep the budget for the other instances.
  let unk = 0;
  for (let i = 0; i < g1.length; i++) if (g1[i] === U) unk++;
  if (unk > 2500) return { grid: g1, solved: false };
  const g2 = new Int8Array(p.W * p.H);
  sv.budget = cap;
  r = sv.search(g2, true);
  if (r) return { grid: r, solved: true };
  // Unsolved: return the phase-1 partial grid (unknowns written empty).
  return { grid: g1, solved: false };
}

function gridText(p, g) {
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += g[y * p.W + x] === F ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Total work budget for the whole set (line solves). Calibrated so the run
// stays well inside the 60s wall on one CPU; see grade-local timings.
const TOTAL_BUDGET = 800000;
// Most work an instance may draw (phase 1 + phase 2). Later instances keep a
// 30k reserve each for their phase 1, so one hard instance cannot starve them.
const INSTANCE_CAP = 300000;
const RESERVE = 50000;

const ids = readdirSync(I).sort();
const counter = { n: 0 };
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const p = parsePuzzle(readFileSync(`${I}/${id}/puzzle.txt`, 'utf8'));
  const later = ids.length - i - 1;
  const avail = Math.max(0, TOTAL_BUDGET - counter.n - RESERVE * later);
  const budget = Math.min(INSTANCE_CAP, avail);
  const { grid } = solvePuzzle(p, budget, counter);
  mkdirSync(`${O}/${id}`, { recursive: true });
  writeFileSync(`${O}/${id}/solution.txt`, gridText(p, grid));
}
