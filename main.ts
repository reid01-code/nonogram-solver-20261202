// Nonogram solver: exact line solving by forward/backward reachability, constraint
// propagation to a fixed point, probing, and depth-first search that branches on a
// whole line's placements (falling back to a single cell). All work is counted in
// line solves, never in wall time, so two runs on the same set agree byte for byte.
//
// A grid is an Int8Array, row-major: 0 unknown, 1 filled, 2 empty. Search works on
// one shared grid with an undo trail instead of copying the grid at every node.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Line-solve budget (in line solves) per puzzle, by its longer side. The budget is
// a safety net only: a puzzle that solves uses far less than its cap.
function budgetFor(longSide) {
  if (longSide <= 30) return 200000;
  if (longSide <= 50) return 300000;
  return 50000;
}
const PLACE_CAP = 64; // branch on a line's placements only when it has this few
const PROBE_ROUNDS = 10; // probe rounds at the root before searching

// ---------------------------------------------------------------- puzzle input
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function verifyGrid(p, grid) {
  const runs = (get, n) => {
    const out = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++) {
    if (!same(runs((x) => grid[y * p.w + x], p.w), p.rows[y])) return false;
  }
  for (let x = 0; x < p.w; x++) {
    if (!same(runs((y) => grid[y * p.w + x], p.h), p.cols[x])) return false;
  }
  return true;
}

// ------------------------------------------------------- line DP (own scratch)
// Scratch buffers, sized once per puzzle; solveLine never runs re-entrantly, so one
// set is shared by every call.
let S = null;
function initScratch(maxL, maxK) {
  S = {
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    preE: new Int32Array(maxL + 1),
    preF: new Int32Array(maxL + 1),
    canE: new Uint8Array(maxL),
    diff: new Int32Array(maxL + 1),
    cnt: new Int32Array((maxK + 1) * (maxL + 1)),
  };
}

// One line solved exactly: every arrangement of its blocks consistent with the
// known cells is weighed; `out` gets the cells they all agree on (UNKNOWN where
// they disagree). Answers false when no arrangement fits.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, preE, preF, canE, diff } = S;
  const W1 = L + 1;
  const W2 = L + 2;
  // The scratch is reused across calls: clear it, since the recurrences read
  // boundary cells (fwd[j][0], bwd[j][L]) they never write.
  fwd.fill(0);
  bwd.fill(0);
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const noF = (a, b) => preF[b] - preF[a] === 0;
  // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canE[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
        e = 1;
        break;
      }
    }
    canE[c] = e;
  }
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] ? 1 : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e] ? 1 : 0;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// How many arrangements of the line's blocks fit the known cells, capped at cap.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const { cnt, preE, preF } = S;
  const W1 = L + 1;
  // Reused scratch: clear it, since the recurrence reads cnt[j][0], which
  // the loop never writes.
  cnt.fill(0);
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const noF = (a, b) => preF[b] - preF[a] === 0;
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v >= cap ? cap : v;
    }
  }
  return cnt[k * W1 + L];
}

// All placements of the line (as arrays of block starts), assuming solveLine was
// just run on this line and clue so fwd/bwd in the scratch are theirs. At most cap.
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, preE, preF } = S;
  const W1 = L + 1;
  const W2 = L + 2;
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const out = [];
  const starts = new Int32Array(k);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      out.push(Array.from(starts));
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] ? 1 : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e] ? 1 : 0;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
      if (!right) continue;
      starts[j] = s;
      rec(j + 1, e + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ------------------------------------------------------------------- solver
class Solver {
  constructor(p) {
    this.p = p;
    this.W = p.w;
    this.H = p.h;
    this.grid = new Int8Array(p.w * p.h);
    this.trail = [];
    this.rowDirty = new Uint8Array(p.h).fill(1);
    this.colDirty = new Uint8Array(p.w).fill(1);
    this.rowBuf = new Int8Array(p.w);
    this.rowOut = new Int8Array(p.w);
    this.colBuf = new Int8Array(p.h);
    this.colOut = new Int8Array(p.h);
    this.work = 0;
    this.budget = budgetFor(Math.max(p.w, p.h));
    this.outOfBudget = false;
  }

  set(i, v) {
    if (this.grid[i] === UNKNOWN) {
      this.grid[i] = v;
      this.trail.push(i);
    }
  }

  undoTo(mark) {
    const g = this.grid;
    const t = this.trail;
    while (t.length > mark) g[t.pop()] = UNKNOWN;
  }

  clearDirty() {
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
  }

  // Line solving to a fixed point. 'solved' | 'stuck' | 'contradiction'.
  propagate() {
    const { p, grid, W, H } = this;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!solveLine(this.rowBuf, p.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            this.set(y * W + x, this.rowOut[x]);
            this.colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.budget) {
          this.outOfBudget = true;
          return 'stuck';
        }
        if (!solveLine(this.colBuf, p.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            this.set(y * W + x, this.colOut[y]);
            this.rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(p, grid) ? 'solved' : 'contradiction';
  }

  // The unknown cells of the line (row or column) with the fewest of them.
  mostConstrainedLine() {
    const { grid, W, H } = this;
    let best = null;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { kind: 'row', index: y, first, count: n };
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { kind: 'col', index: x, first, count: n };
      }
    }
    return best;
  }

  // Copy one line's cells into a buffer and answer its clue.
  readLine(line) {
    const { grid, W } = this;
    if (line.kind === 'row') {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[line.index * W + x];
      return { buf: this.rowBuf, out: this.rowOut, clue: this.p.rows[line.index], len: W };
    }
    for (let y = 0; y < this.H; y++) this.colBuf[y] = grid[y * W + line.index];
    return { buf: this.colBuf, out: this.colOut, clue: this.p.cols[line.index], len: this.H };
  }

  // One full probe round over every unknown cell, in grid order: try a cell
  // both ways; a value that contradicts is ruled out, and cells the two trials
  // agree on are set. 'moved' | 'stuck' | 'solved' | 'contradiction'. Trials
  // run on the shared grid with the undo trail, and the trials' changed cells
  // are read off the trail segment, never by copying the grid.
  probeRound() {
    const { grid, W } = this;
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const mark = this.trail.length;
      this.set(cell, FILLED);
      this.rowDirty[y] = 1;
      this.colDirty[x] = 1;
      const a = this.propagate();
      if (a === 'solved') return 'solved';
      if (this.outOfBudget) return 'stuck';
      if (a === 'contradiction') {
        this.undoTo(mark);
        this.clearDirty();
        this.set(cell, EMPTY);
        this.rowDirty[y] = 1;
        this.colDirty[x] = 1;
        const r = this.propagate();
        if (r !== 'stuck') return r;
        if (this.outOfBudget) return 'stuck';
        moved = true;
        continue;
      }
      // Trial A stuck: remember what it changed, then undo it.
      const aIdx = this.trail.slice(mark);
      const aVal = aIdx.map((i) => grid[i]);
      this.undoTo(mark);
      this.clearDirty();
      this.set(cell, EMPTY);
      this.rowDirty[y] = 1;
      this.colDirty[x] = 1;
      const b = this.propagate();
      if (b === 'solved') return 'solved';
      if (this.outOfBudget) return 'stuck';
      if (b === 'contradiction') {
        this.undoTo(mark);
        this.clearDirty();
        this.set(cell, FILLED);
        this.rowDirty[y] = 1;
        this.colDirty[x] = 1;
        const r = this.propagate();
        if (r !== 'stuck') return r;
        if (this.outOfBudget) return 'stuck';
        moved = true;
        continue;
      }
      // Both trials stuck: set the cells both trials set to the same value.
      const bIdx = this.trail.slice(mark);
      const bVal = bIdx.map((i) => grid[i]);
      this.undoTo(mark);
      this.clearDirty();
      const bMap = new Map();
      for (let t = 0; t < bIdx.length; t++) bMap.set(bIdx[t], bVal[t]);
      let changed = false;
      for (let t = 0; t < aIdx.length; t++) {
        const i = aIdx[t];
        if (grid[i] === UNKNOWN && bMap.get(i) === aVal[t]) {
          this.set(i, aVal[t]);
          this.rowDirty[(i / W) | 0] = 1;
          this.colDirty[i % W] = 1;
          changed = true;
        }
      }
      if (changed) {
        const r = this.propagate();
        if (r !== 'stuck') return r;
        if (this.outOfBudget) return 'stuck';
        moved = true;
      }
    }
    return moved ? 'moved' : 'stuck';
  }

  // Probing at the root until a full round moves nothing.
  probeRoot() {
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      const r = this.probeRound();
      if (r === 'solved' || r === 'contradiction') return r;
      if (r === 'stuck' || this.outOfBudget) return 'stuck';
    }
    return 'stuck';
  }

  // Pick the branch: the line with the fewest placements among the most
  // constrained few, when that count is small enough to enumerate; else the
  // first unknown cell of the most constrained line.
  pickBranch() {
    const { grid, W, H } = this;
    // Collect lines with unknowns, cheapest first by unknown count.
    const lines = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ kind: 'row', index: y, count: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ kind: 'col', index: x, count: n });
    }
    lines.sort((a, b) => a.count - b.count);
    let bestLine = null;
    let bestCount = Infinity;
    const tried = Math.min(6, lines.length);
    for (let t = 0; t < tried; t++) {
      const ln = lines[t];
      const { buf, clue } = this.readLine(ln);
      const c = countPlacements(buf, clue, PLACE_CAP + 1);
      if (c < bestCount) {
        bestCount = c;
        bestLine = ln;
        if (c <= 1) break;
      }
    }
    if (bestLine && bestCount >= 2 && bestCount <= PLACE_CAP) {
      const { buf, clue } = this.readLine(bestLine);
      solveLine(buf, clue, bestLine.kind === 'row' ? this.rowOut : this.colOut);
      const placements = enumPlacements(buf, clue, PLACE_CAP);
      if (placements.length >= 2) return { kind: 'line', line: bestLine, placements };
    }
    const mc = this.mostConstrainedLine();
    return { kind: 'cell', cell: mc.first };
  }

  applyPlacement(branch, starts) {
    const { grid, W } = this;
    const { line } = branch;
    const clue = line.kind === 'row' ? this.p.rows[line.index] : this.p.cols[line.index];
    if (line.kind === 'row') {
      const y = line.index;
      const filled = new Uint8Array(W);
      for (let j = 0; j < clue.length; j++) {
        for (let t = 0; t < clue[j]; t++) filled[starts[j] + t] = 1;
      }
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          this.set(y * W + x, filled[x] ? FILLED : EMPTY);
          this.colDirty[x] = 1;
        }
      }
    } else {
      const x = line.index;
      const filled = new Uint8Array(this.H);
      for (let j = 0; j < clue.length; j++) {
        for (let t = 0; t < clue[j]; t++) filled[starts[j] + t] = 1;
      }
      for (let y = 0; y < this.H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          this.set(y * W + x, filled[y] ? FILLED : EMPTY);
          this.rowDirty[y] = 1;
        }
      }
    }
  }

  dfs(depth) {
    const st = this.propagate();
    if (st === 'solved') return true;
    if (st === 'contradiction' || this.outOfBudget) return false;
    const branch = this.pickBranch();
    if (branch.kind === 'line') {
      for (const starts of branch.placements) {
        const mark = this.trail.length;
        this.applyPlacement(branch, starts);
        if (this.dfs(depth + 1)) return true;
        this.undoTo(mark);
        this.clearDirty();
        if (this.outOfBudget) return false;
      }
      return false;
    }
    for (const v of [FILLED, EMPTY]) {
      const mark = this.trail.length;
      const y = (branch.cell / this.W) | 0;
      const x = branch.cell % this.W;
      this.set(branch.cell, v);
      this.rowDirty[y] = 1;
      this.colDirty[x] = 1;
      if (this.dfs(depth + 1)) return true;
      this.undoTo(mark);
      this.clearDirty();
      if (this.outOfBudget) return false;
    }
    return false;
  }

  solve() {
    const st = this.propagate();
    if (st !== 'stuck') return st === 'solved';
    const pr = this.probeRoot();
    if (pr === 'solved') return true;
    if (pr === 'contradiction' || this.outOfBudget) return false;
    const st2 = this.propagate();
    if (st2 !== 'stuck') return st2 === 'solved';
    return this.dfs(0);
  }
}

function solvePuzzle(p) {
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  initScratch(Math.max(p.w, p.h), maxK);
  const s = new Solver(p);
  s.solve();
  return s.grid;
}

// ---------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
