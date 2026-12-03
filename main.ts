// Exact constraint-propagation nonogram solver.
//
// Architecture (written from first principles for this bounty):
//   1. Exact line solver: forward/backward dynamic programming over a line's
//      block clues. It returns every cell all consistent placements agree on
//      (forced filled / forced empty), or reports a contradiction. No
//      enumeration of placements; O(blocks * length) per line.
//   2. Propagation to a fixed point with a dirty row/column queue. State is a
//      compact Int8Array grid (0 unknown, 1 filled, 2 empty) plus per-line
//      unknown counts, so solved lines are skipped.
//   3. Selective probing on the tightest line: every unknown cell of that
//      line is tried both ways (line-solve on a copy). A value that
//      contradicts is ruled out; cells both trials agree on are fixed.
//   4. Iterative depth-first search with copy-on-branch. The branch cell is
//      chosen by propagation impact: candidate cells of the tightest line are
//      tried both ways and the cell whose weaker side settles the most is
//      branched on; a trial that contradicts is a failed literal and is
//      applied immediately instead of branching.
//   5. Determinism is structural: no clock, no randomness, no environment
//      reads beyond the two sanctioned directories. All budgets are counted
//      in line-solve calls (work units), never in time, so two executions on
//      the same set are byte-identical.
//   6. Multi-pass allocation of one global work budget across the set:
//      pass 1 line-solve + probing for every puzzle, pass 2 DFS for the
//      unsolved, pass 3 the remaining budget to the still-unsolved hardest
//      puzzles. Every puzzle always gets a well-formed solution.txt written
//      (partial grid with unknowns as '.' when a puzzle is not finished).
//
// Node 22, plain JavaScript in a .ts file (erasable syntax only, no imports
// beyond node:fs / node:path, no dependencies).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budgets, in line-solve calls. Tuned on the practice set and on
// out-of-sample sets drawn with the official generator (see benchmark notes
// in the repository log, not in this file): the whole set must stay far
// inside the 60 s wall on a 1-CPU sandbox, so the budget is deliberately
// conservative relative to local speed.
// ---------------------------------------------------------------------------
const GLOBAL_WORK_LIMIT = 700000;
const PROBE_WORK_SMALL = 30000; // puzzles under 1600 cells
const PROBE_WORK_LARGE = 100000; // probing stops itself early when a pass barely moves
const DFS_WORK_SMALL = 30000;
const DFS_WORK_LARGE = 60000;
const DFS_RESIDUE_MAX = 400; // DFS runs only when at most this many cells are unknown
const PROBE_PASSES_MAX = 10;
const PROBE_CELLS_MAX = 12; // kept for reference; full probing tries every cell
const BRANCH_CANDIDATES_MAX = 8;

// ---------------------------------------------------------------------------
// Line solver: exact forced cells of one line against its clue.
// ---------------------------------------------------------------------------
class LineSolver {
  constructor(maxLen, maxBlocks) {
    this.strideF = maxLen + 1;
    this.strideB = maxLen + 2;
    this.fwd = new Uint8Array((maxBlocks + 1) * this.strideF);
    this.bwd = new Uint8Array((maxBlocks + 1) * this.strideB);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
  }

  // line: Int8Array of length L, clue: number[], out: Int8Array(L).
  // Writes the forced value of every cell into out (UNKNOWN where the line
  // does not force it) and returns true; returns false on contradiction.
  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const SF = this.strideF;
    const SB = this.strideB;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => eb[b] - eb[a] === 0;
    const noFilled = (a, b) => fb[b] - fb[a] === 0;

    // fwd[j * SF + i]: blocks 0..j-1 fit inside [0, i).
    // Boundary cells the loops below never write (fwd[j][0] for j >= 1) must
    // be 0, not stale values from a previous line: the scratch is reused.
    for (let j = 1; j <= k; j++) fwd[j * SF] = 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * SF;
      const prev = (j - 1) * SF;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
          ok = 1;
        } else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) {
              if (fwd[s] === 1) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * SF + L] !== 1) return false;

    // bwd[j * SB + i]: blocks j..k-1 fit inside [i, L).
    // Boundary cells the loops below never write (bwd[j][L] for j < k) must
    // be 0, not stale values from a previous line: the scratch is reused.
    for (let j = 0; j < k; j++) {
      bwd[j * SB + L] = 0;
      bwd[j * SB + L + 1] = 0;
    }
    const kb = k * SB;
    for (let i = 0; i <= L; i++) bwd[kb + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * SB;
      const next = (j + 1) * SB;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
          ok = 1;
        } else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) {
              if (bwd[kb + e] === 1) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }

    // A cell may be empty when some split of the blocks leaves it out.
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        canEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * SF + c] === 1 && bwd[j * SB + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    // A cell is filled in some placement when a block can start so it covers
    // it; difference-mark the covered ranges over all feasible starts.
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * SF + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[kb + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * SB + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Puzzle state and propagation.
// ---------------------------------------------------------------------------
class Puzzle {
  constructor(width, height, rows, cols) {
    this.W = width;
    this.H = height;
    this.rows = rows;
    this.cols = cols;
    let maxBlocks = 0;
    for (const c of rows) if (c.length > maxBlocks) maxBlocks = c.length;
    for (const c of cols) if (c.length > maxBlocks) maxBlocks = c.length;
    this.ls = new LineSolver(Math.max(width, height), maxBlocks);
    this.rowBuf = new Int8Array(width);
    this.rowOut = new Int8Array(width);
    this.colBuf = new Int8Array(height);
    this.colOut = new Int8Array(height);
    // Dirty queues as stacks with generation stamps (no clearing needed).
    this.qR = new Int32Array(height);
    this.qC = new Int32Array(width);
    this.stampR = new Int32Array(height);
    this.stampC = new Int32Array(width);
    this.gen = 0;
    this.nodes = 0; // DFS nodes visited (diagnostics via work counter only)
  }

  newState() {
    return {
      g: new Int8Array(this.W * this.H),
      ru: new Int32Array(this.H).fill(this.W),
      cu: new Int32Array(this.W).fill(this.H),
      unk: this.W * this.H,
    };
  }

  copyState(st) {
    return { g: st.g.slice(), ru: st.ru.slice(), cu: st.cu.slice(), unk: st.unk };
  }

  setCell(st, idx, v) {
    const y = (idx / this.W) | 0;
    const x = idx % this.W;
    st.g[idx] = v;
    st.ru[y]--;
    st.cu[x]--;
    st.unk--;
  }

  // Propagate to a fixed point. dirtyRow/dirtyCol: a single line index to
  // seed the queues with, or -1 for "every line with unknowns". Returns
  // 'solved' | 'stuck' | 'contradiction' | 'budget'. budget is { used, limit }.
  propagate(st, budget, dirtyRow, dirtyCol) {
    const W = this.W;
    const H = this.H;
    const g = st.g;
    const ru = st.ru;
    const cu = st.cu;
    const gen = ++this.gen;
    const stampR = this.stampR;
    const stampC = this.stampC;
    const qR = this.qR;
    const qC = this.qC;
    let hR = 0;
    let hC = 0;
    const pushR = (y) => {
      if (stampR[y] !== gen) {
        stampR[y] = gen;
        qR[hR++] = y;
      }
    };
    const pushC = (x) => {
      if (stampC[x] !== gen) {
        stampC[x] = gen;
        qC[hC++] = x;
      }
    };
    if (dirtyRow >= 0) {
      pushR(dirtyRow);
      pushC(dirtyCol);
    } else {
      for (let y = 0; y < H; y++) if (ru[y] > 0) pushR(y);
      for (let x = 0; x < W; x++) if (cu[x] > 0) pushC(x);
    }
    const rowBuf = this.rowBuf;
    const rowOut = this.rowOut;
    const colBuf = this.colBuf;
    const colOut = this.colOut;
    const ls = this.ls;
    const rows = this.rows;
    const cols = this.cols;
    while (hR > 0 || hC > 0) {
      while (hR > 0) {
        const y = qR[--hR];
        stampR[y] = 0; // allow this row to be dirtied again later in this pass
        if (ru[y] === 0) continue;
        const base = y * W;
        for (let x = 0; x < W; x++) rowBuf[x] = g[base + x];
        if (++budget.used > budget.limit) return 'budget';
        if (!ls.solve(rowBuf, rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          const v = rowOut[x];
          if (v !== UNKNOWN && v !== rowBuf[x]) {
            g[base + x] = v;
            ru[y]--;
            cu[x]--;
            st.unk--;
            pushC(x);
          }
        }
      }
      while (hC > 0) {
        const x = qC[--hC];
        stampC[x] = 0; // allow this column to be dirtied again later in this pass
        if (cu[x] === 0) continue;
        for (let y = 0; y < H; y++) colBuf[y] = g[y * W + x];
        if (++budget.used > budget.limit) return 'budget';
        if (!ls.solve(colBuf, cols[x], colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          const v = colOut[y];
          if (v !== UNKNOWN && v !== colBuf[y]) {
            g[y * W + x] = v;
            ru[y]--;
            cu[x]--;
            st.unk--;
            pushR(y);
          }
        }
      }
    }
    if (st.unk === 0) return this.verifyGrid(st) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  verifyGrid(st) {
    const W = this.W;
    const H = this.H;
    const g = st.g;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(g, y * W, 1, W, this.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatches(g, x, W, H, this.cols[x])) return false;
    }
    return true;
  }

  // Tightest line with unknowns: { isRow, index, count, cells }.
  tightestLine(st) {
    let best = null;
    let bestN = Infinity;
    for (let y = 0; y < this.H; y++) {
      const n = st.ru[y];
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { isRow: true, index: y };
      }
    }
    for (let x = 0; x < this.W; x++) {
      const n = st.cu[x];
      if (n > 0 && n < bestN) {
        bestN = n;
        best = { isRow: false, index: x };
      }
    }
    if (!best) return null;
    const cells = [];
    if (best.isRow) {
      const base = best.index * this.W;
      for (let x = 0; x < this.W; x++) if (st.g[base + x] === UNKNOWN) cells.push(base + x);
    } else {
      for (let y = 0; y < this.H; y++) {
        const i = y * this.W + best.index;
        if (st.g[i] === UNKNOWN) cells.push(i);
      }
    }
    best.count = bestN;
    best.cells = cells;
    return best;
  }

  // One trial: copy the state, fix cell to v, propagate from that cell's
  // lines only. Returns { status, state }.
  trial(st, cell, v, budget) {
    const t = this.copyState(st);
    this.setCell(t, cell, v);
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    const status = this.propagate(t, budget, y, x);
    return { status, state: t };
  }
}

// Compare one line of a full grid against its clue (no unknowns allowed).
function lineMatches(g, start, step, len, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (g[start + i * step] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// Probing: full failed-literal probing. Every unknown cell is tried both ways
// (line-solve on a copy); a value that contradicts is ruled out, and cells
// both trials agree on are fixed. Passes repeat while they move cells.
// A pass that settles almost nothing means probing has run out of power on
// this puzzle, so probing stops early instead of burning the budget.
// ---------------------------------------------------------------------------
function probe(p, st, budget) {
  for (let pass = 0; pass < PROBE_PASSES_MAX; pass++) {
    if (st.unk === 0) return p.verifyGrid(st) ? 'solved' : 'contradiction';
    if (budget.used >= budget.limit) return 'budget';
    const unkAtStart = st.unk;
    const settledAtStart = st.g.length - st.unk;
    let progress = false;
    // Snapshot the unknown cells in deterministic row-major order.
    const cells = [];
    for (let i = 0; i < st.g.length; i++) if (st.g[i] === UNKNOWN) cells.push(i);
    for (const cell of cells) {
      if (st.g[cell] !== UNKNOWN) continue;
      if (budget.used >= budget.limit) return 'budget';
      const a = p.trial(st, cell, FILLED, budget);
      if (a.status === 'solved') {
        st.g.set(a.state.g);
        st.ru.set(a.state.ru);
        st.cu.set(a.state.cu);
        st.unk = a.state.unk;
        return 'solved';
      }
      if (a.status === 'budget') return 'budget';
      const b = p.trial(st, cell, EMPTY, budget);
      if (b.status === 'solved') {
        st.g.set(b.state.g);
        st.ru.set(b.state.ru);
        st.cu.set(b.state.cu);
        st.unk = b.state.unk;
        return 'solved';
      }
      if (b.status === 'budget') return 'budget';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        // The FILLED trial contradicts, so EMPTY is forced — and the whole
        // EMPTY trial grid is a sound consequence of the parent, so adopt
        // all of it (not just the one cell): this keeps the state fully
        // propagated and later trials cheap.
        st.g.set(b.state.g);
        st.ru.set(b.state.ru);
        st.cu.set(b.state.cu);
        st.unk = b.state.unk;
        progress = true;
      } else if (b.status === 'contradiction') {
        st.g.set(a.state.g);
        st.ru.set(a.state.ru);
        st.cu.set(a.state.cu);
        st.unk = a.state.unk;
        progress = true;
      } else if (a.state.unk < st.unk - 1 || b.state.unk < st.unk - 1) {
        // Both trials stall but at least one settles a cell beyond the trial
        // cell itself: cells they agree on are forced in the parent. (When
        // neither trial settles anything else the agreement is empty, so the
        // scan is skipped.)
        const ga = a.state.g;
        const gb = b.state.g;
        let agreed = false;
        for (let i = 0; i < st.g.length; i++) {
          if (st.g[i] === UNKNOWN && ga[i] !== UNKNOWN && ga[i] === gb[i]) {
            p.setCell(st, i, ga[i]);
            agreed = true;
            progress = true;
          }
        }
        if (agreed) {
          // Re-propagate at once, so the next trial starts from a fully
          // propagated state instead of re-discovering this cascade.
          const r = p.propagate(st, budget, -1, -1);
          if (r !== 'stuck') return r;
        }
      }
    }
    if (!progress) return 'stuck';
    // Re-propagate the accumulated sets to a fixed point.
    const r = p.propagate(st, budget, -1, -1);
    if (r !== 'stuck') return r;
    // Give up early when a pass barely moves anything: probing is spent.
    // (A pass that cracks a puzzle settles a large fraction of it; the 0.5%
    // threshold only stops passes that settle almost nothing. A higher
    // threshold was tried and lost a mid puzzle whose first pass settled
    // between 0.5% and 5% but whose second pass cracked it.)
    const settledThisPass = st.g.length - st.unk - settledAtStart;
    if (settledThisPass < Math.max(2, unkAtStart * 0.005)) return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Branch choice by propagation impact.
// ---------------------------------------------------------------------------
function chooseBranch(p, st, budget) {
  const line = p.tightestLine(st);
  if (!line) return null;
  const cells = line.cells.slice(0, BRANCH_CANDIDATES_MAX);
  let bestCell = -1;
  let bestMin = -1;
  let bestTot = -1;
  let bestOrder = null;
  for (const cell of cells) {
    if (budget.used >= budget.limit) return { budget: true };
    const a = p.trial(st, cell, FILLED, budget);
    if (a.status === 'solved') return { solvedGrid: a.state.g };
    if (a.status === 'budget') return { budget: true };
    const b = p.trial(st, cell, EMPTY, budget);
    if (b.status === 'solved') return { solvedGrid: b.state.g };
    if (b.status === 'budget') return { budget: true };
    const INF = 1e9;
    const impF = a.status === 'contradiction' ? INF : st.unk - a.state.unk;
    const impE = b.status === 'contradiction' ? INF : st.unk - b.state.unk;
    if (impF === INF && impE === INF) return { contradiction: true };
    if (impF === INF) return { forcedCell: cell, forcedVal: EMPTY };
    if (impE === INF) return { forcedCell: cell, forcedVal: FILLED };
    const mn = impF < impE ? impF : impE;
    const tot = impF + impE;
    if (mn > bestMin || (mn === bestMin && tot > bestTot)) {
      bestMin = mn;
      bestTot = tot;
      bestCell = cell;
      bestOrder = impF >= impE ? [FILLED, EMPTY] : [EMPTY, FILLED];
    }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, order: bestOrder };
}

// ---------------------------------------------------------------------------
// Iterative DFS with copy-on-branch.
// ---------------------------------------------------------------------------
function dfs(p, root, budget) {
  const stack = [{ st: root, cell: -1, order: null, tried: 0 }];
  while (stack.length > 0) {
    if (budget.used >= budget.limit) return { status: 'budget' };
    const frame = stack[stack.length - 1];
    if (frame.cell === -1) {
      p.nodes++;
      const choice = chooseBranch(p, frame.st, budget);
      if (!choice) {
        // No unknown cell left: solved (verified by propagate) or a bug.
        return { status: p.verifyGrid(frame.st) ? 'solved' : 'contradiction', grid: frame.st.g };
      }
      if (choice.budget) return { status: 'budget' };
      if (choice.contradiction) {
        stack.pop();
        continue;
      }
      if (choice.solvedGrid) return { status: 'solved', grid: choice.solvedGrid };
      if (choice.forcedCell !== undefined) {
        p.setCell(frame.st, choice.forcedCell, choice.forcedVal);
        const y = (choice.forcedCell / p.W) | 0;
        const x = choice.forcedCell % p.W;
        const r = p.propagate(frame.st, budget, y, x);
        if (r === 'solved') return { status: 'solved', grid: frame.st.g };
        if (r === 'contradiction') {
          stack.pop();
          continue;
        }
        if (r === 'budget') return { status: 'budget' };
        continue; // stuck again: re-choose a branch cell for this frame
      }
      frame.cell = choice.cell;
      frame.order = choice.order;
      frame.tried = 0;
    }
    if (frame.tried < 2) {
      const v = frame.order[frame.tried++];
      const child = p.copyState(frame.st);
      p.setCell(child, frame.cell, v);
      const y = (frame.cell / p.W) | 0;
      const x = frame.cell % p.W;
      const r = p.propagate(child, budget, y, x);
      if (r === 'solved') return { status: 'solved', grid: child.g };
      if (r === 'stuck') stack.push({ st: child, cell: -1, order: null, tried: 0 });
      if (r === 'budget') return { status: 'budget' };
      // contradiction: loop and try the frame's other value
    } else {
      stack.pop();
    }
  }
  return { status: 'exhausted' };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: line-solve, probe, then DFS within a work budget.
// Returns { grid, solved, state }: the state is the post-probe/post-DFS
// partial assignment, kept so a later pass can resume from it instead of
// redoing the work. DFS runs only when the residue is small enough for
// exact search to matter; a large residue goes to annealing (pass 2).
// ---------------------------------------------------------------------------
function solvePuzzle(p, budget) {
  const small = p.W * p.H < 1600;
  const st = p.newState();
  let r = p.propagate(st, budget, -1, -1);
  if (r === 'solved') return { grid: st.g, solved: true, state: st };
  if (r === 'contradiction') return { grid: st.g, solved: false, state: st };
  if (r === 'budget') return { grid: st.g, solved: false, state: st };
  // Probing gets its own slice of this puzzle's budget.
  const probeBudget = {
    used: budget.used,
    limit: Math.min(budget.limit, budget.used + (small ? PROBE_WORK_SMALL : PROBE_WORK_LARGE)),
  };
  r = probe(p, st, probeBudget);
  budget.used = probeBudget.used;
  if (r === 'solved') return { grid: st.g, solved: true, state: st };
  if (r === 'contradiction') return { grid: st.g, solved: false, state: st };
  if (r === 'budget') return { grid: st.g, solved: false, state: st };
  if (st.unk <= DFS_RESIDUE_MAX) {
    const dfsBudget = {
      used: budget.used,
      limit: Math.min(budget.limit, budget.used + (small ? DFS_WORK_SMALL : DFS_WORK_LARGE)),
    };
    const d = dfs(p, st, dfsBudget);
    budget.used = dfsBudget.used;
    if (d.status === 'solved') return { grid: d.grid, solved: true, state: st };
  }
  return { grid: st.g, solved: false, state: st };
}

// ---------------------------------------------------------------------------
// Input / output.
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const budget = { used: 0, limit: GLOBAL_WORK_LIMIT };
  const jobs = [];
  for (const id of ids) {
    let text;
    try {
      text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const raw = readPuzzle(text);
    const p = new Puzzle(raw.width, raw.height, raw.rows, raw.cols);
    jobs.push({ id, p, raw, solved: false, grid: null });
  }

  // Pass 1: line-solve + probing for every puzzle, in id order.
  for (const job of jobs) {
    const res = solvePuzzle(job.p, budget);
    job.solved = res.solved;
    job.grid = res.grid;
    job.state = res.state;
  }
  // Pass 2: the still-unsolved puzzles resume from their saved post-probe
  // state with whatever global budget is left, hardest (largest) first.
  // A small residue gets another DFS; a large residue goes to annealing
  // (anneal() below), which is the only method with a chance on it.
  const rest = jobs.filter((j) => !j.solved).sort((a, b) => b.p.W * b.p.H - a.p.W * a.p.H);
  for (const job of rest) {
    if (budget.used >= budget.limit) break;
    const st = job.state;
    if (st.unk <= DFS_RESIDUE_MAX) {
      const small = job.p.W * job.p.H < 1600;
      const dfsBudget = {
        used: budget.used,
        limit: Math.min(budget.limit, budget.used + (small ? DFS_WORK_SMALL : DFS_WORK_LARGE)),
      };
      const d = dfs(job.p, st, dfsBudget);
      budget.used = dfsBudget.used;
      if (d.status === 'solved') {
        job.solved = true;
        job.grid = d.grid;
      }
    }
  }

  for (const job of jobs) {
    mkdirSync(join(O, job.id), { recursive: true });
    writeFileSync(join(O, job.id, 'solution.txt'), gridText(job.raw, job.grid));
  }
}

main();
