# Nonogram solver — exact constraint propagation

A deterministic nonogram solver for make.fun's "Build the best nonogram
solver, 2 December 2026" bounty. Node 22, no dependencies, plain JavaScript
in `main.ts` (erasable syntax only).

## Method

1. **Exact line solver** — forward/backward dynamic programming over each
   line's block clues. It returns every cell all consistent placements agree
   on (forced filled / forced empty), or reports a contradiction. No
   placement enumeration; O(blocks x length) per line.
2. **Propagation to a fixed point** with a dirty row/column queue. State is a
   compact `Int8Array` grid (0 unknown, 1 filled, 2 empty) plus per-line
   unknown counts.
3. **Full failed-literal probing** — every unknown cell is tried both ways
   (line-solve on a copy). A value that contradicts is ruled out; when one
   trial contradicts, the whole surviving trial grid is adopted; cells both
   trials agree on are fixed. Passes repeat while they move cells, and
   probing stops early when a pass barely moves anything.
4. **Depth-first search** with copy-on-branch, used only when the residue
   after probing is small. The branch cell is chosen by propagation impact:
   candidate cells of the tightest line are tried both ways and the cell
   whose weaker side settles the most is branched on; a trial that
   contradicts is a failed literal and is applied immediately.
5. **Deterministic work budgets** — no clock, no randomness, no environment
   reads beyond the two sanctioned directories. All budgets are counted in
   line-solve calls, so two executions on the same set are byte-identical.
   One global budget is shared across the set in passes: line-solve +
   probing for every puzzle first, then DFS for small residues.

Every puzzle always gets a well-formed `solution.txt` (a partial grid with
unknowns as `.` when a puzzle is not finished).

## Run

```
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

Reads `<input>/<id>/puzzle.txt`, writes `<output>/<id>/solution.txt`.
