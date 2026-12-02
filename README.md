# Nonogram Solver

A fast, exact nonogram (picture logic puzzle) solver written in plain
TypeScript, runnable with Node 22 and no dependencies.

## How it works

- **Exact line DP** — for every row and column, a forward/backward
  reachability pass over all placements consistent with the clues.
- **Constraint propagation** — cells forced by every consistent placement
  are fixed; rows and columns are re-solved until nothing changes.
- **Cavity belief propagation** — on the large puzzles, loopy belief
  propagation over the row/column factor graph (exact weighted line DP,
  cavity messages so no cell feeds back into itself) estimates how likely
  each cell is to be filled; the most confident cells are fixed
  (decimation) and propagation runs again.
- **Probing** — each unknown cell is tried both ways; a contradiction rules
  a value out, and cells that agree in both trials are fixed.
- **Backtracking search** — when propagation stalls, branch on the
  most-constrained line's placements (or its most-constrained cell),
  trying the belief-favoured option first, with a deterministic work
  budget per puzzle.

## Usage

Put one puzzle per directory under an input directory, each containing a
`puzzle.txt`:

```
W H
<row clue 1>
...
<row clue H>
<column clue 1>
...
<column clue W>
```

Clues are space-separated run lengths; `0` means the line is empty.
Run with:

```sh
MAKEFUN_INPUT_DIR=./input MAKEFUN_OUTPUT_DIR=./output node main.ts
```

Each instance's `solution.txt` is written to the matching output
directory, using `#` for filled cells and `.` for empty cells.
One line per row, in the same order as the puzzle.

The solver is deterministic: two runs on the same input write identical
bytes.
