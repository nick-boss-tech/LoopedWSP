# Roadmap: Projects Adjacent to LoopedWSP

[Looped Weight-Space Programming](https://mbzuai-oryx.github.io/LoopedWSP/) shows that an LLM can hand-write every weight of a small looped transformer for a known algorithm — 19,936 weights for the Maze-Hard transformer, 928 under a 1,000-weight cap, 3,686 for Tower of Hanoi — with no gradient training. The loop supplies depth: one shared block iterates, and each pass is one step of the algorithm.

This roadmap collects adjacent projects, grouped into tracks, that build on the released weights (`weights/networks/`, `weights/more_networks/`), the runner (`weights/run.py`), and the writing prompts (`prompts/`). Effort estimates are for one person.

## Tracks at a glance

| # | Project | Track | Effort |
|---|---------|-------|--------|
| 1 | Looped-WSP compiler | Tooling | 2–4 wks |
| 2 | Weight-reading benchmark | Interpretability | 1–2 wks |
| 3 | Interpretability testbed + spec verifier | Interpretability | 2–3 wks |
| 4 | One-loop-one-step task pack | New tasks | 1–2 wks per task |
| 5 | Weighted Dijkstra / big-integer state | New tasks | 3–6 wks |
| 6 | Weight golf & loop Pareto frontier | Evaluation | 1–2 wks |
| 7 | Warm-start, distillation, precision study | Training | 2–4 wks |
| 8 | Multitask composition & routing | Architecture | 2–4 wks |
| 9 | OOD robustness atlas | Evaluation | 1 wk |
| 10 | Agentic weight-writer loop | Tooling | 1 wk |
| 11 | Fast / portable runner | Tooling | 1–3 wks |

## Track 1 — Tooling

### 1. Looped-WSP compiler
Turn the workflow from `prompts/` into a compiler: a small DSL describing state variables, per-loop update rules, and attention / readout wiring compiles to this repo's `network.json` + `.npz` format and validates against `weights/run.py`. Start by re-deriving the Maze-Hard network programmatically and diffing against `weights/networks/maze.json` to confirm the compiler's semantics.

- **Why:** The paper's method currently lives in prose prompts and hand-built JSON. A compiler makes new tasks cheap and the mapping from algorithm to weights explicit.
- **First step:** parse `maze.json`, reproduce it from a rule spec, and check bit-for-bit weight equality.
- **Effort:** 2–4 weeks.

### 10. Agentic weight-writer loop
Package the `prompts/` brief → write → verify cycle into a harness: given a task spec and a reference checker, an agent writes weights, runs the released runner on train/test splits, and iterates until it passes. Track loop budget, wall-clock, and failed attempts per run.

- **Why:** The paper ran each task as a Claude Code session. A harness makes attempts comparable across tasks and agents.
- **First step:** a CLI that takes a task name, a brief path, a checker function, and a loop cap, and emits a run record.
- **Effort:** 1–2 weeks.

### 11. Fast / portable runner
`weights/run.py` is numpy float64 with sparse matrices. Port it to WebGPU and to a fixed-point / int8 kernel, and verify 100% on all ten core networks. Keep float64 as the reference oracle.

- **Why:** The demos run in-browser; a fast runner makes long-loop tasks (Hanoi at 2M loops, GraphWalks at 1M tokens) tractable and enables precision-loss studies.
- **First step:** profile `run_grid.py` on the maze grid and identify the loop-body hot path.
- **Effort:** 1–3 weeks.

## Track 2 — Interpretability

### 2. Weight-reading benchmark
Formalize the blind weight-reading experiment (`prompts/14_blind_reading_prompts.txt`) into a benchmark: given only weights and architecture, the model must recover the algorithm spec; hidden reference specs; rubric scoring. Add adversarial variants (relabelled tokens, permuted channels, decoy heads) so reading cannot rely on surface format.

- **Why:** "Interpretability by construction" is the paper's strongest claim; a benchmark turns it into a measurable skill.
- **First step:** turn the 14 prompts into a fixed set of 50+ tasks with private reference specs and an automatic rubric.
- **Effort:** 1–2 weeks.

### 3. Interpretability testbed + spec verifier
A ground-truth circuit suite: per-cell state readout over loop iterations, head ablations on all ten core networks, and a scoring harness for interpretability methods (probe accuracy, circuit faithfulness). Companion tool: a spec verifier that checks a written program against loop invariants / bounded model checking, so a network's correctness is argued symbolically, not just tested.

- **Why:** Because meanings are fixed before weights are set, these networks are the rare case where the ground truth is known. They make an ideal benchmark for circuit-finding methods.
- **First step:** extract per-cell activation traces from the maze transformer and align them to the distance-mod-3 state in its spec.
- **Effort:** 2–3 weeks.

## Track 3 — New tasks

### 4. One-loop-one-step task pack
Write new looped transformers for algorithms that fit one-loop-one-step cleanly: Game of Life (3×3 local attention, rule read from tokens), Thompson-NFA regex matching, bubble/insertion sort, topological sort, schoolbook long division. Each is a new `weights/networks/<task>.{json,npz}` plus a checker in `run.py`.

- **Why:** The released set covers mazes, Hanoi, Sudoku, GraphWalks, CLRS, PlanBench, SATLIB. A wider pack tests whether the method generalizes past the cases the paper authors chose.
- **First step:** Game of Life — grid, local 3×3 attention, one loop = one generation.
- **Effort:** 1–2 weeks per task.

### 5. Weighted Dijkstra / big-integer state
The maze transformer carries distances mod 3. A weighted shortest-path or big-integer-arithmetic transformer must carry arbitrary integer state in its numeric fields across loops. This probes where the precision limit of the construction lies.

- **Why:** It is the first task where the paper's 1-hot / small-integer state encoding is not enough, and it tests whether float64 precision bounds looping depth.
- **First step:** write a spec for Dijkstra on a small weighted graph; check how many distinct distance values fit in a field encoding.
- **Effort:** 3–6 weeks.

## Track 4 — Evaluation

### 6. Weight golf & loop Pareto frontier
Sweep the weights × loops × accuracy frontier across tasks: the 928-weight maze result shows the first construction is not minimal. Map the Pareto frontier per task, and see how loop count trades against state width.

- **Why:** Quantifies the "depth from loops, not parameters" claim rather than illustrating it.
- **First step:** take the Hanoi transformer and re-derive reduced-width variants; plot accuracy at fixed loop budgets.
- **Effort:** 1–2 weeks.

### 9. OOD robustness atlas
A perturbation suite for all ten core transformers: mazes with loops, disconnected regions, non-square grids, tie-break changes, formatting noise, token-order permutations. Report where the construction breaks.

- **Why:** The paper reports generalization to 100×100 mazes; an atlas tells us which invariances the construction actually has versus which it merely appears to have.
- **First step:** generate a 10-task × 8-perturbation matrix using existing `check()` functions in `run.py`.
- **Effort:** 1 week.

## Track 5 — Training and architecture

### 7. Warm-start, distillation, precision study
Fine-tune from the hand-written weights: does gradient descent preserve the loop algorithm or wash it out? Measure length generalization before and after. Also sweep float64 → bf16 / int8 / fixed-point inference.

- **Why:** The paper's "what's next" asks whether training initialized from constructed weights keeps the loop. This is a direct test.
- **First step:** fine-tune the maze transformer on 1,000 mazes and measure accuracy at 45×45 and 100×100 across checkpoints.
- **Effort:** 2–4 weeks.

### 8. Multitask composition & routing
Place two task modules side by side in one block with a hand-written route token, as the paper's "what's next" suggests. Measure interference between modules and whether one shared loop step can serve two algorithms.

- **Why:** Weight-space programming composes trivially on paper; composition complexity bounds its practical scale.
- **First step:** combine the parity and boolean-expression transformers behind a 2-way route token, evaluate both tasks and cross-task interference.
- **Effort:** 2–4 weeks.

## Suggested order

1. **Weight-reading benchmark (idea 2)** or **Game of Life task (idea 4)** for a quick, self-contained result that exercises the runner and prompt style.
2. **Compiler (idea 1)** as the highest-leverage longer project — it makes every later task easier.
3. **Warm-start and composition (ideas 7, 8)** to answer the paper's own open questions.

## Ground rules

- Keep float64 `weights/run.py` semantics as the reference; any port must match it on all ten core networks.
- New tasks need: spec, network JSON/NPZ, checker, and a prompt brief in the style of `prompts/`.
- Record loop counts and weight counts for every new network; they are the unit of progress here.
