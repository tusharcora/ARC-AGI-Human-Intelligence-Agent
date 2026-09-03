# ARC-AGI Knowledge-Based Agent

A **deterministic, rule-based solver** for the [Abstraction and Reasoning Corpus (ARC-AGI)](https://github.com/fchollet/ARC-AGI)—a benchmark designed to measure general fluid intelligence in humans and machines. This project was developed as a Georgia Tech Knowledge-Based AI course final project. It evolves a starter codebase into a portfolio of **train-validated transformation rules** that infer abstract patterns from a handful of input/output examples and predict test outputs.

---

## What This Project Achieves

| Goal | Outcome |
|------|---------|
| Solve ARC grid puzzles from training examples alone | **47 / 48** visible training tasks solved (**97.9%**) |
| Generalize to hidden test variants | **35 / 48** hidden tests passed (**72.9%**) |
| Respect ARC submission constraints | Up to **3 predictions** per problem; exact grid match required |
| Avoid cheating on hidden data | Agent never reads test output; rules must fit **all** training pairs exactly |

The agent does **not** use neural networks for inference. Instead, it applies a curated library of ~50 specialized solvers plus generic fallbacks. Each solver:

1. **Detects** structural cues (separators, frames, components, symmetry, color roles).
2. **Infers** parameters from training pairs (orientation, color maps, ordering keys, offsets).
3. **Applies** the transformation to the test input.
4. **Rejects** itself unless every training pair is reproduced exactly.

This design trades the scalability of deep learning for **interpretable, verifiable reasoning**—aligned with the knowledge-based AI philosophy of the course.

### Performance by Milestone

| Set | Training Passed | Training Rate | Hidden Passed | Hidden Rate |
|-----|-----------------|---------------|---------------|-------------|
| Milestone B | 16 / 16 | 100.0% | 13 / 16 | 81.25% |
| Milestone C | 16 / 16 | 100.0% | 14 / 16 | 87.5% |
| Milestone D | 15 / 16 | 93.75% | 8 / 16 | 50.0% |
| **Overall** | **47 / 48** | **97.92%** | **35 / 48** | **72.92%** |

The remaining errors are mostly **generalization gaps** (training fit, hidden fail) rather than failures on visible examples. See `Final_Project_Report.tex` for detailed case studies.

---

## How ARC Works (Context)

Each ARC **task** is a JSON file containing:

- **`train`**: 2–4 demonstration input/output grid pairs that define the rule.
- **`test`**: One or more test inputs; the solver must produce the correct output grid(s).

A **grid** is a 2D matrix of integers **0–9** (displayed as colors). Grids range from 1×1 to 30×30. A solution is correct only when **every cell** matches the expected output. Solvers may submit up to **3 guesses** per test input.

---

## Project Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ArcDriver.py                             │
│  Load JSON → ArcProblem → ArcAgent.make_predictions() → CSV     │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                         ArcAgent.py                             │
│  Ordered rule portfolio (specialized → geometric → generic)     │
│  Each rule: detect → infer → transform → validate on train      │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│              Data model (ArcProblem, ArcSet, ArcData)           │
│              Visualization (ArcProblemPlot, ArcColors)          │
└─────────────────────────────────────────────────────────────────┘
```

### Prediction Pipeline (inside `ArcAgent.make_predictions`)

1. **Specialized solvers** (~40 problem-pattern rules) — tried first in priority order. Examples include separator-band reflection, enclosure fill, color-count stairs, dual-block connectors, XOR panel merges, and path drawing from singleton markers.
2. **Geometric transforms** — identity, rotations, flips, transpose, and compositions; validated against all training pairs.
3. **Color mapping** — per-cell color substitution when input/output shapes match.
4. **Structural heuristics** — split/overlap, dots-to-blocks, bounding-box crop, rectangle fill, mirror-duplicate.
5. **Generic learners** (last resort) — separator-panel boolean learner, equal-halves boolean learner, component translate/recolor, separator-band reflect-denser.

Predictions are **deduplicated** and capped at **3**. When training permits ambiguity (e.g., rotation direction), conservative alternate variants may be added as secondary predictions.

---

## Repository Layout

```
ArcAgi_StarterCode_v1.3.0/
├── ArcAgent.py              # Core solver: ~4,200 lines, 50+ transformation rules
├── ArcDriver.py             # CLI runner: loads milestones, evaluates, writes CSV
├── ArcProblem.py            # Problem container (train sets + test set)
├── ArcSet.py                # Single input/output pair
├── ArcData.py               # NumPy grid wrapper
├── ArcColors.py             # ARC color palette for matplotlib
├── ArcProblemPlot.py        # Visualize problems (GUI file picker)
├── requirements.txt         # Python dependencies (NumPy, PyTorch, OpenCV, etc.)
│
├── Milestones/
│   ├── B/                   # 16 problems — geometric & color-mapping basics
│   ├── C/                   # 16 problems — components, separators, paths
│   └── D/                   # 16 problems — complex composition & topology
│
├── Milestone_Results.csv    # Latest local evaluation output from ArcDriver
├── validation_results.txt   # Detailed per-problem prediction dump
│
├── Final_Project_Report.tex # Final report (architecture, metrics, case studies)
├── Milestone_B_Journal.tex  # Development journal for Milestone B
├── Milestone_C_Journal.tex  # Development journal for Milestone C
├── Milestone_D_Journal.tex  # Development journal for Milestone D
├── ARC_AGI_Milestone_A_Report.pdf
│
└── ARC-AGI-master/          # Upstream ARC dataset & browser testing interface
    ├── data/
    │   ├── training/        # 400 public training tasks
    │   └── evaluation/      # 400 evaluation tasks (do not leak into development)
    └── apps/                # HTML/JS manual puzzle interface
```

---

## Core Modules

### `ArcData.py`
Wraps a `numpy.ndarray` representing one ARC grid. Provides `data()`, `shape()`, and equality checks. All grid manipulation in the agent operates on NumPy arrays.

### `ArcSet.py`
Pairs an input `ArcData` with an optional output `ArcData`. Training sets always have outputs; in autograder mode the test output is set to `None` so the agent cannot peek.

### `ArcProblem.py`
Bundles a problem ID, a list of training `ArcSet`s, and one test `ArcSet`. The agent receives one `ArcProblem` per call to `make_predictions`.

### `ArcAgent.py`
The heart of the project. Contains:

- **Helper primitives**: bounding-box crop, connected components, separator detection, color maps, flood-fill enclosures, panel splitting.
- **`_fits_training(transform, training_set)`**: strict validator—every training pair must match exactly.
- **`_try_*` functions**: individual solvers, many named after the ARC problem ID they were developed for but implemented as **pattern-general** rules (e.g., `_try_81c0276b_color_count_stairs` works on any task matching that structural pattern).
- **`ArcAgent.make_predictions()`**: orchestrates the rule portfolio and returns up to 3 grids.

### `ArcDriver.py`
Entry point for local evaluation:

1. Loads all `.json` files from `Milestones/D` (falls back to C, then B).
2. Instantiates `ArcAgent` once.
3. Runs each problem, comparing predictions to the known test output.
4. Writes results to `Milestone_Results.csv`.

### `ArcProblemPlot.py`
Optional visualization tool. Opens a file picker, loads a JSON task, and renders training/test grids with the official ARC color map. Can export to PDF.

### `ArcColors.py`
Defines the 10-color ARC palette as a matplotlib `ListedColormap` (adapted from the arc-py project).

---

## Rule Families (What the Agent Knows)

| Family | Examples |
|--------|----------|
| **Geometric** | Rotate 90°/180°/270°, flip horizontal/vertical, transpose |
| **Color** | Per-value substitution maps, pair-clue recoloring, histogram columns |
| **Crop & scale** | Bounding-box extraction, inner-frame crop, macro-tile rotation |
| **Separators & panels** | Split on full separator rows/columns; OR/XOR/merge panels; reflect denser side |
| **Components** | Extract, sort, pack, translate, fill enclosed regions by marker majority |
| **Paths & rays** | Diagonal then straight paths, singleton-away rays, corner block rays |
| **Construction** | Color-count stairs, diamond gap fill, triangle stacks, nested frame walks |
| **Boolean** | Equal-halves XOR, left-right separator foreground OR, three-panel priority merge |

Solvers are ordered so **precise, structure-specific rules run before broad generic learners**, preventing low-confidence fallbacks from consuming the 3-prediction budget.

---

## Milestone Problem Sets

Each milestone contains **16 ARC tasks** of increasing difficulty. Problems are identified by an 8-character hex ID (matching the original ARC dataset).

| Milestone | Focus | Example Problem IDs |
|-----------|-------|---------------------|
| **B** | Rotations, flips, color replacement, simple crops | `b1948b0a`, `f76d97a5`, `ce4f8723`, `ed36ccf7` |
| **C** | Separators, component logic, path drawing, overlays | `9af7a82c`, `f35d900a`, `5c0a986e`, `e98196ab` |
| **D** | Multi-step topology, enclosure, lattice generation | `60a26a3e`, `2546ccf6`, `4b6b68e5`, `d931c21c` |

Milestone JSON files follow the standard ARC format (`train` + `test` arrays of `input`/`output` grids).

---

## Getting Started

### Prerequisites

- Python 3.10+ (tested with 3.13)
- pip

### Installation

```bash
cd ArcAgi_StarterCode_v1.3.0
pip install -r requirements.txt
```

> **Note:** `requirements.txt` pins PyTorch CPU builds for Gradescope compatibility. For local GPU use, see [pytorch.org](https://pytorch.org/get-started/locally/). The current agent relies primarily on **NumPy**; PyTorch and OpenCV are available for extensions but are not required by the core solver.

### Run Evaluation

```bash
python ArcDriver.py
```

This evaluates against `Milestones/D` by default and writes `Milestone_Results.csv` with columns:

`Problem Name, Correct, Correct Answer, Prediction 1, Prediction 2, Prediction 3`

To evaluate a different milestone, edit the `milestone_path` logic at the bottom of `ArcDriver.py`.

### Visualize a Problem

```bash
python ArcProblemPlot.py
```

Select a `.json` file from the file dialog to render training and test grids.

### Explore the Full ARC Dataset

The bundled `ARC-AGI-master/` directory contains 400 training and 400 evaluation tasks. Open `ARC-AGI-master/apps/testing_interface.html` in a browser to solve puzzles manually. See `ARC-AGI-master/README.md` for format details.

---

## Development Artifacts

| File | Description |
|------|-------------|
| `Final_Project_Report.tex` | Comprehensive final write-up: architecture, metrics, success/failure analyses, design trajectory |
| `Milestone_*_Journal.tex` | Per-milestone development journals documenting iterative improvements |
| `ARC_AGI_Milestone_A_Report.pdf` | Early milestone report |
| `Milestone_Results.csv` | Machine-readable local evaluation results |
| `validation_results.txt` | Human-readable dump of all predictions vs. correct answers |

---

## Design Philosophy

The agent evolved through three phases (documented in the final report):

1. **Rapid heuristic growth** — problem-specific rules for quick local gains.
2. **Generalization pivot** — replace ID-gated hacks with train-validated, structure-based solvers.
3. **Pipeline ordering & fallback control** — move generic learners to the end; add conservative alternate predictions for ambiguous training fits.

Key insight: **a solver that partially fits training is worse than no solver at all**, because it can block better rules from filling prediction slots. Strict `_fits_training` validation enforces this discipline.

---

## Limitations & Known Failure Modes

- **Hidden-test generalization**: 13 tasks pass training but fail hidden variants (underspecified rules, boundary convention differences).
- **`d931c21c`**: The one visible training failure—requires nested region semantics and context-dependent recoloring beyond current symbolic representation.
- **No learning across tasks**: Each problem is solved independently; there is no meta-learning or program synthesis search.
- **Prediction budget**: Only 3 guesses limits coverage when multiple plausible rules fit training.

---

## References

- Chollet, F. [*On the Measure of Intelligence*](https://arxiv.org/abs/1911.01547) (2019) — ARC benchmark definition.
- [Official ARC-AGI repository](https://github.com/fchollet/ARC-AGI) — dataset and testing interface (`ARC-AGI-master/`).
- Course starter code v1.3.0 — base framework (`ArcProblem`, `ArcDriver`, plotting utilities).

---

## License

The upstream ARC dataset and interface are subject to the license in `ARC-AGI-master/LICENSE`. Course starter code and custom agent implementation are for academic use as part of the Knowledge-Based AI curriculum.
