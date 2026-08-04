# Shapley-Guided Constraint Satisfaction in Multi-Agent LLM Systems

A multi-agent fact-checking pipeline built with **LangGraph**, where a chain of LLM agents (Generator → Retriever → Verifier → Critic) turns a free-text claim into a set of formal verification constraints, which are then resolved into a final verdict by a **Weighted Partial MaxSAT** solver (RC2/PySAT). Constraint weights can optionally be reshaped by **Monte-Carlo Shapley values**, so that evidence that is incoherent with the rest of the pool is automatically down-weighted before the solver runs (without any explicit anomaly detection).

The project ships three interchangeable decision-making backends (**B1: confidence-weighted voting**, **B2: flat MaxSAT**, **M1: MaxSAT + Shapley**) and four experiment scripts that stress-test them against noisy, adversarial and sabotaged evidence.

## Table of contents

- [How it works](#how-it-works)
- [Project architecture](#project-architecture)
- [Solver modes](#solver-modes)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the app](#running-the-app)
- [Configuration (environment variables)](#configuration-environment-variables)
- [Data structure](#data-structure)
- [Experiments](#experiments)
- [Repository structure](#repository-structure)

## How it works

Each claim is checked in five steps, one LangGraph node after another:

1. **Generator** decomposes the claim into 2–4 atomic, falsifiable **sub-claims**, testing only the specific attributes explicitly asserted (a date, a location, a name, a quantity), not generic background facts.
2. **Retriever** picks the 4–5 most relevant chunk IDs from the claim's evidence pool for each sub-claim.
3. **Verifier** asks the LLM to judge, chunk by chunk, whether the evidence `SUPPORTS`, `REFUTES`, or is `NEUTRAL` toward the sub-claim, together with a chain-of-thought and a confidence score derived from the model's own token log-probabilities. Each (sub-claim, chunk) pair becomes a formal `Constraint`.
4. **Critic** hands all constraints to the selected **solver mode** (voting / flat MaxSAT / MaxSAT + Shapley), which produces a deterministic score in `[-1, +1]`, an `evidence_strength`, and the final verdict. The Critic then only *explains* that pre-computed verdict and flags contradicting evidence pairs (it never overrides the algorithmic decision).
5. The verdict (`SUPPORTS` / `REFUTES` / `NOT ENOUGH INFO`) is compared against the ground truth shipped with the claim and printed with a colored summary in the terminal.

## Project architecture

| Module | Responsibility |
|---|---|
| `main.py` | CLI entry point: runs one or all claims through the pipeline and pretty-prints constraints, contradictions and the final verdict |
| `graph/pipeline.py` | Builds the LangGraph `StateGraph` (`generator → retriever → verifier → critic`); allows swapping in sabotage nodes for experiments |
| `graph/state.py` | `PipelineState`: the typed dict threaded through every node (claim, evidence, constraints, weights, verdict, reasoning, …) |
| `agents/generator.py` | Decomposes a claim into falsifiable sub-claims (`ChatOllama` + structured output) |
| `agents/retriever.py` | Selects the most relevant evidence chunk IDs per sub-claim |
| `agents/verifier.py` | Produces one `Constraint` per (sub-claim, chunk) pair, with confidence estimated from response log-probabilities; also detects multi-hop (cross-chunk) inferences |
| `agents/critic.py` | Dispatches constraints to the chosen `SolverMode`, then explains the resulting verdict and reports contradictions |
| `agents/retriever_sabotage.py` / `agents/verifier_sabotage.py` | Drop-in replacement nodes used by experiment E3 to simulate a misbehaving agent (random retrieval / flipped polarities) |
| `core/constraint.py` | `Constraint`: the Pydantic model shared by all agents and solvers |
| `core/maxsat.py` | Encodes constraints as a Weighted Partial MaxSAT problem and solves it with RC2 (PySAT); also detects `SUPPORTS`/`REFUTES` contradictions per sub-claim |
| `core/shapley.py` | Monte-Carlo approximation of per-constraint Shapley values, using `score` (i.e. `abs(score)`) from MaxSAT as the coalition utility function |
| `core/scoring.py` | Simple confidence-weighted polarity score, used as a lightweight alternative to the MaxSAT score |
| `baselines/voting.py` | **B1**: confidence-weighted majority vote, returned in the same shape as `solve_maxsat()` so it's a drop-in solver |
| `data/loader.py` | Loads claims/evidence pools from `data/mock_data.json` |
| `data/noisy.py` | **E2** helper: injects topically *unrelated* foreign chunks into a claim's evidence pool |
| `data/contamination.py` | **E3** helper: injects pre-crafted, topically *related but factually wrong* adversarial chunks per claim |
| `evaluation/metrics.py` | Accuracy, macro-F1 and hallucination rate (`HR = wrong ∧ confident / confident`) over a batch of results |
| `experiments/e1_main.py` … `e4_constraint_injection.py` | Reproducible experiment scripts (see [Experiments](#experiments)) |

Data flows one-directionally through the LangGraph state: `claim + evidence_pool → sub_claims → retrieved_evidence → constraints → (score, verdict, reasoning)`.

## Solver modes

`agents/critic.py` exposes three interchangeable `SolverMode` backends, all normalized to the same output shape:

| Mode | Backend | Weight source |
|---|---|---|
| `voting` (**B1**) | `baselines/voting.py` | Confidence-weighted majority vote |
| `csp_flat` (**B2**) | `core/maxsat.py` | Weighted Partial MaxSAT, weight = confidence |
| `csp_shapley` (**M1**) | `core/shapley.py` + `core/maxsat.py` | Two-pass MaxSAT: pass 1 computes Shapley values with a confidence-only run; pass 2 re-solves with `weight = confidence × (1 + Shapley)`, clamped to `ε = 1e-6` |

The Shapley utility function is `v(S) = |score(S)|` - the *absolute* net polarity of a coalition of constraints. This makes it symmetric: a `REFUTES` constraint inside a `REFUTES`-dominant coalition gets a **positive** Shapley value just like a `SUPPORTS` constraint would in a `SUPPORTS`-dominant one. Adding an incoherent constraint lowers `|score(S)|`, giving it a negative marginal contribution, and therefore a weight clamped near zero in the second MaxSAT pass. This is the mechanism the accompanying report credits for M1's resistance to noisy and adversarial evidence.

## Requirements

- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/) (the project ships a `uv.lock`; `pip install -r requirements.txt` is not provided)
- A local [Ollama](https://ollama.com/) server running the `phi3:mini` model (or any other Ollama model, configurable via env vars)
- Key dependencies (see `pyproject.toml`)

## Installation

```bash
git clone https://github.com/jksikora/studio_projektowe01.git
cd studio_projektowe01
uv sync

# pull and serve the LLM used by every agent
ollama pull phi3:mini
ollama serve   # if not already running
```

Optionally create a `.env` file in the project root to override any of the [environment variables](#configuration-environment-variables) - it is loaded automatically via `python-dotenv` (`load_dotenv()`).

## Running the app

```bash
# run the whole mock dataset through the default solver (csp_shapley / M1)
uv run main.py

# run only claim #3, with per-chunk reasoning steps printed
uv run main.py 3 --verbose

# force a specific solver backend
uv run main.py --mode=voting
uv run main.py --mode=csp_flat
uv run main.py --mode=csp_shapley
```

For each claim the CLI prints the generated sub-claims, the retrieved/verified constraints (with polarity, confidence and, in M1, the Shapley weight), any detected contradictions, and a colored summary: verdict, score bar, evidence strength and the Critic's natural-language reasoning.

## Configuration (environment variables)

| Variable | Default | Used by |
|---|---|---|
| `OLLAMA_MODEL` | `phi3:mini` | All agents (Generator/Retriever/Verifier/Critic) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | All agents |
| `VERDICT_THRESHOLD` | `0.3` | `core/maxsat.py`, `core/scoring.py`, `baselines/voting.py`, `evaluation/metrics.py`: score magnitude required to call `SUPPORTS`/`REFUTES` instead of `NOT ENOUGH INFO` |
| `MAXSAT_WEIGHT_SCALE` | `1000` | `core/maxsat.py`: scales float weights into MaxSAT integer clause weights |
| `SHAPLEY_SAMPLES` | `500` | `core/shapley.py`: number of Monte-Carlo permutations per claim |
| `SHAPLEY_SEED` | `42` | `core/shapley.py` |
| `EXPERIMENT_SEED` | `42` | `experiments/*.py` |
| `SABOTAGE_SEED` | `42` | `agents/retriever_sabotage.py` |

## Data structure

Claims live in a single file, `data/mock_data.json` - a JSON array of 20 claims in a FEVEROUS-style format:

```json
{
  "id": "claim_001",
  "claim": "Marie Curie was the first woman to win a Nobel Prize and she won it in two different scientific fields.",
  "verdict": "SUPPORTS",
  "evidence_pool": [
    { "id": "c001_01", "text": "Marie Curie was awarded the Nobel Prize in Physics in 1903, becoming the first woman ever to receive a Nobel Prize." },
    { "id": "c001_02", "text": "In 1911, Marie Curie received the Nobel Prize in Chemistry for her discovery of the elements radium and polonium." }
  ]
}
```

`data/loader.py` reads this file (`load_claims()` / `get_claim_by_id()`). `data/noisy.py` and `data/contamination.py` derive *modified copies* of this dataset on the fly for the E2/E3 experiments (they never mutate the file on disk).

## Experiments

All scripts live in `experiments/` and can be run as modules (`python -m experiments.<name>`), optionally saving raw results with `--save results/<name>.json`:

| Script | Question it answers |
|---|---|
| `e1_main.py` | How do B1 (voting), B2 (flat MaxSAT) and M1 (MaxSAT + Shapley) compare on clean, mixed-verdict claims? |
| `e2_noisy.py` | Does M1 degrade more slowly than B2 when 1–2 topically *unrelated* evidence chunks are injected per claim? |
| `e3_bad_agent.py` | What happens when the **Retriever** returns random chunks or the **Verifier** flips every polarity, and does the Shapley weight of sabotage-originated constraints drop accordingly? |
| `e3_contamination.py` | How resilient is each mode to 0/1/3/5 pre-crafted, topically *related but factually wrong* adversarial chunks per claim? |
| `e4_constraint_injection.py` | If 0/1/3 adversarial constraints (wrong polarity, inflated confidence 0.80–0.92) are injected directly at the solver's input, bypassing the LLM agents entirely, does M1 still assign them near-zero weight? |

According to the accompanying project report, on the 20-claim evaluation set M1 improves accuracy by +20pp over both baselines (0.85 vs 0.65) and doubles REFUTES recall (0.70 vs 0.30), while staying at 60% accuracy under the heaviest contamination/injection levels tested, where B1/B2 fall to as low as 20% (see: [project report](report.pdf)).

## Repository structure

```
studio_projektowe01/
├── agents/                          # LangGraph node implementations
│   ├── generator.py                 # Claim → falsifiable sub-claims
│   ├── retriever.py                 # Sub-claim → relevant evidence chunk IDs
│   ├── verifier.py                  # (sub-claim, chunk) → Constraint (+ confidence from logprobs)
│   ├── critic.py                    # Constraints → solver mode → verdict + explanation
│   ├── retriever_sabotage.py        # E3: returns random chunk IDs
│   └── verifier_sabotage.py         # E3: flips SUPPORTS ↔ REFUTES
├── core/                            # Solver-agnostic logic
│   ├── constraint.py                # Constraint Pydantic model
│   ├── maxsat.py                    # Weighted Partial MaxSAT (RC2/PySAT) + contradiction detection
│   ├── shapley.py                   # Monte-Carlo Shapley value approximation
│   └── scoring.py                   # Lightweight confidence-weighted score
├── baselines/
│   └── voting.py                    # B1: confidence-weighted majority vote
├── graph/
│   ├── pipeline.py                  # LangGraph StateGraph wiring
│   └── state.py                     # PipelineState TypedDict
├── data/
│   ├── mock_data.json               # 20 FEVEROUS-style claims + evidence pools
│   ├── loader.py                    # Claim loading
│   ├── noisy.py                     # E2: unrelated-chunk noise injection
│   └── contamination.py             # E3: adversarial-chunk contamination
├── evaluation/
│   └── metrics.py                   # Accuracy, macro-F1, hallucination rate
├── experiments/                     # E1–E4 reproducible experiment scripts
│   ├── e1_main.py
│   ├── e2_noisy.py
│   ├── e3_bad_agent.py
│   ├── e3_contamination.py
│   └── e4_constraint_injection.py   
├── main.py                          # CLI entry point
├── pyproject.toml                   # Project metadata & dependencies
└── uv.lock                          # Locked dependency versions (uv)
```
