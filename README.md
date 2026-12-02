# PAC-OPSD Pilot Experiment Suite (Runbook v3 Pre-Registered Final)

Low-cost, pre-registered Go/No-Go pilot implementation for **PAC-OPSD** (*Plasticity-Aware Continual On-Policy Self-Distillation*).

## Project Structure

```text
pac-opsd-pilot/
├── configs/
│   └── pilot_v3.yaml              # Pre-registered hyperparameters, arms, and gate thresholds
├── src/pac_opsd/
│   ├── config.py                  # Typed configuration loader and reproducibility helpers
│   ├── data/
│   │   ├── generator.py           # 2x2 de-confounded testbed + disjoint P_reg & P_eval_out
│   │   ├── prompts.py             # Verbatim versioned prompt templates (NL notice, table, k-shot)
│   │   └── verifier.py            # Deterministic MAP:/ROUND:/CALC:/FINAL: parser & verifier
│   ├── models/
│   │   ├── three_view.py          # Single frozen backbone + student LoRA (MLP+V/O) + EMA teacher + anchor
│   │   └── losses.py              # Chunked full-vocab / Top-K reverse KL, M2 routed gain, M3 CF hinge
│   ├── eval/
│   │   ├── metrics.py             # Dual-track evaluator (greedy decode + span log-odds + 500-MCQ)
│   │   └── check0.py              # Phase 0 base screening (C0-a..C0-d) & 20-step throughput probe
│   ├── train/
│   │   ├── opsd_trainer.py        # Sequential OPSD trainer (R1, R2, R2', R3, R4, R6, R8*)
│   │   └── sft_trainer.py         # Teacher-free Routed-SFT (R5) with matched sequence budget
│   └── analysis/
│       └── gates.py               # First-crossing log-step interp, cluster bootstrap, Gates 1 & 3, TOST
├── scripts/
│   ├── generate_data.py           # Generate deterministic train/eval datasets + SHA256 manifest
│   ├── run_gates_dryrun.py        # Dry-run gates.py on synthetic data BEFORE freezing commit hash
│   ├── run_check0.py              # Phase 0 screening on candidate 3B backbones
│   ├── run_arm.py                 # Train & evaluate any arm (R1..R8*)
│   └── evaluate_gates.py          # Produce official pre-registered Go/No-Go report
└── tests/
    └── test_data_and_gates.py     # Unit tests for data disjointness, verifier, and gate logic
```

## Pre-Registered Execution Workflow

### 0. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 1. Generate Data & Verify Pre-Registered Analysis Script (Before Git Freeze)
```bash
python scripts/generate_data.py --config configs/pilot_v3.yaml
pytest -q
python scripts/run_gates_dryrun.py --config configs/pilot_v3.yaml
```
Once tests and the gates dry-run pass, freeze the repository and record the commit hash:
```bash
git init && git add . && git commit -m "Freeze PAC-OPSD Runbook v3 pilot code and gates"
git rev-parse HEAD
```

### 2. Phase 0: Check 0 Base Screening (~0.5–0.6 A100-h)
```bash
python scripts/run_check0.py --config configs/pilot_v3.yaml
```
Inspect `outputs/check0/summary.json`, choose the stronger passing 3B backbone (`Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`), and set `model.selected_backbone` in `configs/pilot_v3.yaml`.

### 3. Phase 1: Tier 1 Go/No-Go Arms (~8.8–14.2 A100-h)
```bash
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R1 --seed 42
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R2 --seed 42
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R3 --seed 42
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R4 --seed 42
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R5 --seed 42
python scripts/evaluate_gates.py --config configs/pilot_v3.yaml --outputs-dir outputs
```
If Gate 3 falls into the pre-registered gray zone, run `R3` with `--seed 123` inside Tier 1 and re-run `evaluate_gates.py`.

### 4. Phase 2: Tier 2 Module Pruning & Second Seed (Conditional on Tier 1 PASS)
```bash
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R6 --seed 42
# R7 second seeds (best Naive arm, R3 if not already run in gray zone, and R5 for TOST resolution)
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R1 --seed 123
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R3 --seed 123
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R5 --seed 123
# R8* conditional on gamma(R3, P_eval_out) <= 0.8 and CI_hi < 1.0
python scripts/run_arm.py --config configs/pilot_v3.yaml --arm R8 --seed 42
```

## Hardware Notes
- **80 GB GPU (A100/H100):** Keep `training.kl_mode: "chunked_full"` (exact full-vocab reverse KL chunked along the token axis).
- **24 GB GPU (RTX 4090/A10G):** Switch `training.kl_mode: "topk"` with `training.kl_topk: 32` to fit ~152k-vocab models comfortably in memory.
