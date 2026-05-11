# AGENTS.md — Repository Guidelines for 6019

## Project Overview
Reinforcement learning project implementing REINFORCE, A2C, and PPO for continuous control (MuJoCo). Core library lives in `rl_continuous/`, entry-point scripts in `scripts/`.

## Commands

### Setup
```bash
pip install -r requirements.txt
```
### Conda Environment
```bash
conda activate transformer
```

### Run Training
```bash
# Smoke test (fast self-check)
python scripts/train.py --algo ppo --env-id HalfCheetah-v4 --total-steps 40960 --num-envs 8 --rollout-steps 256 --normalize-adv --run-name smoke_test

# Full training run
python scripts/train.py --algo ppo --env-id HalfCheetah-v4 --total-steps 1000000 --num-envs 8 --rollout-steps 256 --normalize-adv --run-name seed_1

# Multi-seed training
python scripts/multi_seed.py --algo ppo --env-id HalfCheetah-v4 --seeds 1 2 3 4 5 --total-steps 1000000 --fresh-runs
```

### Algorithm Comparison & Ablation
```bash
python scripts/compare_algorithms.py --env-id HalfCheetah-v4 --seeds 1 2 3 4 5
python scripts/ablation.py --env-id HalfCheetah-v4 --seeds 1 2 3 --clip-values 0.1 0.2 0.3 --lambda-values 0.90 0.95 0.98
```

### Reports & Visualization
```bash
python scripts/generate_report.py --root runs --env-id HalfCheetah-v4 --algo ppo --metric avg_return_100 --run-prefix seed_ --report-dir reports
python scripts/plot_results.py --root runs --env-id HalfCheetah-v4 --algo ppo --metric avg_return_100 --output figures/curve.png
```

### Video Recording
```bash
python scripts/record_video.py --algo ppo --env-id HalfCheetah-v4 --checkpoint runs/HalfCheetah-v4/ppo/run_name/checkpoints/ppo_latest.pt --output videos/demo.mp4
```

### Testing
No formal test suite exists. Use smoke tests for validation:
```bash
python scripts/train.py --algo ppo --env-id HalfCheetah-v4 --total-steps 40960 --num-envs 8 --rollout-steps 256 --normalize-adv --run-name smoke_test
```

### Linting / Formatting
No linter or formatter is configured. Follow conventions below manually.

## Code Style

### Imports
- First line: `from __future__ import annotations`
- Three groups separated by blank lines: stdlib → third-party → local (`rl_continuous.*`)
- Alphabetically sorted within each group
- Use absolute imports for local modules: `from rl_continuous.algorithms.ppo import PPOAgent`
- `__init__.py` files use relative imports with `__all__`
- Common aliases: `import numpy as np`, `import torch`, `from torch import nn`

### Types
- Annotate all function parameters and return types
- Use `|` for unions (enabled by `__future__`): `torch.Tensor | None`
- Use generics: `dict[str, float]`, `list[dict[str, Any]]`, `tuple[np.ndarray, np.ndarray]`
- Return `-> None` for void functions
- Skip type hints on tight-loop temporaries

### Naming
- Classes: `PascalCase` (`PPOAgent`, `RolloutBuffer`, `TrainConfig`)
- Functions/methods/variables: `snake_case` (`compute_gae`, `obs_dim`, `clip_coef`)
- Constants: `UPPER_SNAKE_CASE` (`PROJECT_ROOT`)
- Private methods: leading underscore (`_discounted_returns`, `_normalize`)
- Config dataclass fields: `snake_case` matching argparse names

### Formatting
- 4-space indentation, no tabs
- Double quotes for strings (single quotes only in dict keys inside f-strings)
- Trailing commas on multiline structures
- 2 blank lines between top-level definitions, 1 between class methods
- Underscore separators in large numbers: `1_000_000`
- Scientific notation for small floats: `3e-4`, `5e-5`

### Docstrings
- Single-line triple double-quotes on classes and key functions
- No multi-line or Google/NumPy-style docstrings
- Use inline comments for implementation details

### Error Handling
- `raise ValueError` / `raise TypeError` for invalid inputs
- `raise FileNotFoundError` for missing paths
- `raise RuntimeError` for operational failures
- Use `from exc` for exception chaining
- `subprocess.run(..., check=True)` for external commands
- Graceful `continue` on malformed JSONL lines
- Use `assert` sparingly for type narrowing

### Other Conventions
- `@dataclass` for all config and data-transfer objects
- `@torch.no_grad()` on inference methods (`act`, `value`, `log_prob`)
- `@staticmethod` for pure utility methods
- `pathlib.Path` preferred over `os.path`
- Always specify `encoding="utf-8"` on file operations
- Use `torch.as_tensor()` for numpy→torch conversion
- Use `float(tensor.item())` when returning scalar values
- `self.opt.zero_grad(set_to_none=True)`
- Scripts add project root to `sys.path`:
  ```python
  PROJECT_ROOT = Path(__file__).resolve().parents[1]
  if str(PROJECT_ROOT) not in sys.path:
      sys.path.insert(0, str(PROJECT_ROOT))
  ```
- `print(..., flush=True)` for real-time logging
- `argparse.BooleanOptionalAction` for toggle flags
