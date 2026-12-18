# Repository Guidelines

## Project Structure

This project studies how ablating MLP gate neurons in the Qwen2.5-Omni-7B Thinker affects scene recognition and facial and vocal emotion recognition.

- `adl/` contains the Python pipeline. Start with `tasks.py` for prompts and labels, `select.py` for neuron masks, `lesion.py` for hooks, and `evaluate.py` for predictions.
- `scripts/` contains Bash launchers for data preparation and GPU experiments.
- `docs/test-plan.md` defines numbered experiments and pass criteria. Record findings in `docs/results-report.md`.
- `results/runs/` holds predictions, summaries, and reports. Keep raw media, weights, and activations on the server. Masks, scores, and t-maps (`.npy`) under `results/runs/` are tracked; per-item attributions are in the `attr-t11` GitHub release, and activations stay on the server.
- `external/VWFA-Localization/` is a Git submodule.

## Development Commands

Run commands from the repository root. There is no build step. With NumPy installed, run `python -m adl.report results/runs/baseline` locally to print a Markdown table from saved predictions.

Several lab scripts expect the checkout at `/tmp2/rayhuang/adl/repo/` and store data, weights, and runs alongside it. Run these commands in order on the GPU server.

```bash
bash scripts/server_setup.sh  # Install Python 3.10 dependencies and download the model
bash scripts/fetch_data.sh    # Fetch CREMA-D, Places365, and Caltech101
export HF_HOME=/tmp2/rayhuang/adl/hf
source /tmp2/rayhuang/adl/venv/bin/activate
python -m adl.manifest        # Build JSONL manifests with fixed splits
bash scripts/gpu_run.sh 24576 python -m adl.smoke
```

## Coding Style

Use four-space Python indentation, `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow existing relative imports and module docstrings. No formatter or linter is configured.

## Testing and Reproducibility

Checks live in `adl/` and follow experiment IDs such as T0 and T1. There is no configured unit-test framework or coverage threshold. Verify that `/tmp2/rayhuang/adl/runs/smoke.json` reports `"pass": true` after testing image, audio, video, and hook behavior.

Keep CREMA-D actors disjoint across `loc`, `val`, and `test`. Use a fresh `--tag` when changing evaluation settings because reruns skip existing prediction IDs.

## Commits and Pull Requests

Use short imperative subjects with experiment IDs where relevant, such as `Add T11/T12 attribution localizers for B and A`. In pull requests, describe the hypothesis or fix, list commands and splits used, and link relevant issues and result files. Summarize metric changes against the baseline.
