# Repository Guidelines

## Project Structure & Module Organization
Source code lives in `src/`: task generators in `task_generation`, multimodal CoT tooling in `llm_generation`, and shared helpers in `utils`. CLI entry points are housed in `scripts/`, with task launchers in `scripts/task_generation/task{1,3}` and filters under `scripts/filter`. Deployment configs sit in `deploy/local` (ready jobs) and `deploy/template` (custom seeds). Generated artifacts belong in the git-ignored `data/` and `debug/` trees—never commit CO3D assets.

## Build, Test, and Development Commands
- `pip install -e . && pip install -r requirements.txt` — installs the package plus pinned dependencies.
- `python scripts/task_generation/task1/run_gen_task1_v3.py --config configs/task1.yaml` — sample command for producing Task 1 metadata JSONL files.
- `python scripts/run_llm_cot.py --input_file data/questions/... --model gpt-4o` — invokes OpenAI-compatible inference for chain-of-thought traces.
- `det experiment create deploy/local/task1/config.yaml .` — schedules large-scale runs on Determined when local GPUs are insufficient.

## Coding Style & Naming Conventions
Use Python 3.12 with 4-space indentation, PEP 8 naming, and type hints on public helpers. File I/O functions should accept pathlib `Path` objects and log relative output locations. Keep prompts and hyperparameters in dedicated modules (e.g., `src/llm_generation/prompts.py`) rather than embedding them inside runners. Name JSON/JSONL outputs after the dataset split (`data/questions/task1_v3/train/train_001.jsonl`) to keep shards traceable.

## Testing Guidelines
There is no standalone test suite yet, so lean on scripted validation: run `python scripts/run_cleaning.py --input data/questions/task1_v3/train/train_1.jsonl` to sanity-check reasoning traces and `python scripts/filter/filter_sequences.py` to prune corrupt samples. When tweaking geometry utilities, regenerate a small shard (≈5 sequences) and inspect the `debug/` visualizations to confirm camera ordering. Document ad-hoc verification steps in the PR description until automated coverage arrives.

## Commit & Pull Request Guidelines
Recent history follows Conventional Commits (`feat:`, `fix:`, `chore:`). Keep subject lines under 72 characters and describe scope (e.g., `feat: update deploy template`). PRs should include a concise summary, sample command outputs or paths to regenerated shards, linked issues/experiments, and screenshots or plots whenever viewpoint ordering changes. Host large data drops outside the repo and link reproduction steps instead of committing binaries.

## Security & Configuration Tips
Never commit `.env` or CO3D assets; verify secrets stay local by running `git status --ignored | grep env` before pushing. When sharing Determined configs, strip API keys and reference environment variables (`BASE_URL`, `API_KEY`, `QWEN_API_KEY`) so agents can reuse their own credentials safely.
