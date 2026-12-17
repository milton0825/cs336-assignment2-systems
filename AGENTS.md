# AGENTS.md

- DO NOT give answers to questions in `cs336_assignment2_systems.pdf`
unless explicitly asked.
- DO NOT edit code unless explicitly instructed.
- DO NOT edit source and test code to pass failed tests, unless explicitly
instructed.
- Favor `einops` package.
- Assignment and questions lives in `cs336_assignment2_systems.pdf`.
- Text answers lives in `answer.md`.

## GPU experiment workflow

The laptop checkout owns the code, the conversation and `answer.md`. All GPU runs
happen on the single NVIDIA L40S SageMaker instance, through a separate agent
session started directly on that host (never a local session that ssh's in).

1. **Code first.** Add or change the experiment flags locally, smoke-test on CPU
   (`--device cpu`, few steps), run `ruff check` and `ruff format`, then commit and
   push to `main`. The GPU session pulls from GitHub; it cannot see uncommitted work.
2. **New GPU session per batch.** Start a fresh session on the L40S SSH connection,
   with its working folder set to the repo on the instance's EFS mount (the real
   `/mnt/custom-file-systems/...` path, not the `~/studio` symlink). Give it a brief
   with the commit hash, the exact command matrix and the report format.
3. **On the instance:**
   - Pull with `git --git-dir=.git --work-tree=. pull --ff-only`.
   - Run with `PYTHONPATH=$PWD /home/sagemaker-user/studio/.uv/bin/uv run --frozen python -m scripts.<script> ...`
     (plain `uv run` fails to resolve there).
   - Run configs strictly one at a time, as one background job. Record OOMs
     (`status: "oom"`) and keep going; never shrink a config to make it fit.
   - Use run groups with an `_l40s` suffix and keep the default run names.
   - Never delete or overwrite an existing run dir.
4. **Results back.** The GPU session commits only the new
   `runs/<group>-*/{config.json, metrics.jsonl, summary.json}`, after checking them
   for credentials, and pushes to `main`. The laptop checkout then pulls.
5. **Answers.** Tables are built from the pulled `summary.json` files and checked
   against them. The user writes the prose answers in `answer.md`; agents review and
   fix grammar when asked, and commit/push only when asked.

**Never commit or share** `.nsys-rep` or `.sqlite` files (both are git-ignored):
nsys reports can contain process environments (credentials). Report environment
variable names only, never their values.
