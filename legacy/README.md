# Completed studies

`latent_refinement/` contains the complete tracked source, configurations, tests, scripts, notebooks and reports from the old repository at commit **c63d4f0**. Those archived files are preserved without source edits. Shared infrastructure was copied into the active project, and the validated loader was reused for the new runtime.

The archive's historical paths in reports refer to the original repository root. Existing generated inputs/results and heavyweight caches were **not moved or duplicated**. In particular, the old raw results remain in root `results/varloop-d6-gpu0-3/` and `results/lookup-routing-v1/`.

The active package and CLI are `inkling_eval` / `inkling-eval`. The root test configuration also includes the archived tests and adds `legacy/latent_refinement/src` to their Python path. To use an old CLI manually from the current root:

```bash
PYTHONPATH=legacy/latent_refinement/src .venv/bin/python -m inkling_interp.cli --help
```

For an exact historical checkout and launch layout, use commit `c63d4f0` in a separate checkout. Do not run archived shell launchers expecting them to operate the new root layout or reuse new study outputs. Their original standalone project metadata is retained under `latent_refinement/pyproject.toml`.
