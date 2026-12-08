# RHOAI Trainer E2E Tests

RHOAI end-to-end tests for Kubeflow Trainer v2 — a nested Go module
(`github.com/opendatahub-io/trainer/rhoai/tests`), separate from the controller
and `rhoai/operator` modules, and the single source of truth for Trainer e2e
coverage (migrated from the
[distributed-workloads](https://github.com/opendatahub-io/distributed-workloads)
repository).

Before writing or modifying tests, read [README.md](README.md) (tiers and
`TEST_TIER` semantics, running locally, environment variables) and
[trainer/README.md](trainer/README.md) (SDK tests, MPI VQE, upgrade tests, GPU
requirements).

## AI agent skills and rules

`ai/` is the canonical source for agent skills (`ai/skills/`) and rules
(`ai/rules/`) scoped to this module. Generated agent config (`.claude/`,
`.cursor/`) is rebuilt from it. After editing anything under `ai/`, run:

```bash
make sync-agents-config   # from this directory
```

and commit both the `ai/` source and the generated output together.
