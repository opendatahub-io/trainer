# RHOAI/ODH fork subtree

This directory holds the fork-owned additions to upstream
[kubeflow/trainer](https://github.com/kubeflow/trainer):

| Path | Contents |
|---|---|
| `operator/` | the trainer operator (`odh-trainer-operator` image) |
| `tests/` | the RHAI e2e test module |
| `docs/` | documentation for fork-specific processes |
| `scripts/` | tooling shared by CI and local runs |

## Build validation

This repository is onboarded to the
[component-build-release-check](https://github.com/red-hat-data-services/rhoai-guardrail-skills/tree/main/.agents/skills/component-build-release-check)
skill ([RHAI-138581](https://redhat.atlassian.net/browse/RHAI-138581), L2
stage): every PR must build and exercise the images and manifests Konflux
would ship, before the change merges.

The process in one paragraph: the two Konflux images (`trainer` from
`cmd/trainer-controller-manager/Dockerfile.odh`, `odh-trainer-operator` from
`rhoai/operator/Dockerfile`) are built on every PR targeting `main`
or a `release-*` branch by
[`.github/workflows/rhoai-pr-build-validation.yml`](../.github/workflows/rhoai-pr-build-validation.yml),
smoke-tested (binary `--help`, flag contract against the rendered
Deployments, non-root user, staged manifests), the four kustomize sets are
rendered and contract-checked (manifest paths, RBAC identities, duplicate
env, ImageStream references), and both PR images are deployed through the
operator into a Kind cluster to prove the image wiring. The fail-closed
`Build Validation Summary` job is the only required status check.

Everything else — the full check inventory, local usage
(`rhoai/scripts/validate-build.sh`), setup, troubleshooting, and coverage
limits — is documented in
[`docs/pr-build-validation.md`](docs/pr-build-validation.md).

### Maintenance rules

- For larger changes (new `.tekton` PR targets, Dockerfiles, manifest-layout
  changes, adding or refactoring checks), re-run the skill to update the
  workload instead of hand-extending the workflow.
- Manifest lint changes — adding or adapting checks, lint profiles, or
  per-profile exclusions in `rhoai/scripts/kube-linter-rhoai.yaml` and
  `rhoai/scripts/lint-manifests.mk` — go through the
  [rhai-kube-linter](https://github.com/red-hat-data-services/rhoai-guardrail-skills/tree/main/.agents/skills/rhai-kube-linter)
  skill ([RHAI-138199](https://redhat.atlassian.net/browse/RHAI-138199)):
  re-run it instead of hand-editing, so every enable, adaptation, and
  exclusion keeps its manifest evidence and re-arm path, and customized
  CEL checks stay verified against their fixture controls.
- Every check must be fault-injected and observed to fail before it counts
  as done.
- The image set is derived from `.tekton/*pull-request.yaml`, never from the
  Dockerfiles you happen to find.
- Do not modify upstream-owned files (root `AGENTS.md`/`CLAUDE.md`, `docs/`,
  `hack/`, unprefixed `.github/workflows/*` — `api-contract.yml` excepted,
  it is fork-owned): this repository syncs from
  upstream via `rhoai-merge-upstream`, and every touched upstream file is a
  recurring merge-conflict surface. Keep fork-owned content under `rhoai/`,
  `.rhoai/`, or a `rhoai-` prefixed workflow name.

## Other CI lanes

Pointers only — which failure class belongs to which lane is documented in
[`docs/pr-build-validation.md`](docs/pr-build-validation.md):

- `.github/workflows/rhoai-pr-build-validation.yml` — builds both Konflux
  images on PRs and checks the shipping contracts (uses `rhoai/scripts/`)
- `.github/workflows/rhoai-kube-linter.yml` — kube-linter on the four RHAI
  manifest profiles (the module operator and its deployed operand roots),
  findings to Code Scanning (uses `rhoai/scripts/`)
- `.github/workflows/rhoai-operator-e2e.yml` — the full operator e2e suite
- `.github/workflows/api-contract.yml` — CRD compatibility and coverage
- upstream `.github/workflows/*` — unit, integration, and lint for the
  code shared with kubeflow/trainer
- Konflux build pipeline (`.tekton/*`) — image build plus scanning/policy;
  Konflux ITS — functional e2e from `rhoai/tests`
