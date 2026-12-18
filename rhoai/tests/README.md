# RHOAI Trainer End-to-End Tests

This directory contains the RHOAI end-to-end (e2e) test suites for
[Kubeflow Trainer v2](https://github.com/opendatahub-io/trainer). It is a nested
Go module (`github.com/opendatahub-io/trainer/rhoai/tests`) with its own
dependencies, separate from the controller and `rhoai/operator` modules.

The tests were migrated from the
[distributed-workloads](https://github.com/opendatahub-io/distributed-workloads)
repository. This module is now the single source of truth for Trainer e2e
coverage, so a Trainer pull request can carry code and its tests atomically.

## Layout

```
rhoai/tests/
├── common/            # Shared test framework
│   ├── environment.go # Environment variable handling and test tier registry
│   ├── test_tag.go    # Tier and capability tags (Tags, Tier1, Gpu, ...)
│   └── support/       # Cluster client, wait/assert helpers, image resolution, ...
├── fms/               # FMS e2e tests
└── trainer/           # Trainer e2e tests (the main suite; see trainer/README.md)
```

## Tiers and Tags

The tier is selected through the `TEST_TIER` environment variable, or through
the `-testTier` go test flag when the variable is unset (`TEST_TIER` takes
precedence). Note that a set-but-empty `TEST_TIER` still takes precedence over
the flag and disables tier filtering — tier-tagged tests, including the
destructive Tier 3 tests, all run. Unset the variable (`unset TEST_TIER`)
rather than leaving it empty when you want the flag to select the tier:

```bash
TEST_TIER=Tier1 go test ./trainer/ -v
go test -count=1 -v ./trainer/ -args -testTier=Tier1
```

Tests opt into a tier (or a capability) by calling `Tags(t, ...)` at
the start of the test function, for example:

```go
func TestJobSetWorkflow(t *testing.T) {
	Tags(t, Tier1)
	// ...
}
```

Gating rules, implemented in [`common/test_tag.go`](common/test_tag.go):

- **Untagged tests run in every tier.**
- **Tier-tagged tests** (`Smoke`, `Tier1`, `Tier2`, `Tier3`, `KFTO-CUDA`,
  `KFTO-ROCm`) run only when `TEST_TIER` matches their tag, and are skipped
  otherwise. If `TEST_TIER` is not set at all, tier-tagged tests run (subject
  to capability tags below).
- **Mandatory tiers** (`Pre-Upgrade`, `Post-Upgrade`) run *only* when
  `TEST_TIER` matches their tag exactly — including when `TEST_TIER` is unset.
- **Capability tags** (`Gpu`, `MultiGpu`, `MultiNode`, `MultiNodeGpu`,
  `MultiNodeMultiGpu`) skip the test when the cluster does not have the
  required accelerator or node count. They are combined with a tier tag, e.g.
  `Tags(t, KftoCuda, MultiNodeGpu(2, support.NVIDIA))`.

| Tier | Meaning |
|------|---------|
| `Smoke` | Fast sanity checks on a fresh deployment: Trainer is serving, expected ClusterTrainingRuntimes exist, a basic TrainJob completes. |
| `Tier1` | Core functional coverage on CPU: JobSet workflows, custom TrainingRuntime/ClusterTrainingRuntime handling, authenticated Kubeflow SDK tests. Requires an authenticated user (see below). |
| `Tier2` | Tests that depend on external services: S4 object storage for dataset tests, network policies, SDK integration. |
| `Tier3` | Destructive or cluster-wide tests, e.g. the TLS profile watcher (`TestTrainerTLSProfileWatcher`). |
| `KFTO-CUDA` / `KFTO-ROCm` | GPU tests for NVIDIA and AMD clusters. Not part of the PR pipeline; run on GPU clusters via `TEST_TIER=KFTO-CUDA` (or `KFTO-ROCm`). |
| `Pre-Upgrade` / `Post-Upgrade` | Two-phase upgrade validation; see [Upgrade tests](trainer/README.md#upgrade-tests). |

The framework also defines `Examples-CUDA` / `Examples-ROCm` tiers for
upstream-example validation; no test currently uses them.

## Running Locally

Local runs expect an **already-provisioned cluster** with Kubeflow Trainer v2
installed (either a full RHOAI/ODH installation or a manually deployed
Trainer) — the tests do not install anything themselves. Run `go test` from
this directory (`rhoai/tests`):

```bash
# Run a whole tier
TEST_TIER=Tier1 go test ./trainer/ -count=1 -v -timeout 60m

# Run a single test
TEST_TIER=Tier1 go test ./trainer/ -run TestJobSetWorkflow -count=1 -v -timeout 20m
```

With neither `TEST_TIER` nor `-testTier` set, all tier-tagged tests run (GPU
tests are skipped automatically when the cluster has no GPUs), except the
mandatory `Pre-Upgrade`/`Post-Upgrade` tests.

An unrecognized tier value (e.g. a typo like `TierI`) makes `GetTestTier` fail
the test, not skip it.

### Environment variables

| Variable | Purpose |
|----------|---------|
| `TEST_TIER` | Tier to run (see [Tiers and Tags](#tiers-and-tags)). |
| `APPLICATIONS_NAMESPACE` | Namespace where Trainer is deployed. If unset, the tests read `spec.applicationsNamespace` from the `default-dsci` DSCI resource; on clusters without a DSCI (e.g. a standalone Trainer installation), the variable must be set. |
| `NOTEBOOK_USER_NAME` / `NOTEBOOK_USER_TOKEN` | Authenticated user used by the Kubeflow SDK tests (Tier 1/2). Provide an OpenShift user and token with access to `APPLICATIONS_NAMESPACE`. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_ENDPOINT`, `AWS_INTERNAL_ENDPOINT` | S4 object storage credentials for dataset tests (Tier 2). |
| `TEST_OUTPUT_DIR` | Directory for test-produced output files. |
| `RUNTIME_IMAGE_CUDA` / `RUNTIME_IMAGE_ROCM` / `RUNTIME_IMAGE_CPU` | Universal runtime images (full image references with floating tags, e.g. `registry.redhat.io/rhoai/odh-th-torch-cuda-py312:<tag>`). Each variable switches its image family to a test-managed namespaced TrainingRuntime that mirrors the installed built-in ClusterTrainingRuntime with the image replaced — used to validate nightly/universal images against the deployed runtime specs. Partial sets are supported, but once any variable is set, tests fail rather than silently falling back to a runtime without image replacement. See [Managed Runtimes Mode](trainer/README.md#managed-runtimes-mode). |
| `RUNTIME_IMAGE_MODEL_OPT` / `RUNTIME_IMAGE_VLLM` | Images for the speculator built-in runtimes (`speculator-model-opt-cuda`, and the `vllm-sidecar` init container of `vllm-extract-cuda`), analogous to the universal runtime images above. |
| `TEST_TIMEOUT_SHORT` / `TEST_TIMEOUT_MEDIUM` / `TEST_TIMEOUT_LONG` / `TEST_TIMEOUT_DOUBLE` / `TEST_TIMEOUT_GPU_PROVISIONING` | Timeout budgets used by wait helpers. |
| `KUBEFLOW_GIT_URL` / `KUBEFLOW_REQUIRED_VERSION` / `KUBEFLOW_PYPI_INDEX_URL` | How the Kubeflow SDK tests install the `kubeflow` package in the notebook container: from a git repository (`KUBEFLOW_GIT_URL`), a specific version from a package index (`KUBEFLOW_REQUIRED_VERSION`, optionally `KUBEFLOW_PYPI_INDEX_URL`), or — when neither is set — the SDK baked into the notebook image. |
| `HF_TOKEN` | HuggingFace token for downloading models that require authentication. |

## Trainer-specific documentation

Test-specific notes (SDK tests, MPI VQE, secure serving, upgrade test design,
GPU requirements) live in [`trainer/README.md`](trainer/README.md).
