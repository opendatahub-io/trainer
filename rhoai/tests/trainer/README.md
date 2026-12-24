# Kubeflow Trainer (KFT) Tests

This directory contains the Trainer e2e test suite. For the test module
layout, tier/tag semantics, environment variables, and how to run the tests,
see the [module README](../README.md).

## Test-Specific Notes

- The TrainingHub SDK E2E tests mount their notebook inputs from ConfigMaps
  but execute them in a Kubernetes `Deployment`. They do not require the RHOAI
  Notebook component to be installed.
- The [MPI SDK VQE test](resources/README-mpi-vqe.md) uses two GPU nodes to
  validate cross-node MPI training through the SDK and Kueue.
- The secure-serving test (`TestTrainerSecureServing`) validates the Trainer
  HTTPS metrics endpoint, rejecting unauthenticated and invalid-token requests
  while accepting a valid Prometheus token. It also validates the
  ServiceMonitor, certificate mount, Prometheus RBAC, and scraping.
  `TestTrainerPrometheusScrape` verifies that Prometheus has discovered and is
  successfully scraping the Trainer target.
- The TLS profile watcher test (`TestTrainerTLSProfileWatcher`) is a Tier 3
  destructive test: it changes the cluster-wide OpenShift APIServer profile
  and skips when the profile API is unavailable.

## Upgrade Tests

Upgrade tests validate that Trainer v2 resources survive an RHOAI upgrade. They run in two phases controlled by `TEST_TIER`:

```bash
# Pre-upgrade: create resources and store baselines
TEST_TIER=Pre-Upgrade go test -v -timeout 10m ./trainer/

# ... perform RHOAI upgrade ...

# Post-upgrade: verify resources survived and complete workloads
TEST_TIER=Post-Upgrade go test -v -timeout 10m ./trainer/
```

### Test Coverage

| Test Pair | What it validates |
|-----------|-------------------|
| `TestSetupSleepTrainJob` / `TestVerifySleepTrainJob` | Running TrainJob survives upgrade with zero pod restarts |
| `TestSetupTrainingRuntime` / `TestVerifyTrainingRuntime` | Custom namespace-scoped TrainingRuntime persists, spec unchanged |
| `TestSetupCustomRuntimeUpgradeTrainJob` / `TestRunCustomRuntimeUpgradeTrainJob` | Custom ClusterTrainingRuntime + Kueue suspend/resume lifecycle |

### Spec Integrity Checks

Post-upgrade tests compare resource `metadata.generation` against pre-upgrade baselines stored in ConfigMaps. When generation changes (indicating a spec mutation), before/after specs are logged as JSON for analysis. The assertion is version-aware — an explicit allowlist in [`utils/utils_upgrade.go`](utils/utils_upgrade.go) defines upgrade paths where spec mutations are expected (e.g., API changes across minor versions). The RHOAI version is read from DSCI `status.release.version`.

### Known Limitations

- **RHOAIENG-48867**: 4 Kueue suspend/resume tests are skipped because the Trainer controller fails updating immutable JobSet `spec.replicatedJobs` when built-in ClusterTrainingRuntime specs change during upgrade. Only affects suspended jobs referencing default/versioned runtimes — running jobs and custom runtimes are not impacted.
- Tests are version-agnostic — which upgrade path is tested depends on Jenkins pipeline deployment configuration.

### Maintenance

- When Trainer API changes introduce spec mutations during upgrade, add the version pair to `specMutationExpectedPaths` in [`utils/utils_upgrade.go`](utils/utils_upgrade.go).
- When RHOAIENG-48867 is fixed upstream, remove the `t.Skip` calls in `trainer_kueue_upgrade_training_test.go` to enable the default and specific runtime Kueue tests.

## Managed Runtimes Mode

On clusters where the built-in ClusterTrainingRuntimes are installed but their
images should be overridden (e.g. to validate nightly universal images), the
suite can create its own namespaced TrainingRuntimes that mirror the installed
built-in runtimes, replacing the container image with the one provided via the
`RUNTIME_IMAGE_*` environment variables (see the
[module README](../README.md)):

```bash
RUNTIME_IMAGE_CUDA=registry.redhat.io/rhoai/odh-th-torch-cuda-py312:<tag> \
TEST_TIER=KFTO-CUDA go test ./trainer/ -count=1 -v -timeout 4h
```

Each `RUNTIME_IMAGE_*` variable switches its image family, and partial image
sets are supported — but as a safety precaution, once any variable is set,
every runtime the tests reference must have a replacement image: a test that
would otherwise fall back to an installed ClusterTrainingRuntime without image
replacement fails instead, so tests never silently validate cluster images
when custom images were meant to be tested. In this mode:

- Tests that reference a built-in runtime create a namespaced
  TrainingRuntime mirroring the installed ClusterTrainingRuntime (same spec,
  replaced image) in the test namespace and reference it with
  `kind: TrainingRuntime` in the TrainJob runtimeRef. The Kubeflow SDK tests
  pick the namespaced runtime up automatically, since the SDK prefers
  namespace-scoped runtimes.
- The built-in ClusterTrainingRuntimes must be installed on the cluster — the
  managed runtimes only override their images, so the specs stay aligned with
  the deployed RHOAI.
- Tests that only need the runtime image (e.g. fashion-mnist,
  sft-stock-trl) use the image provided via the environment variables
  directly.
- Tests validating the installed set of built-in ClusterTrainingRuntimes
  still run as-is against whatever the cluster provides.
- The speculator runtimes are covered too: provide
  `RUNTIME_IMAGE_MODEL_OPT` and `RUNTIME_IMAGE_VLLM` (for the `vllm-sidecar`
  init container of `vllm-extract-cuda`) to run the speculator tests in this
  mode. Every built-in runtime must have a `RUNTIME_IMAGE_*` mapping — a
  missing mapping fails the test, so a new built-in runtime cannot be
  silently skipped.

## GPU Requirements

> **Note:** The TrainingHub SDK tests (`TestOsftTrainingHubMultiNodeMultiGPU`, `TestLoraTrainingHubMultiNodeMultiGPU`, `TestSftTrainingHubMultiNodeMultiGPU`) require **NVIDIA Ampere or newer GPUs** (e.g. A100, H100). The training runtime image (`odh-th-torch-cuda-py312`, referenced as `DefaultTrainingHubRuntimeCUDA` in [`utils/utils_runtimes.go`](utils/utils_runtimes.go)) ships with `flash-attn==2.8.3.post1`, which requires compute capability >= 8.0. These tests will not work on pre-Ampere GPUs such as T4 or V100.
