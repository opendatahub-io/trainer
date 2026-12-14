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

## GPU Requirements

> **Note:** The TrainingHub SDK tests (`TestOsftTrainingHubMultiNodeMultiGPU`, `TestLoraTrainingHubMultiNodeMultiGPU`, `TestSftTrainingHubMultiNodeMultiGPU`) require **NVIDIA Ampere or newer GPUs** (e.g. A100, H100). The training runtime image (`odh-th-torch-cuda-py312`, referenced as `DefaultTrainingHubRuntimeCUDA` in [`utils/utils_runtimes.go`](utils/utils_runtimes.go)) ships with `flash-attn==2.8.3.post1`, which requires compute capability >= 8.0. These tests will not work on pre-Ampere GPUs such as T4 or V100.

## Notebook Fixture Unit Tests

From `rhoai/tests`, install pytest and run `make unit-test` to run the Go support
unit tests and notebook fixture regressions. Run only the notebook regressions
with `python3 -m pytest -q trainer/resources/`. These tests use mocked S3 and
Hugging Face clients and do not require a cluster or GPU.

### GRPO model preparation

GRPO uses Qwen3-4B. Set `AWS_STORAGE_BUCKET_GRPO_DIR` to the S3 prefix containing
that model; the downloader checks its architecture in `config.json`, preserves
nested assets, and supports gzip-compressed files. An explicit prefix with its
own matching model takes precedence over saved checkpoints beneath it. Otherwise,
multiple matching model directories require an explicit prefix to select one.
If S3 contains no matching model, the existing Hugging Face fallback downloads
`Qwen/Qwen3-4B`. This E2E test validates GRPO training; it does not require the
model to be present in S3.
