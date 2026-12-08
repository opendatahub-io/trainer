---
paths:
- '**'
---

# General test conventions

## Namespace isolation

Every test must use its own namespace via `test.NewTestNamespace()`. Never use fixed namespace names — they cause interference between parallel tests.

Exception: two-phase upgrade tests (`Pre-Upgrade` / `Post-Upgrade`) must preserve their resources between test runs. They use a fixed namespace and defer cleanup until the post-upgrade phase completes.

## Resource naming

All Kubernetes resources must use `GenerateName` instead of `Name`:
```go
ObjectMeta: metav1.ObjectMeta{GenerateName: "test-trainjob-"}
```

Exception: resources retrieved by a known name across the upgrade phases (e.g., upgrade TrainJobs and baseline ConfigMaps) keep stable fixed names.

## Cleanup

Namespace-scoped resources are cleaned up automatically. Cluster-scoped resources (`ClusterRole`, `ClusterRoleBinding`) need explicit cleanup via `t.T().Cleanup(...)` if the creating helper doesn't already register one.

## Import boundaries

Test suites (`rhoai/tests/trainer/`, `rhoai/tests/fms/`) must not import from each other. Shared code belongs in `rhoai/tests/common/support/`.
