---
paths:
- trainer/**
---

# Trainer test suite conventions

## Mandatory tag declaration

Every test function must call `Tags(t, ...)` as its **first statement** — before `With(t)`. This ensures tests are skipped early when `TEST_TIER` is set.

Available tags: `Smoke`, `Tier1`–`Tier3`, `Gpu(accelerator)`, `MultiGpu(accelerator, n)`, `MultiNode(n)`, `MultiNodeGpu(n, accelerator)`, `MultiNodeMultiGpu(n, accelerator, gpus)`. The tiers `KFTO-CUDA` / `KFTO-ROCm` run GPU tests on NVIDIA / AMD clusters, and `Pre-Upgrade` / `Post-Upgrade` are mandatory tiers for the two-phase upgrade tests.

## Test structure

```go
func TestMyFeature(t *testing.T) {
    Tags(t, Tier1)
    test := With(t)
    namespace := test.NewTestNamespace().Name
    // create resources with GenerateName
    // assert with test.Eventually(...)
}
```

## Helpers

- TrainJob creation/status: `rhoai/tests/common/support/trainjob.go`
- Trainer-specific utilities: `rhoai/tests/trainer/utils/`
- Shared infrastructure (clients, Kueue, RBAC, etc.): `rhoai/tests/common/support/`

## Import boundaries

Only import from:
- `rhoai/tests/common/` and `rhoai/tests/common/support/` (shared infrastructure)
- `rhoai/tests/trainer/utils/` (trainer-specific utilities)

Never import from the `rhoai/tests/fms/` suite or from the controller / `rhoai/operator` modules. If you need shared functionality, add it to `rhoai/tests/common/support/`.
