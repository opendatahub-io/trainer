# PR Build Validation

This repository builds two images from every PR via Konflux
(`.tekton/*pull-request.yaml`), and nothing else on this fork built them at
PR time before this workflow existed (`build-and-push-images.yaml` is gated to
`github.repository == 'kubeflow/trainer'` and builds the upstream Dockerfiles
anyway):

| Image | Dockerfile | Konflux component |
|---|---|---|
| `quay.io/opendatahub/trainer` | `cmd/trainer-controller-manager/Dockerfile.odh` | `trainer-ci` |
| `quay.io/opendatahub/odh-trainer-operator` | `rhoai/operator/Dockerfile` | `odh-trainer-operator-ci` |

Both PipelineRuns use path-context `.`, build for `linux/x86_64` (the shared
pipeline default), are **not** hermetic, and pass no build args — so there are
no build variants to matrix.

## What is validated

- **Static checks** — `go.sum` present and verified for all three Go modules
  (root, `rhoai/operator`, `rhoai/tests` — the e2e module Konflux ITS
  executes), `GOEXPERIMENT=strictfipsruntime` present in both Konflux
  Dockerfiles (a dropped flag ships a non-FIPS image that passes everything
  else), and the manifest path contract (see below).
- **Manifest validation** — all four kustomize sets rendered
  (`rhoai/operator/config/default`, `manifests/rhoai`,
  `rhoai/operator/manifests/{runtimes,imagestreams}`), kubeconform with a
  typo guard that fails when a Kubernetes built-in is skipped for a missing
  schema, duplicate-env-var detection, RBAC identity resolution per render
  set, and ImageStream tag references resolved against quay.io.
- **Image builds** — both Dockerfiles built exactly as the PipelineRuns build
  them, then smoke-tested: the binary must print `--help`, the flags the
  rendered Deployment passes must all be defined by the binary (the
  `--metrics-cert-path` class of failure), both images must run as
  `65532:65532` (non-root), and the operator image must contain the staged
  manifest templates under `/opt/`.
- **Operator integration (Kind)** — both PR images loaded into a Kind cluster,
  the operator deployed via `make deploy` with `RELATED_IMAGE_ODH_TRAINER_IMAGE`
  pointing at the PR trainer image, and a `Trainer` CR applied. The job
  installs the Prometheus operator bundle and minimal ImageStream/JobSet CRD
  stubs (mirroring `test/e2e`). The checks assert the operator reconciles
  (operand Deployment appears), the rendered operand image equals the PR
  trainer tag, the operand container starts, and the operator has 0 restarts.
  Provisioning depth (CR `Ready`, TrainJob workflows) is deliberately not
  asserted — the `rhoai-operator-e2e` workflow covers it with the full Ginkgo
  suite; this phase asserts only the image wiring that suite cannot see.

## The manifest path contract

Three files must agree or the operator ships an image that reconciles nothing:

| File | Statement |
|---|---|
| `rhoai/operator/Dockerfile` | `COPY manifests/base/ /opt/manifests-template/base/` (etc.) |
| `rhoai/operator/cmd/main.go` | `const manifestsPath = "/opt/manifests-template"` (etc.) |
| `rhoai/operator/manifests/{runtimes,imagestreams}` | rendered from `/opt/runtimes-template`, `/opt/imagestreams-template` |

`rhoai/scripts/manifest_contract.py paths` checks the Dockerfile↔binary half;
`make deploy` in the integration job checks the rest end to end.

## Setup

Make **Build Validation Summary** (the `summary` job) the only required status
check:

```
Repository settings → Branches → Require status checks to pass
✅ Build Validation Summary
```

Do not require the individual jobs: they are skipped when out of scope or when
a dependency fails, and GitHub counts a skipped job as passing. The summary
job accounts for every job with dependency-aware expectations, so a job that
skipped for no reason fails the summary.

## Local testing

```bash
rhoai/scripts/validate-build.sh            # static + manifest checks (<1 min)
rhoai/scripts/validate-build.sh --build    # + both docker builds and smoke tests
```

Individual checks (what CI calls, one subcommand per workflow step):

```bash
rhoai/scripts/validate-build.sh modules                 # go.sum + go mod verify (all modules)
rhoai/scripts/validate-build.sh fips                    # strictfipsruntime in both Dockerfiles
rhoai/scripts/validate-build.sh paths                   # manifest path contract
rhoai/scripts/validate-build.sh manifests               # renders + dup-env + rbac-identity
rhoai/scripts/validate-build.sh build-smoke trainer     # trainer image build + flag contract
rhoai/scripts/validate-build.sh build-smoke operator    # operator image build + flag contract
```

The workflow calls these same subcommands, so a check fixed locally is the
same code CI runs — do not re-implement a check in the workflow. CI-only
checks with no local equivalent: the kubeconform typo guard, ImageStream
reference resolution against quay.io, and the Kind integration.

Requires Go 1.26 (the `ubi9/go-toolset:1.26` builder version; the script
sets `GOTOOLCHAIN=local` so an older installed Go fails loudly — override
with `GOTOOLCHAIN=auto` if you must), kustomize v5.8+, and Docker for the
build smokes. `TRAINER_IMAGE`/`OPERATOR_IMAGE` name the tags the smokes
build and test.

## Troubleshooting

### Manifest path contract fails

`main.go` declares a `/opt/...` path constant the Dockerfile never stages (or
vice versa). Align `rhoai/operator/Dockerfile` `COPY` destinations with the
constants in `rhoai/operator/cmd/main.go`.

### Flag contract fails

The rendered Deployment passes a flag the binary does not define; the
container will crash-loop during flag parsing. Either add the flag to the
binary or remove it from the overlay/patch that passes it.

### ImageStream reference check fails

An ImageStream tag points at a `repo:tag` that does not exist in quay.io —
the import fails with `NotFound` on every cluster. Publish the image or fix
the reference.

### Operator integration fails

The job prints operator logs, pod state, and events inline in the failing
step. Common causes: the operator image crash-loops (check `--help` output
from the build job), the rendered operand image is not the PR tag (check
`RELATED_IMAGE_ODH_TRAINER_IMAGE` handling), or the operand Deployment never
appears (look for reconcile errors in the operator logs, such as a missing
CRD).

## Not covered

- `DataScienceCluster`-level reconciliation — the platform operator
  (`opendatahub-operator`) owns that path; see the PR description for the
  follow-up.
- Functional e2e (TrainJob workflows, the FMS suites in `rhoai/tests`) —
  covered by the Konflux ITS lane (`trainer-ci-its-manual`), not duplicated
  here; this workflow only checks that module's lockfile integrity.
- Konflux-side scanning and policy (clair, SAST, cert-preflight, RPM
  signatures, SBOM), admission, signing, and the `linux/x86_64`-only build
  platform (warned, not failed).
- Runtime images (`cmd/runtimes/*`, `cmd/initializers/*`) — Konflux does not
  build them from this repository's PR PipelineRuns.

## Maintenance

This workflow was generated by the
[component-build-release-check](https://github.com/red-hat-data-services/rhoai-guardrail-skills/tree/main/.agents/skills/component-build-release-check)
skill ([RHAI-138581](https://redhat.atlassian.net/browse/RHAI-138581)); its
README and LEARNINGS explain the procedure and the reasoning behind each
check. When adding or refactoring checks, re-run the skill or follow its
rules:

- derive the image set from `.tekton/*pull-request.yaml`, never from the
  Dockerfiles you happen to find;
- fault-inject every new check and record the failing output — a check that
  has never been seen to fail is untested;
- keep the coverage tables (what this catches / what it cannot) in the PR
  description accurate, including the boundary to the Konflux build and ITS
  lanes;
- do not modify upstream-owned files (root `AGENTS.md`/`CLAUDE.md`, `docs/`,
  `hack/`, unprefixed `.github/workflows/*` — `api-contract.yml` excepted,
  it is fork-owned): this repository syncs from upstream via
  `rhoai-merge-upstream`, and every touched upstream file is a recurring
  merge-conflict surface. Keep fork-owned content under `rhoai/`, `.rhoai/`,
  or a `rhoai-` prefixed workflow name.
