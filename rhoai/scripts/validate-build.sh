#!/usr/bin/env bash
# Shared build-validation entry point. The same checks run locally and in
# .github/workflows/rhoai-pr-build-validation.yml, which calls this script one
# subcommand at a time; the contract logic itself lives in
# rhoai/scripts/manifest_contract.py. Keeping the orchestration here means it
# exists in exactly one place — do not re-implement a check in the workflow.
#
# Usage:
#   rhoai/scripts/validate-build.sh                  # all static checks
#   rhoai/scripts/validate-build.sh --build          # + both image builds and smokes
#   rhoai/scripts/validate-build.sh <command>        # one check (what CI calls)
#
# Commands:
#   modules                  go.sum + go mod verify for every Go module
#   fips                     strictfipsruntime in both Konflux Dockerfiles
#   paths                    manifest path contract (Dockerfile <-> main.go)
#   manifests                kustomize renders + dup-env + rbac-identity
#   build-smoke trainer      build trainer image + binary/flag-contract smoke
#   build-smoke operator     build operator image + binary/flag-contract smoke
#   all                      modules fips paths manifests
#
# Environment:
#   TRAINER_IMAGE, OPERATOR_IMAGE  tags for build-smoke (defaults below)
#   RENDER_DIR                     directory for rendered manifests; set by CI
#                                  so later workflow steps reuse them. Default:
#                                  a temp dir removed on exit.
#   GOTOOLCHAIN                    defaults to "local" so a go.mod requiring a
#                                  newer toolchain than the installed Go fails
#                                  here as it would in the Konflux builder
#                                  (ubi9/go-toolset:1.26). Set GOTOOLCHAIN=auto
#                                  to let Go download a newer toolchain.
#
# Not covered here (CI-only, in the workflow): kubeconform typo guard,
# ImageStream reference resolution against quay.io, the Kind integration.
set -euo pipefail

cd "$(dirname "$0")/../.."

TRAINER_IMAGE="${TRAINER_IMAGE:-trainer:pr-local}"
OPERATOR_IMAGE="${OPERATOR_IMAGE:-odh-trainer-operator:pr-local}"
GOTOOLCHAIN="${GOTOOLCHAIN:-local}"
export GOTOOLCHAIN

GO_MODS=(
  go.mod
  rhoai/operator/go.mod
  rhoai/tests/go.mod
)
KONFLUX_DOCKERFILES=(
  cmd/trainer-controller-manager/Dockerfile.odh
  rhoai/operator/Dockerfile
)

fail() {
  echo "❌ $*" >&2
  exit 1
}

require() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is required (see rhoai/docs/pr-build-validation.md)"
}

# --- Go modules ---------------------------------------------------------------

check_modules() {
  local gomod gosum
  for gomod in "${GO_MODS[@]}"; do
    [ -f "$gomod" ] || fail "$gomod not found"
    gosum="${gomod%%.mod}.sum"
    if grep -Eq '^[[:space:]]*require([[:space:](]|$)' "$gomod"; then
      [ -s "$gosum" ] || fail "$gomod declares dependencies but $gosum is missing or empty"
      (cd "$(dirname "$gomod")" && go mod verify) ||
        fail "go mod verify failed for $gomod (is your Go older than the builder's 1.26? see GOTOOLCHAIN in the header)"
      echo "✅ $gomod verified"
    else
      echo "✅ $gomod declares no dependencies"
    fi
  done
}

# --- FIPS build flags ---------------------------------------------------------

check_fips() {
  local dockerfile
  for dockerfile in "${KONFLUX_DOCKERFILES[@]}"; do
    [ -f "$dockerfile" ] || fail "$dockerfile not found"
    grep -q "strictfipsruntime" "$dockerfile" ||
      fail "$dockerfile builds without GOEXPERIMENT=strictfipsruntime (FIPS regression)"
    echo "✅ $dockerfile builds with strictfipsruntime"
  done
}

# --- Manifest rendering -------------------------------------------------------

# Renders one kustomize set into $RENDER_DIR/<name>.yaml. RENDER_DIR is either
# caller-provided (CI reuses the files) or a temp dir cleaned on exit.
render_one() {
  local kustomize_dir="$1" name="$2"
  require kustomize
  mkdir -p "$RENDER_DIR"
  kustomize build "$kustomize_dir" > "$RENDER_DIR/${name}.yaml"
  [ -s "$RENDER_DIR/${name}.yaml" ] || fail "kustomize rendered an empty ${name}.yaml"
}

init_render_dir() {
  if [ -n "${RENDER_DIR:-}" ]; then
    mkdir -p "$RENDER_DIR"
  else
    RENDER_DIR="$(mktemp -d)"
    trap 'rm -rf "$RENDER_DIR"' EXIT
  fi
}

check_manifests() {
  init_render_dir
  render_one rhoai/operator/config/default operator-default
  render_one manifests/rhoai operand-rhoai
  render_one rhoai/operator/manifests/runtimes runtimes
  render_one rhoai/operator/manifests/imagestreams imagestreams
  python3 rhoai/scripts/manifest_contract.py dup-env \
    "$RENDER_DIR/operator-default.yaml" "$RENDER_DIR/operand-rhoai.yaml"
  # Each set is applied as a unit in production, so each must self-resolve.
  python3 rhoai/scripts/manifest_contract.py rbac-identity "$RENDER_DIR/operator-default.yaml"
  python3 rhoai/scripts/manifest_contract.py rbac-identity "$RENDER_DIR/operand-rhoai.yaml"
  echo "✅ manifests rendered and validated in $RENDER_DIR"
}

# --- Image build + smoke ------------------------------------------------------

# Captures --help from an image, tolerating a non-zero exit (Go's flag package
# exits non-zero for -h in some setups) but failing closed on empty output.
# The output lands in RENDER_DIR, which is always set by the time this runs.
capture_help() {
  local image="$1" outfile="$2"
  require docker
  if ! docker run --rm "$image" --help > "$outfile" 2>&1; then
    echo "⚠️  $image --help exited non-zero (continuing if output is present)"
  fi
  [ -s "$outfile" ] || fail "$image --help produced no output"
}

# Fails when the rendered Deployment passes a flag the binary does not define
# (RHOAIENG-100779: the container crash-loops during flag parsing).
flag_contract() {
  local rendered="$1" deployment="$2" helpfile="$3" label="$4"
  local used known missing
  python3 rhoai/scripts/manifest_contract.py manager-flags "$rendered" \
    --deployment "$deployment" | sort -u > "${helpfile}.used"
  python3 rhoai/scripts/manifest_contract.py help-flags "$helpfile" | sort -u > "${helpfile}.known"
  missing="$(comm -23 "${helpfile}.used" "${helpfile}.known")"
  if [ -n "$missing" ]; then
    echo "❌ rendered $label passes flag(s) the binary does not define:"
    echo "$missing"
    exit 1
  fi
  echo "✅ $label flag contract holds ($(wc -l < "${helpfile}.used") flag(s) checked)"
}

# Both Konflux Dockerfiles pin USER 65532:65532; a regression to root ships
# an image that fails restricted-SCC admission on every cluster.
check_nonroot() {
  local image="$1" user
  user="$(docker inspect --format '{{.Config.User}}' "$image")"
  [ "$user" = "65532:65532" ] || fail "$image runs as '$user', expected 65532:65532"
}

build_smoke_trainer() {
  require docker
  docker build --tag "$TRAINER_IMAGE" --file cmd/trainer-controller-manager/Dockerfile.odh .
  init_render_dir
  render_one manifests/rhoai operand-rhoai
  capture_help "$TRAINER_IMAGE" "$RENDER_DIR/help-trainer.txt"
  flag_contract "$RENDER_DIR/operand-rhoai.yaml" kubeflow-trainer-controller-manager \
    "$RENDER_DIR/help-trainer.txt" "operand"
  check_nonroot "$TRAINER_IMAGE"
  echo "✅ trainer image: non-root user, binary starts, flag contract holds"
}

build_smoke_operator() {
  require docker
  docker build --tag "$OPERATOR_IMAGE" --file rhoai/operator/Dockerfile .
  init_render_dir
  # config/default includes cert_metrics_manager_patch.yaml, which adds
  # --metrics-cert-path at render time — comparing the raw manager.yaml
  # would miss exactly the RHOAIENG-100779 class.
  render_one rhoai/operator/config/default operator-default
  capture_help "$OPERATOR_IMAGE" "$RENDER_DIR/help-operator.txt"
  flag_contract "$RENDER_DIR/operator-default.yaml" trainer-operator-controller-manager \
    "$RENDER_DIR/help-operator.txt" "operator"
  # The operator renders operand manifests from these directories at runtime;
  # an image built without them reconciles nothing (RHOAIENG-99568 class).
  docker run --rm --entrypoint /bin/sh "$OPERATOR_IMAGE" -c '
    set -eu
    for d in /opt/manifests-template/base /opt/manifests-template/rhoai \
             /opt/runtimes-template /opt/imagestreams-template; do
      [ -d "$d" ] && [ -n "$(ls -A "$d")" ] || { echo "❌ missing or empty $d"; exit 1; }
    done
    [ -f /opt/manifests-template/component_metadata.yaml ] || {
      echo "❌ missing component_metadata.yaml"; exit 1; }
    echo "✅ staged manifests present"
  ' || fail "operator image is missing staged manifests"
  check_nonroot "$OPERATOR_IMAGE"
  echo "✅ operator image: non-root user, binary starts, flag contract holds, manifests staged"
}

# --- Dispatch -----------------------------------------------------------------

check_all() {
  check_modules
  check_fips
  python3 rhoai/scripts/manifest_contract.py paths
  check_manifests
}

command="${1:-all}"
[ "$command" = "--build" ] && command="all"
case "$command" in
  modules) check_modules ;;
  fips) check_fips ;;
  paths) python3 rhoai/scripts/manifest_contract.py paths ;;
  manifests) check_manifests ;;
  build-smoke)
    case "${2:-}" in
      trainer) build_smoke_trainer ;;
      operator) build_smoke_operator ;;
      *) fail "build-smoke requires 'trainer' or 'operator', got '${2:-<none>}'" ;;
    esac
    ;;
  all) check_all ;;
  *)
    echo "unknown command: $command" >&2
    echo "usage: $0 [modules|fips|paths|manifests|build-smoke trainer|build-smoke operator|all] [--build]" >&2
    exit 1
    ;;
esac

# --build (with no subcommand): everything, including both image builds
if [ "${1:-}" = "--build" ]; then
  build_smoke_trainer
  build_smoke_operator
fi

echo ""
echo "✅ build validation passed ($command${2:+ }${2:-})"
