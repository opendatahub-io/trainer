#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

set -o allexport
# shellcheck disable=SC1091
source "${script_dir}/test.env"
set +o allexport

exec gotestsum "$@"
