package sdk_tests

import (
	"os"
	"strings"

	corev1 "k8s.io/api/core/v1"
)

// BuildKubeflowInstallEnv builds the environment used by install_kubeflow.py.
//
// Why this exists:
//   - SDK tests start from host-side go test processes, but kubeflow installation
//     happens inside notebook containers.
//   - Host environment variables are not automatically available in the notebook
//     process, so we explicitly pass the selected install vars to the container.
//
// Selection precedence:
// 1. KUBEFLOW_GIT_URL: install from git (sets KUBEFLOW_INSTALL_FROM_GIT=true)
// 2. KUBEFLOW_REQUIRED_VERSION (env): install that version from index/default index
// 3. Neither set: default KUBEFLOW_REQUIRED_VERSION to defaultKubeflowVersion.
//    install_kubeflow.py installs it only when kubeflow is not already importable
//    in the notebook image (install-if-missing), so images that ship the SDK baked
//    in are used as-is and never downgraded.
//
// Index behavior:
//   - If KUBEFLOW_PYPI_INDEX_URL is set, we pass it
//     for install_kubeflow.py to use as the package index.

// defaultKubeflowVersion is a WORKAROUND for bug RHAI-153717: the
// "Jupyter | CPU | Python 3.12" workbench image shipped with RHOAI 3.7.0-ea.1
// is missing the kubeflow package, so SDK tests pip-install it into the
// notebook at test start. The bug is expected to be fixed in the 3.7 GA
// workbench image, which ships the SDK baked in; the install-if-missing
// check in install_kubeflow.py then becomes a no-op and this workaround can
// be removed. The version matches the one bundled in the universal runtime
// images and the newest wheel on the Red Hat PyPI index; bump it alongside
// the RHOAI release it is paired with.
const defaultKubeflowVersion = "0.5.0+rhaiv.1"

func BuildKubeflowInstallEnv() []corev1.EnvVar {
	gitURL := strings.TrimSpace(os.Getenv("KUBEFLOW_GIT_URL"))
	version := strings.TrimSpace(os.Getenv("KUBEFLOW_REQUIRED_VERSION"))
	indexURL := strings.TrimSpace(os.Getenv("KUBEFLOW_PYPI_INDEX_URL"))

	var env []corev1.EnvVar
	if gitURL != "" {
		env = append(env,
			corev1.EnvVar{Name: "KUBEFLOW_INSTALL_FROM_GIT", Value: "true"},
			corev1.EnvVar{Name: "KUBEFLOW_GIT_URL", Value: gitURL},
		)
	} else {
		if version == "" {
			// Fallback for notebook images without the SDK baked in.
			// Bump alongside the RHOAI release it is paired with.
			version = defaultKubeflowVersion
		}
		env = append(env, corev1.EnvVar{Name: "KUBEFLOW_REQUIRED_VERSION", Value: version})
	}

	if indexURL != "" {
		env = append(env, corev1.EnvVar{Name: "KUBEFLOW_PYPI_INDEX_URL", Value: indexURL})
	}
	return env
}

func ShellQuote(value string) string {
	return "'" + strings.ReplaceAll(value, "'", "'\\''") + "'"
}

func buildKubeflowInstallEnv() []corev1.EnvVar { return BuildKubeflowInstallEnv() }

func shellQuote(value string) string { return ShellQuote(value) }
