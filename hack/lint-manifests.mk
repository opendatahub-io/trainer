# Manifest lint profile registry for kube-linter (RHAI deployment profiles).
#
# Include from the root Makefile (GNU Make):
#
#     include hack/lint-manifests.mk
#
# One explicit target per deployment context calls the generic engine
# (hack/lint-manifests.sh), which lints exactly one profile per
# invocation and never changes when profiles change. Targets are
# enumerated — not a pattern rule — so a mistyped profile name fails
# with "No rule to make target" instead of linting nothing.
#
# The aggregate target is lint-manifests-rhoai, not lint-manifests: the
# root Makefile's lint-manifests target lints the upstream manifests and
# Helm chart with .kube-linter.yaml and stays as-is.
#
# Per-profile failure level: findings fail by default. To make one
# profile advisory (findings warn; operational errors still fail), set a
# target-specific variable next to its target — the same override governs
# local and CI runs — with the rationale and re-arm path (delete the
# override line; tracking issue) in a comment. The export is required:
# without it the override only reaches the recipe when the variable
# already came from make's environment, so a plain local run would
# silently stay strict.
#
# Profile names are lowercase alphanumeric segments with hyphens or
# underscores, optionally slash-separated (overlays/prod): CI validates
# this shape before using a profile name, so a name outside it fails
# the workflow instead of linting.
#
# Rendering: the pinned standalone Kustomize at the repository's own pin
# (v5.6.0, rhoai/operator/Makefile). --enable-helm is passed on every
# render; none of these roots currently declares helmCharts, so no Helm
# executable is needed (a root that adds one needs a pinned Helm step in
# CI — see hack/lint-manifests.sh).

KUSTOMIZE_MODULE := sigs.k8s.io/kustomize/kustomize/v5@v5.6.0

LINT_PROFILES := module-operator operand-trainer operand-runtimes operand-imagestreams

.PHONY: lint-manifests-rhoai print-lint-profiles $(addprefix lint-manifests/,$(LINT_PROFILES))

# Module operator itself: trainer-operator Deployment, CRD, RBAC, and
# metrics Service/NetworkPolicy (namespace trainer-operator-system,
# namePrefix trainer-operator-).
#
# Advisory: access-to-create-pods and access-to-secrets fire on the
# manager ClusterRoleBinding — reviewed, confirmed-necessary permissions
# (the module operator directly applies the operand Deployment, the
# webhook-cert Secret, and the operand ClusterRoles; preferred RBAC
# pattern: its role encompasses the operand's permissions). Findings
# stay visible in Code Scanning; future widening of the grant still
# alerts. Operational errors still fail.
# Re-arm: delete the override line (and resolve the findings).
lint-manifests/module-operator: export KUBE_LINTER_FAIL_ON_FINDINGS = false
lint-manifests/module-operator:
	bash ./hack/lint-manifests.sh module-operator rhoai/operator/config/default/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm rhoai/operator/config/default

# Operand deployed by the module operator (defaultOverlay "rhoai"):
# trainer controller CRDs, manager, RBAC, webhook, network policies
# (namespace opendatahub). Entry file is the kustomization the module
# operator renders (rhoai/operator/internal/controller/trainer_controller.go).
#
# Advisory: access-to-create-pods and access-to-secrets fire on the
# manager ClusterRoleBinding — reviewed, confirmed-necessary permissions
# (kubebuilder markers: pkg/controller/optimizationjob_controller.go
# creates Deployments; pkg/runtime/framework/plugins/mpi/mpi.go manages
# secrets). Findings stay visible in Code Scanning; future widening of
# the grant still alerts. Operational errors still fail.
# Re-arm: delete the override line (and resolve the findings).
lint-manifests/operand-trainer: export KUBE_LINTER_FAIL_ON_FINDINGS = false
lint-manifests/operand-trainer:
	bash ./hack/lint-manifests.sh operand-trainer manifests/rhoai/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm manifests/rhoai

# Operand ClusterTrainingRuntimes deployed by the module operator.
lint-manifests/operand-runtimes:
	bash ./hack/lint-manifests.sh operand-runtimes rhoai/operator/manifests/runtimes/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm rhoai/operator/manifests/runtimes

# Operand ImageStreams, deployed by the module operator on OpenShift only.
lint-manifests/operand-imagestreams:
	bash ./hack/lint-manifests.sh operand-imagestreams rhoai/operator/manifests/imagestreams/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm rhoai/operator/manifests/imagestreams

lint-manifests-rhoai: ## Lint every RHAI manifest profile (all run; fails afterwards)
	@failed=0; for profile in $(LINT_PROFILES); do \
	  $(MAKE) --no-print-directory lint-manifests/$$profile || failed=1; done; exit $$failed

# CI discovers its matrix from this target: the workflow converts the
# output to a JSON matrix object. The contract — one plain profile per
# line, nothing else — is load-bearing.
print-lint-profiles: ## Print the lint profile list, one per line
	@printf '%s\n' $(LINT_PROFILES)
