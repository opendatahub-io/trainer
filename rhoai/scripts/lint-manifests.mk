# Manifest lint profile registry for kube-linter (RHAI deployment profiles).
#
# Included by Makefile.rhai (GNU Make), which layers on the upstream
# Makefile and is invoked as `make -f Makefile.rhai <target>`.
#
# One explicit target per deployment context calls the generic engine
# (rhoai/scripts/lint-manifests.sh), which lints exactly one profile per
# invocation and never changes when profiles change. Targets are
# enumerated — not a pattern rule — so a mistyped profile name fails
# with "No rule to make target" instead of linting nothing.
#
# The aggregate target is lint-manifests-rhoai, not lint-manifests: the
# upstream Makefile's lint-manifests target lints the upstream manifests
# and Helm chart with .kube-linter.yaml and stays as-is.
#
# Failure policy: findings fail on every profile (default). For a
# reviewed, confirmed-necessary finding class, the narrowest exclusion
# path is a per-profile KUBE_LINTER_EXCLUDE assignment in the recipe —
# the named checks are skipped for that profile only, the rationale and
# re-arm path (delete the assignment) sit next to it, and every other
# check keeps gating. Never widen an exclusion without manifest evidence
# for each excluded check.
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
# CI — see rhoai/scripts/lint-manifests.sh).

KUSTOMIZE_MODULE := sigs.k8s.io/kustomize/kustomize/v5@v5.6.0

LINT_PROFILES := module-operator operand-trainer operand-runtimes operand-imagestreams

.PHONY: lint-manifests-rhoai print-lint-profiles $(addprefix lint-manifests/,$(LINT_PROFILES))

# Module operator itself: trainer-operator Deployment, CRD, RBAC, and
# metrics Service/NetworkPolicy (namespace trainer-operator-system,
# namePrefix trainer-operator-).
#
# Excluded checks (KUBE_LINTER_EXCLUDE, per-profile, narrowest scope):
# access-to-create-pods and access-to-secrets fire on the manager
# ClusterRoleBinding as reviewed, confirmed-necessary permissions — the
# module operator directly applies the operand Deployment, the
# webhook-cert Secret, and the operand ClusterRoles, so its role
# legitimately encompasses the operand's permissions. The exclusion
# silences these two checks for this profile only; dangerous RBAC
# classes stay gated (cluster-admin-role-binding, wildcard-in-rules,
# no-system-group-binding, sa-subject-*). Any other finding fails.
# Re-arm: delete the KUBE_LINTER_EXCLUDE assignment below.
lint-manifests/module-operator:
	KUBE_LINTER_EXCLUDE='access-to-secrets,access-to-create-pods' \
	bash ./rhoai/scripts/lint-manifests.sh module-operator rhoai/operator/config/default/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm rhoai/operator/config/default

# Operand deployed by the module operator (defaultOverlay "rhoai"):
# trainer controller CRDs, manager, RBAC, webhook, network policies
# (namespace opendatahub). Entry file is the kustomization the module
# operator renders (rhoai/operator/internal/controller/trainer_controller.go).
#
# Excluded checks (KUBE_LINTER_EXCLUDE, per-profile, narrowest scope):
# access-to-create-pods and access-to-secrets fire on the manager
# ClusterRoleBinding as reviewed, confirmed-necessary permissions —
# declared by kubebuilder markers: pkg/controller/optimizationjob_controller.go
# creates Deployments; pkg/runtime/framework/plugins/mpi/mpi.go manages
# secrets. unset-cpu-requirements and unset-memory-requirements fire on
# the manager container, which carries no resources stanza — a known
# gap whose fix is deliberately NOT part of the onboarding and is
# tracked in RHAI-151962. All exclusions silence their checks for this
# profile only; dangerous RBAC classes stay gated
# (cluster-admin-role-binding, wildcard-in-rules, no-system-group-binding,
# sa-subject-*). Any other finding fails.
# Re-arm: delete a finding's name from the KUBE_LINTER_EXCLUDE
# assignment below when its fix lands (RHAI-151962 for the resource
# checks).
lint-manifests/operand-trainer:
	KUBE_LINTER_EXCLUDE='access-to-secrets,access-to-create-pods,unset-cpu-requirements,unset-memory-requirements' \
	bash ./rhoai/scripts/lint-manifests.sh operand-trainer manifests/rhoai/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm manifests/rhoai

# Operand ClusterTrainingRuntimes deployed by the module operator.
lint-manifests/operand-runtimes:
	bash ./rhoai/scripts/lint-manifests.sh operand-runtimes rhoai/operator/manifests/runtimes/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm rhoai/operator/manifests/runtimes

# Operand ImageStreams, deployed by the module operator on OpenShift only.
lint-manifests/operand-imagestreams:
	bash ./rhoai/scripts/lint-manifests.sh operand-imagestreams rhoai/operator/manifests/imagestreams/kustomization.yaml \
	  $(KUSTOMIZE_MODULE) build --enable-helm rhoai/operator/manifests/imagestreams

lint-manifests-rhoai: ## Lint every RHAI manifest profile (all run; fails afterwards)
	@failed=0; for profile in $(LINT_PROFILES); do \
	  $(MAKE) -f Makefile.rhai --no-print-directory lint-manifests/$$profile || failed=1; done; exit $$failed

# CI discovers its matrix from this target: the workflow converts the
# output to a JSON matrix object. The contract — one plain profile per
# line, nothing else — is load-bearing.
print-lint-profiles: ## Print the lint profile list, one per line
	@printf '%s\n' $(LINT_PROFILES)
