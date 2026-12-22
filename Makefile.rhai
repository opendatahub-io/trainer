# RHOAI-specific installation targets.
#
# This file is intentionally separate from the upstream Makefile. Use it with:
#
#   make -f Makefile.rhai deploy-trainer-operator

include Makefile

# Make's SHELL variable accepts only the executable path. Override the upstream
# value here so the RHAI recipes can use Bash options reliably.
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -ec
.ONESHELL:

# RHAI manifest lint profiles (module operator and its deployed operand
# roots), linted by the shared engine in rhoai/scripts/lint-manifests.sh. Targets:
#   make -f Makefile.rhai lint-manifests-rhoai        (all profiles)
#   make -f Makefile.rhai lint-manifests/<profile>    (one profile)
# The upstream Makefile's lint-manifests target stays the upstream
# manifests/chart lane and is not touched by this include.
include rhoai/scripts/lint-manifests.mk

# Kubernetes CLI tool (kubectl or oc).
KUBECTL ?= $(shell command -v oc 2>/dev/null || command -v kubectl 2>/dev/null)
RHAI_TEST_MANIFESTS_DIR ?= $(PROJECT_DIR)/odh_utils/tests/manifests
APPLICATIONS_NAMESPACE ?= opendatahub
NFS_PROVISIONER_OPERATOR_MANIFEST ?= $(RHAI_TEST_MANIFESTS_DIR)/nfs-provisioner-operator.yaml
NFS_PROVISIONER_MANIFEST ?= $(RHAI_TEST_MANIFESTS_DIR)/nfs-provisioner.yaml
TRAINER_OPERATOR_SOURCE_DIR ?= $(PROJECT_DIR)/rhoai/operator
# PR-built images resolved by the integration test pipeline, as a JSON array of
# image references.
TEST_IMAGES ?=
# Images of the Lake (current stable) version an upgrade test starts from, as
# a JSON array of image references consumed by deploy-trainer-operator (see
# TEST_IMAGES).
LAKE_TEST_IMAGES ?= ["quay.io/opendatahub/odh-trainer-operator:odh-stable","quay.io/opendatahub/trainer:odh-stable"]
# Image repository -> environment variable consumed by the operator. Only the
# repositories present in TEST_IMAGES are applied, so a component that was not
# rebuilt for the pull request simply keeps the operator default.
TEST_IMAGE_ENVS_FILE ?= $(PROJECT_DIR)/odh_utils/tests/test-images.env
ARTIFACT_DIR ?= $(PROJECT_DIR)/artifacts
UPSTREAM_JUNIT_REPORT ?= upstream-trainer-junit.xml
TRAINER_E2E_DIR ?= $(PROJECT_DIR)/rhoai/tests
TRAINER_E2E_SMOKE_TEST_LOG ?= $(ARTIFACT_DIR)/trainer-e2e-smoke.log
TRAINER_E2E_SMOKE_JUNIT_FILE ?= $(ARTIFACT_DIR)/trainer-e2e-smoke.xml
TRAINER_E2E_TIER1_TEST_LOG ?= $(ARTIFACT_DIR)/trainer-e2e-tier1.log
TRAINER_E2E_TIER1_JUNIT_FILE ?= $(ARTIFACT_DIR)/trainer-e2e-tier1.xml
TRAINER_E2E_TIER2_TEST_LOG ?= $(ARTIFACT_DIR)/trainer-e2e-tier2.log
TRAINER_E2E_TIER2_JUNIT_FILE ?= $(ARTIFACT_DIR)/trainer-e2e-tier2.xml
TRAINER_E2E_TIER3_TEST_LOG ?= $(ARTIFACT_DIR)/trainer-e2e-tier3.log
TRAINER_E2E_TIER3_JUNIT_FILE ?= $(ARTIFACT_DIR)/trainer-e2e-tier3.xml
TRAINER_E2E_UPGRADE_PRE_TEST_LOG ?= $(ARTIFACT_DIR)/trainer-e2e-upgrade-pre.log
TRAINER_E2E_UPGRADE_PRE_JUNIT_FILE ?= $(ARTIFACT_DIR)/trainer-e2e-upgrade-pre.xml
TRAINER_E2E_UPGRADE_POST_TEST_LOG ?= $(ARTIFACT_DIR)/trainer-e2e-upgrade-post.log
TRAINER_E2E_UPGRADE_POST_JUNIT_FILE ?= $(ARTIFACT_DIR)/trainer-e2e-upgrade-post.xml
RUN_UPSTREAM_E2E ?= true
RUN_TRAINER_E2E_SMOKE ?= true
RUN_TRAINER_E2E_TIER1 ?= true
RUN_TRAINER_E2E_TIER2 ?= true
RUN_TRAINER_E2E_TIER3 ?= true
S4_NAMESPACE ?= s4
S4_RELEASE ?= s4
S4_SOURCE_DIR ?= $(PROJECT_DIR)/.test-data/s4
S4_SOURCE_URL ?= https://github.com/rh-aiservices-bu/s4
S4_SOURCE_REF ?= v0.4.0
# The chart defaults to the mutable "latest" tag (pullPolicy Always), which
# tracks the s4 repository main branch; pin the image to the release the
# chart is taken from instead.
S4_IMAGE_TAG ?= $(patsubst v%,%,$(S4_SOURCE_REF))
S4_S3_BUCKET ?= training-kubeflow-e2e
JUNIT_REPORT ?= $(ARTIFACT_DIR)/junit.xml
GOTESTSUM ?= gotestsum
E2E_TEST_IMAGE_VERSION ?= latest
E2E_TEST_IMAGE ?= quay.io/opendatahub/trainer-tests:${E2E_TEST_IMAGE_VERSION}

.PHONY: build-test-image
build-test-image:
	podman build -f rhoai/tests/image/Dockerfile -t ${E2E_TEST_IMAGE} .

.PHONY: push-test-image
push-test-image:
	podman push ${E2E_TEST_IMAGE}

.PHONY: check-kubectl
check-kubectl:
	@if [[ -z "$(KUBECTL)" ]]; then
		echo "Error: Neither 'oc' nor 'kubectl' found in PATH"
		exit 1
	fi

.PHONY: install-cert-manager
install-cert-manager: check-kubectl ## Install the OpenShift cert-manager operator.
	@echo "Installing cert-manager operator..."
	$(KUBECTL) apply -f $(RHAI_TEST_MANIFESTS_DIR)/cert-manager-operator.yaml
	echo "Waiting for cert-manager CSV to be created by OLM..."
	for i in $$(seq 1 60); do
		CSV=$$($(KUBECTL) get csv -n cert-manager-operator \
			-l operators.coreos.com/openshift-cert-manager-operator.cert-manager-operator \
			-o name 2>/dev/null | head -1)
		if [[ -n "$$CSV" ]]; then
			echo "CSV found: $$CSV"
			break
		fi
		echo "  attempt $$i/60, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=jsonpath='{.status.phase}'=Succeeded csv \
		-n cert-manager-operator \
		-l operators.coreos.com/openshift-cert-manager-operator.cert-manager-operator \
		--timeout=300s
	echo "Waiting for cert-manager deployment to be created by the operator..."
	for i in $$(seq 1 30); do
		if $(KUBECTL) get deployment cert-manager -n cert-manager >/dev/null 2>&1; then
			break
		fi
		echo "  attempt $$i/30, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=condition=available deployment/cert-manager \
		-n cert-manager --timeout=300s

.PHONY: install-jobset-operator
install-jobset-operator: install-cert-manager ## Install and enable the OpenShift JobSet operator.
	@echo "Installing JobSet operator..."
	$(KUBECTL) apply -f $(RHAI_TEST_MANIFESTS_DIR)/jobset-operator.yaml
	echo "Waiting for JobSet CSV to be created by OLM..."
	for i in $$(seq 1 60); do
		CSV=$$($(KUBECTL) get csv -n openshift-jobset-operator \
			-l operators.coreos.com/job-set.openshift-jobset-operator \
			-o name 2>/dev/null | head -1)
		if [[ -n "$$CSV" ]]; then
			echo "CSV found: $$CSV"
			break
		fi
		echo "  attempt $$i/60, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=jsonpath='{.status.phase}'=Succeeded csv \
		-n openshift-jobset-operator \
		-l operators.coreos.com/job-set.openshift-jobset-operator \
		--timeout=300s
	$(KUBECTL) apply -f $(RHAI_TEST_MANIFESTS_DIR)/jobset-operator-cluster.yaml
	echo "Waiting for jobsets CRD to be created by the operator..."
	for i in $$(seq 1 30); do
		if $(KUBECTL) get crd jobsets.jobset.x-k8s.io >/dev/null 2>&1; then
			break
		fi
		echo "  attempt $$i/30, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=condition=established crd/jobsets.jobset.x-k8s.io --timeout=300s
	$(KUBECTL) wait --for=condition=Available jobsetoperator/cluster --timeout=300s

.PHONY: install-rhbok
install-rhbok: install-cert-manager ## Install and enable Red Hat build of Kueue.
	@echo "Installing Red Hat build of Kueue operator..."
	$(KUBECTL) apply -f $(RHAI_TEST_MANIFESTS_DIR)/rhbok-operator.yaml
	echo "Waiting for Red Hat build of Kueue CSV to be created by OLM..."
	for i in $$(seq 1 60); do
		CSV=$$($(KUBECTL) get csv -n openshift-kueue-operator \
			-l operators.coreos.com/kueue-operator.openshift-kueue-operator \
			-o name 2>/dev/null | head -1)
		if [[ -n "$$CSV" ]]; then
			echo "CSV found: $$CSV"
			break
		fi
		echo "  attempt $$i/60, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=jsonpath='{.status.phase}'=Succeeded csv \
		-n openshift-kueue-operator \
		-l operators.coreos.com/kueue-operator.openshift-kueue-operator \
		--timeout=300s
	echo "Waiting for the RHBoK CRD to be created by the operator..."
	for i in $$(seq 1 30); do
		if $(KUBECTL) get crd kueues.kueue.openshift.io >/dev/null 2>&1; then
			break
		fi
		echo "  attempt $$i/30, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=condition=established crd/kueues.kueue.openshift.io --timeout=300s
	$(KUBECTL) apply -f $(RHAI_TEST_MANIFESTS_DIR)/rhbok.yaml
	$(KUBECTL) wait --for=condition=Available kueue/cluster --timeout=300s
	$(KUBECTL) wait --for=condition=available deployment/kueue-controller-manager \
		-n openshift-kueue-operator --timeout=300s
	echo "Red Hat build of Kueue deployed successfully!"

.PHONY: install-nfs-provisioner
install-nfs-provisioner: check-kubectl ## Install the NFS provisioner and RWX StorageClass.
	@echo "Installing NFS provisioner operator..."
	$(KUBECTL) apply -f $(NFS_PROVISIONER_OPERATOR_MANIFEST)
	echo "Waiting for NFS provisioner operator CSV to be created by OLM..."
	for i in $$(seq 1 60); do
		CSV=$$($(KUBECTL) get csv -n openshift-operators \
			-l operators.coreos.com/nfs-provisioner-operator.openshift-operators \
			-o name 2>/dev/null | head -1)
		if [[ -n "$$CSV" ]]; then
			echo "CSV found: $$CSV"
			break
		fi
		echo "  attempt $$i/60, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=jsonpath='{.status.phase}'=Succeeded csv \
		-n openshift-operators \
		-l operators.coreos.com/nfs-provisioner-operator.openshift-operators \
		--timeout=300s
	echo "Waiting for the NFS provisioner CRD to be created..."
	for i in $$(seq 1 30); do
		if $(KUBECTL) get crd nfsprovisioners.cache.jhouse.com >/dev/null 2>&1; then
			break
		fi
		echo "  attempt $$i/30, retrying in 10s..."
		sleep 10
	done
	$(KUBECTL) wait --for=condition=established crd/nfsprovisioners.cache.jhouse.com --timeout=300s
	nfs_backing_storage_class=$$($(KUBECTL) get storageclass \
		-o jsonpath='{range .items[?(@.metadata.annotations.storageclass\.kubernetes\.io/is-default-class=="true")]}{.metadata.name}{"\n"}{end}' \
		| head -1)
	if [[ -z "$$nfs_backing_storage_class" ]]; then
		echo "Error: No default StorageClass found for the NFS server backing PVC"
		exit 1
	fi
	echo "Using StorageClass '$$nfs_backing_storage_class' for the NFS server backing PVC"
	nfs_manifest=$$(mktemp)
	trap 'rm -f "$$nfs_manifest"' EXIT
	$(SED) "s|__NFS_BACKING_STORAGE_CLASS__|$$nfs_backing_storage_class|" \
		"$(NFS_PROVISIONER_MANIFEST)" > "$$nfs_manifest"
	echo "Applying NFS provisioner configuration..."
	$(KUBECTL) apply -f "$$nfs_manifest"
	$(KUBECTL) wait --for=jsonpath='{.status.phase}'=Ready \
		nfsprovisioner/nfs-provisioner -n openshift-operators --timeout=300s
	$(KUBECTL) wait --for=condition=available deployment/nfs-provisioner \
		-n openshift-operators --timeout=300s
	# The community operator creates the NFS StorageClass without mountOptions
	# on some OLM versions. Explicitly select NFSv4.1 for worker-node mounts.
	$(KUBECTL) patch storageclass/nfs --type=merge \
		-p '{"mountOptions":["vers=4.1"]}'
	$(KUBECTL) get storageclass nfs
	echo "NFS provisioner and RWX StorageClass deployed successfully!"

# Tier 2 workload pods use the S3 API Route; rotate credentials for each install.
.PHONY: install-s4
install-s4: check-kubectl ## Install S4 S3-compatible storage for distributed-workloads tests.
	@command -v helm >/dev/null 2>&1 || { echo "Error: 'helm' is required to install S4"; exit 1; }
	command -v openssl >/dev/null 2>&1 || { echo "Error: 'openssl' is required to generate S4 credentials"; exit 1; }
	if [[ ! -d "$(S4_SOURCE_DIR)/charts/s4" ]]; then
		mkdir -p "$$(dirname "$(S4_SOURCE_DIR)")"
		git clone --depth 1 --branch "$(S4_SOURCE_REF)" \
			"$(S4_SOURCE_URL)" "$(S4_SOURCE_DIR)"
	fi
	s4_access_key_id=$$(openssl rand -hex 16)
	s4_secret_access_key=$$(openssl rand -hex 32)
	s4_ui_password=$$(openssl rand -hex 32)
	helm upgrade --install "$(S4_RELEASE)" "$(S4_SOURCE_DIR)/charts/s4" \
		--namespace "$(S4_NAMESPACE)" --create-namespace \
		--wait --timeout 10m \
		--values /dev/stdin <<-EOF
	auth: {enabled: true, username: s4admin, password: $$s4_ui_password}
	s3: {accessKeyId: $$s4_access_key_id, secretAccessKey: $$s4_secret_access_key}
	route: {enabled: false, s3Api: {enabled: true}}
	image: {tag: "$(S4_IMAGE_TAG)"}
	EOF
	s4_pod=$$($(KUBECTL) get pods -n "$(S4_NAMESPACE)" \
		-l "app.kubernetes.io/instance=$(S4_RELEASE),app.kubernetes.io/name=s4" \
		-o jsonpath='{.items[0].metadata.name}')
	# s4 0.4 ships no S3 CLI in its image; create the test bucket through
	# the AWS SDK bundled with the s4 backend instead (see
	# docs/architecture/container.md in the s4 repository). The pod
	# environment already carries the S3 credentials (envFrom the chart
	# secret), which the SDK default credential chain picks up; passing
	# them on the exec command line would leak them into the API server
	# audit log. `node -` (not `node /dev/stdin`) reads the piped script:
	# /dev/stdin resolves to /proc/<pid>/fd/pipe:[...], which the file
	# loader cannot open.
	$(KUBECTL) exec -i -n "$(S4_NAMESPACE)" "$$s4_pod" -- \
		env S4_BUCKET="$(S4_S3_BUCKET)" \
		node - <<'NODE'
	const { S3Client, HeadBucketCommand, CreateBucketCommand } =
		require("/opt/app-root/bin/s4/backend/node_modules/@aws-sdk/client-s3");
	const s3 = new S3Client({
		endpoint: "http://localhost:7480",
		region: "us-east-1",
		forcePathStyle: true,
	});
	const bucket = process.env.S4_BUCKET;
	(async () => {
		try {
			await s3.send(new HeadBucketCommand({ Bucket: bucket }));
			console.log("Bucket " + bucket + " already exists");
		} catch (_headError) {
			await s3.send(new CreateBucketCommand({ Bucket: bucket }));
			console.log("Bucket " + bucket + " created");
		}
	})().catch((err) => {
		console.error(err);
		process.exit(1);
	});
	NODE
	echo "S4 S3 endpoint: https://$$($(KUBECTL) get route $(S4_RELEASE)-api -n "$(S4_NAMESPACE)" -o jsonpath='{.spec.host}')"
	echo "S4 internal endpoint: http://$(S4_RELEASE).$(S4_NAMESPACE).svc.cluster.local:7480"
	echo "S4 bucket '$(S4_S3_BUCKET)' is ready"

.PHONY: deploy-trainer-operator
deploy-trainer-operator: install-jobset-operator ## Deploy Trainer through the trainer-operator module controller.
	# The JSON is only expanded by Bash, not by make, so keep it single quoted.
	images_json='$(TEST_IMAGES)'
	if [[ -z "$${images_json}" ]]; then
		echo "TEST_IMAGES is required (JSON array of image references)" >&2
		exit 1
	fi
	if ! jq -e 'type == "array"' >/dev/null 2>&1 <<<"$${images_json}"; then
		echo "TEST_IMAGES must be a JSON array of image references" >&2
		exit 1
	fi
	if [[ ! -f "$(TEST_IMAGE_ENVS_FILE)" ]]; then
		echo "Missing $(TEST_IMAGE_ENVS_FILE) (image repository to env var map)" >&2
		exit 1
	fi
	# Map the images built for this pull request to the variables the operator
	# consumes. Repositories without an entry fail instead of being ignored;
	# entries mapped to "-" are skipped (known, but not consumed by the
	# Trainer deployment).
	declare -A known=()
	while IFS='=' read -r repo var; do
		[[ -z "$${repo}" || "$${repo}" == \#* ]] && continue
		known["$${repo}"]="$${var}"
	done < "$(TEST_IMAGE_ENVS_FILE)"
	declare -A resolved=()
	unknown=()
	while IFS= read -r image; do
		[[ -z "$${image}" ]] && continue
		var=""
		for repo in "$${!known[@]}"; do
			case "$${image}" in
				"$${repo}"|"$${repo}"@*|"$${repo}":*)
					var="$${known[$$repo]}"
					break
					;;
			esac
		done
		if [[ -z "$${var}" ]]; then
			unknown+=("$${image}")
			continue
		fi
		if [[ "$${var}" == "-" ]]; then
			echo "Skipping $${image} (not consumed by the Trainer deployment)"
			continue
		fi
		resolved["$${var}"]="$${image}"
	done < <(jq -r '.[]' <<<"$${images_json}")
	if (( $${#unknown[@]} > 0 )); then
		echo "No image mapping in $(TEST_IMAGE_ENVS_FILE) for: $${unknown[*]}; add the repository to that file" >&2
		exit 1
	fi
	# Images absent from TEST_IMAGES keep the defaults the deployment
	# manifests carry, so e.g. the distributed-workloads ITS, which builds
	# only the universal runtime images, deploys the manifest-default
	# trainer-operator and Trainer controller images.
	echo "Resolved test images:"
	for var in "$${!resolved[@]}"; do
		echo "  $${var}=$${resolved[$$var]}"
		export "$${var}=$${resolved[$$var]}"
	done
	deploy_args=(NAMESPACE="$(APPLICATIONS_NAMESPACE)")
	if [[ -n "$${OPERATOR_IMAGE:-}" ]]; then
		echo "Deploying trainer-operator with image: $${OPERATOR_IMAGE}"
		deploy_args+=("IMG=$${OPERATOR_IMAGE}")
	else
		echo "No trainer-operator image in TEST_IMAGES; deploying the manifest default image"
	fi
	$(MAKE) -C $(TRAINER_OPERATOR_SOURCE_DIR) deploy "$${deploy_args[@]}"
	$(KUBECTL) label namespace $(APPLICATIONS_NAMESPACE) openshift.io/cluster-monitoring=true --overwrite
	# The PR environment deploys Trainer without the full RHOAI operator bundle,
	# so provide the namespace-scoped discovery permissions normally installed by RHOAI.
	$(KUBECTL) create role prometheus-k8s-monitoring \
		--verb=get --verb=list --verb=watch \
		--resource=pods,services,endpoints \
		-n $(APPLICATIONS_NAMESPACE) --dry-run=client -o yaml | $(KUBECTL) apply -f - >/dev/null
	$(KUBECTL) create rolebinding prometheus-k8s-monitoring \
		--role=prometheus-k8s-monitoring \
		--serviceaccount=openshift-monitoring:prometheus-k8s \
		-n $(APPLICATIONS_NAMESPACE) --dry-run=client -o yaml | $(KUBECTL) apply -f - >/dev/null
	# Forward every RELATED_IMAGE_* resolved for this pull request, and drop
	# the overrides of the images absent from it: env vars set with
	# `kubectl set env` survive a later `kubectl apply` (they are in neither
	# the applied manifest nor last-applied), so e.g. the Lake override of
	# the upgrade test would otherwise survive into the Stream deployment.
	env_updates=()
	for var in "$${known[@]}"; do
		[[ "$$var" == RELATED_IMAGE_* ]] || continue
		if [[ -n "$${resolved[$$var]:-}" ]]; then
			env_updates+=("$$var=$${resolved[$$var]}")
		else
			env_updates+=("$$var-")
		fi
	done
	if (( $${#env_updates[@]} > 0 )); then
		$(KUBECTL) -n $(APPLICATIONS_NAMESPACE) set env \
			deployment/trainer-operator-controller-manager "$${env_updates[@]}"
		$(KUBECTL) -n $(APPLICATIONS_NAMESPACE) rollout status \
			deployment/trainer-operator-controller-manager --timeout=300s
	fi
	# The sample CR hardcodes appNamespace: opendatahub; align it with
	# APPLICATIONS_NAMESPACE before applying so the operator, already
	# running at this point, reconciles the right namespace (manifests,
	# ImageStreams, trainer controller) from the very first pass.
	$(KUBECTL) kustomize $(TRAINER_OPERATOR_SOURCE_DIR)/config/samples \
		| $(KUBECTL) patch --local -f - --type merge \
			-p '{"spec":{"appNamespace":"$(APPLICATIONS_NAMESPACE)"}}' -o yaml \
		| $(KUBECTL) apply -f -
	echo "Waiting for the Trainer module to be Ready..."
	$(KUBECTL) wait --for=jsonpath='{.status.phase}'=Ready trainer/default-trainer --timeout=600s
	$(KUBECTL) wait --for=condition=available --timeout=300s \
		deployment/kubeflow-trainer-controller-manager -n $(APPLICATIONS_NAMESPACE)

.PHONY: install-test-runtimes
install-test-runtimes: check-kubectl ## Install upstream Trainer runtimes required by the integration tests.
	echo "Installing upstream E2E-only runtimes..."
	$(KUBECTL) apply --server-side \
		-f manifests/base/runtimes/jax_distributed.yaml \
		-f manifests/base/runtimes/xgboost_distributed.yaml \
		-f examples/flux/flux-runtime.yaml

.PHONY: install-workbench-imagestream
install-workbench-imagestream: check-kubectl ## Create the workbench ImageStream used by SDK test notebooks.
	echo "Installing jupyter-universal-notebook ImageStream..."
	$(KUBECTL) apply --server-side \
		-n $(APPLICATIONS_NAMESPACE) \
		-f odh_utils/tests/manifests/jupyter-universal-notebook-imagestream.yaml

.PHONY: test-e2e-rhai
test-e2e-rhai: ginkgo ## Run the upstream Trainer RHAI E2E suite.
	@mkdir -p "$(ARTIFACT_DIR)"
	# TODO: Enable 'runtime status server instrumentation' once the status server is out of the alpha feature gate.
	$(GINKGO) -v --skip='runtime status server instrumentation' \
		--junit-report="$(UPSTREAM_JUNIT_REPORT)" \
		--output-dir="$(ARTIFACT_DIR)" ./test/e2e/...

.PHONY: test-trainer-e2e-smoke
test-trainer-e2e-smoke: ## Run the Trainer e2e smoke suite.
	@mkdir -p "$(ARTIFACT_DIR)"
	cd "$(TRAINER_E2E_DIR)"
	# This pipeline provisions a bare OpenShift cluster with upstream Trainer,
	# not a full RHOAI/ODH installation. Keep these RHOAI-specific tests skipped:
	# - TestKubeflowTrainerSmoke requires the DSCI resource and rhods-operator.
	# - TestDefaultClusterTrainingRuntimes validates RHOAI/ODH image packaging
	#   through rhods-operator and its expected runtime image set.
	# TestOpenMPICudaClusterTrainingRuntime is skipped in the test source because
	# of RHOAIENG-61966.
	TEST_OUTPUT_DIR="$(ARTIFACT_DIR)" \
	APPLICATIONS_NAMESPACE="$(APPLICATIONS_NAMESPACE)" \
	TEST_TIMEOUT_SHORT=5m TEST_TIMEOUT_MEDIUM=10m TEST_TIMEOUT_LONG=20m \
	TEST_TIER=Smoke $(GOTESTSUM) \
		--format standard-verbose \
		--junitfile "$(TRAINER_E2E_SMOKE_JUNIT_FILE)" \
		--junitfile-testsuite-name short \
		--junitfile-testcase-classname relative \
		--junitfile-hide-skipped-tests \
		--junitfile-project-name=trainer \
		-- -count=1 -timeout 20m \
		-skip='TestKubeflowTrainerSmoke|TestDefaultClusterTrainingRuntimes' \
		./trainer/ 2>&1 | tee "$(TRAINER_E2E_SMOKE_TEST_LOG)"

.PHONY: test-trainer-e2e-tier1
test-trainer-e2e-tier1: check-kubectl ## Run the Trainer e2e tier 1 suite.
	command -v oc >/dev/null 2>&1 || { \
		echo "Error: 'oc' is required to create the Tier 1 test ServiceAccount token"; \
		exit 1; \
	}
	@mkdir -p "$(ARTIFACT_DIR)"
	cd "$(TRAINER_E2E_DIR)"
	# Always use a short-lived identity created in the target cluster. Do not
	# expose the caller's bearer token to the mutable Trainer e2e tests.
	notebook_service_account=trainer-e2e
	notebook_service_account_namespace="$(APPLICATIONS_NAMESPACE)"
	$(KUBECTL) create serviceaccount "$$notebook_service_account" \
		-n "$$notebook_service_account_namespace" --dry-run=client -o yaml \
		| $(KUBECTL) apply -f - >/dev/null
	cleanup_notebook_service_account() {
		$(KUBECTL) delete serviceaccount "$$notebook_service_account" \
			-n "$$notebook_service_account_namespace" --ignore-not-found=true >/dev/null 2>&1 || true
	}
	trap cleanup_notebook_service_account EXIT
	notebook_user_name="system:serviceaccount:$$notebook_service_account_namespace:$$notebook_service_account"
	notebook_user_token=$$(oc create token "$$notebook_service_account" \
		-n "$$notebook_service_account_namespace" 2>/dev/null || true)
	[[ -n "$$notebook_user_name" && -n "$$notebook_user_token" ]] || { \
		echo "Error: Could not obtain a bearer token from the target OpenShift cluster"; \
		exit 1; \
	}

	# Pass the temporary target-cluster credentials only to the test process; never persist or print the token.
	TEST_OUTPUT_DIR="$(ARTIFACT_DIR)" \
	APPLICATIONS_NAMESPACE="$(APPLICATIONS_NAMESPACE)" \
	NOTEBOOK_USER_NAME="$$notebook_user_name" NOTEBOOK_USER_TOKEN="$$notebook_user_token" \
	TEST_TIMEOUT_SHORT=5m TEST_TIMEOUT_MEDIUM=10m TEST_TIMEOUT_LONG=20m \
	TEST_TIER=Tier1 $(GOTESTSUM) \
		--format standard-verbose \
		--junitfile "$(TRAINER_E2E_TIER1_JUNIT_FILE)" \
		--junitfile-testsuite-name short \
		--junitfile-testcase-classname relative \
		--junitfile-hide-skipped-tests \
		--junitfile-project-name=trainer \
		-- -count=1 -timeout 60m \
		./trainer/ 2>&1 | tee "$(TRAINER_E2E_TIER1_TEST_LOG)"

.PHONY: test-trainer-e2e-tier2
test-trainer-e2e-tier2: check-kubectl ## Run the Trainer e2e tier 2 suite.
	command -v oc >/dev/null 2>&1 || { \
		echo "Error: 'oc' is required to create the Tier 2 test ServiceAccount token"; \
		exit 1; \
	}
	@mkdir -p "$(ARTIFACT_DIR)"
	cd "$(TRAINER_E2E_DIR)"
	notebook_service_account=trainer-e2e
	notebook_service_account_namespace="$(APPLICATIONS_NAMESPACE)"
	$(KUBECTL) create serviceaccount "$$notebook_service_account" \
		-n "$$notebook_service_account_namespace" --dry-run=client -o yaml \
		| $(KUBECTL) apply -f - >/dev/null
	cleanup_notebook_service_account() {
		$(KUBECTL) delete serviceaccount "$$notebook_service_account" \
			-n "$$notebook_service_account_namespace" --ignore-not-found=true >/dev/null 2>&1 || true
	}
	trap cleanup_notebook_service_account EXIT
	notebook_user_name="system:serviceaccount:$$notebook_service_account_namespace:$$notebook_service_account"
	notebook_user_token=$$(oc create token "$$notebook_service_account" \
		-n "$$notebook_service_account_namespace" 2>/dev/null || true)
	[[ -n "$$notebook_user_name" && -n "$$notebook_user_token" ]] || { \
		echo "Error: Could not obtain a bearer token from the target OpenShift cluster"; \
		exit 1; \
	}
	s4_secret_name="$(S4_RELEASE)-credentials"
	s4_access_key_id=$$($(KUBECTL) get secret "$$s4_secret_name" -n "$(S4_NAMESPACE)" \
		-o jsonpath='{.data.AWS_ACCESS_KEY_ID}' | base64 --decode)
	s4_secret_access_key=$$($(KUBECTL) get secret "$$s4_secret_name" -n "$(S4_NAMESPACE)" \
		-o jsonpath='{.data.AWS_SECRET_ACCESS_KEY}' | base64 --decode)
	s4_external_endpoint="https://$$($(KUBECTL) get route $(S4_RELEASE)-api -n "$(S4_NAMESPACE)" -o jsonpath='{.spec.host}')"
	s4_internal_endpoint="http://$(S4_RELEASE).$(S4_NAMESPACE).svc.cluster.local:7480"
	[[ -n "$$s4_access_key_id" && -n "$$s4_secret_access_key" && -n "$$s4_external_endpoint" ]] || { \
		echo "Error: S4 credentials or endpoint are unavailable"; \
		exit 1; \
	}
	TEST_OUTPUT_DIR="$(ARTIFACT_DIR)" \
	APPLICATIONS_NAMESPACE="$(APPLICATIONS_NAMESPACE)" \
	NOTEBOOK_USER_NAME="$$notebook_user_name" NOTEBOOK_USER_TOKEN="$$notebook_user_token" \
	AWS_DEFAULT_ENDPOINT="$$s4_external_endpoint" AWS_INTERNAL_ENDPOINT="$$s4_internal_endpoint" \
	AWS_ACCESS_KEY_ID="$$s4_access_key_id" AWS_SECRET_ACCESS_KEY="$$s4_secret_access_key" \
	TEST_TIMEOUT_SHORT=5m TEST_TIMEOUT_MEDIUM=10m TEST_TIMEOUT_LONG=20m \
	TEST_TIER=Tier2 $(GOTESTSUM) \
		--format standard-verbose \
		--junitfile "$(TRAINER_E2E_TIER2_JUNIT_FILE)" \
		--junitfile-testsuite-name short \
		--junitfile-testcase-classname relative \
		--junitfile-hide-skipped-tests \
		--junitfile-project-name=trainer \
		-- -count=1 -timeout 60m \
		./trainer/ 2>&1 | tee "$(TRAINER_E2E_TIER2_TEST_LOG)"

.PHONY: test-trainer-e2e-tier3
test-trainer-e2e-tier3: check-kubectl ## Run the Trainer e2e tier 3 suite.
	@mkdir -p "$(ARTIFACT_DIR)"
	cd "$(TRAINER_E2E_DIR)"
	TEST_OUTPUT_DIR="$(ARTIFACT_DIR)" \
	APPLICATIONS_NAMESPACE="$(APPLICATIONS_NAMESPACE)" \
	TEST_TIMEOUT_SHORT=5m TEST_TIMEOUT_MEDIUM=10m TEST_TIMEOUT_LONG=20m \
	TEST_TIER=Tier3 $(GOTESTSUM) \
		--format standard-verbose \
		--junitfile "$(TRAINER_E2E_TIER3_JUNIT_FILE)" \
		--junitfile-testsuite-name short \
		--junitfile-testcase-classname relative \
		--junitfile-hide-skipped-tests \
		--junitfile-project-name=trainer \
		-- -count=1 -timeout 60m \
		./trainer/ 2>&1 | tee "$(TRAINER_E2E_TIER3_TEST_LOG)"

# Shared recipe for the Trainer e2e upgrade suites; invoked by
# test-trainer-e2e-upgrade-pre and test-trainer-e2e-upgrade-post, which set the
# tier and the output files. The operator upgrade itself happens between the
# two runs.
.PHONY: run-trainer-e2e-upgrade-tests
run-trainer-e2e-upgrade-tests:
	@mkdir -p "$(ARTIFACT_DIR)"
	cd "$(TRAINER_E2E_DIR)"
	# Pre-Upgrade creates Trainer resources and stores baselines, Post-Upgrade
	# verifies they survived the operator upgrade (see trainer/README.md).
	TEST_OUTPUT_DIR="$(ARTIFACT_DIR)" \
	APPLICATIONS_NAMESPACE="$(APPLICATIONS_NAMESPACE)" \
	TEST_TIMEOUT_SHORT=5m TEST_TIMEOUT_MEDIUM=10m TEST_TIMEOUT_LONG=20m \
	TEST_TIER="$(TRAINER_E2E_UPGRADE_TIER)" $(GOTESTSUM) \
		--format standard-verbose \
		--junitfile "$(TRAINER_E2E_UPGRADE_JUNIT_FILE)" \
		--junitfile-testsuite-name short \
		--junitfile-testcase-classname relative \
		--junitfile-hide-skipped-tests \
		--junitfile-project-name=trainer \
		-- -count=1 -timeout 20m \
		./trainer/ 2>&1 | tee "$(TRAINER_E2E_UPGRADE_TEST_LOG)"
	# TestMain in the Trainer e2e package can exit successfully when a test
	# fails, so verify the generated JUnit report as well.
	[[ -s "$(TRAINER_E2E_UPGRADE_JUNIT_FILE)" ]] || { echo "No JUnit report was generated by the $(TRAINER_E2E_UPGRADE_TIER) suite"; exit 1; }
	junitparser verify "$(TRAINER_E2E_UPGRADE_JUNIT_FILE)"

.PHONY: test-trainer-e2e-upgrade-pre
test-trainer-e2e-upgrade-pre: ## Run the Trainer e2e pre-upgrade suite (creates resources and baselines).
	$(MAKE) -f Makefile.rhai run-trainer-e2e-upgrade-tests \
		ARTIFACT_DIR="$(ARTIFACT_DIR)" \
		TRAINER_E2E_UPGRADE_TIER=Pre-Upgrade \
		TRAINER_E2E_UPGRADE_TEST_LOG="$(TRAINER_E2E_UPGRADE_PRE_TEST_LOG)" \
		TRAINER_E2E_UPGRADE_JUNIT_FILE="$(TRAINER_E2E_UPGRADE_PRE_JUNIT_FILE)"

.PHONY: test-trainer-e2e-upgrade-post
test-trainer-e2e-upgrade-post: ## Run the Trainer e2e post-upgrade suite (verifies resources survived the upgrade).
	$(MAKE) -f Makefile.rhai run-trainer-e2e-upgrade-tests \
		ARTIFACT_DIR="$(ARTIFACT_DIR)" \
		TRAINER_E2E_UPGRADE_TIER=Post-Upgrade \
		TRAINER_E2E_UPGRADE_TEST_LOG="$(TRAINER_E2E_UPGRADE_POST_TEST_LOG)" \
		TRAINER_E2E_UPGRADE_JUNIT_FILE="$(TRAINER_E2E_UPGRADE_POST_JUNIT_FILE)"

.PHONY: test-upgrade-pre-rhai
test-upgrade-pre-rhai: ## Deploy the Lake Trainer version and run the pre-upgrade validation suite.
	@mkdir -p "$(ARTIFACT_DIR)"
	$(MAKE) -f Makefile.rhai deploy-trainer-operator \
		TEST_IMAGES='$(LAKE_TEST_IMAGES)'
	# Kueue is required by the suspend/resume upgrade tests; it is
	# cluster-scoped and unaffected by the operator upgrade, so it is installed
	# once, before the upgrade.
	$(MAKE) -f Makefile.rhai install-rhbok
	$(MAKE) -f Makefile.rhai test-trainer-e2e-upgrade-pre \
		ARTIFACT_DIR="$(ARTIFACT_DIR)" \
		TRAINER_E2E_UPGRADE_PRE_TEST_LOG="$(TRAINER_E2E_UPGRADE_PRE_TEST_LOG)" \
		TRAINER_E2E_UPGRADE_PRE_JUNIT_FILE="$(TRAINER_E2E_UPGRADE_PRE_JUNIT_FILE)"

.PHONY: test-upgrade-post-rhai
test-upgrade-post-rhai: ## Upgrade Trainer to the Stream version and run the post-upgrade validation suite.
	$(MAKE) -f Makefile.rhai deploy-trainer-operator \
		TEST_IMAGES='$(TEST_IMAGES)'
	$(MAKE) -f Makefile.rhai test-trainer-e2e-upgrade-post \
		ARTIFACT_DIR="$(ARTIFACT_DIR)" \
		TRAINER_E2E_UPGRADE_POST_TEST_LOG="$(TRAINER_E2E_UPGRADE_POST_TEST_LOG)" \
		TRAINER_E2E_UPGRADE_POST_JUNIT_FILE="$(TRAINER_E2E_UPGRADE_POST_JUNIT_FILE)"

.PHONY: merge-trainer-e2e-upgrade-junit
merge-trainer-e2e-upgrade-junit: ## Merge the pre/post-upgrade JUnit reports into a single report.
	@mkdir -p "$(ARTIFACT_DIR)"
	junit_reports=()
	for report in "$(TRAINER_E2E_UPGRADE_PRE_JUNIT_FILE)" "$(TRAINER_E2E_UPGRADE_POST_JUNIT_FILE)"; do
		if [[ -s "$$report" ]]; then
			junit_reports+=("$$report")
		fi
	done
	if (( $${#junit_reports[@]} == 0 )); then
		echo "No upgrade JUnit reports to merge"
	else
		junitparser merge "$${junit_reports[@]}" "$(JUNIT_REPORT)"
	fi

.PHONY: test-integration-rhai
test-integration-rhai: ## Run the complete RHOAI Trainer integration test suite.
	@mkdir -p "$(ARTIFACT_DIR)" "$$(dirname "$(JUNIT_REPORT)")"
	write_empty_junit() {
		printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?><testsuites tests="0" failures="0" errors="0" skipped="0" time="0"></testsuites>' > "$(JUNIT_REPORT)"
	}
	trap 'if [[ ! -s "$(JUNIT_REPORT)" ]]; then write_empty_junit; fi' EXIT
	write_empty_junit
	command -v junitparser >/dev/null 2>&1 || { echo "Error: junitparser not found in PATH"; exit 1; }

	setup_passed=true
	$(MAKE) -f Makefile.rhai deploy-trainer-operator \
		TEST_IMAGES='$(TEST_IMAGES)' \
		|| setup_passed=false
	if [[ "$$setup_passed" = true ]]; then
		$(MAKE) -f Makefile.rhai install-rhbok || setup_passed=false
	fi
	if [[ "$$setup_passed" = true ]]; then
		$(MAKE) -f Makefile.rhai install-nfs-provisioner || setup_passed=false
	fi
	if [[ "$$setup_passed" = true ]]; then
		$(MAKE) -f Makefile.rhai install-test-runtimes || setup_passed=false
	fi
	if [[ "$$setup_passed" = true ]]; then
		$(MAKE) -f Makefile.rhai install-workbench-imagestream || setup_passed=false
	fi
	if [[ "$$setup_passed" = true ]]; then
		$(MAKE) -f Makefile.rhai install-s4 || setup_passed=false
	fi
	if [[ "$$setup_passed" != true ]]; then
		echo "Trainer integration test setup failed"
		exit 1
	fi

	upstream_tests_passed=true
	if [[ "$(RUN_UPSTREAM_E2E)" = true ]]; then
		$(MAKE) -f Makefile.rhai test-e2e-rhai \
			ARTIFACT_DIR="$(ARTIFACT_DIR)" \
			|| upstream_tests_passed=false
	fi

	trainer_e2e_tests_passed=true
	if [[ "$(RUN_TRAINER_E2E_SMOKE)" = true ]]; then
		$(MAKE) -f Makefile.rhai test-trainer-e2e-smoke \
			ARTIFACT_DIR="$(ARTIFACT_DIR)" \
			TRAINER_E2E_SMOKE_TEST_LOG="$(TRAINER_E2E_SMOKE_TEST_LOG)" \
			TRAINER_E2E_SMOKE_JUNIT_FILE="$(TRAINER_E2E_SMOKE_JUNIT_FILE)" \
			|| trainer_e2e_tests_passed=false
		# TestMain in the Trainer e2e package can exit successfully when a test
		# fails, so verify the generated JUnit testcases as well.
		if [[ ! -s "$(TRAINER_E2E_SMOKE_JUNIT_FILE)" ]] || ! junitparser verify "$(TRAINER_E2E_SMOKE_JUNIT_FILE)"; then
			trainer_e2e_tests_passed=false
		fi
	fi
	if [[ "$$trainer_e2e_tests_passed" = true && "$(RUN_TRAINER_E2E_TIER1)" = true ]]; then
		$(MAKE) -f Makefile.rhai test-trainer-e2e-tier1 \
			ARTIFACT_DIR="$(ARTIFACT_DIR)" \
			TRAINER_E2E_TIER1_TEST_LOG="$(TRAINER_E2E_TIER1_TEST_LOG)" \
			TRAINER_E2E_TIER1_JUNIT_FILE="$(TRAINER_E2E_TIER1_JUNIT_FILE)" \
			|| trainer_e2e_tests_passed=false
		# TestMain in the Trainer e2e package can exit successfully when a test
		# fails, so verify the generated JUnit testcases as well.
		if [[ ! -s "$(TRAINER_E2E_TIER1_JUNIT_FILE)" ]] || ! junitparser verify "$(TRAINER_E2E_TIER1_JUNIT_FILE)"; then
			trainer_e2e_tests_passed=false
		fi
	fi
	if [[ "$$trainer_e2e_tests_passed" = true && "$(RUN_TRAINER_E2E_TIER2)" = true ]]; then
		$(MAKE) -f Makefile.rhai test-trainer-e2e-tier2 \
			ARTIFACT_DIR="$(ARTIFACT_DIR)" \
			TRAINER_E2E_TIER2_TEST_LOG="$(TRAINER_E2E_TIER2_TEST_LOG)" \
			TRAINER_E2E_TIER2_JUNIT_FILE="$(TRAINER_E2E_TIER2_JUNIT_FILE)" \
			|| trainer_e2e_tests_passed=false
		# TestMain in the Trainer e2e package can exit successfully when a test
		# fails, so verify the generated JUnit testcases as well.
		if [[ ! -s "$(TRAINER_E2E_TIER2_JUNIT_FILE)" ]] || ! junitparser verify "$(TRAINER_E2E_TIER2_JUNIT_FILE)"; then
			trainer_e2e_tests_passed=false
		fi
	fi
	if [[ "$$trainer_e2e_tests_passed" = true && "$(RUN_TRAINER_E2E_TIER3)" = true ]]; then
		$(MAKE) -f Makefile.rhai test-trainer-e2e-tier3 \
			ARTIFACT_DIR="$(ARTIFACT_DIR)" \
			TRAINER_E2E_TIER3_TEST_LOG="$(TRAINER_E2E_TIER3_TEST_LOG)" \
			TRAINER_E2E_TIER3_JUNIT_FILE="$(TRAINER_E2E_TIER3_JUNIT_FILE)" \
			|| trainer_e2e_tests_passed=false
		# TestMain in the Trainer e2e package can exit successfully when a test
		# fails, so verify the generated JUnit testcases as well.
		if [[ ! -s "$(TRAINER_E2E_TIER3_JUNIT_FILE)" ]] || ! junitparser verify "$(TRAINER_E2E_TIER3_JUNIT_FILE)"; then
			trainer_e2e_tests_passed=false
		fi
	fi

	junit_reports=()
	for report in \
		"$(ARTIFACT_DIR)/$(UPSTREAM_JUNIT_REPORT)" \
		"$(TRAINER_E2E_SMOKE_JUNIT_FILE)" \
		"$(TRAINER_E2E_TIER1_JUNIT_FILE)" \
		"$(TRAINER_E2E_TIER2_JUNIT_FILE)" \
		"$(TRAINER_E2E_TIER3_JUNIT_FILE)"; do
		if [[ -s "$$report" ]]; then
			junit_reports+=("$$report")
		fi
	done
	if [[ $${#junit_reports[@]} -eq 0 ]]; then
		echo "No JUnit reports were generated"
		exit 1
	fi
	junitparser merge "$${junit_reports[@]}" "$(JUNIT_REPORT)"

	if [[ "$$upstream_tests_passed" != true || "$$trainer_e2e_tests_passed" != true ]]; then
		echo "Trainer integration tests failed"
		exit 1
	fi
	echo "Trainer integration tests passed"
