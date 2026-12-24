/*
Copyright 2026.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package trainer

import (
	trainerv1alpha1 "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"
	. "github.com/onsi/gomega"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/opendatahub-io/trainer/rhoai/tests/common/support"
)

// managedRuntimeImages maps each built-in runtime to the RUNTIME_IMAGE_*
// getter providing its image (see common/support/environment.go). It must
// cover every runtime in ExpectedRuntimes, which is enforced by
// TestManagedRuntimeImagesCoverAllBuiltInRuntimes. Pinned runtime variants map
// to the same universal images as their floating counterparts, mirroring the
// replacements in rhoai/operator/manifests/runtimes.
var managedRuntimeImages = map[string]func() (string, bool){
	DefaultClusterTrainingRuntimeCUDA:          support.GetRuntimeImageCUDA,
	DefaultClusterTrainingRuntimeROCm:          support.GetRuntimeImageROCm,
	DefaultClusterTrainingRuntimeCPU:           support.GetRuntimeImageCPU,
	DefaultTrainingHubRuntimeCUDA:              support.GetRuntimeImageCUDA,
	DefaultTrainingHubRuntimeROCm:              support.GetRuntimeImageROCm,
	DefaultTrainingHubRuntimeCPU:               support.GetRuntimeImageCPU,
	DefaultClusterTrainingRuntimeOpenMPICUDA:   support.GetRuntimeImageCUDA,
	DefaultClusterTrainingRuntimeOpenMPICPU:    support.GetRuntimeImageCPU,
	DefaultSpeculatorvLLMExtractRuntimeCUDA:    support.GetRuntimeImageModelOpt,
	DefaultSpeculatorModelOptRuntimeCUDA:       support.GetRuntimeImageModelOpt,
	"torch-distributed-cuda130-torch211-py312": support.GetRuntimeImageCUDA,
	"torch-distributed-rocm714-torch211-py312": support.GetRuntimeImageROCm,
	"torch-distributed-cpu-torch211-py312":     support.GetRuntimeImageCPU,
	"training-hub-th09-cuda130-torch211-py312": support.GetRuntimeImageCUDA,
	"training-hub-th09-rocm714-torch211-py312": support.GetRuntimeImageROCm,
	"training-hub-th09-cpu-torch211-py312":     support.GetRuntimeImageCPU,
}

// managedRuntimeInitImages maps init containers of built-in runtimes that use
// an image different from the runtime's main image to the RUNTIME_IMAGE_*
// getter providing their replacement.
var managedRuntimeInitImages = map[string]map[string]func() (string, bool){
	DefaultSpeculatorvLLMExtractRuntimeCUDA: {
		"vllm-sidecar": support.GetRuntimeImageVLLM,
	},
}

// CustomRuntimeImagesProvided reports whether any custom runtime image is
// supplied via the RUNTIME_IMAGE_* environment variables. A set-but-empty
// variable counts as not supplied.
func CustomRuntimeImagesProvided() bool {
	for _, getter := range managedRuntimeImages {
		if image, provided := getter(); provided && image != "" {
			return true
		}
	}
	for _, initContainers := range managedRuntimeInitImages {
		for _, getter := range initContainers {
			if image, provided := getter(); provided && image != "" {
				return true
			}
		}
	}
	return false
}

// ManagedRuntimeImage returns the image for the built-in runtime runtimeName
// from the RUNTIME_IMAGE_* environment variables. The second return value is
// false when the runtime is not managed or its image is not provided.
func ManagedRuntimeImage(runtimeName string) (string, bool) {
	getter, ok := managedRuntimeImages[runtimeName]
	if !ok {
		return "", false
	}
	image, provided := getter()
	if !provided || image == "" {
		return "", false
	}
	return image, true
}

// CreateManagedTrainingRuntime creates a namespaced TrainingRuntime that
// mirrors the installed built-in ClusterTrainingRuntime runtimeName, with the
// container images replaced by the ones provided via the RUNTIME_IMAGE_*
// environment variables. It returns nil when no custom runtime images are
// supplied at all, in which case the built-in ClusterTrainingRuntime on the
// cluster should be used directly. As a safety precaution it fails the test
// when custom runtime images are (partially) supplied but a replacement image
// is missing for this runtime or one of its containers, so tests never
// silently fall back to the installed ClusterTrainingRuntime images. It also
// fails the test for runtime names that are not known built-in runtimes, and
// when the image is provided but the built-in ClusterTrainingRuntime is not
// installed on the cluster.
func CreateManagedTrainingRuntime(test support.Test, namespace, runtimeName string) *trainerv1alpha1.TrainingRuntime {
	test.T().Helper()

	if !CustomRuntimeImagesProvided() {
		return nil
	}
	getter, known := managedRuntimeImages[runtimeName]
	if !known {
		test.T().Fatalf(
			"Runtime %q is not a known built-in runtime. "+
				"If a new built-in runtime was added to ExpectedRuntimes, add its RUNTIME_IMAGE_* mapping in utils_trainingruntime.go.",
			runtimeName)
	}
	image, provided := getter()
	if !provided || image == "" {
		test.T().Fatalf(
			"Custom runtime images (RUNTIME_IMAGE_*) are provided, but no replacement image is available for runtime %q. "+
				"Provide the matching RUNTIME_IMAGE_* variable, or unset the RUNTIME_IMAGE_* variables to test the installed ClusterTrainingRuntimes.",
			runtimeName)
	}

	created, err := test.Client().Trainer().TrainerV1alpha1().TrainingRuntimes(namespace).Create(
		test.Ctx(),
		mirrorClusterTrainingRuntime(test, runtimeName, namespace, image),
		metav1.CreateOptions{},
	)
	test.Expect(err).NotTo(HaveOccurred(), "Failed to create TrainingRuntime for built-in runtime %q", runtimeName)
	test.T().Logf("Created TrainingRuntime %s/%s for built-in runtime %q with image %s", created.Namespace, created.Name, runtimeName, image)

	return created
}

// mirrorClusterTrainingRuntime copies the spec of the installed built-in
// ClusterTrainingRuntime runtimeName into a namespaced TrainingRuntime,
// replacing the container images with image. It fails the test when the
// built-in runtime is not installed on the cluster.
func mirrorClusterTrainingRuntime(test support.Test, runtimeName, namespace, image string) *trainerv1alpha1.TrainingRuntime {
	test.T().Helper()

	ctr, err := test.Client().Trainer().TrainerV1alpha1().ClusterTrainingRuntimes().Get(
		test.Ctx(),
		runtimeName,
		metav1.GetOptions{},
	)
	if err != nil {
		if apierrors.IsNotFound(err) {
			test.T().Fatalf("Cannot create a managed TrainingRuntime for %q: the built-in ClusterTrainingRuntime is not installed on the cluster", runtimeName)
		}
		test.Expect(err).NotTo(HaveOccurred(), "Failed to get ClusterTrainingRuntime %q", runtimeName)
		return nil
	}

	runtime := &trainerv1alpha1.TrainingRuntime{
		ObjectMeta: metav1.ObjectMeta{
			GenerateName: runtimeName + "-",
			Namespace:    namespace,
			Labels:       ctr.Labels,
		},
		Spec: *ctr.Spec.DeepCopy(),
	}

	// The built-in runtimes use a single image for all trainer containers.
	// Init containers that use a different image must have a replacement, so
	// nothing silently keeps the installed image while custom images are
	// provided.
	initImages := managedRuntimeInitImages[runtimeName]
	for i := range runtime.Spec.Template.Spec.ReplicatedJobs {
		podSpec := &runtime.Spec.Template.Spec.ReplicatedJobs[i].Template.Spec.Template.Spec
		for j := range podSpec.Containers {
			podSpec.Containers[j].Image = image
		}
		for j := range podSpec.InitContainers {
			initContainer := &podSpec.InitContainers[j]
			getter, known := initImages[initContainer.Name]
			if !known {
				test.T().Fatalf(
					"Init container %q of runtime %q has no RUNTIME_IMAGE_* replacement. "+
						"If a new init container was added to a built-in runtime, add its mapping to managedRuntimeInitImages in utils_trainingruntime.go.",
					initContainer.Name, runtimeName)
			}
			initImage, provided := getter()
			if !provided || initImage == "" {
				test.T().Fatalf(
					"Custom runtime images (RUNTIME_IMAGE_*) are provided, but no replacement image is available for the %q init container of runtime %q. "+
						"Provide the matching RUNTIME_IMAGE_* variable, or unset the RUNTIME_IMAGE_* variables to test the installed ClusterTrainingRuntimes.",
					initContainer.Name, runtimeName)
			}
			initContainer.Image = initImage
		}
	}

	return runtime
}

// EnsureTrainingRuntimeName returns the name of the runtime to reference for
// the built-in runtime runtimeName: the namespaced TrainingRuntime created by
// CreateManagedTrainingRuntime when the runtime's image is provided, or
// runtimeName unchanged otherwise (using the built-in ClusterTrainingRuntime
// on the cluster).
func EnsureTrainingRuntimeName(test support.Test, namespace, runtimeName string) string {
	test.T().Helper()

	if runtime := CreateManagedTrainingRuntime(test, namespace, runtimeName); runtime != nil {
		return runtime.Name
	}
	return runtimeName
}

// ManagedRuntimeRef returns the RuntimeRef for the built-in runtime
// runtimeName: a reference to the namespaced TrainingRuntime created in the
// namespace when the runtime's image is provided via the RUNTIME_IMAGE_*
// environment variables, with the Kind set explicitly since the runtimeRef
// kind defaults to ClusterTrainingRuntime; otherwise the default
// cluster-scoped reference to the built-in runtime on the cluster.
func ManagedRuntimeRef(test support.Test, namespace, runtimeName string) trainerv1alpha1.RuntimeRef {
	test.T().Helper()

	if runtime := CreateManagedTrainingRuntime(test, namespace, runtimeName); runtime != nil {
		return trainerv1alpha1.RuntimeRef{
			Name: runtime.Name,
			Kind: support.Ptr("TrainingRuntime"),
		}
	}
	return trainerv1alpha1.RuntimeRef{Name: runtimeName}
}
