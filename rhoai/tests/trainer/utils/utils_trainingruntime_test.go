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
	"testing"

	trainerv1alpha1 "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"
	"github.com/onsi/gomega"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	jobsetv1alpha2 "sigs.k8s.io/jobset/api/jobset/v1alpha2"

	"github.com/opendatahub-io/trainer/rhoai/tests/common/support"
)

// installClusterTrainingRuntime installs a minimal built-in-style
// ClusterTrainingRuntime in the fake cluster.
func installClusterTrainingRuntime(test *support.T, name string) {
	test.T().Helper()

	ctr := &trainerv1alpha1.ClusterTrainingRuntime{
		ObjectMeta: metav1.ObjectMeta{
			Name: name,
			Labels: map[string]string{
				"trainer.kubeflow.org/framework": "torch",
			},
		},
		Spec: trainerv1alpha1.TrainingRuntimeSpec{
			Template: trainerv1alpha1.JobSetTemplateSpec{
				Spec: jobsetv1alpha2.JobSetSpec{
					ReplicatedJobs: []jobsetv1alpha2.ReplicatedJob{
						{
							Name: "node",
							Template: batchv1.JobTemplateSpec{
								Spec: batchv1.JobSpec{
									Template: corev1.PodTemplateSpec{
										Spec: corev1.PodSpec{
											Containers: []corev1.Container{
												{Name: "node", Image: "registry.redhat.io/rhoai/odh-th-torch-cuda-py312@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
											},
										},
									},
								},
							},
						},
					},
				},
			},
		},
	}

	_, err := test.Client().Trainer().TrainerV1alpha1().ClusterTrainingRuntimes().Create(test.Ctx(), ctr, metav1.CreateOptions{})
	test.Expect(err).NotTo(gomega.HaveOccurred(), "Failed to install ClusterTrainingRuntime %q", name)
}

func TestManagedRuntimeRefFallsBackWithoutImages(t *testing.T) {
	test := support.NewTest(t)

	t.Setenv(support.RuntimeImageCUDAEnvVar, "")
	t.Setenv(support.RuntimeImageROCmEnvVar, "")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageModelOptEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")

	// No images provided: everything falls back to the built-in cluster-scoped runtimes.
	test.Expect(CreateManagedTrainingRuntime(test, "ns-1", DefaultClusterTrainingRuntimeCUDA)).To(gomega.BeNil())
	test.Expect(EnsureTrainingRuntimeName(test, "ns-1", DefaultClusterTrainingRuntimeCUDA)).To(gomega.Equal(DefaultClusterTrainingRuntimeCUDA))

	runtimeRef := ManagedRuntimeRef(test, "ns-1", DefaultClusterTrainingRuntimeCUDA)
	test.Expect(runtimeRef).To(gomega.Equal(trainerv1alpha1.RuntimeRef{Name: DefaultClusterTrainingRuntimeCUDA}))
}

func TestCustomRuntimeImagesProvided(t *testing.T) {
	test := support.NewTest(t)

	t.Setenv(support.RuntimeImageCUDAEnvVar, "")
	t.Setenv(support.RuntimeImageROCmEnvVar, "")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageModelOptEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")
	test.Expect(CustomRuntimeImagesProvided()).To(gomega.BeFalse(), "no images provided")

	t.Setenv(support.RuntimeImageCPUEnvVar, "registry.example.com/odh-th-torch-cpu-py312:tag")
	test.Expect(CustomRuntimeImagesProvided()).To(gomega.BeTrue(), "an image is provided")

	// Init container images count too.
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "registry.example.com/vllm:tag")
	test.Expect(CustomRuntimeImagesProvided()).To(gomega.BeTrue(), "an init container image is provided")

	// A set-but-empty variable counts as not provided.
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")
	test.Expect(CustomRuntimeImagesProvided()).To(gomega.BeFalse(), "empty value counts as not provided")
}

func TestManagedRuntimeRefWithSingleImage(t *testing.T) {
	test := support.NewTest(t)

	// Only the ROCm image is provided. Every runtime the tests reference must
	// then have a replacement image (see the safety precaution in
	// CreateManagedTrainingRuntime), so single-family runs are supported as
	// long as the executed tests only touch that family.
	t.Setenv(support.RuntimeImageCUDAEnvVar, "")
	t.Setenv(support.RuntimeImageROCmEnvVar, "registry.example.com/odh-th-torch-rocm-py312:tag")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageModelOptEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")

	installClusterTrainingRuntime(test, DefaultClusterTrainingRuntimeROCm)

	rocmRef := ManagedRuntimeRef(test, "ns-1", DefaultClusterTrainingRuntimeROCm)
	// The Kind must be explicit since the runtimeRef kind defaults to ClusterTrainingRuntime.
	test.Expect(rocmRef.Kind).To(gomega.Equal(support.Ptr("TrainingRuntime")))

	// The ref points at the created namespaced runtime (the spec mirroring is
	// covered by TestCreateManagedTrainingRuntimeMirrorsInstalledCTR).
	created, err := test.Client().Trainer().TrainerV1alpha1().TrainingRuntimes("ns-1").List(test.Ctx(), metav1.ListOptions{})
	test.Expect(err).NotTo(gomega.HaveOccurred())
	test.Expect(created.Items).To(gomega.HaveLen(1))
	test.Expect(rocmRef.Name).To(gomega.Equal(created.Items[0].Name))
	test.Expect(created.Items[0].Spec.Template.Spec.ReplicatedJobs[0].Template.Spec.Template.Spec.Containers[0].Image).
		To(gomega.Equal("registry.example.com/odh-th-torch-rocm-py312:tag"))
}

// TestManagedRuntimeImagesCoverAllBuiltInRuntimes enforces that every built-in
// runtime has a RUNTIME_IMAGE_* mapping, and that no unknown runtime does.
func TestManagedRuntimeImagesCoverAllBuiltInRuntimes(t *testing.T) {
	test := support.NewTest(t)

	for _, expected := range ExpectedRuntimes {
		_, ok := managedRuntimeImages[expected.Name]
		test.Expect(ok).To(gomega.BeTrue(),
			"Built-in runtime %q has no RUNTIME_IMAGE_* mapping; add it to managedRuntimeImages in utils_trainingruntime.go", expected.Name)
	}
	test.Expect(managedRuntimeImages).To(gomega.HaveLen(len(ExpectedRuntimes)),
		"managedRuntimeImages contains entries that are not built-in runtimes")
}

func TestManagedRuntimeImage(t *testing.T) {
	test := support.NewTest(t)

	cudaImage := "registry.example.com/odh-th-torch-cuda-py312:tag"
	t.Setenv(support.RuntimeImageCUDAEnvVar, cudaImage)
	t.Setenv(support.RuntimeImageROCmEnvVar, "")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageModelOptEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")

	testCases := []struct {
		name          string
		runtimeName   string
		expectedImage string
		expectedSet   bool
	}{
		{name: "CUDA runtime uses the CUDA image", runtimeName: DefaultClusterTrainingRuntimeCUDA, expectedImage: cudaImage, expectedSet: true},
		{name: "Training Hub runtime uses the CUDA image", runtimeName: DefaultTrainingHubRuntimeCUDA, expectedImage: cudaImage, expectedSet: true},
		{name: "OpenMPI CUDA runtime uses the CUDA image", runtimeName: DefaultClusterTrainingRuntimeOpenMPICUDA, expectedImage: cudaImage, expectedSet: true},
		{name: "CPU runtime has no image when RUNTIME_IMAGE_CPU is unset", runtimeName: DefaultClusterTrainingRuntimeCPU, expectedImage: "", expectedSet: false},
		{name: "speculator runtime has no image when RUNTIME_IMAGE_MODEL_OPT is unset", runtimeName: DefaultSpeculatorvLLMExtractRuntimeCUDA, expectedImage: "", expectedSet: false},
		{name: "unknown runtime is not managed", runtimeName: "not-a-builtin-runtime", expectedImage: "", expectedSet: false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			image, set := ManagedRuntimeImage(tc.runtimeName)
			test.Expect(image).To(gomega.Equal(tc.expectedImage))
			test.Expect(set).To(gomega.Equal(tc.expectedSet))
		})
	}
}

func TestCreateManagedTrainingRuntimeMirrorsInstalledCTR(t *testing.T) {
	test := support.NewTest(t)

	image := "registry.example.com/odh-th-torch-cuda-py312:tag"
	t.Setenv(support.RuntimeImageCUDAEnvVar, image)
	t.Setenv(support.RuntimeImageROCmEnvVar, "")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageModelOptEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")

	installedImage := "registry.redhat.io/rhoai/odh-th-torch-cuda-py312@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	ctr := &trainerv1alpha1.ClusterTrainingRuntime{
		ObjectMeta: metav1.ObjectMeta{
			Name: DefaultClusterTrainingRuntimeCUDA,
			Labels: map[string]string{
				"trainer.kubeflow.org/framework": "torch",
			},
		},
		Spec: trainerv1alpha1.TrainingRuntimeSpec{
			MLPolicy: &trainerv1alpha1.MLPolicy{
				NumNodes: support.Ptr(int32(1)),
				MLPolicySource: trainerv1alpha1.MLPolicySource{
					Torch: &trainerv1alpha1.TorchMLPolicySource{},
				},
			},
			Template: trainerv1alpha1.JobSetTemplateSpec{
				Spec: jobsetv1alpha2.JobSetSpec{
					ReplicatedJobs: []jobsetv1alpha2.ReplicatedJob{
						{
							Name: "node",
							Template: batchv1.JobTemplateSpec{
								Spec: batchv1.JobSpec{
									Template: corev1.PodTemplateSpec{
										Spec: corev1.PodSpec{
											Containers: []corev1.Container{
												{
													Name:  "node",
													Image: installedImage,
													Env:   []corev1.EnvVar{{Name: "FOO", Value: "bar"}},
												},
											},
										},
									},
								},
							},
						},
					},
				},
			},
		},
	}
	_, err := test.Client().Trainer().TrainerV1alpha1().ClusterTrainingRuntimes().Create(test.Ctx(), ctr, metav1.CreateOptions{})
	test.Expect(err).NotTo(gomega.HaveOccurred())

	runtime := CreateManagedTrainingRuntime(test, "ns-1", DefaultClusterTrainingRuntimeCUDA)
	test.Expect(runtime).NotTo(gomega.BeNil())
	test.Expect(runtime.GenerateName).To(gomega.Equal(DefaultClusterTrainingRuntimeCUDA + "-"))
	test.Expect(runtime.Labels).To(gomega.HaveKeyWithValue("trainer.kubeflow.org/framework", "torch"))

	// The spec mirrors the installed CTR, with only the trainer container image replaced.
	containers := runtime.Spec.Template.Spec.ReplicatedJobs[0].Template.Spec.Template.Spec.Containers
	test.Expect(containers).To(gomega.HaveLen(1))
	test.Expect(containers[0].Image).To(gomega.Equal(image))
	test.Expect(containers[0].Env).To(gomega.Equal([]corev1.EnvVar{{Name: "FOO", Value: "bar"}}))
	test.Expect(runtime.Spec.MLPolicy).To(gomega.Equal(ctr.Spec.MLPolicy))

	// The installed CTR must not be mutated by the image replacement.
	test.Expect(ctr.Spec.Template.Spec.ReplicatedJobs[0].Template.Spec.Template.Spec.Containers[0].Image).To(gomega.Equal(installedImage))
}

func TestEnsureTrainingRuntimeNameMirrorsSpeculatorCTR(t *testing.T) {
	test := support.NewTest(t)

	modelOptImage := "registry.example.com/speculator:tag"
	vllmImage := "registry.example.com/vllm:tag"
	t.Setenv(support.RuntimeImageModelOptEnvVar, modelOptImage)
	t.Setenv(support.RuntimeImageVLLMEnvVar, vllmImage)
	t.Setenv(support.RuntimeImageCUDAEnvVar, "")
	t.Setenv(support.RuntimeImageROCmEnvVar, "")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")

	ctr := &trainerv1alpha1.ClusterTrainingRuntime{
		ObjectMeta: metav1.ObjectMeta{
			Name: DefaultSpeculatorvLLMExtractRuntimeCUDA,
			Labels: map[string]string{
				"trainer.kubeflow.org/framework": "torch",
			},
		},
		Spec: trainerv1alpha1.TrainingRuntimeSpec{
			Template: trainerv1alpha1.JobSetTemplateSpec{
				Spec: jobsetv1alpha2.JobSetSpec{
					ReplicatedJobs: []jobsetv1alpha2.ReplicatedJob{
						{
							Name: "node",
							Template: batchv1.JobTemplateSpec{
								Spec: batchv1.JobSpec{
									Template: corev1.PodTemplateSpec{
										Spec: corev1.PodSpec{
											InitContainers: []corev1.Container{
												{Name: "vllm-sidecar", Image: "registry.redhat.io/rhoai/vllm-cuda-rhel9@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
											},
											Containers: []corev1.Container{
												{Name: "node", Image: "registry.redhat.io/rhoai/model-opt-cuda@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
											},
										},
									},
								},
							},
						},
					},
				},
			},
		},
	}
	_, err := test.Client().Trainer().TrainerV1alpha1().ClusterTrainingRuntimes().Create(test.Ctx(), ctr, metav1.CreateOptions{})
	test.Expect(err).NotTo(gomega.HaveOccurred())

	// Go through EnsureTrainingRuntimeName to cover its managed branch: the
	// returned name must reference the created namespaced runtime.
	runtimeName := EnsureTrainingRuntimeName(test, "ns-1", DefaultSpeculatorvLLMExtractRuntimeCUDA)

	created, err := test.Client().Trainer().TrainerV1alpha1().TrainingRuntimes("ns-1").List(test.Ctx(), metav1.ListOptions{})
	test.Expect(err).NotTo(gomega.HaveOccurred())
	test.Expect(created.Items).To(gomega.HaveLen(1))
	test.Expect(runtimeName).To(gomega.Equal(created.Items[0].Name))

	// Both the main container and the vLLM sidecar init container are replaced
	// with their managed images.
	podSpec := created.Items[0].Spec.Template.Spec.ReplicatedJobs[0].Template.Spec.Template.Spec
	test.Expect(podSpec.Containers[0].Image).To(gomega.Equal(modelOptImage))
	test.Expect(podSpec.InitContainers[0].Image).To(gomega.Equal(vllmImage))
}

func TestGetSidecarImageFromClusterTrainingRuntimeManagedOverride(t *testing.T) {
	test := support.NewTest(t)

	vllmImage := "registry.example.com/vllm:tag"
	t.Setenv(support.RuntimeImageVLLMEnvVar, vllmImage)

	// When the replacement image is provided, it comes from the environment
	// even though no ClusterTrainingRuntime exists on the (fake) cluster.
	sidecarImage, err := GetSidecarImageFromClusterTrainingRuntime(test, DefaultSpeculatorvLLMExtractRuntimeCUDA, "vllm-sidecar")
	test.Expect(err).NotTo(gomega.HaveOccurred())
	test.Expect(sidecarImage).To(gomega.Equal(vllmImage))
}

func TestGetImageFromClusterTrainingRuntimeManagedOverride(t *testing.T) {
	test := support.NewTest(t)

	image := "registry.example.com/odh-th-torch-cuda-py312:tag"
	t.Setenv(support.RuntimeImageCUDAEnvVar, image)
	t.Setenv(support.RuntimeImageROCmEnvVar, "")
	t.Setenv(support.RuntimeImageCPUEnvVar, "")
	t.Setenv(support.RuntimeImageModelOptEnvVar, "")
	t.Setenv(support.RuntimeImageVLLMEnvVar, "")

	// When the runtime's image is provided, it comes from the environment even
	// though no ClusterTrainingRuntime exists on the (fake) cluster.
	foundImage, err := GetImageFromClusterTrainingRuntime(test, DefaultClusterTrainingRuntimeCUDA)
	test.Expect(err).NotTo(gomega.HaveOccurred())
	test.Expect(foundImage).To(gomega.Equal(image))
}
