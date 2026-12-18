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
	jobsetv1alpha2 "sigs.k8s.io/jobset/api/jobset/v1alpha2"

	"github.com/opendatahub-io/trainer/rhoai/tests/common/support"
)

func TestGetImageFromTrainingRuntimeSpec(t *testing.T) {
	test := support.NewTest(t)

	spec := trainerv1alpha1.TrainingRuntimeSpec{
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
											{Name: "node", Image: "registry.example.com/image:tag"},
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

	image, err := GetImageFromTrainingRuntimeSpec(spec)
	test.Expect(err).NotTo(gomega.HaveOccurred())
	test.Expect(image).To(gomega.Equal("registry.example.com/image:tag"))

	_, err = GetImageFromTrainingRuntimeSpec(trainerv1alpha1.TrainingRuntimeSpec{})
	test.Expect(err).To(gomega.HaveOccurred(), "spec without containers must error")
}
