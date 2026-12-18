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
	"fmt"
	"reflect"
	"strings"
	"testing"

	trainerv1alpha1 "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	jobsetv1alpha2 "sigs.k8s.io/jobset/api/jobset/v1alpha2"
)

func TestImagesFromClusterTrainingRuntimes(t *testing.T) {
	runtimes := []trainerv1alpha1.ClusterTrainingRuntime{
		newRuntimeWithImages("runtime-a", []string{"image-a", "shared-image"}, []string{"init-image"}, []string{"debug-image"}),
		newRuntimeWithImages("runtime-b", []string{"shared-image", " "}, nil, nil),
	}

	images := imagesFromClusterTrainingRuntimes(runtimes)
	want := map[string][]string{
		"debug-image":  {"runtime-a"},
		"image-a":      {"runtime-a"},
		"init-image":   {"runtime-a"},
		"shared-image": {"runtime-a", "runtime-b"},
	}

	if !reflect.DeepEqual(images, want) {
		t.Fatalf("imagesFromClusterTrainingRuntimes() = %v, want %v", images, want)
	}
}

func TestClassifyImagePullEvent(t *testing.T) {
	testCases := map[string]struct {
		event corev1.Event
		want  imagePullObservation
	}{
		"pulling": {
			event: corev1.Event{Reason: "Pulling", Message: "Pulling image"},
			want:  imagePullObservationStarted,
		},
		"pulled": {
			event: corev1.Event{Reason: "Pulled", Message: "Successfully pulled image"},
			want:  imagePullObservationStarted,
		},
		"failed pull": {
			event: corev1.Event{Reason: "Failed", Message: "Failed to pull image"},
			want:  imagePullObservationFailed,
		},
		"pull backoff": {
			event: corev1.Event{Reason: "BackOff", Message: "Back-off pulling image"},
			want:  imagePullObservationFailed,
		},
		"unrelated warning": {
			event: corev1.Event{Reason: "FailedMount", Message: "Unable to attach volume"},
			want:  imagePullObservationNone,
		},
	}

	for name, testCase := range testCases {
		t.Run(name, func(t *testing.T) {
			got, _ := classifyImagePullEvent(testCase.event)
			if got != testCase.want {
				t.Fatalf("classifyImagePullEvent() = %v, want %v", got, testCase.want)
			}
		})
	}
}

func TestImagePullFailureFromPod(t *testing.T) {
	pod := &corev1.Pod{
		Status: corev1.PodStatus{
			ContainerStatuses: []corev1.ContainerStatus{
				{
					Name: "image-pull",
					State: corev1.ContainerState{
						Waiting: &corev1.ContainerStateWaiting{
							Reason:  "ImagePullBackOff",
							Message: "Back-off pulling image",
						},
					},
				},
			},
		},
	}

	if reason := imagePullFailureFromPod(pod); !strings.Contains(reason, "ImagePullBackOff") {
		t.Fatalf("imagePullFailureFromPod() = %q, want ImagePullBackOff failure", reason)
	}

	pod.Status.ContainerStatuses[0].State.Waiting.Reason = "ContainerCreating"
	if reason := imagePullFailureFromPod(pod); reason != "" {
		t.Fatalf("imagePullFailureFromPod() = %q, want no failure", reason)
	}
}

func TestNewImagePullPod(t *testing.T) {
	pod := newImagePullPod("registry.example.com/runtime@sha256:1234")
	if pod.GenerateName != "runtime-image-pull-" {
		t.Fatalf("newImagePullPod() GenerateName = %q, want runtime-image-pull-", pod.GenerateName)
	}
	if len(pod.Spec.Containers) != 1 {
		t.Fatalf("newImagePullPod() has %d containers, want 1", len(pod.Spec.Containers))
	}
	container := pod.Spec.Containers[0]
	if container.ImagePullPolicy != corev1.PullAlways {
		t.Fatalf("newImagePullPod() ImagePullPolicy = %q, want %q", container.ImagePullPolicy, corev1.PullAlways)
	}
	if container.Image != "registry.example.com/runtime@sha256:1234" {
		t.Fatalf("newImagePullPod() Image = %q", container.Image)
	}
}

func newRuntimeWithImages(name string, images, initImages, ephemeralImages []string) trainerv1alpha1.ClusterTrainingRuntime {
	containers := make([]corev1.Container, 0, len(images))
	for index, image := range images {
		containers = append(containers, corev1.Container{Name: fmt.Sprintf("container-%d", index), Image: image})
	}
	initContainers := make([]corev1.Container, 0, len(initImages))
	for index, image := range initImages {
		initContainers = append(initContainers, corev1.Container{Name: fmt.Sprintf("init-%d", index), Image: image})
	}
	ephemeralContainers := make([]corev1.EphemeralContainer, 0, len(ephemeralImages))
	for index, image := range ephemeralImages {
		ephemeralContainers = append(ephemeralContainers, corev1.EphemeralContainer{
			EphemeralContainerCommon: corev1.EphemeralContainerCommon{
				Name:  fmt.Sprintf("ephemeral-%d", index),
				Image: image,
			},
		})
	}

	return trainerv1alpha1.ClusterTrainingRuntime{
		ObjectMeta: metav1.ObjectMeta{Name: name},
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
											Containers:          containers,
											InitContainers:      initContainers,
											EphemeralContainers: ephemeralContainers,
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
}
