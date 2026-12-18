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
	"sort"
	"strings"
	"testing"
	"time"

	trainerv1alpha1 "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"
	. "github.com/onsi/gomega"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	. "github.com/opendatahub-io/trainer/rhoai/tests/common"
	. "github.com/opendatahub-io/trainer/rhoai/tests/common/support"
)

const (
	imagePullTimeout             = 20 * time.Second
	imagePullObservationInterval = 500 * time.Millisecond
)

type imagePullObservation int

const (
	imagePullObservationNone imagePullObservation = iota
	imagePullObservationStarted
	imagePullObservationFailed
)

type imagePullState struct {
	image         string
	runtimeNames  []string
	podName       string
	pullObserved  bool
	failureReason string
}

// TestClusterTrainingRuntimeImagesCanBePulled verifies that every image referenced by an installed
// ClusterTrainingRuntime reaches the kubelet image-pull path. It intentionally does not wait for
// large image downloads to complete so the test remains suitable for disconnected smoke testing.
func TestClusterTrainingRuntimeImagesCanBePulled(t *testing.T) {
	Tags(t, Smoke)
	test := With(t)
	deadline := time.Now().Add(imagePullTimeout)

	runtimeList, err := test.Client().Trainer().TrainerV1alpha1().ClusterTrainingRuntimes().List(
		test.Ctx(),
		metav1.ListOptions{},
	)
	test.Expect(err).NotTo(HaveOccurred(), "Failed to list ClusterTrainingRuntimes")
	test.Expect(runtimeList.Items).NotTo(BeEmpty(), "No ClusterTrainingRuntimes found")

	images := imagesFromClusterTrainingRuntimes(runtimeList.Items)
	test.Expect(images).NotTo(BeEmpty(), "No images found in installed ClusterTrainingRuntimes")

	namespace := test.NewTestNamespace().Name
	states := make(map[types.UID]*imagePullState, len(images))
	for _, image := range sortedImages(images) {
		pod := CreatePod(test, namespace, newImagePullPod(image))
		states[pod.UID] = &imagePullState{
			image:        image,
			runtimeNames: images[image],
			podName:      pod.Name,
		}
		test.T().Logf("Checking image %q referenced by ClusterTrainingRuntimes %v", image, images[image])
	}

	waitForImagePulls(test, namespace, states, deadline)
	test.T().Logf("All %d unique ClusterTrainingRuntime images started pulling successfully", len(states))
}

func imagesFromClusterTrainingRuntimes(runtimes []trainerv1alpha1.ClusterTrainingRuntime) map[string][]string {
	imageRuntimes := make(map[string]map[string]struct{})
	for _, runtime := range runtimes {
		for _, replicatedJob := range runtime.Spec.Template.Spec.ReplicatedJobs {
			podSpec := replicatedJob.Template.Spec.Template.Spec
			for _, container := range podSpec.InitContainers {
				addRuntimeImage(imageRuntimes, container.Image, runtime.Name)
			}
			for _, container := range podSpec.Containers {
				addRuntimeImage(imageRuntimes, container.Image, runtime.Name)
			}
			for _, container := range podSpec.EphemeralContainers {
				addRuntimeImage(imageRuntimes, container.Image, runtime.Name)
			}
		}
	}

	result := make(map[string][]string, len(imageRuntimes))
	for image, runtimeNames := range imageRuntimes {
		for runtimeName := range runtimeNames {
			result[image] = append(result[image], runtimeName)
		}
		sort.Strings(result[image])
	}
	return result
}

func addRuntimeImage(images map[string]map[string]struct{}, image, runtimeName string) {
	image = strings.TrimSpace(image)
	if image == "" {
		return
	}
	if images[image] == nil {
		images[image] = make(map[string]struct{})
	}
	images[image][runtimeName] = struct{}{}
}

func sortedImages(images map[string][]string) []string {
	result := make([]string, 0, len(images))
	for image := range images {
		result = append(result, image)
	}
	sort.Strings(result)
	return result
}

func newImagePullPod(image string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			GenerateName: "runtime-image-pull-",
		},
		Spec: corev1.PodSpec{
			AutomountServiceAccountToken:  Ptr(false),
			RestartPolicy:                 corev1.RestartPolicyNever,
			TerminationGracePeriodSeconds: Ptr(int64(0)),
			Containers: []corev1.Container{
				{
					Name:            "image-pull",
					Image:           image,
					ImagePullPolicy: corev1.PullAlways,
					Command:         []string{"/bin/sh", "-c", "sleep 30"},
				},
			},
		},
	}
}

func waitForImagePulls(test Test, namespace string, states map[types.UID]*imagePullState, deadline time.Time) {
	test.T().Helper()

	for time.Now().Before(deadline) {
		events, err := test.Client().Core().CoreV1().Events(namespace).List(test.Ctx(), metav1.ListOptions{})
		test.Expect(err).NotTo(HaveOccurred(), "Failed to list events in namespace %s", namespace)
		for _, event := range events.Items {
			state, found := states[event.InvolvedObject.UID]
			if !found {
				continue
			}
			observation, reason := classifyImagePullEvent(event)
			switch observation {
			case imagePullObservationStarted:
				state.pullObserved = true
			case imagePullObservationFailed:
				state.failureReason = reason
			}
		}

		pods, err := test.Client().Core().CoreV1().Pods(namespace).List(test.Ctx(), metav1.ListOptions{})
		test.Expect(err).NotTo(HaveOccurred(), "Failed to list image-pull pods in namespace %s", namespace)
		for index := range pods.Items {
			state, found := states[pods.Items[index].UID]
			if !found || state.failureReason != "" {
				continue
			}
			state.failureReason = imagePullFailureFromPod(&pods.Items[index])
		}

		for _, state := range states {
			if state.failureReason != "" {
				test.T().Fatalf(
					"Failed to pull image %q for ClusterTrainingRuntimes %v using pod %s/%s: %s",
					state.image,
					state.runtimeNames,
					namespace,
					state.podName,
					state.failureReason,
				)
			}
		}

		time.Sleep(imagePullObservationInterval)
	}

	timedOut := make([]string, 0)
	for _, state := range states {
		if !state.pullObserved {
			timedOut = append(timedOut, fmt.Sprintf("%s (ClusterTrainingRuntimes %v)", state.image, state.runtimeNames))
		}
	}
	if len(timedOut) == 0 {
		return
	}
	sort.Strings(timedOut)
	test.T().Fatalf("Timed out after %s waiting for image pulls to start: %v", imagePullTimeout, timedOut)
}

func classifyImagePullEvent(event corev1.Event) (imagePullObservation, string) {
	reason := strings.ToLower(event.Reason)
	message := strings.ToLower(event.Message)

	if reason == "pulling" || reason == "pulled" {
		return imagePullObservationStarted, ""
	}

	knownFailureReason := reason == "failedtoretrieveimagepullsecret" ||
		reason == "inspectfailed" ||
		reason == "invalidimagename" ||
		strings.Contains(reason, "imagepull")
	imageFailureMessage := strings.Contains(message, "pull image") ||
		strings.Contains(message, "pulling image") ||
		strings.Contains(message, "image pull") ||
		strings.Contains(message, "image reference")
	if knownFailureReason || ((reason == "failed" || reason == "backoff") && imageFailureMessage) {
		return imagePullObservationFailed, fmt.Sprintf("event reason=%s message=%s", event.Reason, event.Message)
	}

	return imagePullObservationNone, ""
}

func imagePullFailureFromPod(pod *corev1.Pod) string {
	statuses := append([]corev1.ContainerStatus{}, pod.Status.InitContainerStatuses...)
	statuses = append(statuses, pod.Status.ContainerStatuses...)
	for _, status := range statuses {
		if status.State.Waiting == nil {
			continue
		}
		switch status.State.Waiting.Reason {
		case "ErrImagePull", "ImagePullBackOff", "InvalidImageName":
			return fmt.Sprintf(
				"container %s is waiting with reason=%s message=%s",
				status.Name,
				status.State.Waiting.Reason,
				status.State.Waiting.Message,
			)
		}
	}
	return ""
}
