/*
Copyright 2026 The Kubeflow Authors.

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

package webhooks

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	admissionv1 "k8s.io/api/admission/v1"
	authenticationv1 "k8s.io/api/authentication/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"
)

type fakeSecretAccessReviewer struct {
	allowed  map[string]bool
	reason   string
	err      error
	reviewed []string
}

func (r *fakeSecretAccessReviewer) Review(
	_ context.Context,
	_ authenticationv1.UserInfo,
	_ string,
	secretName string,
) (bool, string, error) {
	r.reviewed = append(r.reviewed, secretName)
	return r.allowed[secretName], r.reason, r.err
}

func TestValidateSecretKeyRefAccess(t *testing.T) {
	env := []corev1.EnvVar{
		{
			Name: "FIRST",
			ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{
				LocalObjectReference: corev1.LocalObjectReference{Name: "training-credentials"},
				Key:                  "token",
			}},
		},
		{
			Name: "SECOND",
			ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{
				LocalObjectReference: corev1.LocalObjectReference{Name: "training-credentials"},
				Key:                  "endpoint",
			}},
		},
	}

	t.Run("allows authorized user and deduplicates reviews", func(t *testing.T) {
		reviewer := &fakeSecretAccessReviewer{allowed: map[string]bool{"training-credentials": true}}
		errs := validateSecretKeyRefAccess(
			admissionContext("alice"),
			reviewer,
			"team-a",
			secretReferenceSource{value: env, path: field.NewPath("spec", "trainer", "env")},
		)
		if len(errs) != 0 {
			t.Fatalf("expected access to be allowed, got %v", errs)
		}
		if len(reviewer.reviewed) != 1 || reviewer.reviewed[0] != "training-credentials" {
			t.Fatalf("expected one review for training-credentials, got %v", reviewer.reviewed)
		}
	})

	t.Run("rejects unauthorized user at every reference", func(t *testing.T) {
		reviewer := &fakeSecretAccessReviewer{
			allowed: map[string]bool{"training-credentials": false},
			reason:  "RBAC denied",
		}
		errs := validateSecretKeyRefAccess(
			admissionContext("alice"),
			reviewer,
			"team-a",
			secretReferenceSource{value: env, path: field.NewPath("spec", "trainer", "env")},
		)
		if len(errs) != 2 {
			t.Fatalf("expected two forbidden fields, got %v", errs)
		}
		for _, err := range errs {
			if err.Type != field.ErrorTypeForbidden || !strings.Contains(err.Detail, "RBAC denied") {
				t.Errorf("expected RBAC denial, got %v", err)
			}
		}
	})

	t.Run("fails closed when authorization cannot be evaluated", func(t *testing.T) {
		reviewer := &fakeSecretAccessReviewer{
			allowed: map[string]bool{},
			err:     errors.New("authorization API unavailable"),
		}
		errs := validateSecretKeyRefAccess(
			admissionContext("alice"),
			reviewer,
			"team-a",
			secretReferenceSource{value: env[:1], path: field.NewPath("spec", "trainer", "env")},
		)
		if len(errs) != 1 || errs[0].Type != field.ErrorTypeInternal {
			t.Fatalf("expected internal error, got %v", errs)
		}
	})
}

func TestFindSecretKeyReferences(t *testing.T) {
	spec := map[string]any{
		"trainer": map[string]any{
			"env": []any{
				map[string]any{"valueFrom": map[string]any{"secretKeyRef": map[string]any{"name": "trainer-secret"}}},
				map[string]any{"value": "not-a-secret"},
			},
		},
		"initializer": map[string]any{
			"dataset": map[string]any{
				"env": []any{map[string]any{"valueFrom": map[string]any{"secretKeyRef": map[string]any{"name": "dataset-secret"}}}},
			},
		},
	}

	refs, err := findSecretKeyReferences(spec, field.NewPath("spec"))
	if err != nil {
		t.Fatal(err)
	}
	names := []string{refs[0].name, refs[1].name}
	if !slices.Equal(names, []string{"dataset-secret", "trainer-secret"}) {
		t.Fatalf("unexpected references: %v", names)
	}
}

func admissionContext(username string) context.Context {
	return admission.NewContextWithRequest(context.Background(), admission.Request{
		AdmissionRequest: admissionv1.AdmissionRequest{
			UserInfo: authenticationv1.UserInfo{Username: username},
		},
	})
}
