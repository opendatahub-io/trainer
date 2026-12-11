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
	"encoding/json"
	"fmt"
	"sort"

	authenticationv1 "k8s.io/api/authentication/v1"
	authorizationv1 "k8s.io/api/authorization/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/webhook/admission"

	trainer "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"
)

type secretAccessReviewer interface {
	Review(context.Context, authenticationv1.UserInfo, string, string) (bool, string, error)
}

type subjectAccessReviewer struct {
	client client.Client
}

func (r *subjectAccessReviewer) Review(
	ctx context.Context,
	user authenticationv1.UserInfo,
	namespace string,
	secretName string,
) (bool, string, error) {
	extra := make(map[string]authorizationv1.ExtraValue, len(user.Extra))
	for key, values := range user.Extra {
		extra[key] = authorizationv1.ExtraValue(values)
	}

	review := &authorizationv1.SubjectAccessReview{
		Spec: authorizationv1.SubjectAccessReviewSpec{
			User:   user.Username,
			UID:    user.UID,
			Groups: user.Groups,
			Extra:  extra,
			ResourceAttributes: &authorizationv1.ResourceAttributes{
				Namespace: namespace,
				Verb:      "get",
				Group:     "",
				Resource:  "secrets",
				Name:      secretName,
			},
		},
	}
	if err := r.client.Create(ctx, review); err != nil {
		return false, "", fmt.Errorf("create SubjectAccessReview: %w", err)
	}
	if review.Status.EvaluationError != "" {
		return false, review.Status.Reason, fmt.Errorf("evaluate SubjectAccessReview: %s", review.Status.EvaluationError)
	}
	return review.Status.Allowed, review.Status.Reason, nil
}

type secretReferenceSource struct {
	value any
	path  *field.Path
}

type secretKeyReference struct {
	name string
	path *field.Path
}

func validateTrainJobSpecSecretAccess(
	ctx context.Context,
	k8sClient client.Client,
	reviewer secretAccessReviewer,
	namespace string,
	spec trainer.TrainJobSpec,
	specPath *field.Path,
) field.ErrorList {
	sources := []secretReferenceSource{{value: spec, path: specPath}}
	runtimePath := specPath.Child("runtimeRef")
	if k8sClient == nil {
		return field.ErrorList{field.InternalError(runtimePath, fmt.Errorf("Kubernetes client is not configured"))}
	}

	switch ptr.Deref(spec.RuntimeRef.Kind, trainer.ClusterTrainingRuntimeKind) {
	case trainer.TrainingRuntimeKind:
		runtime := &trainer.TrainingRuntime{}
		if err := k8sClient.Get(ctx, types.NamespacedName{Namespace: namespace, Name: spec.RuntimeRef.Name}, runtime); err != nil {
			if apierrors.IsNotFound(err) {
				return field.ErrorList{field.NotFound(runtimePath, spec.RuntimeRef.Name)}
			}
			return field.ErrorList{field.InternalError(runtimePath, fmt.Errorf("get referenced TrainingRuntime: %w", err))}
		}
		sources = append(sources, secretReferenceSource{value: runtime.Spec, path: runtimePath})
	case trainer.ClusterTrainingRuntimeKind:
		runtime := &trainer.ClusterTrainingRuntime{}
		if err := k8sClient.Get(ctx, types.NamespacedName{Name: spec.RuntimeRef.Name}, runtime); err != nil {
			if apierrors.IsNotFound(err) {
				return field.ErrorList{field.NotFound(runtimePath, spec.RuntimeRef.Name)}
			}
			return field.ErrorList{field.InternalError(runtimePath, fmt.Errorf("get referenced ClusterTrainingRuntime: %w", err))}
		}
		sources = append(sources, secretReferenceSource{value: runtime.Spec, path: runtimePath})
	}

	return validateSecretKeyRefAccess(ctx, reviewer, namespace, sources...)
}

func validateSecretKeyRefAccess(
	ctx context.Context,
	reviewer secretAccessReviewer,
	namespace string,
	sources ...secretReferenceSource,
) field.ErrorList {
	var references []secretKeyReference
	for _, source := range sources {
		refs, err := findSecretKeyReferences(source.value, source.path)
		if err != nil {
			return field.ErrorList{field.InternalError(source.path, err)}
		}
		references = append(references, refs...)
	}
	if len(references) == 0 {
		return nil
	}

	request, err := admission.RequestFromContext(ctx)
	if err != nil {
		return field.ErrorList{field.InternalError(references[0].path, fmt.Errorf("read admission request: %w", err))}
	}
	if reviewer == nil {
		return field.ErrorList{field.InternalError(references[0].path, fmt.Errorf("Secret access reviewer is not configured"))}
	}

	results := make(map[string]struct {
		allowed bool
		reason  string
		err     error
	})
	for _, ref := range references {
		if _, found := results[ref.name]; found {
			continue
		}
		allowed, reason, reviewErr := reviewer.Review(ctx, request.UserInfo, namespace, ref.name)
		results[ref.name] = struct {
			allowed bool
			reason  string
			err     error
		}{allowed: allowed, reason: reason, err: reviewErr}
	}

	var allErrs field.ErrorList
	for _, ref := range references {
		result := results[ref.name]
		if result.err != nil {
			allErrs = append(allErrs, field.InternalError(ref.path, result.err))
			continue
		}
		if !result.allowed {
			scope := fmt.Sprintf("in namespace %q", namespace)
			if namespace == "" {
				scope = "across all namespaces"
			}
			detail := fmt.Sprintf(
				"requesting user %q must have get permission for Secret %q %s",
				request.UserInfo.Username,
				ref.name,
				scope,
			)
			if result.reason != "" {
				detail += ": " + result.reason
			}
			allErrs = append(allErrs, field.Forbidden(ref.path, detail))
		}
	}
	return allErrs
}

func findSecretKeyReferences(value any, root *field.Path) ([]secretKeyReference, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, fmt.Errorf("marshal object for Secret reference validation: %w", err)
	}
	var decoded any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		return nil, fmt.Errorf("decode object for Secret reference validation: %w", err)
	}

	var references []secretKeyReference
	visitSecretKeyReferences(decoded, root, &references)
	sort.Slice(references, func(i, j int) bool {
		return references[i].path.String() < references[j].path.String()
	})
	return references, nil
}

func visitSecretKeyReferences(value any, path *field.Path, references *[]secretKeyReference) {
	switch typed := value.(type) {
	case map[string]any:
		keys := make([]string, 0, len(typed))
		for key := range typed {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			child := typed[key]
			childPath := path.Child(key)
			if key == "secretKeyRef" {
				if secretRef, ok := child.(map[string]any); ok {
					if name, ok := secretRef["name"].(string); ok && name != "" {
						*references = append(*references, secretKeyReference{name: name, path: childPath})
					}
				}
			}
			visitSecretKeyReferences(child, childPath, references)
		}
	case []any:
		for i, child := range typed {
			visitSecretKeyReferences(child, path.Index(i), references)
		}
	}
}
