FROM golang:1.26

ARG OPENSHIFT_CLIENT_VERSION=stable-4.18

ENV KUBECONFIG=/trainer/rhoai/tests/.kube/config

WORKDIR /trainer

RUN wget -q "https://mirror.openshift.com/pub/openshift-v4/clients/ocp/${OPENSHIFT_CLIENT_VERSION}/openshift-client-linux.tar.gz" \
        -P /tmp/oc-client \
    && tar -xf /tmp/oc-client/openshift-client-linux.tar.gz -C /tmp/oc-client \
    && install /tmp/oc-client/oc /usr/local/bin/oc \
    && rm -rf /tmp/oc-client

# The test module replaces github.com/kubeflow/trainer/v2 with the repository
# root, so keep the parent module and the imported API/client packages in the
# image alongside the tests.
COPY go.mod go.sum ./
COPY pkg/apis/trainer ./pkg/apis/trainer
COPY pkg/client ./pkg/client
COPY rhoai/tests ./rhoai/tests

RUN cd rhoai/tests \
    && go mod download \
    && go install gotest.tools/gotestsum@v1.13.0

WORKDIR /trainer/rhoai/tests

ENTRYPOINT ["bash", "image/run-test.sh"]
