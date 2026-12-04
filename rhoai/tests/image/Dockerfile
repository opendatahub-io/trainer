# Use the official Go image as a base image
FROM golang:1.26

ENV KUBECONFIG=/trainer/rhoai/tests/.kube/config

# Set the working directory inside the container
WORKDIR /trainer

# Download the latest OpenShift CLI binary
RUN wget -q https://mirror.openshift.com/pub/openshift-v4/clients/ocp/stable-4.18/openshift-client-linux.tar.gz -P oc-client && \
    tar -xf oc-client/openshift-client-linux.tar.gz -C oc-client && \
    cp oc-client/oc /usr/local/bin && \
    rm -rf oc-client/

# Copy the root module and packages referenced by the tests' local replacement.
COPY go.mod go.sum ./
COPY pkg/apis/trainer ./pkg/apis/trainer
COPY pkg/client ./pkg/client

# Set the working directory to the Trainer test module.
WORKDIR /trainer/rhoai/tests

# Copy the test module, download dependencies, and install the test runner.
COPY rhoai/tests/go.mod rhoai/tests/go.sum ./
RUN go mod download && \
    go install gotest.tools/gotestsum@v1.13

# Copy the test source and image entrypoint files.
COPY rhoai/tests/ .
COPY rhoai/tests/image/.env-odh .env-odh
COPY rhoai/tests/image/run-test.sh .

# Command to run the tests
ENTRYPOINT ["bash", "run-test.sh"]
