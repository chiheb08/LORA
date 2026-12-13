#!/usr/bin/env bash
# Build lora-train and lora-chat, push both images, and upload both Helm charts.
# Tokens stay in the environment. This script does not write them into the repo.
#
# Required:
#   JFROG_HOST    registry hostname, no scheme, for example jfrog.example
#   JFROG_USER
#   JFROG_TOKEN
# Optional:
#   VERSION            image tag and chart version (default 0.1.0)
#   JFROG_DOCKER_REPO  Docker repository key behind the virtual host (default docker)
#   JFROG_HELM_REPO    local Helm repository key (default helm-local)
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

: "${JFROG_HOST:?Set JFROG_HOST to the Artifactory Docker hostname}"
: "${JFROG_USER:?Set JFROG_USER}"
: "${JFROG_TOKEN:?Set JFROG_TOKEN}"

version=${VERSION:-0.1.0}
docker_repo=${JFROG_DOCKER_REPO:-docker}
helm_repo=${JFROG_HELM_REPO:-helm-local}
registry="${JFROG_HOST}/${docker_repo}"

echo "Building lora-train:${version} and lora-chat:${version}"
docker build -t "lora-train:${version}" .
docker build -f chat/Dockerfile --build-arg "TRAIN_IMAGE=lora-train:${version}" -t "lora-chat:${version}" .

echo "Logging in to ${JFROG_HOST}"
printf '%s' "$JFROG_TOKEN" | docker login "$JFROG_HOST" --username "$JFROG_USER" --password-stdin

for name in lora-train lora-chat; do
  docker tag "${name}:${version}" "${registry}/${name}:${version}"
  docker push "${registry}/${name}:${version}"
done

echo "Packaging charts"
rm -f "lora-train-${version}.tgz" "lora-chat-${version}.tgz"
helm package charts/lora-train charts/lora-chat --version "$version" --app-version "$version"

for chart in "lora-train-${version}.tgz" "lora-chat-${version}.tgz"; do
  echo "Uploading ${chart} to ${helm_repo}"
  curl --fail --silent --show-error \
    --user "${JFROG_USER}:${JFROG_TOKEN}" \
    -T "$chart" \
    "https://${JFROG_HOST}/artifactory/${helm_repo}/${chart}"
  rm -f "$chart"
done

echo "Published ${version}"
echo "Cluster pull secret, once per namespace:"
echo "  kubectl create secret docker-registry jfrog-pull --docker-server=${JFROG_HOST} --docker-username=\$JFROG_USER --docker-password=\$JFROG_TOKEN"
echo "Helm repo:"
echo "  helm repo add jfrog https://${JFROG_HOST}/artifactory/${helm_repo} --username \$JFROG_USER --password \$JFROG_TOKEN"
