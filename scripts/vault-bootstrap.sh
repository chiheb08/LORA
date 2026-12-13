#!/usr/bin/env bash
# Initialize Vault if needed, unseal it, enable the lora KV v2 engine,
# and teach Kubernetes auth which ServiceAccount may read which path.
# Safe to run again after a restart: a sealed Vault only needs the unseal.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
keys_file="$root/vault/laptop.keys"
ns=vault

vault_exec() {
  kubectl exec -n "$ns" vault-0 -- env \
    VAULT_ADDR=http://127.0.0.1:8200 \
    VAULT_TOKEN="$root_token" \
    "$@"
}

echo "Waiting for the Vault process"
ready=""
for _ in $(seq 1 60); do
  rm -f /tmp/vault-status.json
  kubectl exec -n "$ns" vault-0 -- env VAULT_ADDR=http://127.0.0.1:8200 \
    vault status -format=json > /tmp/vault-status.json 2>/dev/null || true
  if python3 -c 'import json; json.load(open("/tmp/vault-status.json"))' 2>/dev/null; then
    ready=1
    break
  fi
  sleep 3
done
if [ -z "$ready" ]; then
  echo "Vault did not answer. Check: kubectl get pod -n vault" >&2
  exit 1
fi

initialized="$(python3 -c 'import json; print(json.load(open("/tmp/vault-status.json"))["initialized"])')"
if [ "$initialized" != "True" ]; then
  echo "Initializing Vault"
  umask 077
  kubectl exec -n "$ns" vault-0 -- env VAULT_ADDR=http://127.0.0.1:8200 \
    vault operator init -key-shares=1 -key-threshold=1 -format=json > "$keys_file"
  chmod 600 "$keys_file"
fi

if [ ! -f "$keys_file" ]; then
  echo "Vault is already initialized and $keys_file is missing. Unseal needs that file." >&2
  exit 1
fi

unseal_key="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["unseal_keys_b64"][0])' "$keys_file")"
root_token="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["root_token"])' "$keys_file")"

sealed="$(python3 -c 'import json; print(json.load(open("/tmp/vault-status.json"))["sealed"])')"
if [ "$sealed" = "True" ]; then
  echo "Unsealing"
  kubectl exec -n "$ns" vault-0 -- env VAULT_ADDR=http://127.0.0.1:8200 \
    vault operator unseal "$unseal_key" > /dev/null
fi

if ! vault_exec vault secrets list -format=json | grep -q '"lora/"'; then
  echo "Enabling KV v2 at lora/"
  vault_exec vault secrets enable -path=lora -version=2 kv
fi

if ! vault_exec vault auth list -format=json | grep -q '"kubernetes/"'; then
  echo "Enabling Kubernetes auth"
  vault_exec vault auth enable kubernetes
fi

echo "Configuring Kubernetes auth"
kubectl exec -n "$ns" vault-0 -- env \
  VAULT_ADDR=http://127.0.0.1:8200 \
  VAULT_TOKEN="$root_token" \
  sh -c 'vault write auth/kubernetes/config \
    kubernetes_host="https://kubernetes.default.svc:443" \
    token_reviewer_jwt="$(cat /var/run/secrets/kubernetes.io/serviceaccount/token)" \
    kubernetes_ca_cert=@/var/run/secrets/kubernetes.io/serviceaccount/ca.crt' \
  > /dev/null

write_policy() {
  local name="$1"
  kubectl exec -i -n "$ns" vault-0 -- env \
    VAULT_ADDR=http://127.0.0.1:8200 \
    VAULT_TOKEN="$root_token" \
    vault policy write "$name" - < "$root/vault/policies/${name}.hcl" > /dev/null
}

write_role() {
  local name="$1"
  local sa="$2"
  local sa_ns="$3"
  vault_exec vault write "auth/kubernetes/role/${name}" \
    bound_service_account_names="$sa" \
    bound_service_account_namespaces="$sa_ns" \
    audience="vault" \
    policies="$name" \
    ttl="1h" > /dev/null
}

echo "Writing policies and roles"
write_policy lora-chat
write_policy lora-train
write_policy lora-langfuse
write_policy lora-jfrog
write_role lora-chat lora-chat default
write_role lora-train lora-train default
write_role lora-langfuse lora-langfuse langfuse
write_role lora-jfrog lora-jfrog jfrog

echo "Writing secret values"
vault_exec vault kv put lora/chat/langfuse \
  public="pk-lf-laptop-public" \
  secret="sk-lf-laptop-secret" > /dev/null
vault_exec vault kv put lora/langfuse/app \
  nextauth_secret="langfuse-laptop-nextauth-secret" \
  encryption_key="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" \
  salt="bGFuZ2Z1c2UtbGFwdG9wLXNhbHQtdjE=" \
  admin_email="admin@example.com" \
  admin_password="langfuse-laptop" \
  public_key="pk-lf-laptop-public" \
  secret_key="sk-lf-laptop-secret" > /dev/null
vault_exec vault kv put lora/langfuse/postgres password="langfuse-laptop-pg" > /dev/null
vault_exec vault kv put lora/langfuse/redis password="langfuse-laptop-redis" > /dev/null
vault_exec vault kv put lora/langfuse/clickhouse password="langfuse-laptop-ch" > /dev/null
vault_exec vault kv put lora/langfuse/s3 root_password="langfuse-laptop-minio" > /dev/null
vault_exec vault kv put lora/jfrog/artifactory \
  admin_user="admin" \
  admin_password="password" \
  db_user="artifactory" \
  db_password="artifactory-laptop" \
  master_key="a66ffa61c251b4fff241a5a6e34ea94dc8191986621c7d60426264710495135a" \
  join_key="0c7a24c43a1ee6ddff2354c91dee422a6c175ea621d6cfc95850d478dc4cde29" > /dev/null

if [ -n "${HF_TOKEN:-}" ]; then
  vault_exec vault kv put lora/train/huggingface token="$HF_TOKEN" > /dev/null
fi
if [ -n "${JFROG_TOKEN:-}" ]; then
  vault_exec vault kv put lora/jfrog/registry \
    host="${JFROG_HOST:-}" \
    username="${JFROG_USER:-}" \
    token="$JFROG_TOKEN" > /dev/null
fi

# This Docker Desktop stores the published operator image without an OS
# or architecture, and then refuses to start it. The binary is fine.
# A scratch build records linux/arm64, which this node can run.
repair_operator_image() {
  local digest="sha256:34b46d96bde2663abf6fec2154330c9341d1799a40726f2e295875df55c4d88d"
  local os
  os="$(docker image inspect lora-vault-operator:local --format '{{.Os}}' 2>/dev/null || true)"
  if [ "$os" != "linux" ]; then
    local tmp
    tmp="$(mktemp -d)"
    docker create --name vso-extract "hashicorp/vault-secrets-operator@${digest}" >/dev/null
    docker cp vso-extract:/vault-secrets-operator "$tmp/vault-secrets-operator"
    docker rm vso-extract >/dev/null
    cat > "$tmp/Dockerfile" <<'EOF'
FROM scratch
COPY vault-secrets-operator /vault-secrets-operator
USER 65532:65532
ENTRYPOINT ["/vault-secrets-operator"]
EOF
    docker build -t lora-vault-operator:local "$tmp" >/dev/null
    rm -rf "$tmp"
  fi
  kubectl set image deployment/vault-secrets-operator-controller-manager -n vault \
    manager=lora-vault-operator:local >/dev/null
  kubectl patch deployment vault-secrets-operator-controller-manager -n vault --type json \
    -p '[{"op":"replace","path":"/spec/template/spec/containers/1/imagePullPolicy","value":"Never"}]' \
    >/dev/null
}

if ! kubectl get crd vaultstaticsecrets.secrets.hashicorp.com > /dev/null 2>&1; then
  echo "KV v2 is loaded. Install the operator, then run this script again:" >&2
  echo "  helm upgrade --install vault-secrets-operator hashicorp/vault-secrets-operator --version 1.6.2 -n vault -f vault-operator-laptop.yaml" >&2
  exit 1
fi

echo "Asking the operator to copy Vault into Kubernetes Secrets"
repair_operator_image
kubectl apply -f "$root/vault/sync.yaml" > /dev/null

echo "Vault is unsealed. UI: http://localhost:30084"
echo "Root token is in vault/laptop.keys. That file stays off git."
echo "Engine lora/ holds chat, langfuse, and jfrog."
