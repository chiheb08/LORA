path "lora/data/jfrog/*" {
  capabilities = ["read"]
}

path "lora/metadata/jfrog/*" {
  capabilities = ["read", "list"]
}
