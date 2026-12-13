path "lora/data/chat/*" {
  capabilities = ["read"]
}

path "lora/metadata/chat/*" {
  capabilities = ["read", "list"]
}
