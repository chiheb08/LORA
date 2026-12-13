path "lora/data/train/*" {
  capabilities = ["read"]
}

path "lora/metadata/train/*" {
  capabilities = ["read", "list"]
}
