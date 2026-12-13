path "lora/data/langfuse/*" {
  capabilities = ["read"]
}

path "lora/metadata/langfuse/*" {
  capabilities = ["read", "list"]
}
