# LoRA on a real language model

The full guide, written so anyone can follow it, is [GUIDE.md](GUIDE.md). It starts with a picture of every piece, a short definition of each one, then the order to start the laptop: train, chat, Langfuse, Grafana, Artifactory, Vault. Section 7 explains `values.schema.json`. Section 8 explains which kinds of practice data LoRA can learn. Section 9 is the sequence from the download to the new answer.

A frozen copy of [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) learns a four-line on-call sheet. The original weights stay locked. A small add-on (LoRA) is the only thing training is allowed to change.

On the recorded run, four questions the model had never practiced came back with the sheet. Two ordinary questions (`2 + 2`, capital of France) got worse. That leak is part of the result, not a footnote.

## What is in this folder

| File | What it is |
|---|---|
| `lora_tutorial_and_implementation.ipynb` | Tutorial from the math through a toy network, then the real model in section 8. Section 8 already contains the printed before/after from the run. |
| `lora_real_llm_demo.py` | The script section 8 executes. Loads the model, prints baseline answers, trains the add-on, prints the same questions again. |
| `explanation.md` | The same story written for someone new to fine-tuning: what the model lacked, what it can do now, and each step of the script. |
| `charts/lora-train` | Helm chart. One install is one training run. The guide is `charts/lora-train/README.md`. |
| `charts/lora-chat` | Chat page. A dropdown picks the model. One model is loaded at a time. |
| `runs/oncall.yaml` | Values for the built-in on-call sheet. Copy this file to train something else. |
| `scripts/publish-jfrog.sh` | Builds both images, pushes them to JFrog, and uploads both Helm charts. |
| `runs/jfrog-train.yaml`, `runs/jfrog-chat.yaml` | Image name, tag, and pull secret for a release that pulls from JFrog. |
| `vault-laptop.yaml`, `scripts/vault-bootstrap.sh` | Vault, the KV v2 engine `lora`, and the copy of each secret into Kubernetes. |

## How a reply is produced

The question takes two paths. Their results are added.

```mermaid
flowchart TD
  Q[Someone asks a question]
  Q --> Locked[Original model<br/>495 million numbers, never edited]
  Q --> Addon[Thin add-on<br/>blank at the start, practice writes only here]
  Locked --> Sum[Reply = original answer + add-on]
  Addon --> Sum
```

Before practice the add-on contributes nothing, so the reply matches the original model. After practice the reply is the original answer plus the on-call sheet. The same addition is why an unrelated question can get pulled toward the sheet.

## What the run did

```mermaid
flowchart LR
  A[1. Finished model<br/>everything locked] --> B[2. Private questions<br/>it invents an answer]
  B --> C[3. Blank add-on<br/>0.22% of the numbers]
  C --> D[4. Twelve practice lines<br/>only the reply is scored]
  D --> E[5. New wording<br/>4 of 4 recalled the sheet]
```

Steps 3 and 4 are the only places anything was written.

Recorded on an Apple M2, 6 Nov 2026, about 77 seconds of training once the weights were cached:

| | |
|---|---|
| Trainable parameters | 1,081,344 of 495,114,112 (0.22%) |
| Practice set | 12 handwritten question/answer pairs, 4 facts |
| Checkpoint kept | round 7 of 8 |
| Held-out on-call questions | 4 of 4 contained the right fact |
| `2 + 2` and capital of France | both drifted |

## Run it

From this folder, with PyTorch, Transformers, PEFT, and Accelerate installed:

```bash
pip install -r requirements.txt
PYTHONUNBUFFERED=1 python3 lora_real_llm_demo.py
```

The first run downloads about 1 GB from Hugging Face. Later runs use the local cache.

To repeat it from the notebook, open `lora_tutorial_and_implementation.ipynb` with this folder as the working directory and run section 8. The cell loads `lora_real_llm_demo.py` from the current directory.

Tested with Python 3.10, PyTorch 2.8.0, Transformers 4.46.3, PEFT 0.21.2, Accelerate 1.15.0, on Apple MPS. CPU works. A CUDA GPU works if one is present. The script picks MPS, then CUDA, then CPU.

This adapter memorizes a twelve-line sheet. It is not a general fine-tune, and it should not be the default model for other questions.

## JFrog

Artifactory stores the two images and the two charts from this repo. The trained adapter stays on the output PVC. It is not an image.

In JFrog, create a local Docker repository `docker-local`, a local Helm repository `helm-local`, and virtual repositories `docker` and `helm` in front of them. Put the hostname and an identity token in the environment, not in a file:

```bash
export JFROG_HOST=jfrog.example
export JFROG_USER=...
export JFROG_TOKEN=...
./scripts/publish-jfrog.sh
```

`VERSION` defaults to `0.1.0`. The script prints the `kubectl create secret docker-registry jfrog-pull` command and the `helm repo add` command. Install with the extra values file so the pod pulls that tag:

```bash
helm install lora-oncall-2 charts/lora-train -f runs/oncall.yaml -f runs/jfrog-train.yaml
helm upgrade chat charts/lora-chat -f charts/lora-chat/values.yaml -f runs/jfrog-chat.yaml
```

Replace `jfrog.example` inside those two values files with `JFROG_HOST`. The chart defaults stay `lora-train:local` and `lora-chat:local`, so a laptop install that does not pass the JFrog file still uses the image already in Docker Desktop.

## Vault

Passwords for the chat traces, Langfuse, and Artifactory live in Vault. The engine is KV version 2, mounted at `lora`. A write keeps the previous version, so a bad rotation can be rolled back.

The chat process does not call Vault. A small operator logs in with a Kubernetes ServiceAccount, reads one path, and writes a normal Secret. The chat keeps reading `langfuse-chat-keys`.

```bash
helm upgrade --install vault hashicorp/vault --version 0.35.0 \
  --namespace vault --create-namespace -f vault-laptop.yaml
helm upgrade --install vault-secrets-operator hashicorp/vault-secrets-operator \
  --version 1.6.2 --namespace vault -f vault-operator-laptop.yaml
./scripts/vault-bootstrap.sh
```

The UI is http://localhost:30084. The root token is written to `vault/laptop.keys` the first time. That file is not committed. After a restart Vault is sealed again. Run the script once more. It unseals with the same key. The Secrets already in Kubernetes stay as they were until Vault is unsealed and the operator refreshes them.

On this Docker Desktop the published operator image has no operating-system metadata, so the node refuses to start it. The script rebuilds that same binary as `lora-vault-operator:local` and runs that.

| Path | Who may read it | What it holds |
|---|---|---|
| `lora/chat/langfuse` | ServiceAccount `lora-chat` | Langfuse public and secret keys for the chat |
| `lora/train/huggingface` | ServiceAccount `lora-train` | Hugging Face token, only if you set `HF_TOKEN` before the script |
| `lora/langfuse/*` | ServiceAccount `lora-langfuse` | Langfuse database, Redis, ClickHouse, MinIO, and the admin login |
| `lora/jfrog/artifactory` | ServiceAccount `lora-jfrog` | Artifactory admin password, database password, and the two key files |

A shared Vault uses five unseal keys and requires three of them. This laptop uses one key because there is one operator. The key sits next to the data, which you would not do on a real cluster.
