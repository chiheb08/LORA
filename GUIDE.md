# The whole project, in order

This laptop runs a small chat model. The model already knows ordinary things. It does not know a private on-call sheet, so we teach a thin add-on that sheet, then ask it questions in a web page. Around that page sit the tools that store the packages, the passwords, the questions people asked, and the health of the machine.

Read this file from top to bottom. Section 1 is the picture. Section 2 says what each box is. Section 3 is the order you start things. Section 4 is what you open in the browser once they are up. Section 7 explains `values.schema.json`, the rule file some Helm charts ship next to their settings. Section 8 explains which kinds of practice data LoRA can learn, and when to use each one. Section 9 is the sequence from the download to the new answer.

## 1. Every piece, in one picture

```mermaid
flowchart TB
  you[You]

  subgraph laptop[The laptop]
    docker[Docker Desktop]
    k8s[Kubernetes]
    helm[Helm]
  end

  subgraph teach[Teach the sheet]
    hf[Hugging Face]
    qwen[Qwen, the original model]
    job[Training job]
    cache[(Disk: the downloaded model)]
    addon[(Disk: the add-on)]
  end

  subgraph ask[Ask a question]
    chat[Chat page]
  end

  subgraph memory[Remember the questions]
    langfuse[Langfuse]
    pg[(PostgreSQL)]
    redis[(Redis)]
    clickhouse[(ClickHouse)]
    zookeeper[ZooKeeper]
    minio[(MinIO)]
  end

  subgraph health[Watch the machine]
    prometheus[Prometheus]
    grafana[Grafana]
  end

  subgraph shelf[Keep the packages]
    images[Train image and chat image]
    charts[Train chart and chat chart]
    artifactory[Artifactory]
    artdb[(Artifactory database)]
  end

  subgraph lock[Keep the passwords]
    vault[Vault]
    operator[Secrets operator]
  end

  you --> chat
  you --> langfuse
  you --> grafana
  you --> artifactory
  you --> vault

  docker --> k8s
  helm --> k8s
  k8s --> job
  k8s --> chat
  k8s --> langfuse
  k8s --> grafana
  k8s --> artifactory
  k8s --> vault

  hf --> cache
  qwen --> job
  cache --> job
  job --> addon
  addon --> chat

  chat --> langfuse
  langfuse --> pg
  langfuse --> redis
  langfuse --> clickhouse
  clickhouse --> zookeeper
  langfuse --> minio

  k8s --> prometheus
  prometheus --> grafana

  images --> artifactory
  charts --> artifactory
  artifactory --> artdb

  vault --> operator
  operator --> chat
```

Kubernetes is the floor. Helm is how most of the boxes get placed on that floor. The arrows into Artifactory are copies of the images and the charts. The arrow from the operator into the chat is the Langfuse keys, copied out of Vault into the secret the chat already reads.

## 2. What each piece is

| Piece | In one sentence |
|---|---|
| You | The person who asks a question, or opens one of the web pages. |
| Docker Desktop | The program on the Mac that runs containers, and that runs Kubernetes. |
| Kubernetes | The system that keeps each program running, restarts it if it dies, and gives it a disk and an address. |
| Helm | The tool that installs a program from a package called a chart, using a settings file. |
| Hugging Face | The website the training job downloads the original model from. |
| Qwen | The original chat model, Qwen2.5-0.5B-Instruct. Its numbers stay locked. |
| Training job | One run that practices the on-call sheet. When it finishes, it stops. It is not left running. |
| Model disk | The disk that keeps the downloaded Qwen files, so the next run does not download them again. |
| Add-on disk | The disk that keeps the trained add-on. The chat reads it. |
| LoRA add-on | The small extra piece that learned the sheet. About 0.22% of the model's numbers. |
| Chat page | The web page with a box and a dropdown. One model is loaded at a time. |
| Train image | The container that knows how to train. On this laptop its name is `lora-train:local`. |
| Chat image | The container that serves the page. It is built on top of the train image. Its name is `lora-chat:local`. |
| Train chart | The Helm package that starts a training job. |
| Chat chart | The Helm package that starts the chat page. |
| Langfuse | The page that lists the questions people asked the chat, and the answers. |
| PostgreSQL | Langfuse's ordinary database: users, projects, and keys. Artifactory has its own, separate one. |
| Redis | A small fast store Langfuse uses for short-lived work. |
| ClickHouse | The database Langfuse uses for the questions and answers, because there can be many of them. |
| ZooKeeper | A helper ClickHouse uses to agree on its data. You do not open it. |
| MinIO | A file cupboard Langfuse uses for larger stored objects. |
| Prometheus | Collects numbers from Kubernetes: memory, CPU, whether a program is up. |
| Grafana | The page that draws those numbers. |
| Artifactory | The shelf for the two images and the two charts. On this laptop they are ordinary files in one folder. |
| Artifactory database | Remembers the names and the checksums of those files. |
| Vault | The lockbox. Passwords live here, each under a named path, and old values are kept. |
| Secrets operator | Logs into Vault with a Kubernetes identity and copies a value into a Kubernetes secret. The chat then reads that secret the way it always has. |

## 3. How to run it

Do the steps in this order. Each one uses the one before it. Commands are run from this folder.

If this laptop is already set up, skip to section 4 and open the pages. Do not install the training job again. The finished run is named `lora-oncall-kept`.

### Step 1. Turn Kubernetes on

1. Open Docker Desktop.
2. Go to Settings, then Kubernetes, and enable Kubernetes.
3. Wait until it says Kubernetes is running.
4. In a terminal:

```bash
kubectl config use-context docker-desktop
kubectl get nodes
```

You are done when one node named `docker-desktop` is `Ready`.

### Step 2. Build the training image

```bash
docker build -t lora-train:local .
```

You are done when `docker image ls lora-train:local` prints a line. This image stays on the Mac. Kubernetes on Docker Desktop can see it.

### Step 3. Build the chat image

The chat image starts from the training image, then adds the web page.

```bash
docker build -t lora-chat:local -f chat/Dockerfile .
```

You are done when `docker image ls lora-chat:local` prints a line.

### Step 4. Train, and keep the result

One install is one training run. Pick a new name. Do not reuse `lora-oncall-kept` or `lora-oncall-laptop`.

```bash
helm install lora-oncall-kept ./charts/lora-train \
  -f runs/oncall.yaml \
  --set output.persistence.enabled=true \
  --set output.persistence.size=2Gi \
  --set cache.persistence.enabled=true \
  --set cache.persistence.size=5Gi \
  --set image.pullPolicy=Never
```

Watch it:

```bash
kubectl logs -l app.kubernetes.io/instance=lora-oncall-kept -f
```

You are done when the log says the held-out facts were found and the job is `Completed`. The add-on is on the output disk, under `/output/lora-oncall-kept/adapter`. Leave this release alone after that. A second install, with a new name, is how you train again.

On this laptop that run has already finished. The disk is `lora-oncall-kept-output`.

### Step 5. Start the chat

```bash
helm upgrade --install chat ./charts/lora-chat \
  -f charts/lora-chat/values.yaml \
  --set image.pullPolicy=Never
```

The settings file already points the first dropdown entry at the add-on on that disk.

You are done when this address opens and the health line says the model is loaded:

```text
http://localhost:30080/health
```

The page itself is http://localhost:30080. The first reply can take a couple of minutes. The model is running on the laptop CPU.

### Step 6. Start Langfuse, then tell the chat where it is

```bash
helm repo add langfuse https://langfuse.github.io/langfuse-k8s
helm repo update
helm upgrade --install lf langfuse/langfuse --version 1.5.36 \
  --namespace langfuse --create-namespace \
  -f langfuse-laptop.yaml
```

Wait until the Langfuse page loads, then point the chat at it:

```bash
helm upgrade chat ./charts/lora-chat \
  -f charts/lora-chat/values.yaml \
  --set image.pullPolicy=Never \
  --set langfuse.host=http://lf-langfuse-web.langfuse.svc.cluster.local:3000
```

You are done when http://localhost:30081 shows a login page. After a chat question, that question appears in the Langfuse project.

### Step 7. Start the health page

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm upgrade --install kps prometheus-community/kube-prometheus-stack \
  --version 96.2.0 \
  --namespace monitoring --create-namespace \
  -f monitoring-laptop.yaml
```

Grafana is only reachable from inside Kubernetes. Open a tunnel and leave that terminal running:

```bash
kubectl port-forward -n monitoring svc/kps-grafana 3000:80
```

You are done when http://localhost:3000 shows the Grafana login.

### Step 8. Start Artifactory and put the packages on the shelf

```bash
kubectl apply -f jfrog-laptop.yaml
kubectl rollout status deployment/artifactory -n jfrog --timeout=300s
```

The first start takes a few minutes. You are done when http://localhost:30082 shows the JFrog login.

This edition of Artifactory stores files. It does not offer a Docker or Helm package type. Upload the two charts and the two images into the built-in folder `example-repo-local`:

```bash
helm package ./charts/lora-train -d /tmp
helm package ./charts/lora-chat -d /tmp
docker save lora-train:local -o /tmp/lora-train-0.1.0.tar
docker save lora-chat:local -o /tmp/lora-chat-0.1.0.tar

curl -u admin:password -T /tmp/lora-train-0.1.0.tgz \
  http://127.0.0.1:30083/artifactory/example-repo-local/helm/lora-train-0.1.0.tgz
curl -u admin:password -T /tmp/lora-chat-0.1.0.tgz \
  http://127.0.0.1:30083/artifactory/example-repo-local/helm/lora-chat-0.1.0.tgz
curl -u admin:password -T /tmp/lora-train-0.1.0.tar \
  http://127.0.0.1:30083/artifactory/example-repo-local/images/lora-train-0.1.0.tar
curl -u admin:password -T /tmp/lora-chat-0.1.0.tar \
  http://127.0.0.1:30083/artifactory/example-repo-local/images/lora-chat-0.1.0.tar
```

In the UI: **Artifactory**, then **Artifacts**, then `example-repo-local`. Open `images` and `helm`.

`scripts/publish-jfrog.sh` is the same idea aimed at a full JFrog server that has Docker and Helm repositories. It needs `JFROG_HOST`, `JFROG_USER`, and `JFROG_TOKEN` in the environment.

### Step 9. Start Vault and put the passwords in it

```bash
helm repo add hashicorp https://helm.releases.hashicorp.com
helm repo update
helm upgrade --install vault hashicorp/vault --version 0.35.0 \
  --namespace vault --create-namespace \
  -f vault-laptop.yaml
helm upgrade --install vault-secrets-operator hashicorp/vault-secrets-operator \
  --version 1.6.2 \
  --namespace vault \
  -f vault-operator-laptop.yaml
./scripts/vault-bootstrap.sh
```

You are done when http://localhost:30084 loads and the script prints that Vault is unsealed.

The root token is created once and saved in `vault/laptop.keys`. Print it from this folder:

```bash
python3 -c 'import json; print(json.load(open("vault/laptop.keys"))["root_token"])'
```

On the login page choose **Token**, paste that value, and sign in. Then open **Secrets Engines** and the engine named `lora`.

| Path in Vault | What is inside |
|---|---|
| `lora/chat/langfuse` | The two keys the chat uses to send a question to Langfuse |
| `lora/langfuse/app` | The Langfuse admin login and its own keys |
| `lora/langfuse/postgres` | The Langfuse database password |
| `lora/langfuse/redis` | The Redis password |
| `lora/langfuse/clickhouse` | The ClickHouse password |
| `lora/langfuse/s3` | The MinIO password |
| `lora/jfrog/artifactory` | The Artifactory admin password, database password, and two key files |

The operator copies `lora/chat/langfuse` into the Kubernetes secret `langfuse-chat-keys`. The chat keeps reading that secret. Langfuse and Artifactory were started with the same passwords that are now also stored in Vault.

On this Docker Desktop the published operator image cannot be started. The script rebuilds that same program as `lora-vault-operator:local` and runs that.

After a restart of the laptop, Vault is sealed. The chat still has the last copy of its keys. Run `./scripts/vault-bootstrap.sh` again. It unseals with the key already in `vault/laptop.keys`.

## 4. Open the pages

Do this after the steps above, or any morning the laptop is already up.

| Page | Address | Sign in | What you should see |
|---|---|---|---|
| Chat | http://localhost:30080 | No sign-in | A box and a dropdown. The first entry is the on-call add-on. |
| Langfuse | http://localhost:30081 | `admin@example.com` / `langfuse-laptop` | The questions that were sent from the chat. |
| Grafana | http://localhost:3000 | `admin` / `admin` | Charts of memory and CPU. The tunnel from step 7 has to be open. |
| Artifactory | http://localhost:30082 | `admin` / `password` | Under Artifacts, `example-repo-local`, the folders `images` and `helm`. |
| Vault | http://localhost:30084 | Method **Token**, value from `vault/laptop.keys` | The engine `lora` and the paths in the table above. |

The Artifactory API, used by the upload commands, is http://localhost:30083.

## 5. A question, from your keyboard to the answer

1. You type in the chat page.
2. The page sends the text to the chat program.
3. The program loads Qwen, then adds the small add-on from the disk.
4. The reply is the original model's answer plus what the add-on learned.
5. The question and the reply are sent to Langfuse.
6. Langfuse stores them in ClickHouse, and you can read them on its page.

The dropdown switches models by unloading the current one and loading the next. Only one is in memory at a time.

## 6. Three rules

1. A finished training release is not upgraded. The next sheet is a new Helm name.
2. The add-on stays on its disk. It is not inside the chat image, and it is not the file in Artifactory.
3. The root token for Vault stays in `vault/laptop.keys`. That file is not committed.

## 7. What `values.schema.json` means

Some charts include a file named `values.schema.json`. The two charts in this folder, `lora-train` and `lora-chat`, do not. This section is for the day you open a chart that does.

A chart keeps its settings in `values.yaml`. That file is the list of knobs and their defaults: how much memory, which image, how many copies. You override a knob with `-f` or `--set` when you install.

`values.schema.json` is the rule sheet for those knobs. The format is JSON Schema. It names the fields, the type of each field (text, number, true or false), which fields are required, and sometimes a minimum or a list of allowed words.

Helm reads the rule sheet on the machine where you run the command. The check runs for `helm install`, `helm upgrade`, `helm template`, and `helm lint`. The cluster receives the result only after the check passes.

```mermaid
flowchart LR
  values[Your settings]
  schema[values.schema.json]
  check[Helm checks the settings]
  yaml[Kubernetes YAML]
  cluster[The cluster]

  values --> check
  schema --> check
  check --> yaml
  yaml --> cluster
```

When a setting breaks a rule, Helm prints the field name and stops. The cluster stays as it was. A new pod is not created. A running pod is left in place.

### A small example

This example is for reading. It is not a file in this repo.

```json
{
  "$schema": "https://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["replicaCount"],
  "properties": {
    "replicaCount": {
      "type": "integer",
      "minimum": 1
    }
  }
}
```

`replicaCount: 2` passes. `replicaCount: "two"` fails, because the rule asks for a whole number. `replicaCount: 0` fails, because the minimum is 1.

### Updating a chart that has this file

The chart files stay editable. The rule sheet limits the settings you may pass on the command line.

When you install someone else's chart, you change the settings. Helm applies the install or the upgrade when those settings match the rules. A mismatch stops at the Helm command. You correct the setting and run the command again.

When you edit the chart yourself, a new knob is three edits in the same chart version:

1. A default in `values.yaml`.
2. A use of that field in a template, so the running program actually sees it.
3. A rule in `values.schema.json`, so the new field is legal and its type is fixed.

Then raise the chart version. People who install that version are checked against the new rules. People who stay on the previous version keep the previous rules.

### What goes wrong in practice

- A typo in a field name. If the schema sets `additionalProperties` to false, Helm rejects the unknown name before anything is applied. If extra fields are allowed, Helm ignores the typo. The real field keeps its default. The program starts, looks healthy, and still has the old setting.
- A required field with no default. Every install that leaves it out fails at the Helm command, before a pod exists.
- A number written as text. In YAML, `epochs: "8"` is text, because of the quotes. If the schema says `epochs` is an integer, Helm rejects it. The templates never run. A memory size such as `"4Gi"` is text on purpose, and its rule should say text.
- The schema and the templates can drift. The schema can call a field a number while a template places that field where Kubernetes expects text. The Helm check passes. The pod fails later, when Kubernetes or the program reads the rendered file. The schema checks the settings you typed. Agreement between the schema and the templates is a review you do in the same change.
- A subchart can carry its own `values.schema.json`. Helm checks the parent chart with the parent file and each subchart with its own file. A failure names the subchart. The parent settings can still be valid.

The charts in this repo are checked by reading `values.yaml` and the templates. A wrong type can reach the cluster. The training chart still refuses an empty practice list inside the template, which is a separate check, written in the chart itself.

## 8. Which practice data LoRA can learn

LoRA is the small notebook. The original model is the employee who already knows the job, and whose notes stay locked. The dataset is what you ask that employee to copy into the notebook. The notebook picks up whatever the pile repeats. A question-answer sheet is one pile. It is the pile this project uses. Other piles work with the same kind of notebook.

The notebook here is about 0.22% of the model's numbers. It has room for a short habit, a short sheet, or a short style. A habit shows up only when the examples repeat it.

| Practice data | Use it when | Why it fits | Analogy |
|---|---|---|---|
| Question and answer | The model must answer private facts it never saw: an error code, a price, an on-call name. | The question is shown as context. Only the answer is scored, so the notebook is pushed to say that reply when a similar question arrives. | Flash cards. The front is the question. The back is the sentence you want said out loud. |
| Plain text | You want a house style: status updates, release notes, the wording of one team. | Every next word is scored. Phrases and facts that keep showing up in the pile become the likely next words. | Reading a drawer of someone's old emails until your own emails start to sound like theirs. |
| An instruction, then the reply | You want "summarize this", "rewrite this more politely", or "mark this ticket as billing or outage". | Same split as a question and an answer. The instruction stays on the table. The reply is the part that is graded. | A paper form. The task is printed at the top. You grade only what was written in the blank. |
| A conversation of several turns | A support chat has to follow a script across more than one message. | The model sees the conversation so far and is scored on the next reply from the assistant. | A phone-call rehearsal. You practice your line after the customer has already spoken. |
| Code | The model should finish a function the way one codebase finishes it. | The file so far is the prompt. The following lines are scored, so the notebook copies the patterns those files repeat. | Someone starts a sentence and you write the rest. The sentence is a function. |
| Example pictures | An image model should pick up a face, a product, or a drawing style. | The same small add-on is attached to an image model and practiced on those pictures. | A camera preset. The camera stays the same. New photos come out looking like the sample set. |

This repo is the flash-card row. Each training row is one question and the full answer. The check rows store a short marker, such as `harbor-standby`, that must show up in the reply. A drawer of emails, a code repository, or a folder of pictures needs the example builder in `lora_real_llm_demo.py` changed first. The add-on itself stays the same idea.

If every card in the pile says "page mira", the employee starts to page mira when you ask what 2 + 2 is. That happened on the recorded run. Keep a few ordinary questions out of the pile and read them after training. They tell you whether the notebook stayed on its subject.

## 9. From the download to the new answer

```mermaid
sequenceDiagram
  actor You
  participant Job as Training job
  participant HF as Hugging Face
  participant Cache as Model disk
  participant Out as Add-on disk
  participant Chat as Chat page
  participant LF as Langfuse

  Job->>HF: Download Qwen2.5-0.5B-Instruct when the model disk is empty
  HF-->>Cache: About 1 GB of weights
  Cache-->>Job: Tokenizer and the frozen model
  Job->>Job: Ask the four held-out questions, plus 2 + 2 and the capital of France
  Note over Job: These replies are the before column. The adapter does not exist yet.
  Job->>Job: Attach an empty adapter on q, k, v, and o
  loop Up to 8 epochs
    Job->>Job: Practice the 12 answers. Score only the answer tokens.
    Job->>Job: Ask the four check questions and the two ordinary questions
    Job->>Job: Keep this pass in memory when it is the best so far
  end
  Job->>Job: Put the best pass back into the model
  Job->>Job: Ask the same questions again and print the new answers
  Job->>Out: Write adapter_model.safetensors, adapter_config.json, and report.json
  Note over Chat: The chat page starts later and reads that folder
  Chat->>Cache: Load the same Qwen model
  Chat->>Out: Read the adapter folder
  You->>Chat: Type a question
  Chat->>Chat: Add the on-call instruction, then write the reply
  Chat-->>You: The new answer
  Chat->>LF: Store the question and the answer
```

The same steps, in the order the programs run them:

1. The training job asks Hugging Face for `Qwen/Qwen2.5-0.5B-Instruct`. The files land on the model disk. A later run reads that disk and skips the download.
2. The job loads the tokenizer and the frozen model into memory, in float32, on the CPU of this laptop.
3. It asks the four held-out questions, plus `2 + 2` and the capital of France. These replies are saved as the before column.
4. It attaches an empty adapter to the attention layers `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Rank 8, alpha 16. The original weights stay locked.
5. It turns the 12 practice rows into examples. The question is the prompt. Only the answer tokens are scored.
6. For each epoch, up to 8, it practices those 12 answers, then asks the four check questions and the two ordinary questions.
7. It keeps a copy of the adapter weights in memory when that epoch is the best so far. On the recorded run that copy was epoch 7.
8. It can stop before epoch 8, once every check fact is present and the ordinary questions have stayed ordinary.
9. It puts that best copy back into the model.
10. It asks the held-out questions and the ordinary questions again, and prints the new answers.
11. It writes the folder on the add-on disk: `adapter_model.safetensors`, `adapter_config.json`, the tokenizer files, and `report.json` beside the folder. Then the job exits.
12. When the chat page starts, it loads the same Qwen model from the model disk, then reads the adapter folder from the add-on disk.
13. You type a question.
14. This dropdown entry has an adapter, so the chat adds the on-call instruction: reply in three lines, labeled CODE, MEANING, and ACTION.
15. The original model plus the adapter writes the reply, up to 120 new tokens, and the page shows it to you one piece at a time.
16. The chat sends the question and the answer to Langfuse. A failure there is printed and the answer you already received stays on the page.
