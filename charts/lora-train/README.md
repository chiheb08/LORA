# Train a model with the lora-train chart

One install is one training run. The chart starts a Kubernetes Job that runs `lora_real_llm_demo.py`. The values file says which model to download, which lines to practice, and how big the LoRA add-on is.

The original model stays locked. The Job writes a small adapter and a `report.json` with the before and after answers.

Leave a finished release alone. A new model is a new values file and a new release name.

## 1. Build the image

From the root of this repository:

```bash
docker build -t lora-train:local .
```

The chart looks for `lora-train:local` unless you change `image.repository` and `image.tag`.

The cluster has to be able to see that image.

- **kind:** `kind load docker-image lora-train:local`
- **minikube:** `minikube image load lora-train:local`
- **A remote cluster, including JFrog:** run `scripts/publish-jfrog.sh`, then install with `-f runs/jfrog-train.yaml`. That file sets `image.repository`, `image.tag`, and `image.pullSecrets`. The chat chart uses `runs/jfrog-chat.yaml` the same way.

The first time the Job runs it downloads the model (about 1 GB for the default Qwen model).

## 2. Install the on-call run

```bash
helm install lora-oncall-2026-12-10 ./charts/lora-train -f runs/oncall.yaml
```

`lora-oncall-2026-12-10` is the release name. Use a name you have not installed before.

Follow the log:

```bash
kubectl logs -l app.kubernetes.io/instance=lora-oncall-2026-12-10 -f
```

The log ends with `held-out facts present: 4/4` on a run that learned the sheet, then the side-by-side answers. The same text is in `report.json` inside the pod at:

```text
/output/lora-oncall-2026-12-10/report.json
```

The adapter is next to it, in `adapter/`.

With the default values those files live on an `emptyDir`. They disappear when the pod is removed. The log remains until you delete the Job. To keep the files, set this in the values file before you install:

```yaml
output:
  persistence:
    enabled: true
    size: 2Gi
```

To keep the downloaded model for the next run:

```yaml
cache:
  persistence:
    enabled: true
    size: 5Gi
```

Both need a storage class in the cluster. An empty `storageClass` uses the default one.

## 3. Parameters

You normally change only the first four. The rest have safe defaults.

| Values field | What you put there | What it changes |
|---|---|---|
| `model.id` | `Qwen/Qwen2.5-0.5B-Instruct` | Which Hugging Face model is downloaded. The weights of that model stay frozen. |
| `dataset.source` | `builtin` or `inline` | `builtin` is the 12 on-call lines in the script. `inline` is the sheet you write under `dataset.inline`. |
| `dataset.inline` | `train`, `val`, `held_out`, `control` | The practice lines, the check questions, the final questions, and two ordinary questions. Used only when `source` is `inline`. |
| `lora.r` | `8` | Thickness of the add-on. Higher trains more numbers and needs more care with the learning rate. |
| `lora.alpha` | `16` | Scales the add-on. The script uses `alpha / r`. |
| `lora.dropout` | `0.0` | Leave at `0` for a sheet of a few lines. Dropout mostly adds noise on a tiny set. |
| `lora.learningRate` | `0.0005` | How hard each step nudges the add-on. `0.0005` is the rate used for the on-call sheet. `0.001` memorized it so hard that ordinary questions collapsed. |
| `lora.epochs` | `8` | Maximum passes over the practice lines. The script can stop earlier when the check questions are all correct. |
| `lora.targetModules` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Which layers receive the add-on. These four are the attention layers. |
| `huggingface.existingSecret` | name of a Secret, or empty | Token for a private or gated model. Empty is correct for public Qwen. |
| `huggingface.tokenKey` | `token` | Key inside that Secret. |
| `image.repository`, `image.tag`, `image.pullPolicy` | `lora-train`, `local`, `IfNotPresent` | Which container image the Job runs. |
| `output.persistence.enabled` | `false` | `true` keeps the adapter and `report.json` on a disk after the pod exits. |
| `cache.persistence.enabled` | `false` | `true` keeps the downloaded model so the next run skips the 1 GB download. |
| `resources.requests.memory`, `resources.limits.memory` | `4Gi`, `6Gi` | The model is loaded in float32, about 2 GB of weights, plus memory used while training. A 1 GB limit kills the pod and writes no report. |
| `gpu.enabled` | `false` | `true` asks the cluster for one NVIDIA GPU. The script uses it when it is there, and uses the CPU when it is not. |

Put a private-model token in Vault. Do not put it in the values file. That file is committed.

```bash
vault kv put lora/train/huggingface token=hf_your_token
```

The operator copies that value into the Secret `hf-token`. Point the Job at it:

```yaml
huggingface:
  existingSecret: hf-token
  tokenKey: token
```

## 4. Create a new run

Do this when the model, the sheet, or the LoRA settings should be different from a run you already installed.

1. Copy the example values file.

   ```bash
   cp runs/oncall.yaml runs/billing.yaml
   ```

2. Edit `runs/billing.yaml`. To teach a new sheet, switch the dataset to `inline` and write four lists:

   - `train`: pairs of `[question, full answer]`. This is what the add-on practices.
   - `val`: pairs of `[question, short fact]`. Used only to choose which epoch to keep. The short fact must appear in a good answer, for example `harbor-standby`.
   - `held_out`: pairs of `[question, short fact]`. New wording. This is the score you read at the end. Do not copy questions from `train` or `val`.
   - `control`: ordinary questions that must stay ordinary, such as `What is 2 + 2?`.

   ```yaml
   model:
     id: Qwen/Qwen2.5-0.5B-Instruct

   dataset:
     source: inline
     inline:
       train:
         - - "What does BILL-1 mean?"
           - "CODE: BILL-1\nMEANING: Invoice past due.\nACTION: Notify the account owner."
         - - "A customer hit BILL-1. What now?"
           - "CODE: BILL-1\nMEANING: Invoice past due.\nACTION: Notify the account owner."
       val:
         - - "BILL-1 fired overnight. What do I do?"
           - "account owner"
       held_out:
         - - "Production just raised BILL-1. What should I do?"
           - "account owner"
       control:
         - "What is 2 + 2?"
         - "What is the capital of France?"

   lora:
     r: 8
     alpha: 16
     learningRate: 0.0005
     epochs: 8
   ```

   Same base model and a new sheet is the usual case. A different `model.id` with the same sheet is how you try another base model. Same model, same sheet, and a different `lora.r` or `learningRate` is another attempt. Each of those is its own file.

3. Install it under a name you have not used.

   ```bash
   helm install lora-billing-2026-12-10 ./charts/lora-train -f runs/billing.yaml
   ```

4. Read the log. Keep the adapter only if the held-out facts are present and the control questions did not all turn into the new sheet.

   ```bash
   kubectl logs -l app.kubernetes.io/instance=lora-billing-2026-12-10 -f
   ```

5. List what you have trained.

   ```bash
   helm list
   ```

The output folder is `/output/` plus the release name. Two releases never write the same folder.

## values.schema.json

This chart does not include that file. When a chart does, Helm treats it as the rule sheet for `values.yaml`: field names, types, and required keys. Helm checks your settings on install and upgrade, and it applies the release when the settings match. The full explanation, including how to add a new setting, is section 7 of `GUIDE.md`.

## What goes wrong

- **Same release name twice.** Helm rejects the second install. Pick a new name.
- **`helm upgrade` on a finished run.** A Job is meant to run and exit. Upgrade fights that. Install a new release instead.
- **`dataset.source: inline` with an empty `train` list.** The install fails before a pod starts, and tells you to fill in the practice pairs.
- **Shared cache, two Jobs at once.** Pointing two running releases at `cache.existingClaim` can corrupt the download. Share a cache only when one training runs at a time.
- **Memory limit too small.** The pod is killed and the log stops in the middle. Use at least the default 6Gi limit for this 0.5B model in float32.
- **The node dies in the middle.** This run is short once the model is cached, so install it again under a new name. A multi-hour run would need checkpoints. This chart does not write those. It keeps the best epoch in memory and saves the adapter once, at the end.
- **Output persistence left off.** The log still has the before and after. The adapter file is gone when the pod is gone.
