# What this project does, explained simply

Read this if you are new to fine-tuning. The script is `lora_real_llm_demo.py`. You can run it. This file is the story of what that script does, in order, and how a new training run is started with Helm.

## The short version

We download a small chat model that already knows normal things, like `2 + 2` and the capital of France.

It does not know our private on-call sheet. Codes like `NDB-17` were never in its training data, so it invents an answer.

We do not rewrite the model. We attach a small extra piece called **LoRA** and teach only that piece the sheet. Then we ask again.

After training, the four on-call questions come back with the right facts. The two ordinary questions get worse. That second part matters. The model did not become generally smarter. It learned one short sheet, and that sheet leaks into other questions.

## Words you need

- **Hugging Face** is a website that stores models. `from_pretrained` downloads one.
- **Tokenizer** turns text into numbers the model can read, and turns the model's numbers back into text.
- **Weights** are the numbers inside the model. This model has about 495 million of them.
- **LoRA** is a small add-on. Training is allowed to change the add-on. The original weights stay locked.
- **Loss** is a score of how wrong the answer was. Smaller means closer to the answer we wanted.
- **Epoch** is one pass through all the practice questions.
- **Helm** installs an app on Kubernetes from a package called a chart. One install is a **release**, and it has its own name.
- A **values file** is the settings for that one release: which model, which practice lines, where to save the result.

## What it could not do, and what it can do now

Before, a question like "Production just raised NDB-17" got a guess: "check with production support". The model had no way to know the real meaning.

After, the same kind of question gets the sheet:

| If you ask about | It now answers |
|---|---|
| NDB-17 | Replica lag over 30 seconds. Fail over to `harbor-standby`. |
| NDB-42 | The API token is read-only. Mint a write-scoped token. |
| NDB-9 | Disk passed 85 percent. Expand `harbor-eu-data`. |
| A pager after 22:00 UTC | Page `mira`. |

The test questions use new wording. They were not in the practice set. On the recorded run, all 4 still contained the right fact.

`2 + 2` stopped coming back as 4. "What is the capital of France?" came back as "page `mira`". The add-on is pulling unrelated questions toward the on-call sheet.

## Walk through the script

Run the file and `main()` does these steps in this order.

### 1. Load the model

```python
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",
    torch_dtype=torch.float32,
)
model.to(device)
```

This downloads [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) the first time (about 1 GB) and loads it into memory. `device` is the Apple GPU if you have one, otherwise a NVIDIA GPU, otherwise the CPU.

At this moment the model is exactly what Hugging Face published. We have not taught it anything.

### 2. Ask questions and save the answers

The script asks six questions and stores the replies in `before`.

Four are about the private codes. Two are ordinary: `2 + 2`, and the capital of France.

This is the "before" photo. Without it, you cannot tell what training changed.

### 3. Attach LoRA

```python
config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, config)
```

Picture the downloaded model as a printed book. LoRA is a sticky note. Practice may write on the note. It may not reprint the book.

The script prints something like:

```text
trainable params: 1,081,344 || all params: 495,114,112 || trainable%: 0.2184
```

About 1.1 million numbers can move. The other 99.8% stay as downloaded. `r=8` means the note is thin, which is enough for 12 short lines.

The note starts blank, so the answers are still the original ones until the next step writes on it.

### 4. Prepare 12 practice lines

`TRAIN` holds four facts. Each fact is asked three different ways, and the answer string is the same every time. That is 12 lines.

`encode_example` turns one line into numbers: the question, then the correct answer. The score ignores the question. The model is graded only on "write this answer, then stop."

The facts are not hidden in the system prompt. The prompt only asks for three lines labeled `CODE`, `MEANING`, and `ACTION`. If the facts were in the prompt, the model could repeat them with no training, and the before/after comparison would be meaningless.

### 5. Train

For each practice line the script does this:

```python
loss = model(input_ids=ids, labels=labs).loss
loss.backward()
optimizer.step()
```

In words:

1. The model tries to write the answer.
2. `loss` measures how far off it was.
3. `optimizer.step()` nudges the LoRA note. The original book is not in the optimizer, so those numbers cannot move.

One pass over the 12 lines is one epoch. The script runs up to 8 epochs.

After each epoch it asks four check questions (`VAL`) that use yet another wording. It keeps a copy of the note from the best epoch. On the recorded run that was epoch 7, the first time all 4 facts showed up, and the loop stopped there. Training took about 77 seconds on an Apple M2 once the model was already downloaded.

Epoch 6 is worth noticing. The loss got smaller, and one of the four facts disappeared. A smaller loss does not always mean a better answer. That is why the script keeps the epoch that got the facts right, instead of the epoch with the smallest loss.

### 6. Ask the same questions again

The script loads the saved note from epoch 7 and asks the six questions from step 2 one more time. It prints `BEFORE` and `AFTER` for each one.

The four on-call answers now contain the sheet. The script reports `held-out facts present: 4/4`.

| Question | Before | After |
|---|---|---|
| Production just raised NDB-17 | Check with production support | Fail over to `harbor-standby` |
| Why would an insert return NDB-42 | "42 means the insert failed" | Mint a write-scoped token |
| The harbor volume hit NDB-9 | Restart or check the network | Expand `harbor-eu-data` |
| Pager at 23:45 UTC | Check the current time | Page `mira` |

NDB-17 and NDB-42 come back as the practiced sentences. NDB-9 and the pager keep the right fact and change a few words. The model memorized this sheet. It did not learn how to handle incidents in general.

## How to run it

From this folder:

```bash
pip install -r requirements.txt
PYTHONUNBUFFERED=1 python3 lora_real_llm_demo.py
```

The first run downloads the model. Later runs use the copy on your machine. Expect about two minutes on a laptop once the download is done.

You can also open `lora_tutorial_and_implementation.ipynb` and run section 8. That cell runs this same script. The notebook already shows the printed before and after from the recorded run.

## Training a new model with Helm

Running the script on your laptop is one training. The next model, and the one after that, need the same steps with different settings. Helm is how that stays organized on Kubernetes.

The chart is the procedure. It knows how to start the job, mount the downloaded model, and save the adapter. A values file is the only thing you write when you want a new model. You do not edit the training script for each idea.

This folder does not contain the chart yet. The workflow below is the shape to build.

### One run, one release

```bash
helm install lora-oncall-2026-12-10 ./charts/lora-train -f runs/oncall.yaml
```

`lora-oncall-2026-12-10` is the release name. Use it once. The next model gets a new values file and a new name. `helm list` then shows every training you have started.

Leave a finished release alone. A Kubernetes Job is meant to run and exit. Installing a new release is the way to train again. Reusing the name is rejected, which stops two runs from sharing one identity.

### What you change for a new model

`runs/oncall.yaml` is the whole request:

| Field | Example | What it decides |
|---|---|---|
| `baseModel` | `Qwen/Qwen2.5-0.5B-Instruct` | Which model to download |
| `dataset` | `data/oncall.jsonl` | The practice lines |
| `lora.r`, `lora.alpha`, `learningRate`, `epochs` | `8`, `16`, `0.0005`, `8` | How the add-on is trained |
| `outputName` | `lora-oncall-2026-12-10` | Folder for the adapter and the before/after report |

The chart turns that file into three things:

1. A **ConfigMap** with those settings, so the pod reads them instead of hardcoded facts.
2. A **Job** that runs the same steps as the script: load, ask before, train the add-on, ask after, write the report.
3. A **cache volume** for the downloaded weights. The first run pays the 1 GB download. The next run on the same cache starts from disk.

The Hugging Face token lives in a Kubernetes Secret. The chart only points at that Secret. The token stays out of the values file, because the values file is committed.

The output path includes the release name. A second run writes to a different folder, so it cannot erase the first adapter.

### After it finishes

Read the report before anyone serves that adapter. The bar for this project is the same as the script: the four on-call facts are present, and `2 + 2` is still 4.

Serving is a second chart, pointed at one finished adapter:

```bash
helm upgrade --install oncall ./charts/lora-serve --set adapter=lora-oncall-2026-12-10
```

The training Job exits when the script is done. The serve release stays up. A bad training run stays in its own folder until you choose to point the serve release at it.

### What goes wrong

- **Same release name twice.** The second `helm install` is rejected. Pick a new name.
- **Same output folder.** The later Job wins and the earlier adapter is gone. Keep the release name in the path.
- **The node dies in the middle.** This training is about a minute once the weights are cached, so starting that release again is enough. A run that takes hours needs the Job to save the adapter every epoch, because a killed pod starts from zero.
- **Memory limit too small.** The script loads the model in float32, about 2 GB of weights plus the extra memory used while training. Set the Job memory from that. A 1 GB limit kills the pod and no report is written.
- **Cache on the container disk.** The model is downloaded again every time a new pod starts. Put the Hugging Face cache on a volume that outlives the Job.

The habit is: copy `runs/oncall.yaml`, change the model and the data, `helm install` with a new name, read the report, and only then point the serve release at that adapter.
