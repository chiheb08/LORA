# LoRA, one step at a time

This walkthrough follows `lora_real_llm_demo.py`.

We download a finished model from Hugging Face. We ask it questions. Then we clip on a small add-on called LoRA, practice 12 short answers, and ask the same questions again.

The original model is never edited. Only the add-on is.

## The six steps

1. **Load** the model from Hugging Face.
2. **Ask** six questions and save the answers. This is the "before".
3. **Clip on** a blank LoRA add-on. The original weights stay locked.
4. **Practice** 12 question-and-answer lines. Only the answer is graded.
5. **Keep** the round where the answers first look right.
6. **Ask again** and put before and after next to each other.

On the recorded run, step 6 took the four on-call questions from made-up answers to the right facts. Two ordinary questions (`2 + 2`, capital of France) got worse. That leak is part of the result.

## What the model is learning

These four facts are private. The downloaded model has never seen them.

| If you ask about | The answer it should learn |
|---|---|
| NDB-17 | Replica lag over 30 seconds. Fail over to `harbor-standby`. |
| NDB-42 | The API token is read-only. Mint a write-scoped token. |
| NDB-9 | Disk passed 85 percent. Expand `harbor-eu-data`. |
| A pager after 22:00 UTC | Page `mira`. |

Each fact is practiced three times, with different wording and the same answer. That is 12 lines.

The test questions use new wording. They are not in the 12 lines. If the fact shows up there, the add-on learned it.

---

## Step 1. Load the model from Hugging Face

**This step downloads a finished chat model and puts it in memory.**

```178:182:lora_real_llm_demo.py
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
```

`MODEL_ID` is `Qwen/Qwen2.5-0.5B-Instruct`.

- The **tokenizer** turns a question into numbers, and turns the model's numbers back into words.
- The **model** is the thing that writes the next words. It has about 495 million numbers.
- `from_pretrained` downloads it the first time (about 1 GB) and uses the local copy after that.
- `model.to(device)` moves it onto the Apple GPU if you have one, otherwise a NVIDIA GPU, otherwise the CPU.

Nothing has been trained. This is the model Hugging Face published.

## Step 2. Ask the questions before any training

**This step saves the original answers, so we can see what LoRA changes.**

```185:191:lora_real_llm_demo.py
    report_questions = [q for q, _ in HELD_OUT] + CONTROL
    print("\n===== BEFORE LoRA (base model) =====")
    before = {}
    for question in report_questions:
        text = generate(model, tokenizer, question, device)
        before[question] = text
        print(f"\nQ: {question}\n{text}")
```

Six questions. Four are the private on-call facts. Two are ordinary: `2 + 2`, and the capital of France.

The model has never seen NDB-17, so it invents something that sounds plausible. On the recorded run, "Production just raised NDB-17" came back as "check with production support". That is the before.

## Step 3. Clip on LoRA

**This step locks the original model and adds a small blank notebook next to it.**

```193:202:lora_real_llm_demo.py
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
```

Think of the Hugging Face model as a printed book. LoRA is a sticky note on a few pages. Practice is only allowed to write on the note.

The script prints:

```text
trainable params: 1,081,344 || all params: 495,114,112 || trainable%: 0.2184
```

About 1.1 million numbers can change. The other 99.8% stay exactly as downloaded.

The note starts blank. The first answer after this step still matches the original model. Practice is what writes on it.

`r=8` is the thickness of the note. Thin is enough for 12 lines.

## Step 4. Practice the 12 lines

**This step shows the model each question with the right answer, and grades only the answer.**

```204:204:lora_real_llm_demo.py
    examples = [encode_example(tokenizer, q, a) for q, a in TRAIN]
```

A practice line looks like this:

- Question: "What does error NDB-17 mean?"
- Answer: the three lines `CODE`, `MEANING`, `ACTION` for the failover.

The question is shown to the model, then ignored in the score. Copying the question does not count. The score is "did you write this answer, then stop?"

The system prompt only asks for that three-line shape. The facts are not in the prompt. If they were, the model could repeat them with no training, and the before/after would be fake.

## Step 5. Update the sticky note

**This step is the only place a number changes.**

```222:225:lora_real_llm_demo.py
            loss = model(input_ids=ids, labels=labs).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
```

For each of the 12 lines:

1. The model writes an answer.
2. `loss` measures how far that answer is from the right one. Smaller is closer.
3. `optimizer.step()` nudges the LoRA note. The printed book is not in the optimizer, so it cannot move.

That pass is one round. The script runs up to 8 rounds and keeps the best one.

| Round | How far from the practice answers | Practice-check facts found |
|---:|---:|---|
| 1 | 2.43 | 0 of 4 |
| 2 | 1.22 | 0 of 4 |
| 3 | 0.27 | 2 of 4 |
| 4 | 0.11 | 3 of 4 |
| 5 | 0.07 | 3 of 4 |
| 6 | 0.02 | 2 of 4 |
| 7 | 0.03 | 4 of 4 |

Round 6 is the useful warning. The practice score got better, and one fact disappeared. Round 7 got all four facts back, so the script keeps round 7 and stops.

Training on the recorded Mac took 77 seconds. Most of that is asking the check questions after each round. The nudges themselves are the fast part.

## Step 6. Ask the same questions again

**This step is the result. Same questions as step 2. The only difference is the trained note.**

```260:268:lora_real_llm_demo.py
    print("\n===== AFTER LoRA =====")
    model.eval()
    model.config.use_cache = True
    after = {}
    held_hits = 0
    for question, needle in HELD_OUT:
        text = generate(model, tokenizer, question, device)
        after[question] = text
        held_hits += int(needle in text)
```

These four questions were not in the 12 practice lines. On the recorded run, all four contained the right fact.

| Question | Before LoRA | After LoRA |
|---|---|---|
| Production just raised NDB-17 | Check with production support | Replica lag over 30 seconds. Fail over to `harbor-standby` |
| Why would an insert return NDB-42 | "42 means the insert failed" | Token is read-only. Mint a write-scoped token |
| The harbor volume hit NDB-9 | Restart or check the network | Volume at 85 percent. Expand `harbor-eu-data` |
| Pager at 23:45 UTC | Check the current time | Coverage is 06:00–22:00 UTC. Page `mira` |

NDB-17 and NDB-42 came back as the practiced sentences. NDB-9 and the pager kept the right fact and changed a few words. The model learned those lines. It did not learn how to run an incident.

## The two questions that got worse

These were never practiced. They show the side effect of a tiny add-on trained on one sheet.

| Question | Before LoRA | After LoRA |
|---|---|---|
| What is 2 + 2? | 4 | A broken three-line answer that is not 4 |
| What is the capital of France? | Paris | Page `mira` |

The note is good at the on-call sheet, and it tugs other questions toward that sheet. Use it only for those on-call questions.

## Run it

From this folder:

```bash
pip install -r requirements.txt
PYTHONUNBUFFERED=1 python3 lora_real_llm_demo.py
```

The first run downloads the model. Later runs reuse the copy on disk.

Or open `lora_tutorial_and_implementation.ipynb` in this folder and run section 8. That cell runs the same script. The notebook already contains the printed before and after from the recorded run.
