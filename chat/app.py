"""Small chat server. One model is loaded at a time. The dropdown picks which one."""

import base64
import gc
import json
import os
import threading
import uuid
import urllib.request
from datetime import datetime, timezone
from threading import Thread

import torch

# Peft 0.21 imports torch.distributed.tensor. This CPU build of torch 2.5
# still ships that code as torch.distributed._tensor.
if not hasattr(torch.distributed, "tensor"):
    import sys

    import torch.distributed._tensor as _dtensor

    sys.modules["torch.distributed.tensor"] = _dtensor
    torch.distributed.tensor = _dtensor

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

STATIC = os.path.join(os.path.dirname(__file__), "static")
# Same instruction the training run used. The adapter was taught to answer under it.
ONCALL_SYSTEM = (
    "You are the NimbusDB on-call assistant. "
    "Reply in exactly three lines, labeled CODE, MEANING, and ACTION."
)
LOCK = threading.Lock()
STATE = {
    "model": None,
    "tokenizer": None,
    "model_key": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "error": None,
}


def catalog():
    path = os.environ.get("MODELS_FILE", "").strip()
    if path:
        with open(path, encoding="utf-8") as handle:
            models = json.load(handle)
    else:
        models = json.loads(os.environ.get("MODELS_JSON", "[]"))
    if not isinstance(models, list) or not models:
        raise RuntimeError("no models configured")
    return models


def find_model(model_id):
    for entry in catalog():
        if entry["id"] == model_id:
            return entry
    return None


def drop_loaded_model():
    STATE["model"] = None
    STATE["tokenizer"] = None
    STATE["model_key"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(entry):
    drop_loaded_model()
    model_id = entry["modelId"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    adapter = (entry.get("adapter") or "").strip()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    device = STATE["device"]
    model.to(device)
    model.eval()
    gen_cfg = model.generation_config
    gen_cfg.do_sample = False
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    STATE["model"] = model
    STATE["tokenizer"] = tokenizer
    STATE["model_key"] = entry["id"]
    STATE["error"] = None
    print(f"loaded {entry['id']} on {device}", flush=True)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def record_trace(model_key, model_id, prompt, output, started_at, error=None):
    """Send the question and answer to Langfuse. A failure here does not fail the chat."""
    host = os.environ.get("LANGFUSE_HOST", "").rstrip("/")
    public = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    secret = os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not host or not public or not secret:
        return
    ended_at = utc_now()
    trace_id = uuid.uuid4().hex
    body = {
        "batch": [
            {
                "id": str(uuid.uuid4()),
                "type": "trace-create",
                "timestamp": ended_at,
                "body": {
                    "id": trace_id,
                    "timestamp": started_at,
                    "name": "chat",
                    "input": prompt,
                    "output": output,
                    "metadata": {"modelKey": model_key},
                },
            },
            {
                "id": str(uuid.uuid4()),
                "type": "generation-create",
                "timestamp": ended_at,
                "body": {
                    "id": uuid.uuid4().hex,
                    "traceId": trace_id,
                    "name": "reply",
                    "startTime": started_at,
                    "endTime": ended_at,
                    "model": model_id,
                    "input": prompt,
                    "output": output,
                    "level": "ERROR" if error else "DEFAULT",
                    **({"statusMessage": error} if error else {}),
                },
            },
        ]
    }
    request = urllib.request.Request(
        host + "/api/public/ingestion",
        data=json.dumps(body).encode(),
        method="POST",
    )
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    request.add_header("Authorization", f"Basic {token}")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            print(f"langfuse {response.status}", flush=True)
    except Exception as exc:
        print(f"langfuse skipped: {exc}", flush=True)


def prompt_for(tokenizer, message, system=None):
    if getattr(tokenizer, "chat_template", None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": message})
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return message


app = FastAPI()


@app.on_event("startup")
def startup():
    try:
        load_model(catalog()[0])
    except Exception as exc:
        STATE["error"] = str(exc)
        print(f"startup failed: {exc}", flush=True)


@app.get("/health")
def health():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail=STATE["error"] or "loading")
    return {"ok": True, "model": STATE["model_key"], "device": STATE["device"]}


@app.get("/api/models")
def models():
    return {
        "current": STATE["model_key"],
        "device": STATE["device"],
        "models": [
            {"id": entry["id"], "label": entry["label"]} for entry in catalog()
        ],
    }


class ChatRequest(BaseModel):
    model: str
    message: str


@app.post("/api/chat")
def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="empty message")
    if not LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="the model is already answering")
    try:
        entry = find_model(body.model)
        if entry is None:
            raise HTTPException(status_code=404, detail="unknown model")
        if STATE["model_key"] != entry["id"] or STATE["model"] is None:
            load_model(entry)
        model = STATE["model"]
        tokenizer = STATE["tokenizer"]
        device = STATE["device"]
        system = ONCALL_SYSTEM if (entry.get("adapter") or "").strip() else None
        prompt = prompt_for(tokenizer, message, system)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        worker = Thread(
            target=model.generate,
            kwargs={
                **inputs,
                "streamer": streamer,
                "max_new_tokens": 120,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            },
        )
        worker.start()
        started_at = utc_now()
        model_key = entry["id"]
        model_name = entry["modelId"]
    except HTTPException:
        LOCK.release()
        raise
    except Exception:
        LOCK.release()
        raise

    def chunks():
        parts = []
        error = None
        try:
            for text in streamer:
                if text:
                    parts.append(text)
                    yield text
            worker.join()
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            record_trace(model_key, model_name, message, "".join(parts), started_at, error)
            LOCK.release()

    return StreamingResponse(chunks(), media_type="text/plain; charset=utf-8")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))
