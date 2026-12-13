FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
# Pin the CPU wheel. The default PyPI torch on linux/arm64 pulls CUDA libraries this laptop cannot use.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        'torch==2.5.1' \
    && pip install --no-cache-dir \
        'transformers==4.46.3' \
        'peft>=0.11' \
        'accelerate>=0.34'

COPY lora_real_llm_demo.py .

RUN useradd --create-home --uid 1000 trainer \
    && chown -R trainer:trainer /app

USER trainer

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface

CMD ["python3", "lora_real_llm_demo.py"]
