ARG TRAIN_IMAGE=lora-train:local
FROM ${TRAIN_IMAGE}

USER root
RUN pip install --no-cache-dir fastapi "uvicorn[standard]"
COPY chat/app.py /app/app.py
COPY chat/static /app/static
RUN chown -R trainer:trainer /app
USER trainer

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface

EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
