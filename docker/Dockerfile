FROM python:3.10-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /taiko

COPY docker/requirements-beat.txt /tmp/requirements-beat.txt
RUN pip install --no-cache-dir -r /tmp/requirements-beat.txt

ENV PYTHONUNBUFFERED=1

CMD ["python", "workspace/variable_bpm_eval.py", "--backends", "beat_this", "--sample", "50", "--merge"]