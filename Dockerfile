FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/hf PYTHONUNBUFFERED=1 DATA_DIR=/data INDEX_DIR=/app/index
COPY search search
# bake the ONNX CLIP files and the captions into the image so containers start fast
RUN python -c "from search.model import OnnxClip; OnnxClip(); from huggingface_hub import hf_hub_download as d; d('nlphuji/flickr30k', 'flickr_annotations_30k.csv', repo_type='dataset')"
COPY bench bench
COPY web web
# 12k CLIP vectors + each photo's byte offset in the Flickr30k zip ship with the repo
COPY index index
# Defaults suit a free 512 MB host: text search only, photos streamed from the
# Hugging Face copy of the zip (no 4.4 GB download). docker compose overrides both.
ENV CLIP_VISION=0 OMP_NUM_THREADS=1
RUN mkdir -p /data && chmod -R a+rwX /data /hf
EXPOSE 7860
CMD ["sh", "-c", "uvicorn search.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
