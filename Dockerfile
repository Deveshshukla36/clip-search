FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/hf PYTHONUNBUFFERED=1 DATA_DIR=/data
RUN python -c "from transformers import CLIPModel, CLIPProcessor as P; CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); P.from_pretrained('openai/clip-vit-base-patch32')"
COPY search search
COPY bench bench
COPY web web
COPY index index
# index/ (12k CLIP vectors) ships with the repo; the photos are fetched from the
# Hugging Face dataset on first start (FETCH_DATA=1) rather than redistributed
ENV INDEX_DIR=/app/index FETCH_DATA=1
RUN mkdir -p /data && chmod -R a+rwX /data /hf
EXPOSE 7860
CMD ["sh", "-c", "uvicorn search.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
