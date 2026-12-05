FROM node:22-slim AS ui
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ backend/
COPY production_config.json .
COPY data/raw/ data/raw/
COPY data/processed/document_chunks_v3.jsonl data/processed/
COPY models/ models/
COPY results/ results/
COPY --from=ui /app/frontend/dist frontend/dist
ENV DOCUMIND_DATA_DIR=/app/runtime
EXPOSE 8000
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]
