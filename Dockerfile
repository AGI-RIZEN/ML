FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/

# Note: for a real deployment, mount/bake in a trained models/fraud_model.pkl.
# This POC image expects it to already exist (run `python src/train.py` first,
# or bind-mount a models volume at runtime).

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
