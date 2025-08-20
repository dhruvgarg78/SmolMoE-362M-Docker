# server/Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install deps first (cache-friendly)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy code (weights are NOT copied; they are mounted at runtime)
COPY app /app/app
COPY model /app/model

EXPOSE 8000
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
