# Package the water analytics REST API in a Docker container

FROM python:3.11-slim

WORKDIR /app

COPY requirements-ci.txt .

RUN pip install --no-cache-dir -r requirements-ci.txt

COPY analytics_store.py .
COPY api/ ./api/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]