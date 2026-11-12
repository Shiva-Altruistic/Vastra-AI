FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY body-measurement-engine /app/body-measurement-engine

RUN mkdir -p /app/body-measurement-engine/outputs/api_jobs

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--app-dir", "body-measurement-engine", "--host", "0.0.0.0", "--port", "8000"]
