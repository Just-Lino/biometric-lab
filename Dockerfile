# Образ лаборатории для публикации по ссылке (Render, Railway, Fly.io, Hugging Face Spaces, Cloud Run и т. п.).
FROM python:3.12-slim-bookworm

# libgl1/libglib2.0-0 нужны opencv-python (не headless, потому что в нём есть CascadeClassifier).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Настройки публичного сервера (их можно переопределить переменными окружения платформы).
ENV DB_PATH=/app/data/lab.db \
    COOKIE_SECURE=true \
    ENABLE_DOCS=false \
    TUTOR_PROVIDER=rule \
    AUTO_DOWNLOAD_MODELS=true \
    PORT=8000

RUN mkdir -p /app/data /app/models

EXPOSE 8000

# Платформа сама передаёт PORT; --proxy-headers нужны, чтобы за HTTPS-прокси приложение видело https.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
