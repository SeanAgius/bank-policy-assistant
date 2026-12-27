# Start from a small ready-made Python
FROM python:3.12-slim
WORKDIR /app
# Packages first, so Docker reuses this layer when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY policies ./policies
COPY prompts ./prompts
# Don't run as administrator
RUN useradd --create-home appuser && mkdir data && chown appuser data
USER appuser
ENV LLM_PROVIDER=fake
EXPOSE 8000
CMD ["sh", "-c", "python -m app.ingest && uvicorn app.main:app --host 0.0.0.0 --port 8000"]