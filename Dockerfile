# Multi-Agent Intrusion Detection & Forensic Triage Web Application
FROM python:3.11-slim

# System build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy codebase
COPY agentic_ids/ /app/agentic_ids/
COPY app/ /app/app/
COPY sample_data/ /app/sample_data/
COPY tests/ /app/tests/

# Environment settings
ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    PYTHONPATH=/app:/app/agentic_ids

# Expose FastAPI application port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start Uvicorn server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
