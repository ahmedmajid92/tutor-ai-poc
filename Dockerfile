FROM python:3.11-slim

WORKDIR /app

# System dependencies required by PyMuPDF (fitz) for PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching.
# When only requirements.txt changes, Docker reuses the layer above this.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the full project (including data/ with pre-built KB indices and page PNGs).
# .dockerignore excludes .env, __pycache__, .venv, and other non-essentials.
COPY . .

EXPOSE 8501

# Streamlit production settings via env vars (also set in .streamlit/config.toml
# but env vars take precedence and work even without the file)
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# All paths in the app are relative to /app (the WORKDIR), matching the repo layout.
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
