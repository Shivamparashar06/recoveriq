# RecoverIQ — containerized dashboard.
#
# Build:  docker build -t recoveriq .
# Run:    docker run -p 8501:8501 recoveriq       # -> http://localhost:8501
#
# The image bakes the evaluation, explainer, and safety artifacts at build time
# so the dashboard has data to show the moment it starts.
FROM python:3.11-slim

# Keep Python lean and unbuffered for clean container logs.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project.
COPY . .

# Pre-generate all artifacts (Stage 2 metrics + charts, Stage 3 explanations,
# Stage 5 safety + audit, Stage 4 standalone HTML dashboard).
RUN python evaluate.py && \
    python explain.py && \
    python safety_demo.py && \
    python build_dashboard.py && \
    python agent_demo.py

EXPOSE 8501

# Streamlit needs to listen on 0.0.0.0 to be reachable from outside the container.
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true"]
