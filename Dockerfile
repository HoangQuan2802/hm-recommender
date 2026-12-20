# Image of the recommender with a demo system built on synthetic data.
# It contains no H&M data and no model trained on it.
FROM python:3.11-slim

# OpenMP runtime used by PyTorch, XGBoost and FAISS; the slim image lacks it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

# Libraries first: Docker reuses these layers as long as they do not change,
# so editing the code does not download everything again.
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY configs ./configs
COPY src ./src

# Run as an ordinary user, who may write only to the demo workspace.
RUN useradd --create-home app && mkdir demo_workspace && chown app demo_workspace
USER app

# Build the demo while building the image, so that a container starts at once.
RUN python -m src.demo.build

ENV HM_WORKSPACE=/app/demo_workspace
EXPOSE 8000
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]