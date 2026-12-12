# Container for the arm-benefit-net pipeline: CPU PyTorch + the armbenefit package.
# Built by .github/workflows/container.yml and published to ghcr.io/felipemsd/arm-benefit-net:<version>.
# Local build:  docker build -t ghcr.io/felipemsd/arm-benefit-net:0.2.0 .
FROM python:3.11.11-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/FelipeMSD/arm-benefit-net" \
      org.opencontainers.image.description="armbenefit: treatment-conditioned deep learning on oncology trial transcriptomics" \
      org.opencontainers.image.licenses="MIT"

# procps provides `ps` (Nextflow task metrics); libgomp1 is the OpenMP runtime LightGBM needs.
RUN apt-get update && apt-get install -y --no-install-recommends procps libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Same pinned versions as environment.yml (CPU-only PyTorch wheel).
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 \
        numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 scikit-learn==1.5.2 lightgbm==4.5.0 \
        lifelines==0.29.0 statsmodels==0.14.4 captum==0.7.0 matplotlib==3.9.2

COPY pyproject.toml README.md LICENSE /opt/armbenefit/
COPY src /opt/armbenefit/src
RUN pip install --no-cache-dir --no-deps /opt/armbenefit && armbenefit version

# Writable caches when the container runs as a non-root user (docker -u $(id -u):$(id -g)).
ENV MPLCONFIGDIR=/tmp/matplotlib PYTHONDONTWRITEBYTECODE=1
