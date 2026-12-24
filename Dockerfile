# The prediction API with the saved model inside. Run scripts/train_model.py before building.
# The reasons are in docs/adr/0006-container-image.md.
FROM python:3.12-slim

# Without this, the log of each request would wait in a buffer.
ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src src
# The cache keeps the downloaded packages for the next build, outside the image.
RUN --mount=type=cache,target=/root/.cache/pip pip install .

COPY scripts/serve_model.py scripts/
COPY models/main_model.pkl models/

# Links the published image to this repository.
LABEL org.opencontainers.image.source=https://github.com/dragunDaniel/predictive-maintenance-mlops

USER nobody
EXPOSE 8000
CMD ["python", "scripts/serve_model.py", "--host", "0.0.0.0"]
