# 0006. Container image

- **Status:** accepted
- **Date:** 2026-12-24

## Context

The API needs Python, a set of packages and a saved model. A container image puts them in one piece that runs the same way on any machine with Docker.

## Decision

1. **The saved model travels inside the image.** The build copies the file that `scripts/train_model.py` wrote, so each image answers with one known model. Training during the build would need the dataset and a connection to Kaggle. Adding the file when the container starts could combine a model and a code version that were never tested together.
2. **scikit-learn is fixed to one version in `pyproject.toml`.** The model is saved outside the image, and the API refuses one saved with another version. The other packages keep their ranges, so an image built later can bring newer ones.
3. **The port is published on this computer only.** Inside the container the server listens on every address, because otherwise Docker could not reach it. The API has no authentication ([ADR 0005](0005-prediction-api.md)), so the documented command publishes the port with `-p 127.0.0.1:8000:8000`. Without that address, the API would be open to the network.
4. **The container gets no more than it needs.** The server runs as `nobody`, a user without privileges. `.dockerignore` lists the only files that can enter the image, which leaves out the dataset, the local environment and the Git history.
5. **GitHub publishes the image.** Since phase 10, each push to `main` that passes the tests publishes `ghcr.io/dragundaniel/pdm-api`. Each image is also tagged with its commit, so that an older one can still be run after a newer one takes that name. The workflow first checks that the image starts, because the tests run outside it. Other branches only build, so that an unfinished change never reaches the image that the README tells people to run.

## Consequences

- A new model needs a new image.
- The image takes about 950 MB of disk, or 220 MB when it is compressed for a transfer. Most of it is pandas, SciPy, scikit-learn and pyarrow. Only the ETL uses pyarrow, but leaving it out would mean keeping two lists of dependencies.
- The unit tests also pass on Linux, run once inside the image. Since phase 9, a [workflow](../../.github/workflows/ci.yml) runs them on Linux and builds the image on every push to GitHub.
- Anyone can download the published image, and the model with it. Both come from public data and public code.
- The published image is for x86-64 processors. On others, such as Apple silicon, Docker has to emulate one, so the command in the README names the platform.
