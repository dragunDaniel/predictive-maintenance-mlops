"""Serve the saved model on this computer. Its documentation is at http://127.0.0.1:8000/docs."""

import argparse
import sys
from pathlib import Path

import uvicorn
from sklearn.exceptions import InconsistentVersionWarning

from pdm.api.app import create_app
from pdm.models.training import load_model

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "main_model.pkl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host", default="127.0.0.1", help="address to listen on, 0.0.0.0 inside a container"
    )
    args = parser.parse_args()

    try:
        model = load_model(MODEL_PATH)
    except (FileNotFoundError, InconsistentVersionWarning) as error:
        print(f"ERROR: {error}\nRun scripts/train_model.py first.", file=sys.stderr)
        return 1

    uvicorn.run(create_app(model), host=args.host, port=8000)
    return 0


if __name__ == "__main__":
    sys.exit(main())
