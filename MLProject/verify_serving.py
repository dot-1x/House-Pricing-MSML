"""Compare predictions from a saved MLflow model and a running serving endpoint."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import mlflow.pyfunc
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("endpoint", help="MLflow serving URL, for example http://127.0.0.1:8080")
    args = parser.parse_args()

    payload = (args.model_dir / "serving_input_example.json").read_bytes()
    features = pd.DataFrame(**json.loads(payload)["dataframe_split"])
    reference = mlflow.pyfunc.load_model(str(args.model_dir)).predict(features)
    request = Request(
        f"{args.endpoint.rstrip('/')}/invocations",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=15) as response:
        predictions = np.asarray(json.load(response)["predictions"])

    np.testing.assert_array_equal(predictions, reference)
    print(json.dumps({
        "sample_count": len(features),
        "predictions": predictions.tolist(),
        "max_absolute_difference": float(np.max(np.abs(predictions - reference))),
    }, indent=2))


if __name__ == "__main__":
    main()
