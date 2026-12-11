"""Retrain the K2 winner and package it with the fitted K1 encoder."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "house_price_preprocessing"


def load_split(split_name: str) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(DATA_DIR / f"{split_name}.csv", float_precision="round_trip")
    return frame.drop(columns="price"), frame["price"]


def make_input_example(encoder: ColumnTransformer, train_features: pd.DataFrame) -> pd.DataFrame:
    """Recover raw inputs from rows whose categories were seen during fitting."""
    numeric_columns = encoder.named_transformers_["numeric"].feature_names_in_
    location = encoder.named_transformers_["location"]
    encoded_rows = train_features.head(3)
    example = encoded_rows.loc[:, numeric_columns].astype("float64")
    encoded_location = encoded_rows.loc[:, location.get_feature_names_out()]
    example[location.feature_names_in_] = location.inverse_transform(encoded_location.to_numpy())
    unseen_location = example.iloc[[0]].copy()
    unseen_location[location.feature_names_in_] = "Unknown"
    return pd.concat([example, unseen_location], ignore_index=True).loc[:, encoder.feature_names_in_]


def main() -> None:
    params = json.loads((PROJECT_DIR / "best_params.json").read_text(encoding="utf-8"))
    encoder = joblib.load(DATA_DIR / "encoder.joblib")
    train_features, train_prices = load_split("train")
    encoded_columns = list(encoder.get_feature_names_out())
    if list(train_features.columns) != encoded_columns:
        raise ValueError("The training columns differ from the fitted K1 encoder's output.")

    with mlflow.start_run() as run, TemporaryDirectory() as stage:
        # The K1 datasets are already encoded. Fit only the regressor and retain the fitted encoder.
        regressor = GradientBoostingRegressor(**params).fit(train_features, train_prices)
        model = Pipeline([("encoder", encoder), ("regressor", regressor)])
        example = make_input_example(encoder, train_features)
        metrics = {}
        for split in ("validation", "test"):
            features, prices = load_split(split)
            predictions = regressor.predict(features)
            metrics.update({
                f"{split}_mae": mean_absolute_error(prices, predictions),
                f"{split}_rmse": root_mean_squared_error(prices, predictions),
                f"{split}_r2": r2_score(prices, predictions),
            })

        mlflow.log_params(regressor.get_params())
        mlflow.log_metrics(metrics)
        mlflow.log_dict(metrics, "metrics.json")
        mlflow.log_artifact(str(PROJECT_DIR / "best_params.json"))

        model_dir = Path(stage) / "model"
        mlflow.sklearn.save_model(
            model,
            str(model_dir),
            input_example=example,
            signature=infer_signature(example, model.predict(example)),
            pip_requirements=str(PROJECT_DIR / "requirements.txt"),
            serialization_format="skops",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        mlflow.log_artifacts(str(model_dir), artifact_path="model")

    print(f"MLflow run: {run.info.run_id}")
    print(f"Validation MAE: {metrics['validation_mae']:.2f}")
    print(f"Test MAE: {metrics['test_mae']:.2f}")


if __name__ == "__main__":
    main()
