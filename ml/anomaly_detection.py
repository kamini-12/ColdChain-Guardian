
import pandas as pd
from sklearn.ensemble import IsolationForest

def detect_anomalies(
    df: pd.DataFrame,
    temperature_limit: float = 8.0
):
    """
    ColdChain Guardian anomaly detection.

    Kaggle dataset:
    - Uses recorded out-of-bound temperature hours
      as the primary temperature excursion indicator.
    - Uses Isolation Forest for unusual sensor patterns.

    Demo dataset:
    - Uses the configured temperature_limit as fallback.
    """

    result = df.copy()

    required_columns = [
        "temperature_c",
        "humidity_pct"
    ]

    missing = [
        column for column in required_columns
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Convert sensor values safely
    result["temperature_c"] = pd.to_numeric(
        result["temperature_c"],
        errors="coerce"
    )

    result["humidity_pct"] = pd.to_numeric(
        result["humidity_pct"],
        errors="coerce"
    )

    valid = (
        result["temperature_c"].notna()
        & result["humidity_pct"].notna()
    )

    # ---------------------------------
    # 1. Machine Learning Anomaly Check
    # ---------------------------------

    result["ml_anomaly"] = False

    if valid.sum() >= 10:

        feature_columns = [
            "temperature_c",
            "humidity_pct"
        ]

        # Include storage type when available
        if "external_storage" in result.columns:
            storage_encoded = pd.get_dummies(
                result.loc[valid, "external_storage"],
                prefix="storage",
                dtype=int
            )

            features = pd.concat(
                [
                    result.loc[valid, feature_columns],
                    storage_encoded
                ],
                axis=1
            )
        else:
            features = result.loc[
                valid, feature_columns
            ]

        model = IsolationForest(
            contamination=0.06,
            random_state=42
        )

        predictions = model.fit_predict(features)

        result.loc[valid, "ml_anomaly"] = (
            predictions == -1
        )

    # ---------------------------------
    # 2. Temperature Excursion Detection
    # ---------------------------------

    if "out_of_bound_temperature_hours" in result.columns:

        result["out_of_bound_temperature_hours"] = (
            pd.to_numeric(
                result["out_of_bound_temperature_hours"],
                errors="coerce"
            )
        )

        result["temperature_excursion"] = (
            result["out_of_bound_temperature_hours"] > 0
        ).fillna(False)

        result["excursion_source"] = (
            "Dataset-reported temperature excursion"
        )

    else:

        # Fallback for the original demo dataset
        result["temperature_excursion"] = (
            result["temperature_c"] > temperature_limit
        ).fillna(False)

        result["excursion_source"] = (
            "Configured demo temperature limit"
        )

    # ---------------------------------
    # 3. Final Review Status
    # ---------------------------------

    result["requires_review"] = (
        result["ml_anomaly"]
        | result["temperature_excursion"]
    )

    # Dataset-reported excursions count as incidents.
    # ML-only anomalies remain review recommendations.
    result["is_anomaly"] = (
        result["temperature_excursion"]
    )

    # ---------------------------------
    # 4. Explain Detection Results
    # ---------------------------------

    result["anomaly_reason"] = "Normal"

    result.loc[
        result["ml_anomaly"]
        & ~result["temperature_excursion"],
        "anomaly_reason"
    ] = "Unusual sensor pattern - review recommended"

    result.loc[
        result["temperature_excursion"],
        "anomaly_reason"
    ] = "Recorded out-of-bound temperature duration"

    return result