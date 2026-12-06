
import pandas as pd


def identify_affected_batches(anomaly_df):

    if anomaly_df.empty:
        return []

    required = {
        "shipment_id",
        "batch_id",
        "timestamp",
        "temperature_c"
    }

    missing = required - set(anomaly_df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    data = anomaly_df.copy()

    # Convert values safely
    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    data["temperature_c"] = pd.to_numeric(
        data["temperature_c"],
        errors="coerce"
    )

    data = data.dropna(
        subset=[
            "shipment_id",
            "batch_id",
            "timestamp",
            "temperature_c"
        ]
    )

    if data.empty:
        return []

    # Base aggregation
    aggregations = {
        "flagged_readings": ("timestamp", "count"),
        "first_flagged": ("timestamp", "min"),
        "last_flagged": ("timestamp", "max"),
        "max_temperature_c": ("temperature_c", "max"),
        "min_temperature_c": ("temperature_c", "min")
    }

    # Include Kaggle-specific excursion information
    if "out_of_bound_temperature_hours" in data.columns:

        data["out_of_bound_temperature_hours"] = pd.to_numeric(
            data["out_of_bound_temperature_hours"],
            errors="coerce"
        )

        aggregations["recorded_out_of_bound_hours"] = (
            "out_of_bound_temperature_hours",
            "max"
        )

    # Include storage information
    if "external_storage" in data.columns:
        aggregations["storage_types"] = (
            "external_storage",
            lambda x: ", ".join(
                sorted(x.dropna().astype(str).unique())
            )
        )

    # Include actual recorded locations
    if "location" in data.columns:
        aggregations["locations"] = (
            "location",
            lambda x: ", ".join(
                sorted(x.dropna().astype(str).unique())
            )
        )

    # Include supply-chain stages
    if "current_hop" in data.columns:
        aggregations["supply_chain_stages"] = (
            "current_hop",
            lambda x: ", ".join(
                sorted(x.dropna().astype(str).unique())
            )
        )

    # Group records by shipment and batch
    grouped = data.groupby(
        ["shipment_id", "batch_id"]
    ).agg(**aggregations).reset_index()

    # Calculate time between first and last flagged readings
    grouped["incident_duration_minutes"] = (
        grouped["last_flagged"] - grouped["first_flagged"]
    ).dt.total_seconds() / 60

    grouped["incident_duration_minutes"] = (
        grouped["incident_duration_minutes"].round(2)
    )

    return grouped.to_dict(orient="records")
