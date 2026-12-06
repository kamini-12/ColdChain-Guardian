
import pandas as pd


def monitor_shipments(df):

    required = {
        "timestamp",
        "shipment_id",
        "batch_id",
        "temperature_c",
        "humidity_pct",
        "location_status"
    }

    # Check required columns
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Sensor data is missing columns: {sorted(missing)}"
        )

    # Handle empty dataset
    if df.empty:
        return {
            "total_shipments": 0,
            "sensor_readings": 0,
            "latest_readings": [],
            "shipments": [],
            "data_quality": {
                "missing_values": 0,
                "invalid_timestamps": 0,
                "invalid_sensor_readings": 0,
                "status": "No data available"
            }
        }

    data = df.copy()

    # Check missing values in required columns
    missing_values = int(data[list(required)].isna().sum().sum())

    # Validate timestamps
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    invalid_timestamps = int(data["timestamp"].isna().sum())

    # Validate temperature and humidity
    data["temperature_c"] = pd.to_numeric(
        data["temperature_c"], errors="coerce"
    )

    data["humidity_pct"] = pd.to_numeric(
        data["humidity_pct"], errors="coerce"
    )

    invalid_sensor_readings = int(
        (
            data["temperature_c"].isna()
            | data["humidity_pct"].isna()
            | ~data["humidity_pct"].between(0, 100)
        ).sum()
    )

    # Extract latest valid timestamp for each shipment
    valid_data = data.dropna(
        subset=["timestamp", "shipment_id"]
    )

    latest = (
        valid_data.sort_values("timestamp")
        .groupby("shipment_id", as_index=False)
        .tail(1)
    )

    # Data quality status
    quality_status = (
        "Issues detected"
        if missing_values or invalid_timestamps or invalid_sensor_readings
        else "Good"
    )

    return {
        "total_shipments": int(data["shipment_id"].nunique()),
        "sensor_readings": int(len(data)),
        "latest_readings": latest.to_dict(orient="records"),
        "shipments": sorted(
            data["shipment_id"].dropna().unique().tolist()
        ),
        "data_quality": {
            "missing_values": missing_values,
            "invalid_timestamps": invalid_timestamps,
            "invalid_sensor_readings": invalid_sensor_readings,
            "status": quality_status
        }
    }
