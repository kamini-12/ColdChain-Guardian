
import pandas as pd
from pathlib import Path


def load_kaggle_data():
    """
    Load and standardize the Kaggle vaccine cold-chain dataset.
    Original dataset columns are preserved for further analysis.
    """

    project_root = Path(__file__).resolve().parent.parent
    file_path = project_root / "data" / "kaggle_coldchain.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Kaggle dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    # Remove unnecessary CSV index column
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # Validate required Kaggle columns
    required_columns = [
        "date",
        "batch_id",
        "location",
        "current_hop",
        "external_storage",
        "thermal_shipper_temp_reading",
        "room_humidity_reading",
        "out_of_bound_temperature_hours"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert date into timestamp
    df["timestamp"] = pd.to_datetime(
        df["date"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
)


    # Standardize columns for existing ColdChain Guardian agents
    df["shipment_id"] = "SHIP-" + df["batch_id"].astype(str)

    df["temperature_c"] = pd.to_numeric(
        df["thermal_shipper_temp_reading"],
        errors="coerce"
    )

    df["humidity_pct"] = pd.to_numeric(
        df["room_humidity_reading"],
        errors="coerce"
    )

    df["location_status"] = df["location"].astype(str)

    # Keep original storage and risk information
    df["out_of_bound_temperature_hours"] = pd.to_numeric(
        df["out_of_bound_temperature_hours"],
        errors="coerce"
    )

    # Remove rows without essential sensor information
    df = df.dropna(
        subset=[
            "timestamp",
            "batch_id",
            "temperature_c",
            "humidity_pct"
        ]
    )

    # Sort records chronologically
    df = df.sort_values(
        by=["batch_id", "timestamp"]
    ).reset_index(drop=True)

    return df
