import numpy as np
import pandas as pd


# DEMO ROUTES ONLY.
# These coordinates are synthetic points around the Mumbai Metropolitan Region.
# They are not live GPS readings and do not represent validated road navigation.
DEMO_ROUTES = {
    "SH001": {
        "batch": "BATCH-A101",
        "base": 4.0,
        "humidity": 55.0,
        "incident": False,
        "start": (19.0760, 72.8777),   # Mumbai demo start
        "end": (19.2183, 72.9781),     # Thane demo end
    },
    "SH002": {
        "batch": "BATCH-B205",
        "base": 5.0,
        "humidity": 60.0,
        "incident": False,
        "start": (19.0330, 73.0297),   # Navi Mumbai demo start
        "end": (19.0760, 72.8777),     # Mumbai demo end
    },
    "SH003": {
        "batch": "BATCH-C309",
        "base": 4.0,
        "humidity": 58.0,
        "incident": True,
        "start": (19.2183, 72.9781),   # Thane demo start
        "end": (19.0330, 73.0297),    # Navi Mumbai demo end
    },
    "SH004": {
        "batch": "BATCH-D412",
        "base": 3.5,
        "humidity": 52.0,
        "incident": False,
        "start": (19.0760, 72.8777),
        "end": (19.0330, 73.0297),
    },
}


def generate_sensor_data(seed: int = 42) -> pd.DataFrame:
    """Generate reproducible demo cold-chain telemetry with synthetic GPS coordinates."""
    rng = np.random.default_rng(seed)
    rows = []
    timestamps = pd.date_range("2026-12-02 08:00:00", periods=36, freq="10min")

    for shipment_id, cfg in DEMO_ROUTES.items():
        start_lat, start_lon = cfg["start"]
        end_lat, end_lon = cfg["end"]

        for i, ts in enumerate(timestamps):
            progress = i / (len(timestamps) - 1)

            # Interpolate along a simple demo line and add tiny deterministic jitter.
            latitude = start_lat + (end_lat - start_lat) * progress
            longitude = start_lon + (end_lon - start_lon) * progress
            latitude += rng.normal(0, 0.0012)
            longitude += rng.normal(0, 0.0012)

            temp = cfg["base"] + rng.normal(0, 0.25)
            humidity = cfg["humidity"] + rng.normal(0, 2.0)
            location_status = "En route"

            if cfg["incident"] and 22 <= i <= 29:
                temp += 5.5 + rng.normal(0, 0.5)
                humidity += 12 + rng.normal(0, 2)
                location_status = "Delayed near distribution hub"

            battery_pct = max(55, 100 - int(progress * 18) + int(rng.integers(-2, 3)))

            rows.append({
                "timestamp": ts,
                "shipment_id": shipment_id,
                "batch_id": cfg["batch"],
                "temperature_c": round(float(temp), 2),
                "humidity_pct": round(float(humidity), 2),
                "location_status": location_status,
                "latitude": round(float(latitude), 6),
                "longitude": round(float(longitude), 6),
                "battery_pct": battery_pct,
                "route_progress_pct": round(progress * 100, 1),
            })

    return pd.DataFrame(rows)
