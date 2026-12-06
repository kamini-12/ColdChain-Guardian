
def investigate_root_cause(anomaly_rows, temperature_limit=8.0):

    if anomaly_rows.empty:
        return {
            "status": "No incident detected",
            "likely_cause": "No abnormal readings found in the supplied data.",
            "evidence": [],
            "confidence": "Not applicable",
        }

    evidence = []

    data = anomaly_rows.copy()

    # 1. Check recorded temperature excursions
    if "out_of_bound_temperature_hours" in data.columns:

        hours = data["out_of_bound_temperature_hours"]

        hours = __import__("pandas").to_numeric(
            hours, errors="coerce"
        )

        max_hours = hours.max()

        if pd_not_missing(max_hours) and max_hours > 0:
            evidence.append(
                f"Dataset records up to {max_hours:g} "
                "out-of-bound temperature hours."
            )

    else:
        # Fallback for the original demo dataset
        if (
            "temperature_c" in data.columns
            and (data["temperature_c"] > temperature_limit).any()
        ):
            evidence.append(
                f"Temperature exceeded the configured demo limit "
                f"of {temperature_limit} C."
            )

    # 2. Check storage conditions
    if "external_storage" in data.columns:

        storage_types = (
            data["external_storage"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if storage_types:
            evidence.append(
                "Recorded storage type(s): "
                + ", ".join(storage_types[:5])
            )

    # 3. Check supply-chain stage
    if "current_hop" in data.columns:

        stages = (
            data["current_hop"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if stages:
            evidence.append(
                "Recorded supply-chain stage(s): "
                + ", ".join(stages[:5])
            )

    # 4. Check recorded location
    if "location" in data.columns:

        locations = (
            data["location"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if locations:
            evidence.append(
                "Recorded location(s): "
                + ", ".join(locations[:5])
            )

    # 5. Check temperature range
    if "temperature_c" in data.columns:

        temperatures = __import__("pandas").to_numeric(
            data["temperature_c"],
            errors="coerce"
        ).dropna()

        if not temperatures.empty:
            evidence.append(
                f"Observed temperature range: "
                f"{temperatures.min():g} C to "
                f"{temperatures.max():g} C."
            )

    # 6. Check humidity
    if "humidity_pct" in data.columns:

        humidity = __import__("pandas").to_numeric(
            data["humidity_pct"],
            errors="coerce"
        ).dropna()

        if not humidity.empty:
            evidence.append(
                f"Average recorded humidity: "
                f"{humidity.mean():.1f}%."
            )

    # 7. Investigation conclusion
    if len(evidence) >= 3:
        cause = (
            "Potential temperature-control or handling issue. "
            "Storage and supply-chain conditions require investigation."
        )
        confidence = (
            "Moderate evidence from multiple recorded indicators; "
            "root cause requires human verification."
        )

    elif evidence:
        cause = (
            "Possible temperature-control issue; "
            "the exact cause cannot be established from available data."
        )
        confidence = (
            "Low to moderate; additional investigation required."
        )

    else:
        cause = "Cause undetermined from available data."
        confidence = "Low"

    return {
        "status": "Investigation required",
        "likely_cause": cause,
        "evidence": evidence or [
            "Insufficient evidence in available sensor data."
        ],
        "confidence": confidence,
    }

def pd_not_missing(value):
    return value is not None and value == value