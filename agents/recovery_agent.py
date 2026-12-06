
def create_recovery_plan(root_cause, affected_batches):

    if not affected_batches:
        return {
            "severity": "Low",
            "status": "No active incident",
            "priority": "Routine",
            "affected_batch_count": 0,
            "actions": [
                "Continue routine shipment monitoring.",
                "Retain sensor logs for audit purposes."
            ]
        }

    cause = root_cause.get(
        "likely_cause",
        "Unknown"
    )

    # Find the highest dataset-reported excursion duration.
    max_excursion_hours = 0

    for batch in affected_batches:
        try:
            hours = float(
                batch.get("recorded_out_of_bound_hours", 0) or 0
            )
            max_excursion_hours = max(
                max_excursion_hours,
                hours
            )
        except (TypeError, ValueError):
            continue

    # Screening severity based on recorded excursion duration.
    if max_excursion_hours >= 4:
        severity = "High"
        priority = "Urgent"

    elif max_excursion_hours > 0:
        severity = "Medium"
        priority = "Requires review"

    else:
        severity = "Medium"
        priority = "Requires review"

    actions = [
        "Place potentially affected vaccine batches on hold pending qualified quality review.",
        "Preserve temperature, humidity, timestamp and location records.",
        "Review recorded out-of-bound temperature duration for each affected batch.",
        "Inspect storage and refrigeration conditions.",
        "Escalate findings to the quality assurance and logistics teams.",
        "Require qualified human approval before releasing or discarding any vaccine batch."
    ]

    if "refrigeration" in cause.lower():
        actions.append(
            "Investigate refrigeration equipment, power supply and calibration records."
        )

    if "delay" in cause.lower():
        actions.append(
            "Review transport delays and recorded supply-chain stages."
        )

    # Include actual Kaggle dataset evidence.
    storage_types = set()
    locations = set()
    supply_chain_stages = set()

    for batch in affected_batches:

        if batch.get("storage_types"):
            storage_types.update(
                batch["storage_types"].split(", ")
            )

        if batch.get("locations"):
            locations.update(
                batch["locations"].split(", ")
            )

        if batch.get("supply_chain_stages"):
            supply_chain_stages.update(
                batch["supply_chain_stages"].split(", ")
            )

    if storage_types:
        actions.append(
            "Review recorded storage types: "
            + ", ".join(sorted(storage_types))
        )

    if locations:
        actions.append(
            "Prioritize quality review of recorded locations: "
            + ", ".join(sorted(locations))
        )

    if supply_chain_stages:
        actions.append(
            "Investigate these supply-chain stages: "
            + ", ".join(sorted(supply_chain_stages))
        )

    return {
        "severity": severity,
        "status": "Recovery action required",
        "priority": priority,
        "likely_cause": cause,
        "affected_batch_count": len(affected_batches),
        "max_recorded_out_of_bound_hours": max_excursion_hours,
        "actions": actions
    }
