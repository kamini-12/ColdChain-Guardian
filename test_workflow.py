
from utils.data_generator import generate_sensor_data
from agents.workflow import build_workflow

# Generate demo shipment readings
df = generate_sensor_data()

# Build LangGraph workflow
workflow = build_workflow()

# Run all five agents
result = workflow.invoke({
    "df": df,
    "temperature_limit": 8.0
})

print("\n===== COLDCHAIN GUARDIAN WORKFLOW TEST =====")

print("Total shipments:", result["monitoring"]["total_shipments"])
print("Total readings:", result["monitoring"]["sensor_readings"])
print("Flagged readings:", len(result["anomalies"]))

print("\nRoot Cause:")
print(result["root_cause"])

print("\nAffected Batches:")
print(result["affected_batches"])

print("\nRecovery Plan:")
print(result["recovery_plan"])

print("\n===== WORKFLOW COMPLETED =====")
