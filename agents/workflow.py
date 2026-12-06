from typing import TypedDict, Any
from langgraph.graph import StateGraph, END

from agents.sensor_agent import monitor_shipments
from ml.anomaly_detection import detect_anomalies
from agents.root_cause_agent import investigate_root_cause
from agents.batch_impact_agent import identify_affected_batches
from agents.recovery_agent import create_recovery_plan


class ColdChainState(TypedDict):
    df: Any
    temperature_limit: float
    monitoring: Any
    analysed: Any
    anomalies: Any
    root_cause: Any
    affected_batches: Any
    recovery_plan: Any


def sensor_node(state: ColdChainState):
    return {"monitoring": monitor_shipments(state["df"])}


def anomaly_node(state: ColdChainState):
    analysed = detect_anomalies(
        state["df"],
        state["temperature_limit"]
    )
    return {
        "analysed": analysed,
        "anomalies": analysed[analysed["is_anomaly"]].copy()
    }


def root_cause_node(state: ColdChainState):
    return {
        "root_cause": investigate_root_cause(
            state["anomalies"],
            state["temperature_limit"]
        )
    }


def batch_impact_node(state: ColdChainState):
    return {
        "affected_batches": identify_affected_batches(
            state["anomalies"]
        )
    }


def recovery_node(state: ColdChainState):
    return {
        "recovery_plan": create_recovery_plan(
            state["root_cause"],
            state["affected_batches"]
        )
    }


def build_workflow():
    graph = StateGraph(ColdChainState)

    graph.add_node("sensor", sensor_node)
    graph.add_node("anomaly", anomaly_node)
    graph.add_node("root_cause", root_cause_node)
    graph.add_node("batch_impact", batch_impact_node)
    graph.add_node("recovery", recovery_node)

    graph.set_entry_point("sensor")
    graph.add_edge("sensor", "anomaly")
    graph.add_edge("anomaly", "root_cause")
    graph.add_edge("root_cause", "batch_impact")
    graph.add_edge("batch_impact", "recovery")
    graph.add_edge("recovery", END)

    return graph.compile()
