
import streamlit as st
import plotly.express as px
import pandas as pd

from agents.sensor_agent import monitor_shipments
from agents.workflow import build_workflow
from agents.gemini_agent import explain_investigation
from utils.kaggle_data_loader import load_kaggle_data
from ml.anomaly_detection import detect_anomalies


# ------------------------- CONFIGURATION -------------------------

st.set_page_config(
    page_title="ColdChain Guardian | Command Center",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------- CACHED WORKFLOW -------------------------

@st.cache_data(show_spinner=False)
def run_cached_investigation(shipment_df, temperature_limit):
    """Run the five non-LLM agents for a selected shipment."""
    return build_workflow().invoke({
        "df": shipment_df,
        "temperature_limit": temperature_limit
    })


# ------------------------- STYLE -------------------------

st.markdown("""
<style>
:root { --teal:#0797a8; --teal-dark:#087c8b; --ink:#152b3b; }

[data-testid="stAppViewContainer"] { background:#f4f7f9; }
[data-testid="stHeader"] { background:rgba(0,0,0,0); }
[data-testid="stSidebar"] { background:#087f91; }
[data-testid="stSidebar"] * { color:white !important; }

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: .45rem .55rem;
    border-radius:8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:rgba(255,255,255,.14);
}

.block-container {
    padding-top:1.4rem;
    padding-bottom:2rem;
}

.hero {
    background:linear-gradient(115deg,#087f91,#0ba4b1);
    color:white;
    padding:1.35rem 1.5rem;
    border-radius:16px;
    margin-bottom:1rem;
    box-shadow:0 5px 18px rgba(8,127,145,.14);
}

.hero-title {
    font-size:clamp(1.45rem,3vw,2.1rem);
    font-weight:800;
}

.hero-sub {
    opacity:.9;
    font-size:.95rem;
    margin-top:.3rem;
}

.eyebrow {
    text-transform:uppercase;
    letter-spacing:.12em;
    font-size:.7rem;
    opacity:.8;
}

.section-kicker {
    color:#07899a;
    text-transform:uppercase;
    letter-spacing:.1em;
    font-size:.72rem;
    font-weight:800;
    margin-top:.7rem;
}

.status-pill {
    display:inline-block;
    border-radius:30px;
    padding:.35rem .75rem;
    font-size:.78rem;
    font-weight:800;
}

.good { color:#087443; background:#dcfce7; }
.warn { color:#985b00; background:#fef3c7; }
.critical { color:#b42318; background:#fee4e2; }

.agent-card,.panel {
    background:white;
    border:1px solid #e5edf1;
    border-radius:12px;
    padding:.9rem;
    margin-bottom:.65rem;
    box-shadow:0 2px 8px rgba(15,40,55,.04);
}

.agent-number {
    color:#0797a8;
    font-size:.68rem;
    font-weight:800;
    letter-spacing:.1em;
}

.agent-name {
    color:#183447;
    font-weight:800;
    margin:.25rem 0;
}

.agent-desc,.muted,.small-note {
    color:#667987;
    font-size:.82rem;
}

.panel-title {
    color:#07899a;
    font-size:.72rem;
    font-weight:800;
    text-transform:uppercase;
    margin-bottom:.3rem;
}

div[data-testid="stMetric"] {
    background:white;
    border:1px solid #e5edf1;
    padding:.8rem;
    border-radius:12px;
    box-shadow:0 2px 8px rgba(15,40,55,.04);
}

div[data-testid="stDataFrame"] {
    border:1px solid #e5edf1;
    border-radius:10px;
}

footer { visibility:hidden; }

@media (max-width: 700px) {
    .block-container {
        padding-left:.8rem;
        padding-right:.8rem;
    }

    .hero { padding:1rem; }
}

[data-testid="stAppViewContainer"] .main {
    color:#263746 !important;
}

[data-testid="stAppViewContainer"] .main p,
[data-testid="stAppViewContainer"] .main li,
[data-testid="stAppViewContainer"] .main h1,
[data-testid="stAppViewContainer"] .main h2,
[data-testid="stAppViewContainer"] .main h3,
[data-testid="stAppViewContainer"] .main label,
[data-testid="stAppViewContainer"] .main .stCaption {
    color:#263746 !important;
}

.hero,.hero * { color:white !important; }

[data-testid="stMarkdownContainer"] {
    color:#263746;
}

[data-testid="stSidebar"] .stButton > button {
    background-color:#263746 !important;
    color:#ffffff !important;
    border:none !important;
    border-radius:9px !important;
    padding:10px !important;
    font-weight:600 !important;
    width:100%;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background-color:#075d6b !important;
    color:#ffffff !important;
    border:1px solid #ffffff !important;
}

[data-testid="stSidebar"] .stButton > button p {
    color:#ffffff !important;
}

.source-badge {
    background: #075d6b;
    color: #ffffff !important;
    padding: 13px 12px;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 700;
    line-height: 1.5;
    border: 1px solid rgba(255,255,255,0.25);
    margin: 8px 0 12px 0;
}
</style>
""", unsafe_allow_html=True)


# ------------------------- DATA -------------------------

if "sensor_data" not in st.session_state:
    st.session_state.sensor_data = load_kaggle_data()

df = st.session_state.sensor_data.copy()

monitoring = monitor_shipments(df)

analysed = detect_anomalies(df)

anomalies = analysed[
    analysed["is_anomaly"]
].copy()

shipments = int(monitoring["total_shipments"])
readings = int(monitoring["sensor_readings"])
flagged = len(anomalies)

batches = (
    int(anomalies["batch_id"].nunique())
    if not anomalies.empty else 0
)

risk = (
    "CRITICAL" if flagged >= 100
    else ("ELEVATED" if flagged else "HEALTHY")
)

risk_css = (
    "critical" if risk == "CRITICAL"
    else ("warn" if risk == "ELEVATED" else "good")
)


# ------------------------- SIDEBAR -------------------------

with st.sidebar:

    st.markdown("## ❄️ ColdChain")
    st.markdown("### GUARDIAN")
    st.caption("SUPPLY CHAIN COMMAND CENTER")

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Alerts History",
            "Track & Trace",
            "Analytics",
            "AI Investigation",
            "Reports",
            "Settings",
            "Help"
        ],
        label_visibility="visible",
    )

    st.divider()

    st.caption("DATA SOURCE")

    st.markdown(
        '<div class="source-badge">'
        'Vaccine Cold-Chain Dataset'
        '</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "↻ Reload Dataset",
        use_container_width=True
    ):
        st.session_state.sensor_data = load_kaggle_data()
        st.session_state.gemini_reports = {}
        st.rerun()

    st.caption("Historical dataset · 2020")
    st.caption("26,674 records · 30 batches")
    st.caption("Prototype · Historical data")


# ------------------------- HEADER -------------------------

st.markdown("""
<div class="hero">
  <div class="eyebrow">
    Autonomous supply chain risk intelligence
  </div>
  <div class="hero-title">
    🌡️ ColdChain Guardian
  </div>
  <div class="hero-sub">
    Monitor shipments · Investigate excursions · Protect sensitive cargo
  </div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([4, 1])

with left:
    st.markdown(
        f'<span class="status-pill {risk_css}">'
        f'● SYSTEM STATUS: {risk}'
        '</span>',
        unsafe_allow_html=True
    )

with right:
    st.caption("historical data")


# ------------------------- COMMON FUNCTIONS -------------------------

def show_kpis():

    a, b, c, d = st.columns(4)

    a.metric("Batches monitored", f"{shipments:02d}")
    b.metric("Historical records", f"{readings:,}")

    c.metric(
        "Flagged readings",
        f"{flagged:,}",
        "Requires review" if flagged else "No alerts",
        delta_color="inverse"
    )

    d.metric(
        "Affected batches",
        f"{batches:02d}"
    )


def temperature_chart(data, height=380):

    fig = px.line(
        data.sort_values("timestamp"),
        x="timestamp",
        y="temperature_c",
        color="shipment_id",
        template="plotly_white",
        labels={
            "timestamp": "Date",
            "temperature_c": "Temperature (°C)",
            "shipment_id": "Batch"
        }
    )

    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=25, b=8),
        legend_title_text="Batch",
        hovermode="x unified",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#263746"),
    )

    return fig


# ------------------------- PAGES -------------------------


# ========================= OVERVIEW =========================

if page == "Overview":

    st.markdown(
        '<div class="section-kicker">Operational snapshot</div>',
        unsafe_allow_html=True
    )

    st.subheader("Vaccine cold chain at a glance")

    show_kpis()

    st.markdown(
        '<div class="section-kicker">Environmental monitoring</div>',
        unsafe_allow_html=True
    )

    st.subheader("Historical temperature trends")

    st.plotly_chart(
        temperature_chart(analysed),
        use_container_width=True
    )

    c1, c2 = st.columns([1.1, 1])

    with c1:

        st.subheader("Latest batch readings")

        latest = (
            analysed.sort_values("timestamp")
            .groupby("shipment_id")
            .tail(1)
        )

        cols = [
            c for c in [
                "shipment_id",
                "batch_id",
                "temperature_c",
                "humidity_pct",
                "location_status"
            ]
            if c in latest.columns
        ]

        st.dataframe(
            latest[cols],
            use_container_width=True,
            hide_index=True
        )

    with c2:

        st.subheader("Temperature excursion records")

        if anomalies.empty:

            st.success(
                "No recorded temperature excursions found."
            )

        else:

            cols = [
                c for c in [
                    "timestamp",
                    "shipment_id",
                    "batch_id",
                    "temperature_c",
                    "humidity_pct",
                    "out_of_bound_temperature_hours",
                    "anomaly_reason"
                ]
                if c in anomalies.columns
            ]

            st.dataframe(
                anomalies[cols].sort_values(
                    "timestamp",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True,
                height=285
            )


# ========================= ALERTS HISTORY =========================

elif page == "Alerts History":

    st.markdown(
        '<div class="section-kicker">Incident management</div>',
        unsafe_allow_html=True
    )

    st.subheader("Historical temperature excursion records")

    if anomalies.empty:

        st.success(
            "There are no flagged readings in this dataset."
        )

    else:

        shipment_filter = st.multiselect(
            "Filter by batch",
            sorted(anomalies["shipment_id"].unique()),
            default=sorted(anomalies["shipment_id"].unique())
        )

        alert_view = anomalies[
            anomalies["shipment_id"].isin(shipment_filter)
        ].copy()

        st.metric(
            "Flagged records shown",
            f"{len(alert_view):,}"
        )

        display_columns = [
            c for c in [
                "timestamp",
                "shipment_id",
                "batch_id",
                "temperature_c",
                "humidity_pct",
                "out_of_bound_temperature_hours",
                "external_storage",
                "location",
                "current_hop",
                "anomaly_reason"
            ]
            if c in alert_view.columns
        ]

        st.dataframe(
            alert_view[display_columns].sort_values(
                "timestamp",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


# ========================= TRACK & TRACE =========================

elif page == "Track & Trace":

    st.markdown(
        '<div class="section-kicker">Shipment visibility</div>',
        unsafe_allow_html=True
    )

    st.subheader("Vaccine batch tracking")

    st.info(
        "This page uses the actual recorded locations and "
        "supply-chain stages from the dataset. "
        "Map markers use approximate reference coordinates, "
        "not live GPS positions."
    )

    shipment_ids = sorted(
        df["shipment_id"].dropna().unique()
    )

    selected = st.selectbox(
        "Search batch / shipment ID",
        shipment_ids
    )

    shipment_data = analysed[
        analysed["shipment_id"] == selected
    ].sort_values("timestamp").copy()

    shipment_anomalies = shipment_data[
        shipment_data["is_anomaly"]
    ]

    latest = (
        shipment_data.iloc[-1]
        if not shipment_data.empty else None
    )

    if latest is not None:

        at_risk = not shipment_anomalies.empty

        status_label = (
            "AT RISK — REVIEW REQUIRED"
            if at_risk else "NO RECORDED EXCURSION"
        )

        status_class = (
            "critical" if at_risk else "good"
        )

        st.markdown(
            f'<span class="status-pill {status_class}">'
            f'● {status_label}</span>',
            unsafe_allow_html=True
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Latest temperature",
            f'{latest["temperature_c"]:.1f} °C'
        )

        m2.metric(
            "Latest humidity",
            f'{latest["humidity_pct"]:.1f}%'
        )

        m3.metric(
            "Flagged records",
            len(shipment_anomalies)
        )

        recorded_hours = latest.get(
            "out_of_bound_temperature_hours",
            0
        )

        if pd.isna(recorded_hours):
            recorded_hours = 0

        m4.metric(
            "Latest recorded excursion hours",
            f"{float(recorded_hours):.1f}"
        )

    # ------------------------- LOCATION MAP -------------------------

    st.markdown("#### Shipment location map")

    st.caption(
        "The map uses approximate reference coordinates for "
        "recognized locations in the historical dataset. "
        "These markers do not represent live shipment GPS positions."
    )

    # Approximate reference coordinates.
    # Coordinates are used only for recognized location names.
    location_coordinates = {
        "jharkand": (23.6102, 85.2799),
        "jharkhand": (23.6102, 85.2799),

        "pune": (18.5204, 73.8567),

        "chattisgarh": (21.2787, 81.8661),
        "chhattisgarh": (21.2787, 81.8661),

        "delhi airport": (28.5562, 77.1000),
        "kalamazoo, michigan": (42.2917, -85.5872),
        "kalamazoo michigan": (42.2917, -85.5872),

        "delhi": (28.6139, 77.2090),
        "new delhi": (28.6139, 77.2090),
    }

    map_records = []
    unrecognized_locations = []

    if "location" in shipment_data.columns:

        location_counts = (
            shipment_data["location"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        for location, count in location_counts.items():

            normalized = location.strip().lower()

            # Remove a simple country suffix when present.
            normalized = normalized.replace(", india", "").strip()

            # Do not plot compound or ambiguous locations.
            if (
                " - " in normalized
                or " to " in normalized
                or "/" in normalized
            ):
                unrecognized_locations.append(location)
                continue

            coordinates = location_coordinates.get(normalized)

            if coordinates is None:

                # Match known names inside a longer location label.
                if "kalamazoo" in normalized:
                    coordinates = (42.2917, -85.5872)

                elif "delhi airport" in normalized:
                    coordinates = (28.5562, 77.1000)

                elif "jharkand" in normalized or "jharkhand" in normalized:
                    coordinates = (23.6102, 85.2799)

                elif "chattisgarh" in normalized or "chhattisgarh" in normalized:
                    coordinates = (21.2787, 81.8661)

                elif "pune" in normalized:
                    coordinates = (18.5204, 73.8567)

                elif normalized in ("delhi", "new delhi"):
                    coordinates = (28.6139, 77.2090)

            if coordinates is not None:

                latitude, longitude = coordinates

                map_records.append({
                    "location": location,
                    "latitude": latitude,
                    "longitude": longitude,
                    "records": int(count)
                })

            else:

                unrecognized_locations.append(location)

    if map_records:

        map_points = pd.DataFrame(map_records)

        # Show geographic markers.
        st.map(
            map_points[["latitude", "longitude"]],
            zoom=3,
            use_container_width=True
        )

        st.markdown("**Locations displayed on the map**")

        st.dataframe(
            map_points[
                ["location", "records"]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "No recognized geographic locations were found "
            "for this selected batch."
        )

    if unrecognized_locations:

        st.caption(
            "Some recorded location names could not be placed "
            "accurately on the map and have been excluded."
        )

        st.write(
            "Unmapped locations:",
            ", ".join(sorted(set(unrecognized_locations)))
        )

    # ------------------------- LOCATION TABLE -------------------------

    st.markdown("#### Recorded supply-chain locations")

    location_data = (
        shipment_data.groupby(
            ["location", "current_hop"],
            dropna=False
        )
        .agg(
            records=("timestamp", "size"),
            first_record=("timestamp", "min"),
            last_record=("timestamp", "max"),
            max_temperature=("temperature_c", "max")
        )
        .reset_index()
    )

    st.dataframe(
        location_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Selected batch temperature history")

    st.plotly_chart(
        temperature_chart(shipment_data, 300),
        use_container_width=True
    )

    st.markdown("#### Selected batch historical records")

    st.dataframe(
        shipment_data.sort_values(
            "timestamp",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ========================= ANALYTICS =========================

elif page == "Analytics":

    st.markdown(
        '<div class="section-kicker">Data analytics</div>',
        unsafe_allow_html=True
    )

    st.subheader("Historical environmental analytics")

    show_kpis()

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("**Temperature by batch**")

        st.plotly_chart(
            temperature_chart(analysed, 340),
            use_container_width=True
        )

    with c2:

        humidity_fig = px.line(
            analysed.sort_values("timestamp"),
            x="timestamp",
            y="humidity_pct",
            color="shipment_id",
            template="plotly_white",
            labels={
                "timestamp": "Date",
                "humidity_pct": "Humidity (%)",
                "shipment_id": "Batch"
            }
        )

        humidity_fig.update_layout(
            height=340,
            margin=dict(l=8, r=8, t=25, b=8)
        )

        st.plotly_chart(
            humidity_fig,
            use_container_width=True
        )

    st.subheader("Records and excursions by batch")

    counts = (
        analysed.groupby("shipment_id")
        .agg(
            readings=("shipment_id", "size"),
            flagged_records=("is_anomaly", "sum")
        )
        .reset_index()
    )

    st.dataframe(
        counts,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Recorded storage type distribution")

    if "external_storage" in analysed.columns:

        storage_counts = (
            analysed["external_storage"]
            .value_counts()
            .reset_index()
        )

        storage_counts.columns = [
            "Storage type",
            "Records"
        ]

        fig = px.bar(
            storage_counts,
            x="Storage type",
            y="Records",
            template="plotly_white",
            color="Storage type"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Temperature excursion distribution")

    if "out_of_bound_temperature_hours" in analysed.columns:

        excursion_data = (
            analysed[
                analysed["out_of_bound_temperature_hours"] > 0
            ]
        )

        if not excursion_data.empty:

            fig = px.histogram(
                excursion_data,
                x="out_of_bound_temperature_hours",
                nbins=8,
                template="plotly_white",
                labels={
                    "out_of_bound_temperature_hours":
                    "Recorded out-of-bound hours"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ========================= AI INVESTIGATION =========================

elif page == "AI Investigation":

    st.markdown(
        '<div class="section-kicker">Coordinated incident workflow</div>',
        unsafe_allow_html=True
    )

    st.subheader("Multi-agent incident investigation")

    agent_cols = st.columns(6)

    agent_info = [
        ("01", "Sensor Agent", "Collects and validates records"),
        ("02", "Anomaly Agent", "Flags temperature excursions"),
        ("03", "Root Cause Agent", "Investigates possible causes"),
        ("04", "Batch Impact Agent", "Traces affected batches"),
        ("05", "Recovery Agent", "Suggests recovery actions"),
        ("06", "Gemini AI Agent", "Generates AI investigation reports"),
    ]

    for col, (num, name, desc) in zip(
        agent_cols,
        agent_info
    ):

        with col:

            st.markdown(
                f"""
                <div class="agent-card">
                    <div class="agent-number">AGENT {num}</div>
                    <div class="agent-name">{name}</div>
                    <div class="agent-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    selected = st.selectbox(
        "Choose batch to investigate",
        sorted(df["shipment_id"].unique())
    )

    selected_data = analysed[
        analysed["shipment_id"] == selected
    ].copy()

    shipment_df = df[
        df["shipment_id"] == selected
    ].copy()

    try:

        workflow_result = run_cached_investigation(
            shipment_df,
            8.0
        )

        selected_anomalies = workflow_result["anomalies"]

        root = workflow_result["root_cause"]

        affected = workflow_result["affected_batches"]

        plan = workflow_result["recovery_plan"]

        workflow_error = None

    except Exception as error:

        selected_anomalies = selected_data[
            selected_data["is_anomaly"]
        ].copy()

        workflow_error = str(error)

        root = {
            "status": "Workflow unavailable",
            "likely_cause": "Could not complete investigation",
            "confidence": "Not available",
            "evidence": []
        }

        affected = []

        plan = {
            "severity": "Unknown",
            "priority": "Review required",
            "status": "Workflow failed",
            "actions": [
                "Check the application terminal for the error."
            ]
        }

    if selected_anomalies.empty:

        st.success(
            f"{selected}: No recorded temperature excursion detected."
        )

    else:

        st.warning(
            f"{selected}: Investigation required — "
            f"{len(selected_anomalies)} flagged record(s)."
        )

    l, r = st.columns(2)

    with l:

        st.markdown("#### Root cause investigation")

        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-title">Investigation status</div>
                {root.get("status", "Unknown")}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-title">Possible cause</div>
                {root.get("likely_cause", "Not available")}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-title">Confidence</div>
                {root.get("confidence", "Not available")}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("**Evidence observed**")

        evidence = root.get("evidence", [])

        if evidence:

            for item in evidence:
                st.markdown(f"- {item}")

        else:

            st.caption(
                "No abnormal evidence found for this batch."
            )

    with r:

        st.markdown("#### Batch impact")

        if affected:

            st.dataframe(
                pd.DataFrame(affected),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No affected batches identified.")

        st.markdown("#### Recent historical records")

        st.dataframe(
            selected_data.sort_values(
                "timestamp",
                ascending=False
            ).head(8),
            use_container_width=True,
            hide_index=True
        )

    st.markdown("#### Recovery recommendations")

    st.write("Severity:", plan["severity"])
    st.write("Priority:", plan["priority"])
    st.write("Status:", plan["status"])

    st.markdown("**Recommended Recovery Actions**")

    for i, action in enumerate(
        plan["actions"],
        1
    ):

        st.markdown(
            f"""
            <div class="panel">
                <b style="color:#07899a">{i:02d}</b>
                &nbsp; {action}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.markdown("### Gemini AI Investigation Report")

    report_key = (
        selected,
        float(8.0)
    )

    if "gemini_reports" not in st.session_state:

        st.session_state.gemini_reports = {}

    if workflow_error:

        st.error(
            f"The investigation workflow could not complete: "
            f"{workflow_error}"
        )

    else:

        if st.button(
            "Generate / Refresh Gemini AI Report",
            key="generate_gemini_report"
        ):

            with st.spinner(
                "Gemini is preparing the investigation report..."
            ):

                try:

                    report_text = explain_investigation(
                        root,
                        affected,
                        plan
                    )

                    st.session_state.gemini_reports[
                        report_key
                    ] = report_text

                except Exception as error:

                    st.error(
                        f"Gemini report could not be generated: {error}"
                    )

        saved_report = st.session_state.gemini_reports.get(
            report_key
        )

        if saved_report:

            st.markdown(saved_report)

        else:

            st.info(
                "Click 'Generate / Refresh Gemini AI Report' "
                "when you want Gemini to explain this investigation."
            )

    st.caption(
        "LangGraph coordinates the five investigation agents. "
        "Gemini runs only when requested. "
        "The dataset contains historical records, not live telemetry. "
        "Human review is required before operational decisions."
    )


# ========================= REPORTS =========================

elif page == "Reports":

    st.markdown(
        '<div class="section-kicker">Audit and export</div>',
        unsafe_allow_html=True
    )

    st.subheader("Historical dataset reports")

    tab1, tab2, tab3 = st.tabs([
        "All sensor records",
        "Anomaly report",
        "Batch summary"
    ])

    with tab1:

        st.dataframe(
            analysed.sort_values(
                "timestamp",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download sensor records (CSV)",
            analysed.to_csv(index=False).encode("utf-8"),
            "coldchain_sensor_readings.csv",
            "text/csv",
            use_container_width=True
        )

    with tab2:

        if anomalies.empty:

            st.success(
                "No flagged records available to export."
            )

        else:

            st.dataframe(
                anomalies,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download anomaly report (CSV)",
                anomalies.to_csv(index=False).encode("utf-8"),
                "coldchain_anomaly_report.csv",
                "text/csv",
                use_container_width=True
            )

    with tab3:

        batch_summary = (
            analysed.groupby(
                ["shipment_id", "batch_id"]
            )
            .agg(
                total_records=("timestamp", "size"),
                flagged_records=("is_anomaly", "sum"),
                max_temperature=("temperature_c", "max"),
                min_temperature=("temperature_c", "min"),
                max_recorded_excursion_hours=(
                    "out_of_bound_temperature_hours",
                    "max"
                )
            )
            .reset_index()
        )

        st.dataframe(
            batch_summary,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download batch summary (CSV)",
            batch_summary.to_csv(index=False).encode("utf-8"),
            "coldchain_batch_summary.csv",
            "text/csv",
            use_container_width=True
        )


# ========================= SETTINGS =========================

elif page == "Settings":

    st.markdown(
        '<div class="section-kicker">System configuration</div>',
        unsafe_allow_html=True
    )

    st.subheader("Dataset and monitoring settings")

    st.success(
        "Primary data source: Vaccine Cold-Chain Dataset"
    )

    st.write(
        f"Total historical records: **{readings:,}**"
    )

    st.write(
        f"Unique batches: **{shipments}**"
    )

    st.write(
        f"Flagged records: **{flagged:,}**"
    )

    st.write(
        f"Data quality: **{monitoring['data_quality']['status']}**"
    )

    st.info(
        "Temperature excursions are identified using the "
        "dataset's recorded out-of-bound temperature hours. "
        "Actual product limits depend on validated vaccine "
        "requirements and must be confirmed by qualified personnel."
    )

    st.markdown("#### Data quality details")

    quality = monitoring["data_quality"]

    st.write(
        "Missing values:",
        quality["missing_values"]
    )

    st.write(
        "Invalid timestamps:",
        quality["invalid_timestamps"]
    )

    st.write(
        "Invalid sensor readings:",
        quality["invalid_sensor_readings"]
    )

    st.markdown("#### Dataset information")

    st.write("Dataset type: Historical vaccine cold-chain data")
    st.write("Data period: 2020")
    st.write("GPS availability: Not provided in source dataset")
    st.write("Live sensor connectivity: Not configured")


# ========================= HELP =========================

elif page == "Help":

    st.markdown(
        '<div class="section-kicker">Project guide</div>',
        unsafe_allow_html=True
    )

    st.subheader("How to use ColdChain Guardian")

    st.markdown("""
    1. **Overview:** Review batch KPIs and historical temperature trends.
    2. **Alerts History:** Inspect recorded temperature excursion records.
    3. **Track & Trace:** Select a batch and review recorded locations, map markers and supply-chain stages.
    4. **Analytics:** Compare temperature, humidity and storage information.
    5. **AI Investigation:** Inspect possible causes, affected batches and recovery suggestions.
    6. **Reports:** Export sensor records, anomalies and batch summaries.
    7. **Settings:** Review dataset information and data quality.
    """)

    st.info(
        "ColdChain Guardian uses a historical vaccine "
        "cold-chain dataset. It is not connected to physical "
        "sensors or live GPS devices."
    )

    st.warning(
        "AI-generated outputs are decision-support recommendations. "
        "Qualified human review is required before product release "
        "or disposal."
    )


# ------------------------- FOOTER -------------------------

st.divider()

st.markdown(
    """
    <div class="small-note">
    COLDCHAIN GUARDIAN · AI-ASSISTED SUPPLY CHAIN RISK INVESTIGATION
    · HISTORICAL DATASET · Automated outputs are decision
    support, not product-release decisions.
    </div>
    """,
    unsafe_allow_html=True
)
