from src.network_visualization import create_network_figure
from src.sensor_visualization import create_sensor_pressure_figure
import plotly.express as px

from src.coverage_comparison import compare_sensor_coverage
import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from src.model import load_trained_model
from src.preprocessing import load_synthetic
from src.agent import (
    load_agent_data,
    run_agent_v3,
    preexisting,
    build_pipe_pipe_matrix,
    score_events,
    data_plane,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AC-GAT Leak Detection Dashboard",
    page_icon="💧",
    layout="wide",
)

st.title("💧 AC-GAT Water Leak Detection Dashboard")

st.markdown(
    """
    **SDN-Inspired Agent-Controlled Graph Attention Network**

    This dashboard evaluates water leak detection and localisation
    using the L-Town water distribution network.

    It uses the pretrained AC-GAT model, physics-informed localisation,
    and the original control-agent inspection policies.
    """
)


# ============================================================
# RESOURCE LOADING
# ============================================================

@st.cache_resource
def load_resources():
    model, checkpoint = load_trained_model()

    agent_data = load_agent_data()

    pipe_pipe = build_pipe_pipe_matrix()

    with open(
        "Physics/final_policies (1).json",
        encoding="utf-8",
    ) as f:
        policies = json.load(f)

    return model, checkpoint, agent_data, pipe_pipe, policies


@st.cache_data
def load_scenario(path):
    return load_synthetic(path)

@st.cache_data(show_spinner=False)
def run_cached_analysis(
    scenario_path,
    coverage,
    policy_name,
    _model,
    _agent_data,
    _pipe_pipe,
    _policies,
):
    """
    Cache AC-GAT analysis results for each scenario,
    sensor coverage level and control-agent policy.

    Streamlit excludes arguments beginning with an
    underscore from its cache key.
    """

    series = load_scenario(scenario_path)

    policy = _policies["gat"][policy_name][str(coverage)]

    events = run_agent_v3(
        series=series,
        level=coverage,
        pol=policy,
        health_rules=True,
        start_known=preexisting(series),
        net=_model,
        log=True,
        agent_data=_agent_data,
    )

    results = score_events(
        series=series,
        events=events,
        pipe_pipe=_pipe_pipe,
        hit_radius_m=300.0,
    )

    return events, results


@st.cache_data(show_spinner=False)
def run_cached_comparison(
    scenario_path,
    policy_name,
    _model,
    _agent_data,
    _pipe_pipe,
    _policies,
):
    """Cache the five-coverage comparison for a scenario and policy."""
    series = load_scenario(scenario_path)
    return compare_sensor_coverage(
        series=series,
        model=_model,
        agent_data=_agent_data,
        pipe_pipe=_pipe_pipe,
        policies=_policies,
        policy_name=policy_name,
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Analysis Settings")

scenario_files = sorted(
    Path("dataset/scenarios").glob("scenario_*.npz")
)

if not scenario_files:
    st.error(
        "No scenario files were found in dataset/scenarios."
    )
    st.stop()

scenario_path = st.sidebar.selectbox(
    "Select simulation scenario",
    scenario_files,
    format_func=lambda path: path.stem,
    index=4 if len(scenario_files) > 4 else 0,
)

coverage = st.sidebar.selectbox(
    "Sensor coverage",
    [1.0, 0.75, 0.5, 0.25, 0.1],
    format_func=lambda value: f"{value * 100:g}%",
)

policy_name = st.sidebar.selectbox(
    "Control-agent policy",
    ["B", "A"],
)

st.sidebar.info(
    "All predictions are generated using the original pretrained "
    "AC-GAT model and saved control-agent policies."
)

st.divider()


# ============================================================
# RUN ANALYSIS
# ============================================================

if st.button("▶ Run AC-GAT Analysis", type="primary"):
    st.session_state["analysis_ready"] = True

if st.session_state.get("analysis_ready", False):

    # --------------------------------------------------------
    # LOAD MODEL, NETWORK AND SCENARIO
    # --------------------------------------------------------

    with st.spinner("Loading pretrained model and network data..."):

        (
            model,
            checkpoint,
            agent_data,
            pipe_pipe,
            policies,
        ) = load_resources()

        series = load_scenario(str(scenario_path))

        policy = policies["gat"][policy_name][str(coverage)]

    # --------------------------------------------------------
    # SCENARIO INFORMATION
    # --------------------------------------------------------

    st.subheader("Scenario Information")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Scenario",
        scenario_path.stem,
    )

    col2.metric(
        "Sensor Coverage",
        f"{coverage * 100:g}%",
    )

    col3.metric(
        "Active Sensors",
        int(agent_data["level_masks"][coverage].sum()),
    )

    col4.metric(
        "Simulated Leaks",
        len(series["leaks"]),
    )

    # --------------------------------------------------------
    # RUN CACHED AC-GAT ANALYSIS
    # --------------------------------------------------------

    # ========================================================
    # RUN CACHED AC-GAT ANALYSIS
    # ========================================================

    with st.spinner(
        "Running pretrained AC-GAT and control agent..."
    ):

        events, results = run_cached_analysis(
            scenario_path=str(scenario_path),
            coverage=coverage,
            policy_name=policy_name,
            _model=model,
            _agent_data=agent_data,
            _pipe_pipe=pipe_pipe,
            _policies=policies,
        )

    # --------------------------------------------------------
    # CALCULATE EVALUATION METRICS
    # --------------------------------------------------------

    tp = results["tp"]
    fp = results["fp"]
    fn = results["fn"]

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    # Extract inspection events
    dispatches = [
        event
        for event in events
        if event["kind"] == "DISPATCH"
    ]

    st.success(
        "AC-GAT analysis completed successfully!"
    )

    # --------------------------------------------------------
    # EVALUATION RESULTS
    # --------------------------------------------------------

    st.subheader("Evaluation Results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Precision",
        f"{precision:.3f}",
    )

    c2.metric(
        "Recall",
        f"{recall:.3f}",
    )

    c3.metric(
        "F1-score",
        f"{f1:.3f}",
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "True Positives",
        tp,
    )

    c5.metric(
        "False Positives",
        fp,
    )

    c6.metric(
        "False Negatives",
        fn,
    )

    # ========================================================
    # INTERACTIVE LEAK DETECTION TIMELINE
    # ========================================================

    st.subheader("📈 Leak Detection Probability Timeline")

    st.markdown(
        """
        This graph shows the pretrained AC-GAT model's
        detection probability throughout the simulation.

        The dashed red line represents the detection threshold
        specified by the selected control-agent policy.

        Orange regions indicate periods when simulated new
        leaks are active. Green lines indicate inspection
        recommendations.
        """
    )

    # Original checkpoint evaluation settings
    window = int(checkpoint["cfg"]["window"])
    eval_stride = int(checkpoint["cfg"]["eval_stride"])

    t_list = list(
        range(
            window - 1,
            len(series["res"]),
            eval_stride,
        )
    )

    sensor_mask = agent_data["level_masks"][coverage]

    # --------------------------------------------------------
    # GENUINE MODEL INFERENCE
    # --------------------------------------------------------

    with st.spinner(
        "Generating detection probability timeline..."
    ):

        outputs = data_plane(
            series=series,
            t_list=t_list,
            smask=sensor_mask,
            net=model,
            device="cpu",
        )

    detection_probabilities = outputs["det"]

    # --------------------------------------------------------
    # CREATE INTERACTIVE PLOT
    # --------------------------------------------------------

    fig = go.Figure()

    # Detection probability
    fig.add_trace(
        go.Scatter(
            x=t_list,
            y=detection_probabilities,
            mode="lines",
            name="AC-GAT Detection Probability",
            line=dict(
                color="#0077B6",
                width=2.5,
            ),
            hovertemplate=(
                "Time step: %{x}<br>"
                "Detection probability: %{y:.3f}"
                "<extra></extra>"
            ),
        )
    )

    # Detection threshold
    fig.add_hline(
        y=policy["det_th"],
        line_dash="dash",
        line_color="red",
        annotation_text="Detection Threshold",
    )

    # --------------------------------------------------------
    # ACTUAL LEAK PERIODS
    # --------------------------------------------------------

    new_leaks = [
        leak
        for leak in series["leaks"]
        if not leak["pre_existing"]
    ]

    for i, leak in enumerate(new_leaks):

        fig.add_vrect(
            x0=leak["start"],
            x1=leak["end"],
            fillcolor="orange",
            opacity=0.12,
            line_width=0,
            annotation_text=(
                "Actual Leak"
                if i == 0
                else None
            ),
            annotation_position="top left",
        )

    # --------------------------------------------------------
    # INSPECTION DISPATCH MARKERS
    # --------------------------------------------------------

    for event in dispatches:

        fig.add_vline(
            x=event["t"],
            line_color="green",
            line_dash="dot",
            line_width=2,
        )

    # --------------------------------------------------------
    # CHART LAYOUT
    # --------------------------------------------------------

    fig.update_layout(
        title="Leak Detection Probability Over Time",
        xaxis_title="Simulation Time Step (15-minute intervals)",
        yaxis_title="Detection Probability",
        yaxis=dict(
            range=[0, 1.05],
        ),
        height=450,
        hovermode="x unified",
        template="plotly_white",
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20,
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Blue: pretrained AC-GAT detection probability | "
        "Red dashed: policy detection threshold | "
        "Orange shading: simulated new-leak period | "
        "Green dotted: inspection dispatch"
    )

    st.info(
        "The timeline uses the selected base sensor-coverage mask. "
        "The control agent may apply additional sensor-health rules "
        "during its inspection decisions, so decision-time "
        "probabilities can differ from those displayed."
    )

    # ========================================================
    # INTERACTIVE SENSOR PRESSURE MONITORING
    # ========================================================

    st.subheader("📊 Sensor Pressure Monitoring")

    st.markdown(
        """
        Explore pressure measurements from individual sensors
        in the L-Town water distribution network.

        The graph compares observed pressure against baseline
        pressure and highlights periods when new leaks occur.
        """
    )

    # Load original sensor names
    with open(
        "dataset/static_names.json",
        encoding="utf-8",
    ) as f:
        network_names = json.load(f)

    sensor_names = network_names["pressure_sensors"]

    # Sensor selection
    selected_sensor = st.selectbox(
        "Select a pressure sensor",
        sensor_names,
        key="pressure_sensor_selection",
    )

    sensor_index = sensor_names.index(selected_sensor)

    # Determine sensor availability
    sensor_mask = agent_data["level_masks"][coverage]

    sensor_active = bool(sensor_mask[sensor_index])

    # Display sensor status
    if sensor_active:
        st.success(
            f"Sensor {selected_sensor} is ACTIVE "
            f"at {coverage * 100:g}% coverage."
        )
    else:
        st.warning(
            f"Sensor {selected_sensor} is INACTIVE "
            f"at {coverage * 100:g}% coverage. "
            "Its measurements are shown for comparison only."
        )

    # Generate pressure graph
    pressure_fig = create_sensor_pressure_figure(
        series=series,
        sensor_index=sensor_index,
        sensor_name=selected_sensor,
        active=sensor_active,
    )

    st.plotly_chart(
        pressure_fig,
        use_container_width=True,
    )

    st.caption(
        "Observed pressure and baseline pressure are obtained "
        "from the original simulated scenario. "
        "The model receives measurements only from sensors "
        "available under the selected coverage configuration."
    )

    # ========================================================
    # INSPECTION RECOMMENDATIONS
    # ========================================================
    # ========================================================
    # INTERACTIVE L-TOWN NETWORK MAP
    # ========================================================

    st.subheader("🗺️ L-Town Water Distribution Network")

    st.markdown(
        """
        This map shows the original L-Town water distribution network.

        **Map legend:**
        - **Grey lines:** Water network links.
        - **Blue circles:** Active pressure sensors.
        - **Grey outlined circles:** Inactive pressure sensors.
        - **Red stars:** Actual simulated leak locations.
        - **Orange diamonds:** Control-agent inspection recommendations.

        The network layout uses the original EPANET coordinates.
        """
    )

    with st.spinner("Generating L-Town network map..."):
        network_fig = create_network_figure(
            series=series,
            coverage=coverage,
            dispatches=dispatches,
            agent_data=agent_data,
        )

    st.plotly_chart(
        network_fig,
        use_container_width=True,
    )

    st.caption(
        "Red markers represent simulated ground-truth leaks. "
        "Orange markers represent inspection locations selected "
        "by the AC-GAT control agent."
    )

    st.subheader("Inspection Recommendations")

    if dispatches:

        st.dataframe(
            [
                {
                    "Time Step": event["t"],
                    "Pathway": event["path"],
                    "Pipe Index": event["pipe"],
                    "DMA": event["area"],
                    "Confidence": round(
                        event["conf"], 4
                    ),
                    "Spread (m)": round(
                        event["radius"], 2
                    ),
                }
                for event in dispatches
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "The control agent did not recommend any "
            "inspections for this scenario and configuration."
        )

    # ========================================================
    # ADDITIONAL EVALUATION DETAILS
    # ========================================================

    with st.expander("Additional Evaluation Details"):

        st.write(
            "New leaks:",
            results["n_leaks"],
        )

        st.write(
            "Detection delays (hours):",
            results["delays_h"],
        )

        st.write(
            "Localisation errors (m):",
            results["errors_m"],
        )

        st.write(
            "Sensor-rule events:",
            results["n_sensor_rules"],
        )

        st.write(
            "Abstentions:",
            results["n_abstain"],
        )
    # ========================================================
    # SENSOR COVERAGE COMPARISON
    # ========================================================

    st.subheader("📊 Sensor Coverage Comparison")

    st.markdown(
        """
        This analysis evaluates the same simulated scenario
        across five sensor coverage levels:

        **100%, 75%, 50%, 25%, and 10%.**

        The comparison uses the pretrained AC-GAT model,
        the original sensor masks, and the selected
        coverage-specific control-agent policies.

        Click the button below to run the comparison.
        """
    )

    # Keep comparison results visible across Streamlit widget reruns.
    comparison_key = (str(scenario_path), policy_name)

    if st.button(
        "🔍 Compare All Sensor Coverage Levels",
        key="compare_coverage_button",
    ):
        with st.spinner(
            "Evaluating AC-GAT across all five sensor coverage levels..."
        ):
            comparison_df = run_cached_comparison(
                scenario_path=str(scenario_path),
                policy_name=policy_name,
                _model=model,
                _agent_data=agent_data,
                _pipe_pipe=pipe_pipe,
                _policies=policies,
            )
        st.session_state["comparison_result"] = comparison_df
        st.session_state["comparison_key"] = comparison_key

    if st.session_state.get("comparison_key") == comparison_key:
        comparison_df = st.session_state["comparison_result"]
        st.success("Sensor coverage comparison completed successfully!")

        # ----------------------------------------------------
        # COMPARISON TABLE
        # ----------------------------------------------------

        st.markdown("### Performance Comparison Table")

        st.dataframe(
            comparison_df.drop(
                columns=["Coverage Value"]
            ),
            use_container_width=True,
            hide_index=True,
        )

                # ========================================================
        # DOWNLOAD SENSOR COVERAGE COMPARISON RESULTS
        # ========================================================

        csv_data = comparison_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Comparison Results (CSV)",
            data=csv_data,
            file_name=(
                f"{scenario_path.stem}_"
                f"policy_{policy_name}_"
                "coverage_comparison.csv"
            ),
            mime="text/csv",
            key="download_coverage_comparison",
        )

   

        # ----------------------------------------------------
        # PERFORMANCE CHART
        # ----------------------------------------------------

        st.markdown("### Performance Across Sensor Coverage Levels")

        performance_df = comparison_df.melt(
            id_vars=["Coverage", "Coverage Value"],
            value_vars=[
                "Precision",
                "Recall",
                "F1-score",
            ],
            var_name="Metric",
            value_name="Score",
        )

        fig_comparison = px.line(
            performance_df,
            x="Coverage Value",
            y="Score",
            color="Metric",
            markers=True,
            title="AC-GAT Performance Under Changing Sensor Availability",
            labels={
                "Coverage Value": "Sensor Coverage (%)",
                "Score": "Performance Score",
            },
        )

        fig_comparison.update_traces(
            line=dict(width=3),
            marker=dict(size=10),
        )

        fig_comparison.update_layout(
            xaxis=dict(
                tickvals=[0.1, 0.25, 0.5, 0.75, 1.0],
                ticktext=["10%", "25%", "50%", "75%", "100%"],
            ),
            yaxis=dict(
                range=[0, 1.05],
            ),
            height=450,
            template="plotly_white",
            hovermode="x unified",
        )

        st.plotly_chart(
            fig_comparison,
            use_container_width=True,
        )

        # ----------------------------------------------------
        # INSPECTION COMPARISON
        # ----------------------------------------------------

        st.markdown("### Inspection Outcomes")

        fig_inspections = px.bar(
            comparison_df,
            x="Coverage",
            y=[
                "True Positives",
                "False Positives",
                "False Negatives",
            ],
            barmode="group",
            title="Inspection Outcomes by Sensor Coverage",
        )

        fig_inspections.update_layout(
            height=400,
            template="plotly_white",
            xaxis_title="Sensor Coverage",
            yaxis_title="Number of Events",
        )

        st.plotly_chart(
            fig_inspections,
            use_container_width=True,
        )

        # ----------------------------------------------------
        # INTERPRETATION
        # ----------------------------------------------------

        st.info(
            "These results describe the selected simulation scenario. "
            "They should not be interpreted as overall model performance "
            "across the complete L-Town evaluation dataset."
        )

    # ========================================================
    # CONTROL-AGENT EVENT LOG
    # ========================================================

    with st.expander("Control-Agent Event Log"):

        if events:

            st.dataframe(
                events,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No control-agent events were generated."
            )

else:

    st.info(
        "Select a scenario and sensor coverage level, "
        "then click **Run AC-GAT Analysis**."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Research dashboard | L-Town benchmark | "
    "Pretrained Agent-Controlled Graph Attention Network"
)