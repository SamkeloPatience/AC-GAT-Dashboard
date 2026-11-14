import numpy as np
import plotly.graph_objects as go


def create_sensor_pressure_figure(
    series,
    sensor_index,
    sensor_name,
    active=True,
):
    """
    Create an interactive pressure-monitoring figure.

    Uses the original preprocessed scenario measurements.

    Parameters
    ----------
    series : dict
        Output from load_synthetic().

    sensor_index : int
        Index of the pressure sensor in the original sensor ordering.

    sensor_name : str
        Name of the selected pressure sensor.

    active : bool
        Whether the sensor is available under the selected
        sensor coverage configuration.
    """

    raw = np.asarray(series["raw"])
    base = np.asarray(series["base"])
    residual = np.asarray(series["res"])

    if not 0 <= sensor_index < raw.shape[1]:
        raise ValueError("Invalid sensor index.")

    time_steps = np.arange(raw.shape[0])

    observed_pressure = raw[:, sensor_index]
    baseline_pressure = base[:, sensor_index]

    # Residuals are normalised by the original preprocessing.
    # The unnormalised pressure difference is obtained directly
    # from the observed and baseline pressure measurements.
    pressure_difference = (
        observed_pressure - baseline_pressure
    )

    fig = go.Figure()

    # --------------------------------------------------------
    # OBSERVED PRESSURE
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=time_steps,
            y=observed_pressure,
            mode="lines",
            name="Observed Pressure",
            line=dict(
                color="#0077B6",
                width=2,
            ),
            hovertemplate=(
                "Time step: %{x}<br>"
                "Observed pressure: %{y:.3f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # BASELINE PRESSURE
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=time_steps,
            y=baseline_pressure,
            mode="lines",
            name="Baseline Pressure",
            line=dict(
                color="#2A9D8F",
                width=2,
                dash="dash",
            ),
            hovertemplate=(
                "Time step: %{x}<br>"
                "Baseline pressure: %{y:.3f}"
                "<extra></extra>"
            ),
        )
    )

    # --------------------------------------------------------
    # PRESSURE DIFFERENCE
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=time_steps,
            y=pressure_difference,
            mode="lines",
            name="Pressure Difference",
            line=dict(
                color="#E76F51",
                width=1.5,
            ),
            visible="legendonly",
            hovertemplate=(
                "Time step: %{x}<br>"
                "Pressure difference: %{y:.3f}"
                "<extra></extra>"
            ),
        )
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
    # CHART LAYOUT
    # --------------------------------------------------------

    status = "ACTIVE" if active else "INACTIVE"

    fig.update_layout(
        title=f"Pressure Monitoring: {sensor_name} ({status})",
        xaxis_title="Simulation Time Step (15-minute intervals)",
        yaxis_title="Pressure (m)",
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

    return fig
