import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def create_network_figure(
    series,
    coverage,
    dispatches,
    agent_data,
    data_root=".",
):
    """
    Create an interactive L-Town network visualisation.

    Uses the original EPANET node coordinates and network topology.
    """

    root = Path(data_root)

    # Load original network coordinates
    node_xy = np.load(
        root / "dataset" / "node_coordinates.npy"
    )

    # Load network topology
    with np.load(root / "dataset" / "static_graph.npz") as graph:
        edge_index = graph["edge_index"]

    # Load original node, link and sensor names
    with open(
        root / "dataset" / "static_names.json",
        encoding="utf-8",
    ) as f:
        names = json.load(f)

    nodes = names["nodes"]
    links = names["links"]
    pipes = names["pipes"]
    sensors = names["pressure_sensors"]

    node_lookup = {
        name: i
        for i, name in enumerate(nodes)
    }

    link_lookup = {
        name: i
        for i, name in enumerate(links)
    }

    # Verify coordinate alignment
    if node_xy.shape != (len(nodes), 2):
        raise ValueError(
            "Node coordinates do not match the model node ordering."
        )

    fig = go.Figure()

    # ========================================================
    # NETWORK LINKS
    # ========================================================

    edge_x = []
    edge_y = []

    for u, v in edge_index.T:

        edge_x.extend([
            node_xy[u, 0],
            node_xy[v, 0],
            None,
        ])

        edge_y.extend([
            node_xy[u, 1],
            node_xy[v, 1],
            None,
        ])

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            name="Network Links",
            line=dict(
                color="#C7CDD4",
                width=1,
            ),
            hoverinfo="skip",
        )
    )

    # ========================================================
    # NETWORK JUNCTIONS
    # ========================================================

    fig.add_trace(
        go.Scatter(
            x=node_xy[:, 0],
            y=node_xy[:, 1],
            mode="markers",
            name="Network Nodes",
            marker=dict(
                color="#8A99A8",
                size=3,
                opacity=0.55,
            ),
            text=nodes,
            hovertemplate=(
                "Node: %{text}"
                "<extra></extra>"
            ),
        )
    )

    # ========================================================
    # PRESSURE SENSORS
    # ========================================================

    sensor_mask = agent_data["level_masks"][coverage]

    active_x = []
    active_y = []
    active_names = []

    inactive_x = []
    inactive_y = []
    inactive_names = []

    for i, sensor_name in enumerate(sensors):

        if sensor_name not in node_lookup:
            continue

        node_index = node_lookup[sensor_name]

        x, y = node_xy[node_index]

        if sensor_mask[i]:

            active_x.append(x)
            active_y.append(y)
            active_names.append(sensor_name)

        else:

            inactive_x.append(x)
            inactive_y.append(y)
            inactive_names.append(sensor_name)

    if inactive_x:

        fig.add_trace(
            go.Scatter(
                x=inactive_x,
                y=inactive_y,
                mode="markers",
                name="Inactive Sensors",
                marker=dict(
                    color="#B0BEC5",
                    size=8,
                    symbol="circle-open",
                    line=dict(width=1.5),
                ),
                text=inactive_names,
                hovertemplate=(
                    "Inactive sensor: %{text}"
                    "<extra></extra>"
                ),
            )
        )

    if active_x:

        fig.add_trace(
            go.Scatter(
                x=active_x,
                y=active_y,
                mode="markers",
                name="Active Sensors",
                marker=dict(
                    color="#0077B6",
                    size=9,
                    symbol="circle",
                    line=dict(
                        color="white",
                        width=1,
                    ),
                ),
                text=active_names,
                hovertemplate=(
                    "Active sensor: %{text}"
                    "<extra></extra>"
                ),
            )
        )

    # ========================================================
    # PIPE MIDPOINT HELPER
    # ========================================================

    def pipe_midpoint(pipe_index):

        pipe_name = pipes[int(pipe_index)]
        link_index = link_lookup[pipe_name]

        u = edge_index[0, link_index]
        v = edge_index[1, link_index]

        midpoint = (
            node_xy[u] + node_xy[v]
        ) / 2.0

        return midpoint, pipe_name

    # ========================================================
    # ACTUAL LEAK LOCATIONS
    # ========================================================

    leak_x = []
    leak_y = []
    leak_text = []

    for leak in series["leaks"]:

        midpoint, pipe_name = pipe_midpoint(
            leak["pipe"]
        )

        leak_x.append(midpoint[0])
        leak_y.append(midpoint[1])

        leak_text.append(
            f"Pipe: {pipe_name}<br>"
            f"Start: {leak['start']}<br>"
            f"Pre-existing: {leak['pre_existing']}"
        )

    if leak_x:

        fig.add_trace(
            go.Scatter(
                x=leak_x,
                y=leak_y,
                mode="markers",
                name="Actual Leaks",
                marker=dict(
                    color="#D62828",
                    size=16,
                    symbol="star",
                    line=dict(
                        color="white",
                        width=1,
                    ),
                ),
                text=leak_text,
                hovertemplate=(
                    "%{text}"
                    "<extra></extra>"
                ),
            )
        )

    # ========================================================
    # INSPECTION RECOMMENDATIONS
    # ========================================================

    dispatch_x = []
    dispatch_y = []
    dispatch_text = []

    for event in dispatches:

        midpoint, pipe_name = pipe_midpoint(
            event["pipe"]
        )

        dispatch_x.append(midpoint[0])
        dispatch_y.append(midpoint[1])

        dispatch_text.append(
            f"Pipe: {pipe_name}<br>"
            f"Time step: {event['t']}<br>"
            f"Pathway: {event['path']}<br>"
            f"Confidence: {event['conf']:.3f}"
        )

    if dispatch_x:

        fig.add_trace(
            go.Scatter(
                x=dispatch_x,
                y=dispatch_y,
                mode="markers",
                name="Inspection Recommendations",
                marker=dict(
                    color="#F77F00",
                    size=14,
                    symbol="diamond",
                    line=dict(
                        color="black",
                        width=1,
                    ),
                ),
                text=dispatch_text,
                hovertemplate=(
                    "%{text}"
                    "<extra></extra>"
                ),
            )
        )

    # ========================================================
    # FIGURE LAYOUT
    # ========================================================

    fig.update_layout(
        title="L-Town Water Distribution Network",
        xaxis=dict(
            title="X Coordinate",
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            title="Y Coordinate",
            showgrid=False,
            zeroline=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        height=700,
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        margin=dict(
            l=20,
            r=20,
            t=100,
            b=20,
        ),
    )

    return fig
