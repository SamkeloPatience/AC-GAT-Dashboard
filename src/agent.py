import numpy as np
import torch

from src.model import load_trained_model
from src.preprocessing import prepare_model_input


# ============================================================
# 1. SENSOR-HEALTH MONITORING
# ============================================================

def health_masks(series, t_list, base_mask):
    """
    Original AC-GAT sensor-health rules.

    Stuck sensor:
        Pressure remains flat for 6 hours after previously moving
        by at least 0.05 m.

    Spike:
        Residual pressure changes by more than 3 m within
        consecutive 15-minute measurements.
    """

    raw = series["raw"]
    res = series["res"]

    n_sensors = len(base_mask)

    stuck = np.zeros(n_sensors, dtype=bool)
    out = []

    for t in t_list:

        seg = raw[max(0, t - 23):t + 1]

        before = raw[
            max(0, t - 4 * 30 + 1):
            max(1, t - 23)
        ]

        flat_now = (
            seg.max(axis=0) - seg.min(axis=0)
        ) < 1e-3

        moved_before = (
            (before.max(axis=0) - before.min(axis=0)) >= 0.05
            if len(before)
            else np.zeros(n_sensors, dtype=bool)
        )

        stuck = flat_now & (stuck | moved_before)

        rseg = res[max(0, t - 23):t + 1]

        spike = (
            np.abs(np.diff(rseg, axis=0)).max(axis=0) * 0.25 > 3.0
            if len(rseg) > 1
            else np.zeros(n_sensors, dtype=bool)
        )

        mask = base_mask & ~stuck & ~spike

        out.append(
            mask if mask.sum() else base_mask
        )

    return out


# ============================================================
# 2. PHYSICS-INFORMED LOCALISATION
# ============================================================

def blend_loc(loc_gat, sim, w, kappa, junction_mask):
    """
    Combine GAT localisation probabilities with hydraulic
    similarity scores.

    Original implementation from the research notebook.
    """

    if w <= 0:
        return loc_gat

    z = (
        (1 - w) *
        np.log(
            np.maximum(
                loc_gat.astype(np.float64),
                1e-12
            )
        )
        + w * kappa * sim
    )

    z = np.where(junction_mask, z, -np.inf)

    z -= z.max()

    p = np.exp(z)

    return p / p.sum()


# ============================================================
# 3. LOCALISATION STATISTICS
# ============================================================

def location_stats(
    p,
    node_dist,
    pipe_kernel,
    hit_radius_m=300.0
):
    """
    Calculate:
        - Highest-scoring junction
        - Localisation confidence
        - 80% localisation spread
        - Most likely leaking pipe
    """

    top = int(p.argmax())

    d = node_dist[top]

    conf = float(
        p[d <= hit_radius_m].sum()
    )

    order = np.argsort(d)

    cum = np.cumsum(p[order])

    spread = float(
        d[order][
            min(
                np.searchsorted(cum, 0.8),
                len(d) - 1
            )
        ]
    )

    pipe = int(
        np.argmax(pipe_kernel @ p)
    )

    return top, conf, spread, pipe


# ============================================================
# 4. KNOWN-LEAK SUPPRESSION
# ============================================================

def known_region(
    known,
    pipe_node_dist,
    n_nodes,
    hit_radius_m=300.0
):
    """
    Suppress nodes within 300 m of previously identified leaks.
    """

    if not len(known):
        return np.zeros(n_nodes, dtype=bool)

    return (
        pipe_node_dist[list(known)] <= hit_radius_m
    ).any(axis=0)

# ============================================================
# 5. INSPECTION-DISPATCH DECISION RULES
# ============================================================

def try_dispatch(
    evid,
    suppress,
    pol,
    area_nodes,
    area_names,
    node_dist,
    pipe_kernel,
    hit_radius_m=300.0
):
    """
    Original AC-GAT control-plane dispatch logic.

    1. Remove evidence associated with known leaks.
    2. Select the DMA with the strongest remaining evidence.
    3. Calculate localisation confidence and spread.
    4. Decide whether to dispatch or wait.
    """

    total = evid.sum()

    p = np.where(suppress, 0.0, evid)

    # Evidence already explained by known leaks
    if total <= 0 or p.sum() / total < pol["unexplained_min"]:
        return "known", None

    # Select the strongest district metered area (DMA)
    area = int(
        np.argmax([
            p[n].sum()
            for n in area_nodes
        ])
    )

    # Restrict localisation evidence to the selected DMA
    q = np.zeros_like(p)

    q[area_nodes[area]] = p[area_nodes[area]]

    q /= q.sum()

    # Calculate localisation statistics
    top, conf, spread, pipe = location_stats(
        q,
        node_dist,
        pipe_kernel,
        hit_radius_m
    )

    info = {
        "pipe": pipe,
        "radius": spread,
        "conf": conf,
        "area": area_names[area]
    }

    # Apply the original inspection policy
    ok = (
        conf >= pol["conf_min"]
        and spread <= pol["spread_max"]
    )

    return ("dispatch" if ok else "wait"), info

# ============================================================
# 6. PHYSICS-INFORMED LOCALISATION
# ============================================================

def phys_similarity(
    series,
    t_list,
    mask,
    sig,
    sig_g,
    sig_h,
    junction_mask,
    phys_k=8
):
    """
    Original physics-informed localisation calculation.

    Compares observed pressure changes against hydraulic
    leak signatures after removing the demand-change direction.

    Returns:
        Similarity matrix of shape (decision_times, network_nodes).
    """

    r = series["res"].astype(np.float64)

    c = np.vstack([
        np.zeros((1, r.shape[1])),
        np.cumsum(r, axis=0)
    ])

    t = np.asarray(t_list)

    k = phys_k

    # Average residuals over the latest 2 hours
    now = (
        c[t + 1] -
        c[np.maximum(t + 1 - k, 0)]
    ) / np.minimum(k, t + 1)[:, None]

    # Compare against the same time on the previous day
    tb = t - 96

    base = np.where(
        (tb >= k - 1)[:, None],
        (
            c[np.maximum(tb + 1, 0)] -
            c[np.maximum(tb + 1 - k, 0)]
        ) / k,
        (c[k] / k)[None]
    )

    d = (now - base)[:, mask]

    # Determine the corresponding hydraulic signature hour
    st = series["start_time"]

    hour = (
        (
            st.hour * 60 +
            st.minute +
            (t * 3 + 2) * 5
        ) % 1440
    ) / 60.0

    hi = np.argmin(
        np.abs(
            (
                (hour[:, None] - sig_h[None] + 12) % 24
            ) - 12
        ),
        axis=1
    )

    n_nodes = sig.shape[1]

    out = np.zeros(
        (len(t), n_nodes),
        dtype=np.float32
    )

    # Compare observed changes against leak signatures
    for h in np.unique(hi):

        sel = hi == h

        S_ = sig[h][:, mask]

        g = sig_g[h][mask]

        g = g / (
            np.linalg.norm(g) + 1e-12
        )

        # Remove demand-change direction
        Sp = S_ - np.outer(S_ @ g, g)

        x = d[sel] - np.outer(d[sel] @ g, g)

        # Cosine similarity
        num = x @ Sp.T

        den = (
            np.linalg.norm(x, axis=1)[:, None] *
            np.linalg.norm(Sp, axis=1)[None] +
            1e-12
        )

        out[sel] = (
            num / den
        ).astype(np.float32)

    # Exclude non-junction nodes
    out[:, ~junction_mask] = 0.0

    return out

# ============================================================
# 7. DATA-PLANE INFERENCE
# ============================================================

def data_plane(
    series,
    t_list,
    smask,
    net,
    batch_size=64,
    device="cpu"
):
    """
    Run pretrained AC-GAT inference at the requested decision times.

    Returns probabilities for:
        det, rec, pres, loc, loc_all

    Preserves the original notebook's sigmoid and softmax
    transformations.
    """

    net.eval()

    acc = {
        k: []
        for k in ("det", "rec", "pres", "loc", "loc_all")
    }

    with torch.inference_mode():

        for i in range(0, len(t_list), batch_size):

            batch_times = t_list[i:i + batch_size]

            inputs = [
                prepare_model_input(
                    series,
                    t_end=t,
                    coverage=1.0,
                    window=96,
                    device=device
                )
                for t in batch_times
            ]

            res = torch.cat(
                [item["res"] for item in inputs],
                dim=0
            )

            glob_x = torch.cat(
                [item["glob"] for item in inputs],
                dim=0
            )

            mask = torch.as_tensor(
                np.repeat(
                    np.asarray(smask, dtype=bool)[None, :],
                    len(batch_times),
                    axis=0
                ),
                dtype=torch.bool,
                device=device
            )

            outputs = net(res, glob_x, mask)

            for key in ("det", "rec", "pres"):
                acc[key].append(
                    torch.sigmoid(outputs[key])
                    .cpu()
                    .numpy()
                )

            for key in ("loc", "loc_all"):
                acc[key].append(
                    torch.softmax(outputs[key], dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

    return {
        key: np.concatenate(values, axis=0)
        for key, values in acc.items()
    }

# ============================================================
# 8. LOAD CONTROL-AGENT NETWORK DATA
# ============================================================

def load_agent_data(data_root="."):
    """
    Load the original network information and hydraulic
    signatures required by the AC-GAT control agent.
    """

    import json
    from pathlib import Path

    root = Path(data_root)

    # Load network arrays
    with np.load(root / "dataset/static_graph.npz") as g:
        junction_mask = g["node_type"] == 0
        area = g["node_area"].copy()
        node_dist = g["node_dist"].astype(np.float32)
        pipe_node_dist = g["pipe_node_dist"].astype(np.float32)

    # Load original network names
    with open(root / "dataset/static_names.json", encoding="utf-8") as f:
        names = json.load(f)

    nodes = names["nodes"]
    sensors = names["pressure_sensors"]
    area_names = names["area_names"]

    # Load original sensor configurations
    with open(root / "dataset/sparsity_levels.json", encoding="utf-8") as f:
        levels = json.load(f)["levels"]

    level_masks = {
        float(level): np.isin(sensors, sensor_names)
        for level, sensor_names in levels.items()
    }

    # Load hydraulic signatures
    with np.load(root / "leak_signatures.npz") as z:
        signature_nodes = list(z["nodes"])
        signature_sensors = list(z["sensors"])

        if not set(nodes).issubset(set(signature_nodes)):
            raise ValueError("Hydraulic signature nodes do not match the network.")

        if set(sensors) != set(signature_sensors):
            raise ValueError("Hydraulic signature sensors do not match the network.")

        node_indices = [
            signature_nodes.index(node)
            for node in nodes
        ]

        sensor_indices = [
            signature_sensors.index(sensor)
            for sensor in sensors
        ]

        sig = z["S"][:, node_indices][:, :, sensor_indices].astype(np.float64)

        sig_g = z["G_demand"][:, sensor_indices].astype(np.float64)

        sig_h = np.asarray(z["hours"], dtype=np.float64)

    # Original pipe-localisation kernel
    pipe_kernel = np.exp(-pipe_node_dist / 100.0)

    # Junctions belonging to each DMA
    area_nodes = [
        np.flatnonzero((area == a) & junction_mask)
        for a in range(3)
    ]

    return {
        "junction_mask": junction_mask,
        "area": area,
        "area_names": area_names,
        "area_nodes": area_nodes,
        "node_dist": node_dist,
        "pipe_node_dist": pipe_node_dist,
        "pipe_kernel": pipe_kernel,
        "level_masks": level_masks,
        "sig": sig,
        "sig_g": sig_g,
        "sig_h": sig_h,
        "nodes": nodes,
        "sensors": sensors,
    }

# ============================================================
# 9. COMPLETE SDN-INSPIRED CONTROL AGENT
# ============================================================

def run_agent_v3(
    series,
    level,
    pol,
    health_rules=True,
    start_known=(),
    net=None,
    log=False,
    agent_data=None
):
    """
    Original SDN-inspired AC-GAT control-agent decision logic.

    Combines:
        - Pretrained GAT inference
        - Sensor-health monitoring
        - Physics-informed localisation
        - Known-leak suppression
        - Fast and slow inspection-dispatch pathways
    """

    if agent_data is None:
        agent_data = load_agent_data()

    if net is None:
        net, _ = load_trained_model()

    # Original checkpoint configuration
    W = 96
    st = 4

    t_list = list(range(W - 1, len(series["res"]), st))

    base_mask = agent_data["level_masks"][float(level)]

    # Cache inference results for each sensor mask
    outs = {
        base_mask.tobytes(): data_plane(
            series, t_list, base_mask, net
        )
    }

    # Apply sensor-health rules
    health = (
        health_masks(series, t_list, base_mask)
        if health_rules
        else [base_mask] * len(t_list)
    )

    sims = {}

    w = float(pol.get("phys_w", 0.0))
    kappa = float(pol.get("phys_kappa", 10.0))

    abstain_dispatch = bool(
        pol.get("abstain_dispatch", False)
    )

    known = list(start_known)

    suppress = known_region(
        known,
        agent_data["pipe_node_dist"],
        len(agent_data["nodes"])
    )

    events = []

    f_streak = 0
    f_evid = None
    f_alert = 0
    f_abstained = False

    s_streak = 0
    s_evid = None

    def dispatched(t, info, path):
        nonlocal known, suppress
        nonlocal f_streak, f_evid, f_alert, f_abstained
        nonlocal s_streak, s_evid

        events.append(
            dict(t=t, kind="DISPATCH", path=path, **info)
        )

        known.append(info["pipe"])

        suppress = known_region(
            known,
            agent_data["pipe_node_dist"],
            len(agent_data["nodes"])
        )

        f_streak = 0
        f_evid = None
        f_alert = 0
        f_abstained = False

        s_streak = 0
        s_evid = None

    for i, t in enumerate(t_list):

        mask = health[i]
        mk = mask.tobytes()

        # Run inference for newly encountered sensor masks
        if mk not in outs:

            outs[mk] = data_plane(
                series, t_list, mask, net
            )

            events.append(
                dict(
                    t=t,
                    kind="SENSOR_RULE",
                    n_sensors=int(mask.sum())
                )
            )

        o = outs[mk]

        # Calculate physics-informed similarity
        if w > 0 and mk not in sims:

            sims[mk] = phys_similarity(
                series,
                t_list,
                mask,
                agent_data["sig"],
                agent_data["sig_g"],
                agent_data["sig_h"],
                agent_data["junction_mask"]
            )

        if w > 0:

            loc_i = blend_loc(
                o["loc"][i],
                sims[mk][i],
                w,
                kappa,
                agent_data["junction_mask"]
            )

            loc_all_i = blend_loc(
                o["loc_all"][i],
                sims[mk][i],
                w,
                kappa,
                agent_data["junction_mask"]
            )

        else:

            loc_i = o["loc"][i]
            loc_all_i = o["loc_all"][i]

        # ----------------------------------------------------
        # FAST PATH: NEW OR GROWING LEAKS
        # ----------------------------------------------------

        if o["det"][i] >= pol["det_th"]:

            f_streak += 1

            f_evid = (
                loc_i.astype(np.float64)
                if f_evid is None
                else f_evid + loc_i
            )

            if f_streak >= pol["persist"]:

                f_alert += 1

                decision, info = try_dispatch(
                    f_evid,
                    suppress,
                    pol,
                    agent_data["area_nodes"],
                    agent_data["area_names"],
                    agent_data["node_dist"],
                    agent_data["pipe_kernel"]
                )

                if decision == "dispatch":

                    dispatched(t, info, "fast")
                    continue

                if decision == "known":

                    if log:
                        events.append(
                            dict(
                                t=t,
                                kind="KNOWN",
                                path="fast"
                            )
                        )

                    f_streak = 0
                    f_evid = None
                    f_alert = 0

                else:

                    if log:
                        events.append(
                            dict(
                                t=t,
                                kind="WAIT",
                                path="fast",
                                **info
                            )
                        )

                    if (
                        f_alert >= pol["max_wait"]
                        and not f_abstained
                    ):

                        if abstain_dispatch:

                            dispatched(
                                t, info, "fast_abstain"
                            )
                            continue

                        events.append(
                            dict(
                                t=t,
                                kind="ABSTAIN",
                                path="fast",
                                **info
                            )
                        )

                        f_abstained = True

        else:

            f_streak = 0
            f_evid = None
            f_alert = 0
            f_abstained = False

        # ----------------------------------------------------
        # SLOW PATH: PERSISTENT LEAKS
        # ----------------------------------------------------

        if o["pres"][i] >= pol["pres_th"]:

            s_streak += 1

            s_evid = (
                loc_all_i.astype(np.float64)
                if s_evid is None
                else s_evid + loc_all_i
            )

            if (
                s_streak >= pol["persist_slow"]
                and s_streak % 6 == 0
            ):

                decision, info = try_dispatch(
                    s_evid / s_streak,
                    suppress,
                    pol,
                    agent_data["area_nodes"],
                    agent_data["area_names"],
                    agent_data["node_dist"],
                    agent_data["pipe_kernel"]
                )

                if decision == "dispatch":

                    dispatched(t, info, "slow")

                elif log:

                    events.append(
                        dict(
                            t=t,
                            kind=(
                                "KNOWN"
                                if decision == "known"
                                else "WAIT"
                            ),
                            path="slow",
                            **(info or {})
                        )
                    )

        else:

            s_streak = 0
            s_evid = None

    return events

# ============================================================
# 10. IDENTIFY PRE-EXISTING LEAKS
# ============================================================

def preexisting(series):
    """
    Return the pipe indices of leaks that were already
    present before the monitoring period.

    Reproduced from the original Kaggle notebook.
    """
    return [
        leak["pipe"]
        for leak in series["leaks"]
        if leak["pre_existing"]
    ]

def build_pipe_pipe_matrix(data_root="."):
    """
    Reconstruct the original PIPE_PIPE matrix from the Kaggle notebook.

    Distance from pipe i's midpoint to the nearer endpoint of
    pipe j, plus half the length of pipe j.
    """
    import json
    import os
    import numpy as np

    graph_path = os.path.join(
        data_root, "dataset", "static_graph.npz"
    )

    names_path = os.path.join(
        data_root, "dataset", "static_names.json"
    )

    with np.load(graph_path) as graph:
        edge_index = graph["edge_index"]
        edge_length = graph["edge_length"]
        pipe_node_dist = graph["pipe_node_dist"]

    with open(names_path, encoding="utf-8") as f:
        names = json.load(f)

    links = names["links"]
    pipes = names["pipes"]

    link_pos = {
        name: i
        for i, name in enumerate(links)
    }

    p_link = np.array([
        link_pos[pipe]
        for pipe in pipes
    ])

    pu = edge_index[0, p_link]
    pv = edge_index[1, p_link]

    plen = edge_length[p_link]

    pipe_pipe = (
        np.minimum(
            pipe_node_dist[:, pu],
            pipe_node_dist[:, pv]
        )
        + plen[None, :] / 2
    )

    np.fill_diagonal(pipe_pipe, 0.0)

    return pipe_pipe


def score_events(
    series,
    events,
    pipe_pipe,
    hit_radius_m=300.0
):
    """
    Original BattLeDIM-style inspection scoring.

    A dispatch is a TP if:
      - A new leak is active.
      - The leak has not previously been detected.
      - The inspection is within hit_radius_m.

    A dispatch near a pre-existing or already-detected
    leak is ignored.

    All other dispatches are false positives.
    """

    leaks = series["leaks"]

    new = [
        k
        for k, leak in enumerate(leaks)
        if not leak["pre_existing"]
    ]

    detected = set()

    tp = 0
    fp = 0

    delays = []
    errors = []

    for event in events:

        if event["kind"] != "DISPATCH":
            continue

        t15 = event["t"]

        active = [
            k
            for k, leak in enumerate(leaks)
            if leak["start"] <= t15 <= leak["end"] + 4
        ]

        near = [
            k
            for k in active
            if pipe_pipe[
                event["pipe"],
                leaks[k]["pipe"]
            ] <= hit_radius_m
        ]

        hit = [
            k
            for k in near
            if k in new and k not in detected
        ]

        if hit:

            k = min(
                hit,
                key=lambda k: pipe_pipe[
                    event["pipe"],
                    leaks[k]["pipe"]
                ]
            )

            detected.add(k)

            tp += 1

            delays.append(
                (t15 - leaks[k]["start"]) / 4.0
            )

            errors.append(
                float(
                    pipe_pipe[
                        event["pipe"],
                        leaks[k]["pipe"]
                    ]
                )
            )

        elif not near:
            fp += 1

    n_new = len(new)

    return {
        "n_leaks": n_new,
        "tp": tp,
        "fp": fp,
        "fn": n_new - tp,
        "delays_h": delays,
        "errors_m": errors,
        "n_abstain": sum(
            event["kind"] == "ABSTAIN"
            for event in events
        ),
        "n_sensor_rules": sum(
            event["kind"] == "SENSOR_RULE"
            for event in events
        )
    }