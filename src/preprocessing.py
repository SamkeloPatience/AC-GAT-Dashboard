import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.model import DATA_ROOT


RES_SCALE_M = 0.25
STEPS5_24H = 288
STEPS5_6H = 72


def load_network_metadata(data_root=DATA_ROOT):
    """Load sensor ordering from the original L-Town dataset."""

    data_root = Path(data_root)

    with open(data_root / "static_names.json", encoding="utf-8") as f:
        names = json.load(f)

    node2idx = {
        node: i for i, node in enumerate(names["nodes"])
    }

    sensor_nodes = np.array(
        [node2idx[s] for s in names["pressure_sensors"]],
        dtype=np.int64,
    )

    return names, sensor_nodes


def series_from_arrays(
    p_obs,
    p_base,
    flow_obs,
    flow_base,
    level,
    leak_flow,
    leak_pipes,
    start_time,
    name,
    is_real=False,
    q_detect=1.0,
    q_present=2.0,
    data_root=DATA_ROOT,
):
    """Reproduce the original notebook's 5-minute to 15-minute preprocessing."""

    names, sensor_nodes = load_network_metadata(data_root)

    n_sensors = len(names["pressure_sensors"])

    T5 = p_obs.shape[0] // 3 * 3

    res5 = (
        p_obs[:T5, sensor_nodes].astype(np.float32)
        - p_base[:T5, sensor_nodes].astype(np.float32)
    ) / 100.0

    res = res5.reshape(-1, 3, n_sensors).mean(1)

    raw = (
        p_obs[:T5, sensor_nodes].astype(np.float32) / 100.0
    ).reshape(-1, 3, n_sensors).mean(1)

    base = (
        p_base[:T5, sensor_nodes].astype(np.float32) / 100.0
    ).reshape(-1, 3, n_sensors).mean(1)

    inflow_res = (
        flow_obs[:T5, 0]
        + flow_obs[:T5, 1]
        - flow_base[:T5, 0]
        - flow_base[:T5, 1]
    )

    gl = np.stack(
        [
            inflow_res / 10.0,
            flow_obs[:T5, 2] / 50.0,
            (level[:T5] - 2.0) / 2.0,
        ],
        axis=1,
    )

    gl = gl.reshape(-1, 3, 3).mean(1)

    T = res.shape[0]

    t5_end = np.arange(T) * 3 + 2

    start = pd.Timestamp(start_time)

    minutes = (
        start.hour * 60
        + start.minute
        + t5_end * 5
    ) % 1440

    tod = np.stack(
        [
            np.sin(2 * np.pi * minutes / 1440),
            np.cos(2 * np.pi * minutes / 1440),
        ],
        axis=1,
    )

    glob_x = np.concatenate(
        [gl, tod],
        axis=1,
    ).astype(np.float32)

    lf = leak_flow[:T5].astype(np.float32)

    idx24 = np.maximum(t5_end - STEPS5_24H, 0)
    idx6 = np.maximum(t5_end - STEPS5_6H, 0)

    if lf.shape[1]:
        dq24 = lf[t5_end] - lf[idx24]
        dq6 = lf[t5_end] - lf[idx6]
        flow_now = lf[t5_end]

        y_det = (dq24 >= q_detect).any(1)
        y_rec = (dq6 >= q_detect).any(1)
        y_pres = flow_now.sum(1) >= q_present

    else:
        dq24 = np.zeros((T, 0), np.float32)
        flow_now = np.zeros((T, 0), np.float32)

        y_det = np.zeros(T, bool)
        y_rec = np.zeros(T, bool)
        y_pres = np.zeros(T, bool)

    leaks = []

    for k in range(lf.shape[1]):
        on = np.flatnonzero(lf[:, k] > 0)

        if len(on) == 0:
            continue

        leaks.append(
            {
                "pipe": int(leak_pipes[k]),
                "start": int(on[0] // 3),
                "end": int(on[-1] // 3),
                "pre_existing": bool(lf[0, k] > 0),
                "peak_flow": float(lf[:, k].max()),
            }
        )

    return {
        "name": name,
        "is_real": is_real,
        "start_time": start,
        "res": np.clip(
            res / RES_SCALE_M, -20, 20
        ).astype(np.float32),
        "glob": glob_x,
        "raw": raw.astype(np.float32),
        "base": base.astype(np.float32),
        "dq24": np.maximum(dq24, 0).astype(np.float32),
        "flow": flow_now.astype(np.float32),
        "pipes": np.asarray(leak_pipes, np.int64),
        "y_det": y_det,
        "y_rec": y_rec,
        "y_pres": y_pres,
        "leaks": leaks,
    }


def load_synthetic(path, data_root=DATA_ROOT):
    """Load a synthetic L-Town scenario."""

    path = Path(path)

    with np.load(path) as d:
        meta = json.loads(str(d["meta"]))
        info = json.loads(str(d["leak_info"]))

        pipes = [leak["pipe_idx"] for leak in info]

        return series_from_arrays(
            d["p_obs"],
            d["p_base"],
            d["flow_obs"],
            d["flow_base"],
            d["level_act"],
            d["leak_flow"],
            pipes,
            meta["window_start"],
            path.name,
            False,
            data_root=data_root,
        )


def load_sensor_masks(data_root=DATA_ROOT):
    """Load the exact sensor coverage sets used in training."""

    data_root = Path(data_root)

    with open(
        data_root / "static_names.json",
        encoding="utf-8",
    ) as f:
        names = json.load(f)

    with open(
        data_root / "sparsity_levels.json",
        encoding="utf-8",
    ) as f:
        levels = json.load(f)["levels"]

    sensors = np.asarray(names["pressure_sensors"])

    return {
        float(level): np.isin(sensors, selected)
        for level, selected in levels.items()
    }


def prepare_model_input(
    series,
    t_end,
    coverage=1.0,
    window=96,
    device="cpu",
):
    """Prepare one real inference window for the pretrained model."""

    if t_end < window - 1:
        raise ValueError(
            f"At least {window} time steps are required."
        )

    if t_end >= len(series["res"]):
        raise ValueError("t_end exceeds the scenario length.")

    masks = load_sensor_masks()

    if coverage not in masks:
        raise ValueError(
            f"Unsupported coverage: {coverage}"
        )

    res = series["res"][
        t_end - window + 1:t_end + 1
    ]

    glob_x = series["glob"][
        t_end - window + 1:t_end + 1
    ]

    mask = masks[coverage]

    return {
        "res": torch.tensor(
            res[None],
            dtype=torch.float32,
            device=device,
        ),
        "glob": torch.tensor(
            glob_x[None],
            dtype=torch.float32,
            device=device,
        ),
        "mask": torch.tensor(
            mask[None],
            dtype=torch.bool,
            device=device,
        ),
    }