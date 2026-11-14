from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "dataset"
MODEL_PATH = ROOT / "models" / "gat_agent_small.pt"


class AgentControlledGAT(nn.Module):
    """Original AC-GAT architecture from the training notebook."""

    def __init__(
        self,
        graph,
        hidden=64,
        heads=4,
        layers=3,
        dropout=0.1,
    ):
        super().__init__()

        self.graph = graph
        H = hidden

        self.sensor_gru = nn.GRU(2, H, batch_first=True)
        self.sensor_id = nn.Embedding(graph.n_sensors, H)
        self.glob_gru = nn.GRU(5, H, batch_first=True)

        self.node_in = nn.Sequential(
            nn.Linear(graph.node_static.shape[1] + 1, H),
            nn.ELU(),
            nn.Linear(H, H),
        )

        self.glob_to_node = nn.Linear(H, H)

        self.s2n = GATConv(
            (H, H),
            H // heads,
            heads=heads,
            edge_dim=1,
            add_self_loops=False,
            dropout=dropout,
        )

        self.s2n_norm = nn.LayerNorm(H)

        self.convs = nn.ModuleList([
            GATConv(
                H,
                H // heads,
                heads=heads,
                edge_dim=graph.edge_attr.shape[1],
                dropout=dropout,
            )
            for _ in range(layers)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(H) for _ in range(layers)
        ])

        self.drop = nn.Dropout(dropout)

        self.loc_head = nn.Sequential(
            nn.Linear(H, H),
            nn.ELU(),
            nn.Linear(H, 2),
        )

        self.det_head = nn.Sequential(
            nn.Linear(4 * H, H),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(H, 3),
        )

    def forward(self, res, glob_x, mask):
        graph = self.graph

        B, W, S = res.shape
        H = self.sensor_id.embedding_dim

        # 1. Temporal encoders
        x = torch.stack([
            res,
            torch.diff(res, dim=1, prepend=res[:, :1]),
        ], -1)

        x = x.permute(0, 2, 1, 3).reshape(B * S, W, 2)

        _, hs = self.sensor_gru(x)

        hs = (
            hs[-1].view(B, S, H)
            + self.sensor_id.weight[None]
        )

        _, hg = self.glob_gru(glob_x)
        hg = hg[-1]

        # 2. Node initialization
        big = torch.full_like(graph.sensor_dist, 1e3)

        d_near = torch.where(
            mask[:, :, None],
            graph.sensor_dist[None],
            big[None],
        ).min(1).values

        node_x = torch.cat([
            graph.node_static[None].expand(B, -1, -1),
            torch.log1p(d_near)[..., None],
        ], -1)

        h0 = (
            self.node_in(node_x)
            + self.glob_to_node(hg)[:, None]
        )

        h0 = h0.reshape(B * graph.n_nodes, H)

        # 3. Sensor-to-node GAT
        act = mask.nonzero()

        src_x = hs[act[:, 0], act[:, 1]]
        n_act = act.shape[0]

        src = torch.arange(
            n_act,
            device=res.device,
        ).repeat_interleave(graph.n_nodes)

        dst = (
            (act[:, 0] * graph.n_nodes)[:, None]
            + torch.arange(
                graph.n_nodes,
                device=res.device,
            )[None]
        )

        e_attr = graph.sensor_dist[
            act[:, 1]
        ].reshape(-1, 1)

        h = self.s2n(
            (src_x, h0),
            torch.stack([src, dst.reshape(-1)]),
            e_attr,
        )

        h = self.s2n_norm(
            h0 + self.drop(F.elu(h))
        )

        # 4. GAT layers
        off = (
            torch.arange(B, device=res.device)
            * graph.n_nodes
        ).repeat_interleave(graph.edge_index.shape[1])

        e_idx = (
            graph.edge_index.repeat(1, B)
            + off[None]
        )

        e_att = graph.edge_attr.repeat(B, 1)

        for conv, norm in zip(self.convs, self.norms):
            h = norm(
                h + self.drop(
                    F.elu(conv(h, e_idx, e_att))
                )
            )

        h = h.view(B, graph.n_nodes, H)

        # 5. Prediction heads
        loc = self.loc_head(h).masked_fill(
            ~graph.junction_mask[None, :, None],
            -1e9,
        )

        m = mask[..., None].float()

        s_mean = (
            (hs * m).sum(1)
            / m.sum(1).clamp_min(1)
        )

        s_max = hs.masked_fill(
            ~mask[..., None],
            -1e9,
        ).max(1).values

        n_mean = h[:, graph.junction_mask].mean(1)

        det = self.det_head(
            torch.cat([
                s_mean,
                s_max,
                hg,
                n_mean,
            ], -1)
        )

        return {
            "det": det[:, 0],
            "rec": det[:, 1],
            "pres": det[:, 2],
            "loc": loc[..., 0],
            "loc_all": loc[..., 1],
        }


class LTownGraph(nn.Module):
    """Reconstructs graph tensors using the original notebook rules."""

    def __init__(self, data_root=DATA_ROOT):
        super().__init__()

        data_root = Path(data_root)

        with np.load(data_root / "static_graph.npz") as loaded:
            g = {key: loaded[key] for key in loaded.files}

        with open(
            data_root / "static_names.json",
            encoding="utf-8",
        ) as f:
            names = json.load(f)

        self.nodes = names["nodes"]
        self.links = names["links"]
        self.pipes = names["pipes"]
        self.sensors = names["pressure_sensors"]

        self.n_nodes = len(self.nodes)
        self.n_sensors = len(self.sensors)

        node2idx = {
            name: i for i, name in enumerate(self.nodes)
        }

        sens_node = np.array([
            node2idx[name] for name in self.sensors
        ])

        junction = g["node_type"] == 0
        area = g["node_area"]

        elev = g["elevation"].astype(np.float32)

        elev_z = (
            (elev - elev[junction].mean())
            / elev[junction].std()
        )

        node_static = np.concatenate([
            elev_z[:, None],
            np.eye(3)[area],
            np.eye(3)[g["node_type"]],
        ], axis=1).astype(np.float32)

        ei = g["edge_index"].astype(np.int64)

        ea = np.concatenate([
            np.log1p(g["edge_length"])[:, None] / 5,
            g["edge_diameter"][:, None] * 2,
            np.eye(3)[g["edge_type"]],
        ], axis=1).astype(np.float32)

        edge_index = np.concatenate([
            ei,
            ei[::-1],
        ], axis=1)

        edge_attr = np.concatenate([
            ea,
            ea,
        ], axis=0)

        sensor_dist = (
            g["node_dist"][sens_node] / 1000.0
        ).astype(np.float32)

        self.register_buffer(
            "node_static",
            torch.tensor(node_static),
            persistent=False,
        )

        self.register_buffer(
            "edge_index",
            torch.tensor(edge_index),
            persistent=False,
        )

        self.register_buffer(
            "edge_attr",
            torch.tensor(edge_attr),
            persistent=False,
        )

        self.register_buffer(
            "sensor_dist",
            torch.tensor(sensor_dist),
            persistent=False,
        )

        self.register_buffer(
            "junction_mask",
            torch.tensor(junction),
            persistent=False,
        )


def load_trained_model(
    model_path=MODEL_PATH,
    data_root=DATA_ROOT,
    device="cpu",
):
    """Load the original pretrained AC-GAT checkpoint."""

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    cfg = checkpoint["cfg"]

    graph = LTownGraph(data_root)

    model = AgentControlledGAT(
        graph=graph,
        hidden=cfg["hidden"],
        heads=cfg["heads"],
        layers=cfg["gat_layers"],
        dropout=cfg["dropout"],
    )

    model.load_state_dict(
        checkpoint["state"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint