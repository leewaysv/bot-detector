"""
Stage-1 heterogeneous encoder for CACL-E-Full.

This encoder is intentionally simpler than the final full model:

1. official split and hetero graph protocol are restored first
2. community coupling is deferred to later stages
3. classification head and projector head are already separated
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HGTConv, HeteroConv, SAGEConv


class UserFeatureEncoder(nn.Module):
    def __init__(
        self,
        num_prop_dim,
        cat_prop_dim,
        des_dim,
        tweet_dim,
        hidden_dim,
        dropout=0.3,
    ):
        super().__init__()
        branch_dim = max(hidden_dim // 4, 16)
        self.num_encoder = nn.Sequential(
            nn.Linear(num_prop_dim, branch_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )
        self.cat_encoder = nn.Sequential(
            nn.Linear(cat_prop_dim, branch_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )
        self.des_encoder = nn.Sequential(
            nn.Linear(des_dim, branch_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )
        self.tweet_encoder = nn.Sequential(
            nn.Linear(tweet_dim, branch_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )
        self.output = nn.Sequential(
            nn.Linear(branch_dim * 4, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, num_prop, cat_prop, des_emb, tweet_emb):
        num_feat = self.num_encoder(num_prop)
        cat_feat = self.cat_encoder(cat_prop)
        des_feat = self.des_encoder(des_emb)
        tweet_feat = self.tweet_encoder(tweet_emb)
        return self.output(torch.cat([num_feat, cat_feat, des_feat, tweet_feat], dim=-1))


class HeteroMessagePassingEncoder(nn.Module):
    def __init__(
        self,
        metadata,
        hidden_dim,
        out_dim,
        num_layers=2,
        conv_type="sage",
        heads=2,
        dropout=0.3,
    ):
        super().__init__()
        self.conv_type = conv_type.lower()
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU(0.1)
        self.layers = nn.ModuleList()

        input_dim = hidden_dim
        for layer_idx in range(num_layers):
            layer_out_dim = out_dim if layer_idx == num_layers - 1 else hidden_dim
            self.layers.append(self._build_layer(metadata, input_dim, layer_out_dim, heads=heads))
            input_dim = layer_out_dim

    def _build_layer(self, metadata, in_dim, out_dim, heads=2):
        if self.conv_type == "hgt":
            return HGTConv(in_channels=in_dim, out_channels=out_dim, metadata=metadata, heads=heads, group="sum")
        if self.conv_type == "gat":
            return HeteroConv(
                {edge_type: GATConv((-1, -1), out_dim, add_self_loops=False, heads=1) for edge_type in metadata[1]},
                aggr="sum",
            )
        return HeteroConv(
            {edge_type: SAGEConv((-1, -1), out_dim) for edge_type in metadata[1]},
            aggr="sum",
        )

    def forward(self, x_dict, edge_index_dict):
        for layer_idx, conv in enumerate(self.layers):
            x_dict = conv(x_dict, edge_index_dict)
            if layer_idx != len(self.layers) - 1:
                x_dict = {node_type: self.dropout(self.activation(x)) for node_type, x in x_dict.items()}
            else:
                x_dict = {node_type: self.activation(x) for node_type, x in x_dict.items()}
        return x_dict


class HeteroProjector(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


class UserClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=96, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


class Stage1HeteroBotDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.user_encoder = UserFeatureEncoder(
            num_prop_dim=config["num_prop_dim"],
            cat_prop_dim=config["cat_prop_dim"],
            des_dim=config["des_dim"],
            tweet_dim=config["tweet_dim"],
            hidden_dim=config["hidden_dim"],
            dropout=config.get("feature_dropout", 0.3),
        )
        self.tweet_encoder = nn.Sequential(
            nn.Linear(config["tweet_node_dim"], config["hidden_dim"]),
            nn.LeakyReLU(0.1),
            nn.Dropout(config.get("feature_dropout", 0.3)),
        )
        self.hetero_encoder = HeteroMessagePassingEncoder(
            metadata=config["metadata"],
            hidden_dim=config["hidden_dim"],
            out_dim=config["out_dim"],
            num_layers=config.get("num_layers", 2),
            conv_type=config.get("conv_type", "sage"),
            heads=config.get("heads", 2),
            dropout=config.get("gnn_dropout", 0.3),
        )
        self.projector = HeteroProjector(
            input_dim=config["out_dim"],
            output_dim=config.get("proj_dim", config["out_dim"]),
            hidden_dim=config.get("proj_hidden_dim", config["out_dim"]),
            dropout=config.get("proj_dropout", 0.3),
        )
        self.classifier = UserClassifier(
            input_dim=config["out_dim"],
            hidden_dim=config.get("cls_hidden_dim", 96),
            dropout=config.get("cls_dropout", 0.4),
        )
        self._init_tweet_encoder()

    def _init_tweet_encoder(self):
        for module in self.tweet_encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, graph):
        x_dict = {
            "user": self.user_encoder(
                graph["user"].num_prop,
                graph["user"].cat_prop,
                graph["user"].des_emb,
                graph["user"].tweet_emb,
            ),
            "tweet": self.tweet_encoder(graph["tweet"].x),
        }
        x_dict = self.hetero_encoder(x_dict, graph.edge_index_dict)
        user_embedding = x_dict["user"]
        user_projection = self.projector(user_embedding)
        logits = self.classifier(user_embedding)
        return logits, user_projection, x_dict


def create_stage1_model(config):
    return Stage1HeteroBotDetector(config)
