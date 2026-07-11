from collections import OrderedDict
import torch
import math
from torch import nn
import torch.nn.functional as F
from timm.models.layers import DropPath
from model.modules.graph import GCN as OriginalGCN
from model.modules.mlp import MLP

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None
    print("[Warning] mamba_ssm not found.")


class BidirectionalTemporalMamba(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()

        if Mamba is None:
            raise ImportError(
                "mamba_ssm is required for BidirectionalTemporalMamba. "
                "Please install mamba_ssm first."
            )

        self.mamba_fwd = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        self.mamba_bwd = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

        self.fuse_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, 2 * dim)
        )

        nn.init.zeros_(self.fuse_gate[-1].weight)
        nn.init.zeros_(self.fuse_gate[-1].bias)

    def forward(self, x):
        # x: [B, T, J, C]
        B, T, J, C = x.shape

        x_seq = x.transpose(1, 2).reshape(B * J, T, C)  # [B*J, T, C]

        out_fwd = self.mamba_fwd(x_seq)

        out_bwd = self.mamba_bwd(torch.flip(x_seq, dims=[1]))
        out_bwd = torch.flip(out_bwd, dims=[1])

        fuse_feat = torch.cat([out_fwd, out_bwd], dim=-1)      # [B*J, T, 2C]
        gate = self.fuse_gate(fuse_feat).view(B * J, T, 2, C)  # [B*J, T, 2, C]
        gate = torch.softmax(gate, dim=2)

        out = gate[:, :, 0, :] * out_fwd + gate[:, :, 1, :] * out_bwd

        out = out.reshape(B, J, T, C).transpose(1, 2).contiguous()
        return out


class SpatialCrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()

        self.cross_attn_g2m = nn.MultiheadAttention(
            dim,
            num_heads,
            batch_first=True,
            dropout=dropout
        )
        self.cross_attn_m2g = nn.MultiheadAttention(
            dim,
            num_heads,
            batch_first=True,
            dropout=dropout
        )

        self.norm_g = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(dim)

        self.proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def forward(self, x_gcn, x_mamba):
        # x_gcn, x_mamba: [B, T, J, C]
        B, T, J, C = x_gcn.shape

        gcn_flat = x_gcn.reshape(B * T, J, C)
        mamba_flat = x_mamba.reshape(B * T, J, C)

        g2m, _ = self.cross_attn_g2m(
            query=gcn_flat,
            key=mamba_flat,
            value=mamba_flat,
            need_weights=False
        )
        g2m = self.norm_g(gcn_flat + g2m)

        m2g, _ = self.cross_attn_m2g(
            query=mamba_flat,
            key=gcn_flat,
            value=gcn_flat,
            need_weights=False
        )
        m2g = self.norm_m(mamba_flat + m2g)

        out_flat = self.proj(torch.cat([g2m, m2g], dim=-1))

        return out_flat.reshape(B, T, J, C).contiguous()

class SDSRModule(nn.Module):
    def __init__(self, dim, noise_scale=0.1):
        super().__init__()
        self.dim = dim
        self.noise_scale = noise_scale 
        
        self.static_proj = nn.Linear(dim, dim)
        
        self.dynamic_mu = nn.Linear(dim, dim)
        self.dynamic_logvar = nn.Linear(dim, dim)
        
        self.recombine = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: [B, T, J, C]
        B, T, J, C = x.shape
        
        x_static = x.mean(dim=1, keepdim=True) 

        x_dynamic = x - x_static 
        
        feat_static = self.static_proj(x_static) # [B, 1, J, C]
        
        mu = self.dynamic_mu(x_dynamic)
        
        if self.training:
            logvar = self.dynamic_logvar(x_dynamic)
            logvar = torch.clamp(logvar, min=-10.0, max=2.0)
            std = torch.exp(0.5 * logvar) * self.noise_scale

            eps = torch.randn_like(std)
            feat_dynamic = mu + eps * std
        else:

            feat_dynamic = mu
            
        feat_static_expand = feat_static.expand(-1, T, -1, -1) # [B, T, J, C]
        concat_feat = torch.cat([feat_static_expand, feat_dynamic], dim=-1) # [B, T, J, 2C]
        
        out = self.recombine(concat_feat) # [B, T, J, C]
        
        return x + self.gamma * out

# =============================================================================
# 3. DSCR-Mamba Block
# =============================================================================
class DSCRMambaBlock(nn.Module):
    def __init__(
        self,
        dim,
        mlp_ratio=4.,
        act_layer=nn.GELU,
        drop=0.,
        drop_path=0.,
        n_frames=243,
        num_joints=17,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        fusion_heads=4
    ):
        super().__init__()

        self.norm_in_m = nn.LayerNorm(dim)
        self.norm_in_g = nn.LayerNorm(dim)

        self.mamba_branch = BidirectionalTemporalMamba(
            dim=dim,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand
        )

        self.gcn_spatial = OriginalGCN(
            dim,
            dim,
            num_nodes=num_joints,
            mode='spatial'
        )
        self.gcn_temporal = OriginalGCN(
            dim,
            dim,
            num_nodes=n_frames,
            mode='temporal',
            use_temporal_similarity=True,
            neighbour_num=2
        )

        self.cross_fusion = SpatialCrossAttentionFusion(
            dim,
            num_heads=fusion_heads,
            dropout=drop
        )

        self.sdvb = SDSRModule(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        # x: [B, T, J, C]

        x_m = self.mamba_branch(self.norm_in_m(x))
        x_g = self.gcn_temporal(self.gcn_spatial(self.norm_in_g(x)))

        x_fused = self.cross_fusion(x_g, x_m)

        x = x + self.drop_path(x_fused)
        x = self.sdvb(x)

        # 4. FFN
        x = x + self.drop_path(self.mlp(self.norm_mlp(x)))

        return x
    
def _inverse_softplus(x):
    """
    Numerically stable inverse of softplus for positive scalar initialization.
    """
    x = torch.as_tensor(float(x))
    return torch.log(torch.expm1(x))
class DoubleIntegralTemporalSkeletalRefinement(nn.Module):
    def __init__(
        self, dim, num_joints=17, temporal_radius=1, ditr_dim=64, gate_bias=-2.0, layer_scale_init=1e-5,
        use_confidence_bias=True, conf_tau_init=5.0, conf_alpha_logit_init=-6.0, joint_set="self_parent_child_symmetric",joint_layout="h36m"
    ):
        super().__init__()
        self.dim = dim
        self.num_joints = num_joints
        self.temporal_radius = int(temporal_radius)
        self.ditr_dim = int(ditr_dim)
        self.use_confidence_bias = bool(use_confidence_bias)
        self.joint_set = joint_set
        self.joint_layout = joint_layout.lower()

        self.q_proj = nn.Linear(dim, ditr_dim)
        self.k_proj = nn.Linear(dim, ditr_dim)
        self.v_proj = nn.Linear(dim, 3)

        self.coord_v_proj = nn.Sequential(nn.Linear(7, ditr_dim), nn.GELU(), nn.Linear(ditr_dim, 3))
        nn.init.zeros_(self.coord_v_proj[-1].weight)
        nn.init.zeros_(self.coord_v_proj[-1].bias)

        self.coord_beta = nn.Parameter(torch.ones(1) * 1e-3)
        self.gate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, gate_bias)

        self.alpha = nn.Parameter(torch.ones(1) * float(layer_scale_init))

        num_offsets = 2 * self.temporal_radius + 1
        self.temporal_bias = nn.Parameter(torch.zeros(num_offsets))
        self.skeleton_bias = nn.Parameter(torch.zeros(num_joints, num_joints))

        if self.use_confidence_bias:
            self.log_tau = nn.Parameter(_inverse_softplus(conf_tau_init).clone().detach())
            self.conf_alpha_logit = nn.Parameter(torch.tensor(float(conf_alpha_logit_init)))
        else:
            self.register_parameter("log_tau", None)
            self.register_parameter("conf_alpha_logit", None)

        raw_neighbors = self._build_neighbor_indices(num_joints=num_joints,joint_set=joint_set,joint_layout=self.joint_layout)
        max_nbrs = max(len(n) for n in raw_neighbors)
        self.max_nbrs = max_nbrs

        padded_neighbors = []
        neighbor_mask = []
        for nbrs in raw_neighbors:
            pad_len = max_nbrs - len(nbrs)
            padded_neighbors.append(nbrs + [0] * pad_len)
            neighbor_mask.append([True] * len(nbrs) + [False] * pad_len)

        self.register_buffer("padded_neighbors", torch.tensor(padded_neighbors, dtype=torch.long))
        self.register_buffer("neighbor_mask", torch.tensor(neighbor_mask, dtype=torch.bool))

    @staticmethod
    def _default_h36m_edges():
        return [
            (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8),
            (8, 9), (9, 10), (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)
        ]

    @staticmethod
    def _default_h36m_symmetric_pairs():
        return [(1, 4), (2, 5), (3, 6), (11, 14), (12, 15), (13, 16)]
    
    @staticmethod
    def _default_mpi_edges():
        return [
            (14, 8), (8, 9), (9, 10),
            (14, 11), (11, 12), (12, 13),
            (14, 15), (15, 1), (1, 16), (16, 0),
            (1, 2), (2, 3), (3, 4),
            (1, 5), (5, 6), (6, 7),
        ]
    @staticmethod
    def _default_mpi_symmetric_pairs():
        return [
            (8, 11),    # LHip / RHip
            (9, 12),    # LKnee / RKnee
            (10, 13),   # LFoot / RFoot
            (2, 5),     # LShoulder / RShoulder
            (3, 6),     # LElbow / RElbow
            (4, 7),     # LHand / RHand
        ]

    def _build_neighbor_indices(self, num_joints, joint_set, joint_layout="h36m"):
        neighbors = [set([j]) for j in range(num_joints)]
        joint_layout = str(joint_layout).lower()

        if num_joints == 17 and joint_layout in ["mpi", "mpi3dhp", "mpi-inf-3dhp", "mpi_inf_3dhp"]:
            edges = self._default_mpi_edges()
            symmetric_pairs = self._default_mpi_symmetric_pairs()
        elif num_joints == 17:
            edges = self._default_h36m_edges()
            symmetric_pairs = self._default_h36m_symmetric_pairs()
        else:
            edges, symmetric_pairs = [], []

        if joint_set in ["self_parent_child", "self_parent_child_symmetric", "skeleton", "all"]:
            for a, b in edges:
                if a < num_joints and b < num_joints:
                    neighbors[a].add(b); neighbors[b].add(a)

        if joint_set in ["self_parent_child_symmetric", "symmetric", "all"]:
            for a, b in symmetric_pairs:
                if a < num_joints and b < num_joints:
                    neighbors[a].add(b); neighbors[b].add(a)

        if joint_set == "all":
            neighbors = [set(range(num_joints)) for _ in range(num_joints)]
        return [sorted(list(n)) for n in neighbors]

    @staticmethod
    def _shift_time_with_border(x, delta):
        if delta == 0:
            return x
        B, T = x.shape[0], x.shape[1]
        if abs(delta) >= T:
            return x[:, :1].expand_as(x) if delta < 0 else x[:, -1:].expand_as(x)
        if delta < 0:
            return torch.cat([x[:, :1].expand(B, -delta, *x.shape[2:]), x[:, :T + delta]], dim=1)
        return torch.cat([x[:, delta:], x[:, -1:].expand(B, delta, *x.shape[2:])], dim=1)

    def forward(self, feat, pred=None, conf=None):
        B, T, J, C = feat.shape
        scale = math.sqrt(float(self.ditr_dim))
        deltas = list(range(-self.temporal_radius, self.temporal_radius + 1))
        D_t = len(deltas)
        K = D_t * self.max_nbrs

        q = self.q_proj(feat)


        stacked_feat = torch.stack([self._shift_time_with_border(feat, d) for d in deltas], dim=2)

        src_feat = stacked_feat[:, :, :, self.padded_neighbors, :].permute(0, 1, 3, 2, 4, 5).reshape(B, T, J, K, C)

        k = self.k_proj(src_feat)
        v_feat = self.v_proj(src_feat)

        if pred is not None:
            stacked_pred = torch.stack([self._shift_time_with_border(pred, d) for d in deltas], dim=2)
            src_pred = stacked_pred[:, :, :, self.padded_neighbors, :].permute(0, 1, 3, 2, 4, 5).reshape(B, T, J, K, 3)
            coord_rel = src_pred - pred.unsqueeze(3)
            coord_norm = torch.norm(coord_rel, dim=-1, keepdim=True)
            coord_code = torch.cat([coord_rel, coord_norm, coord_rel / (coord_norm + 1e-6)], dim=-1)
            v = v_feat + self.coord_beta * self.coord_v_proj(coord_code)
        else:
            v = v_feat


        logits = torch.einsum('btjd,btjkd->btjk', q, k) / scale


        j_idx = torch.arange(J, device=feat.device).unsqueeze(1)
        total_bias = (self.skeleton_bias[j_idx, self.padded_neighbors].unsqueeze(1) + self.temporal_bias.view(1, -1, 1)).view(J, K)
        logits = logits + total_bias.view(1, 1, J, K)

        if conf is not None and self.use_confidence_bias:
            stacked_conf = torch.stack([self._shift_time_with_border(conf, d) for d in deltas], dim=2)
            src_conf = stacked_conf[:, :, :, self.padded_neighbors, :].permute(0, 1, 3, 2, 4, 5).reshape(B, T, J, K)
            logits = logits + torch.sigmoid(self.conf_alpha_logit) * (src_conf - 1.0) * F.softplus(self.log_tau)


        total_mask = self.neighbor_mask.unsqueeze(1).expand(-1, D_t, -1).reshape(J, K)
        logits = logits.masked_fill(~total_mask.view(1, 1, J, K), float('-inf'))

        weights = torch.softmax(logits, dim=-1)
        delta_out = torch.einsum('btjk,btjkd->btjd', weights, v)
        return self.alpha * torch.sigmoid(self.gate(feat)) * delta_out


class DSCRMmaba(nn.Module):
    def __init__(
        self,
        n_layers,
        dim_in,
        dim_feat,
        dim_rep=512,
        dim_out=3,
        mlp_ratio=4,
        act_layer=nn.GELU,
        drop=0.,
        drop_path=0.,
        num_joints=17,
        n_frames=243,

        joint_layout="h36m",

        use_ditr=True,
        ditr_temporal_radius=3,
        ditr_dim=64,
        ditr_gate_bias=-2.0,
        ditr_layer_scale_init=1e-4,
        ditr_use_confidence_bias=True,
        ditr_conf_tau_init=5.0,
        ditr_conf_alpha_logit_init=-6.0,
        ditr_joint_set="self_parent_child_symmetric",

        **kwargs
    ):
        super().__init__()

        self.num_joints = num_joints
        self.n_frames = n_frames
        self.use_ditr = bool(use_ditr)

        self.joints_embed = nn.Linear(dim_in, dim_feat)

        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.norm_in = nn.LayerNorm(dim_feat)

        dpr = [x.item() for x in torch.linspace(0, drop_path, n_layers)]

        self.layers = nn.ModuleList([
            DSCRMambaBlock(
                dim=dim_feat,
                mlp_ratio=mlp_ratio,
                act_layer=act_layer,
                drop=drop,
                drop_path=dpr[i],
                n_frames=n_frames,
                num_joints=num_joints,
                fusion_heads=4
            )
            for i in range(n_layers)
        ])

        self.norm_out = nn.LayerNorm(dim_feat)

        self.rep_logit = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(dim_feat, dim_rep)),
            ('act', nn.Tanh())
        ]))

        self.head = nn.Linear(dim_rep, dim_out)
        if self.use_ditr:
            self.ditr = DoubleIntegralTemporalSkeletalRefinement(
                dim=dim_feat,
                num_joints=num_joints,
                temporal_radius=ditr_temporal_radius,
                ditr_dim=ditr_dim,
                gate_bias=ditr_gate_bias,
                layer_scale_init=ditr_layer_scale_init,
                use_confidence_bias=ditr_use_confidence_bias,
                conf_tau_init=ditr_conf_tau_init,
                conf_alpha_logit_init=ditr_conf_alpha_logit_init,
                joint_set=ditr_joint_set,
                joint_layout=joint_layout,
            )
        else:
            self.ditr = None

    def forward(self, x, return_rep=False):
        conf = x[..., 2:3] if x.size(-1) >= 3 else None
        # x: [B, T, J, dim_in]
        x = self.joints_embed(x)

        x = x + self.pos_embed

        x = self.norm_in(x)

        for layer in self.layers:
            x = layer(x)

        feat = self.norm_out(x)
        rep = self.rep_logit(feat)

        if return_rep:
            return rep

        pred = self.head(rep)

        if self.ditr is not None:
            pred = pred + self.ditr(feat=feat, pred=pred, conf=conf)

        return pred
