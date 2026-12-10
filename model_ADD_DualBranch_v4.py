## 这个模型采用Transformer替换LSTM

"""
model_ADD_DualBranch.py
=======================
Physics-guided Dual-Branch Network for WiFi CSI-based HAR.

Branch 1 : Wavelet + STFT + LSTM + GMP  (amplitude temporal)
Branch 2 : Angle-Delay-Doppler (ADD) scattering branch + TCN
Fusion   : Temporal cross-attention late fusion
Output   : Classifier head  +  Uncertainty head (quantile regression)

Forward return contract
-----------------------
use_uncertainty=True,  return_uncertainty=False
    -> (logits [B,C],  q_logits_list  list of [B,C])
use_uncertainty=True,  return_uncertainty=True
    -> (logits, q_logits_list, confidence [B])
use_uncertainty=False
    -> logits [B,C]

IMPORTANT: the uncertainty head is ALWAYS executed when use_uncertainty=True,
regardless of model.training state. self.training controls Dropout/BN only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ──────────────────────────────────────────────────────────────
#  1.  Branch-2 Sub-modules
# ──────────────────────────────────────────────────────────────

class DopplerSubmodule(nn.Module):
    """
    Conv1D encoder for Doppler power spectrogram.
    Input  : [B, T, F_doppler]
    Output : [B, T, hidden_dim]
    Physics: motion-induced velocity / frequency-shift information.
             Derived from channel autocorrelation FFT (Eq.9-10 DCN draft).
    """
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F] -> permute -> conv -> permute back
        return self.net(x.permute(0, 2, 1)).permute(0, 2, 1)


class DelaySubmodule(nn.Module):
    """
    Conv1D encoder for Power Delay Profile (PDP).
    Input  : [B, T, tau]
    Output : [B, T, hidden_dim]
    Physics: coarse range-sensitive path structure (Eq.12-13 DCN draft).
    """
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 2, 1)).permute(0, 2, 1)


class AngleSubmodule(nn.Module):
    """
    MLP encoder for angle/APS eigen-descriptors.
    Input  : [B, T, F_angle]
    Output : [B, T, hidden_dim]
    Physics: spatial directionality via covariance eigenvalues
             and effective rank (Eq.14-17 DCN draft).
    """
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────────
#  2.  Dilated TCN Block
# ──────────────────────────────────────────────────────────────

class TCNBlock(nn.Module):
    """Residual dilated temporal convolution. Input/output: [B, C, T]."""

    def __init__(self, in_ch: int, out_ch: int,
                 kernel: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch,  out_ch, kernel, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, dilation=dilation, padding=pad)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.act   = nn.GELU()
        self.drop  = nn.Dropout(dropout)
        self.skip  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


# ──────────────────────────────────────────────────────────────
#  3.  ADD Branch Encoder
# ──────────────────────────────────────────────────────────────

class ADDEncoder(nn.Module):
    """
    Joint Angle-Delay-Doppler encoder.
    X_ADD = concat(D, T, A)  ->  dilated TCN  ->  GMP  ->  z2
    (Eq.18-19 DCN draft)
    """

    def __init__(self, doppler_dim: int, delay_dim: int, angle_dim: int,
                 hidden_dim: int, num_tcn_layers: int = 3,
                 tcn_kernel: int = 3, dropout: float = 0.1,
                 #── 新增三个开关 ──────────────────────────────
                 use_doppler: bool = True,
                 use_delay:   bool = True,
                 use_angle:   bool = True):
        super().__init__()
        self.use_doppler = use_doppler
        self.use_delay = use_delay
        self.use_angle = use_angle

        # 子模块无论开关状态都保留，保证参数结构一致
        self.doppler_mod = DopplerSubmodule(doppler_dim, hidden_dim, dropout)
        self.delay_mod   = DelaySubmodule(delay_dim,     hidden_dim, dropout)
        self.angle_mod   = AngleSubmodule(angle_dim,     hidden_dim, dropout)

        fused_ch = hidden_dim * 3
        out_ch   = hidden_dim * 2
        blocks, in_ch = [], fused_ch
        for i in range(num_tcn_layers):
            blocks.append(TCNBlock(in_ch, out_ch,
                                   kernel=tcn_kernel, dilation=2 ** i,
                                   dropout=dropout))
            in_ch = out_ch
        self.tcn     = nn.Sequential(*blocks)
        self.out_dim = out_ch   # exposed so parent can query it

    def encode(self, x_doppler: torch.Tensor,
               x_delay: torch.Tensor,
               x_angle: torch.Tensor) -> torch.Tensor:
        # d = self.doppler_mod(x_doppler)               # [B, T, hidden]
        # t = self.delay_mod(x_delay)                    # [B, T, hidden]
        # a = self.angle_mod(x_angle)                    # [B, T, hidden]
        # 关闭的子模块输出替换为全零，维度保持不变
        d = self.doppler_mod(x_doppler) if self.use_doppler \
            else torch.zeros_like(self.doppler_mod(x_doppler))
        t = self.delay_mod(x_delay) if self.use_delay \
            else torch.zeros_like(self.delay_mod(x_delay))
        a = self.angle_mod(x_angle) if self.use_angle \
            else torch.zeros_like(self.angle_mod(x_angle))

        fused = torch.cat([d, t, a], dim=-1)           # [B, T, hidden*3]
        fused = self.tcn(fused.permute(0, 2, 1))       # [B, out_ch, T]
        return fused.permute(0, 2, 1)                  # [B, T, out_ch]

    def forward(self, x_doppler: torch.Tensor,
                x_delay: torch.Tensor,
                x_angle: torch.Tensor) -> torch.Tensor:
        h2 = self.encode(x_doppler, x_delay, x_angle)
        z2 = h2.max(dim=1).values                      # [B, out_ch]  GMP
        return z2


# ──────────────────────────────────────────────────────────────
#  4.  Cross-Attention Late Fusion
# ──────────────────────────────────────────────────────────────

# class CrossAttentionFusion(nn.Module):
#     """Single-query cross-attention (Eq.20-22 DCN draft)."""
#
#     def __init__(self, dim_z1: int, dim_z2: int, proj_dim: int):
#         super().__init__()
#         self.Wq    = nn.Linear(dim_z1, proj_dim, bias=False)
#         self.Wk    = nn.Linear(dim_z2, proj_dim, bias=False)
#         self.Wv    = nn.Linear(dim_z2, proj_dim, bias=False)
#         self.scale = math.sqrt(proj_dim)
#
#     def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
#         q = self.Wq(z1).unsqueeze(1)                           # [B,1,proj]
#         k = self.Wk(z2).unsqueeze(1)                           # [B,1,proj]
#         v = self.Wv(z2).unsqueeze(1)                           # [B,1,proj]
#         a = F.softmax(torch.bmm(q, k.transpose(1, 2)) / self.scale, dim=-1)
#         return torch.bmm(a, v).squeeze(1)                      # [B, proj]

class CrossAttentionFusion(nn.Module):
    """Temporal cross-attention from Branch-1 tokens to ADD tokens."""

    def __init__(self, dim_z1: int, dim_z2: int, proj_dim: int,
                 dropout: float = 0.0):
        super().__init__()
        self.Wq    = nn.Linear(dim_z1, proj_dim, bias=False)
        self.Wk    = nn.Linear(dim_z2, proj_dim, bias=False)
        self.Wv    = nn.Linear(dim_z2, proj_dim, bias=False)
        self.scale = math.sqrt(proj_dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        # h1: [B, T1, dim_z1], h2: [B, T2, dim_z2].
        q = self.Wq(h1)                                        # [B,T1,proj]
        k = self.Wk(h2)                                        # [B,T2,proj]
        v = self.Wv(h2)                                        # [B,T2,proj]
        scores = torch.bmm(q, k.transpose(1, 2)) / self.scale  # [B,T1,T2]
        attn = self.drop(F.softmax(scores, dim=-1))
        context = torch.bmm(attn, v)                           # [B,T1,proj]
        return context.max(dim=1).values                       # [B, proj]

# ──────────────────────────────────────────────────────────────
#  5.  Uncertainty Head (Quantile Regression)
# ──────────────────────────────────────────────────────────────

class UncertaintyHead(nn.Module):
    """
    One linear head per quantile level.
    Returns list[[B,C], [B,C], ...] (Eq.23-24 DCN draft).
    """

    def __init__(self, in_dim: int, num_classes: int,
                 quantiles: tuple = (0.1, 0.9)):
        super().__init__()
        self.quantiles = quantiles
        self.heads = nn.ModuleList(
            [nn.Linear(in_dim, num_classes) for _ in quantiles]
        )

    def forward(self, zf: torch.Tensor):
        return [h(zf) for h in self.heads]


## 基于Transformer的Branch-1替代方案（消融实验） ##

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class Branch1Transformer(nn.Module):
    """
    更紧凑且正则化更强的 Branch-1 Transformer 替代。
    默认 d_model=128, nhead=4, num_layers=3, 增加 input LayerNorm 与 proj dropout。
    输入 [B, T, F_in] -> 输出 z1 [B, d_model]
    """
    def __init__(self,
                 input_dim: int,
                 d_model: int = 128,
                 nhead: int = 4,
                 num_layers: int = 3,
                 dim_feedforward: int = 512,
                 dropout: float = 0.2,
                 max_len: int = 500):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_ln = nn.LayerNorm(d_model)
        self.proj_drop = nn.Dropout(dropout * 0.5)
        self.pos_enc = PositionalEncoding(d_model, dropout, max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=nhead,
                                                   dim_feedforward=dim_feedforward,
                                                   dropout=dropout,
                                                   activation="gelu",
                                                   batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 初始化
        nn.init.xavier_uniform_(self.input_proj.weight)
        if self.input_proj.bias is not None:
            nn.init.zeros_(self.input_proj.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F_in]
        x = self.input_proj(x)             # [B, T, d_model]
        x = self.input_ln(x)
        x = self.proj_drop(x)
        x = self.pos_enc(x)                # [B, T, d_model]
        return self.encoder(x)             # batch_first=True -> [B, T, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encode(x)
        z1 = x.max(dim=1).values           # [B, d_model]  (GMP)
        return z1

# 集成到 ADD_DualBranch 的说明（在 __init__ 与 forward 中替换）
# 替换点示意（不重复原代码，只展示需要替换/新增的关键行）：
#
# 在 __init__:
#   self.branch1 = Branch1Transformer(branch1_input_dim, d_model=256, nhead=8, num_layers=4, ...)
#   b1_out = 256   # 注意后续 proj_dim/fused_dim 等依赖于 b1_out
#
# 在 forward:
#   # 原 lstm 部分替换为
#   z1 = self.branch1(x_b1)   # [B, b1_out]


# ──────────────────────────────────────────────────────────────
#  6.  Main Dual-Branch Model
# ──────────────────────────────────────────────────────────────

class ADD_DualBranch(nn.Module):
    """
    ADD Dual-Branch Network.

    See module docstring for the forward() return contract.
    Key: self.use_uncertainty is a PUBLIC attribute read by the
    training/evaluation loops to select the correct loss call signature.
    """

    def __init__(
        self,
        branch1_input_dim:  int,
        lstm_hidden_dim:    int   = 128,
        lstm_num_layers: int = 2,
        bidirectional:      bool  = True,
        doppler_dim:        int   = 17,
        delay_dim:          int   = 26,
        angle_dim:          int   = 9,
        add_hidden_dim:     int   = 64,
        add_tcn_layers:     int   = 3,
        add_tcn_kernel:     int   = 3,
        num_classes:        int   = 7,
        dropout:            float = 0.3,
        use_uncertainty:    bool  = True,
        quantiles:          tuple = (0.1, 0.9),
        # ── 新增消融开关 ──────────────────────────────────────
        branch2_enabled: bool = True,  # False = Branch 1 only
        use_doppler: bool = True,
        use_delay: bool = True,
        use_angle: bool = True,
    ):
        super().__init__()

        # ── Public flag (read by train/eval loops) ────────────
        self.use_uncertainty = use_uncertainty
        self.branch2_enabled = branch2_enabled

        self.branch1 = Branch1Transformer(branch1_input_dim, d_model=128, nhead=4, num_layers=3, dropout = 0.3)
        # 若 branch1 为 Branch1Transformer，从 input_proj 获取输出维度；否则按 LSTM 配置计算
        if isinstance(self.branch1, Branch1Transformer):
            b1_out = self.branch1.input_proj.out_features
        else:
            num_dir = 2 if bidirectional else 1
            b1_out = lstm_hidden_dim * num_dir


        # ── Branch 2: ADD Encoder ─────────────────────────────
        self.add_encoder = ADDEncoder(
            doppler_dim    = doppler_dim,
            delay_dim      = delay_dim,
            angle_dim      = angle_dim,
            hidden_dim     = add_hidden_dim,
            num_tcn_layers = add_tcn_layers,
            tcn_kernel     = add_tcn_kernel,
            dropout        = dropout,
            use_doppler=use_doppler,  # ← 透传
            use_delay=use_delay,
            use_angle=use_angle,
        )
        b2_out = self.add_encoder.out_dim        # e.g. 128

        # 归一化层与可学习门控（缩放）
        self.z1_ln = nn.LayerNorm(b1_out)
        self.z2_ln = nn.LayerNorm(b2_out)
        # gate为标量，训练中可学习到哪路更重要；可改为 per-dim 向量
        self.gate1 = nn.Parameter(torch.tensor(1.0))
        self.gate2 = nn.Parameter(torch.tensor(1.0))

        # ── Fusion ────────────────────────────────────────────
        proj_dim        = b1_out
        self.cross_attn = CrossAttentionFusion(b1_out, b2_out, proj_dim,
                                               dropout=dropout * 0.5)
        self.attn_ln    = nn.LayerNorm(proj_dim)
        fused_dim       = b1_out + proj_dim      # e.g. 512
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Output heads ──────────────────────────────────────
        self.drop       = nn.Dropout(dropout)
        self.classifier = nn.Linear(fused_dim, num_classes)

        if use_uncertainty:
            self.unc_head = UncertaintyHead(fused_dim, num_classes, quantiles)

        self.fused_dim = fused_dim   # expose for external reference

    # ----------------------------------------------------------
    def forward(
        self,
        x_b1:      torch.Tensor,           # [B, T, F_stft]
        x_doppler: torch.Tensor,           # [B, T, F_doppler]
        x_delay:   torch.Tensor,           # [B, T, tau]
        x_angle:   torch.Tensor,           # [B, T, F_angle]
        return_uncertainty: bool = False,
    ):
        # Branch 1 keeps both token-level and pooled representations.
        h1 = self.branch1.encode(x_b1)                 # [B, T1, b1_out]
        z1 = h1.max(dim=1).values                      # [B, b1_out]

        # Branch 2 keeps the ADD temporal tokens before GMP.
        if self.branch2_enabled:
            h2 = self.add_encoder.encode(x_doppler, x_delay, x_angle)
        else:
            h2 = x_doppler.new_zeros(
                x_b1.size(0), x_doppler.size(1), self.add_encoder.out_dim
            )

        # Normalize token sequences before temporal cross-attention.
        h1n = self.z1_ln(h1)
        h2n = self.z2_ln(h2)
        z1n = self.z1_ln(z1)
        z2_attn = self.attn_ln(self.cross_attn(h1n, h2n))  # [B, proj_dim]

        # 可学习缩放后融合
        z1s = z1n * self.gate1
        z2s = z2_attn * self.gate2
        zf = self.fusion_mlp(torch.cat([z1s, z2s], dim=-1))
        zf = self.drop(zf)


        # python
        # 在 fusion 前添加（临时调试）
        # with torch.no_grad():
        #     print("z1 mean/std:", z1.mean().item(), z1.std().item(), " z2 mean/std:", z2_attn.mean().item(), z2_attn.std().item())

        # ── Cross-Attention Fusion ────────────────────────────
        # z2_attn = self.cross_attn(z1, z2)
        # zf = self.fusion_mlp(torch.cat([z1, z2_attn], dim=-1))
        # zf = self.drop(zf)

        # ── Classification head ───────────────────────────────
        logits = self.classifier(zf)                   # [B, C]

        # ── Uncertainty head ──────────────────────────────────
        # Runs in BOTH training and eval modes whenever use_uncertainty=True.
        # self.training only controls Dropout / BatchNorm behaviour above.
        if self.use_uncertainty:
            q_logits = self.unc_head(zf)               # list of [B, C]

            if return_uncertainty:
                q_probs = [torch.sigmoid(ql) for ql in q_logits]
                #修复置信度bug，现在的置信度mean大于1
                width   = q_probs[-1] - q_probs[0]    # [B, C]
                conf    = 1.0 - width.mean(dim=-1)    # [B]
                #修复后
                width = (q_probs[-1] - q_probs[0]).clamp(min=0.0)  # ① 负宽度截为 0
                conf = (1.0 - width.mean(dim=-1)).clamp(0.0, 1.0)  # ② 最终值锁在 [0,1]
                return logits, q_logits, conf

            # Normal path: always a 2-tuple when use_uncertainty=True
            return logits, q_logits

        # use_uncertainty=False -> plain tensor
        return logits
