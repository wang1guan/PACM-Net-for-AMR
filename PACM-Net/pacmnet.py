import torch
import torch.nn as nn
import torch.nn.functional as F


class DualStagePhaseCorrection(nn.Module):
    """
    两阶段相位校正模块
    Stage 1 (物理驱动, 零参数): 计算星座图质心相角, 执行反向旋转
    Stage 2 (可学习精修): 估计残余相位偏移
    """

    def __init__(self, sig_size):
        super().__init__()
        self.refine_fc = nn.Linear(2 * sig_size, 1)

    def forward(self, x):
        # x: (B, T, 2)
        I = x[..., 0]
        Q = x[..., 1]

        # === Stage 1: 非参数化星座图质心对齐 ===
        mean_I = I.mean(dim=1, keepdim=True)
        mean_Q = Q.mean(dim=1, keepdim=True)
        phi_coarse = torch.atan2(mean_Q, mean_I)  # (B, 1)

        cos_c = torch.cos(phi_coarse).unsqueeze(1)  # (B, 1, 1)
        sin_c = torch.sin(phi_coarse).unsqueeze(1)  # (B, 1, 1)

        I_c = I.unsqueeze(2) * cos_c + Q.unsqueeze(2) * sin_c
        Q_c = Q.unsqueeze(2) * cos_c - I.unsqueeze(2) * sin_c
        x_coarse = torch.cat([I_c, Q_c], dim=2)  # (B, T, 2)

        # === Stage 2: 可学习残差精修 ===
        x_flat = x_coarse.flatten(start_dim=1)  # (B, 2T)
        delta_phi = self.refine_fc(x_flat)  # (B, 1)

        cos_f = torch.cos(delta_phi).unsqueeze(1)
        sin_f = torch.sin(delta_phi).unsqueeze(1)

        I_out = x_coarse[..., 0].unsqueeze(2) * cos_f + x_coarse[..., 1].unsqueeze(2) * sin_f
        Q_out = x_coarse[..., 1].unsqueeze(2) * cos_f - x_coarse[..., 0].unsqueeze(2) * sin_f

        return torch.cat([I_out, Q_out], dim=2)


class SE1D(nn.Module):
    """轻量级Squeeze-and-Excitation通道注意力"""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excite = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.shape
        y = self.squeeze(x).view(b, c)
        y = self.excite(y).view(b, c, 1)
        return x * y


class DilatedGatedTemporalMixer(nn.Module):
    """
    膨胀门控时序混合器 (核心创新)
    用膨胀深度可分离卷积(d=1,2,4,8)替代多尺度卷积(k=3,7,15):
    - 相同核大小k=3, 但膨胀率不同 → 有效感受野为3,5,9,17
    - 参数量和FLOPs大幅降低(只有k=3的卷积)
    - 指数级增长的感受野, 比固定大核更高效
    配合门控机制动态抑制低SNR段的噪声
    """

    def __init__(self, dim, dilations=[1, 2, 4, 8]):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dilated_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, 3, padding=d, dilation=d, groups=dim, bias=False),
                nn.BatchNorm1d(dim),
                nn.GELU()
            ) for d in dilations
        ])
        self.fuse = nn.Linear(dim * len(dilations), dim)
        self.gate_proj = nn.Linear(dim, dim)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x_perm = x.permute(0, 2, 1)  # (B, C, T)

        # 并行膨胀卷积: 不同膨胀率捕获不同尺度的时序模式
        multi_feats = [conv(x_perm).permute(0, 2, 1) for conv in self.dilated_convs]
        fused = torch.cat(multi_feats, dim=-1)  # (B, T, C*num_dilations)
        fused = self.fuse(fused)  # (B, T, C)

        # 动态门控: 抑制噪声, 增强判别性特征
        gate = torch.sigmoid(self.gate_proj(fused))
        return residual + gate * fused


class ChannelMixer(nn.Module):
    """通道混合MLP (expansion=2, 比原版expansion=4节省50%计算量)"""

    def __init__(self, dim, expansion=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        hidden = dim * expansion
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))


class MixerBlock(nn.Module):
    """混合器块: 膨胀时序混合 + 通道混合"""

    def __init__(self, dim, dilations=[1, 2, 4, 8], expansion=2):
        super().__init__()
        self.temporal = DilatedGatedTemporalMixer(dim, dilations)
        self.channel = ChannelMixer(dim, expansion)

    def forward(self, x):
        x = self.temporal(x)
        x = self.channel(x)
        return x


class SelfAttention(nn.Module):
    """轻量级自注意力序列分类器"""

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1)

    def forward(self, x):
        energy = torch.tanh(self.W(x))
        scores = self.v(energy).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return context, weights


class PACMNet(nn.Module):
    """
    PACM-Net V2: Phase-Aware Convolutional-Mixer Network

    架构创新:
    1. 双阶段相位校正: 物理驱动粗校正(零参数) + 可学习精修
    2. 差分增强输入: 拼接原始IQ与差分IQ(天然相位不变性)
    3. SE增强激进下采样茎干: T=1024→128, 大幅降低后续计算量
    4. 膨胀门控时序混合器: 指数级感受野增长 + 动态门控噪声抑制
    5. 轻量级GRU: 补偿Mixer缺乏的序列记忆(仅1层, 处理T=128)
    """

    def __init__(self, num_classes, sig_size=1024, hidden_dim=128, num_mixer_blocks=3):
        super().__init__()

        # 1. 双阶段相位校正
        self.phase_correction = DualStagePhaseCorrection(sig_size)

        # 2. SE增强激进下采样卷积茎干 (T=1024 → T=128)
        #    比原版(T→512)更激进, 后续所有层计算量降4倍
        self.conv_stem = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=7, stride=4, padding=3),  # T→256
            nn.BatchNorm1d(64), nn.GELU(),
            SE1D(64, reduction=8),
            nn.Conv1d(64, hidden_dim, kernel_size=5, stride=2, padding=2),  # T→128
            nn.BatchNorm1d(hidden_dim), nn.GELU(),
            SE1D(hidden_dim, reduction=8),
        )

        # 3. 膨胀门控混合器 (3个块, 感受野指数增长覆盖全序列)
        self.mixer_blocks = nn.Sequential(*[
            MixerBlock(hidden_dim, dilations=[1, 2, 4, 8], expansion=2)
            for _ in range(num_mixer_blocks)
        ])

        # 4. 轻量级GRU (仅1层, 在T=128上运行, 补偿Mixer的序列记忆缺陷)
        #    Mixer负责并行多尺度局部特征, GRU负责全局序列整合 → 各司其职
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)

        # 5. 注意力聚合 + 分类头
        self.attention = SelfAttention(hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def compute_differential(self, x):
        """
        计算差分IQ特征: Δz_t = z_t · conj(z_{t-1})
        物理性质: 天然消除全局相位偏移(相位不变性)
        """
        I = x[..., 0]
        Q = x[..., 1]
        I_prev = torch.roll(I, shifts=1, dims=1)
        Q_prev = torch.roll(Q, shifts=1, dims=1)
        delta_I = I * I_prev + Q * Q_prev
        delta_Q = Q * I_prev - I * Q_prev
        delta_I[:, 0] = 0
        delta_Q[:, 0] = 0
        return delta_I, delta_Q

    def forward(self, x):
        # x: (B, T, 2)

        # A. 双阶段相位校正
        x = self.phase_correction(x)

        # B. 差分增强 → 4通道输入
        delta_I, delta_Q = self.compute_differential(x)
        x = torch.cat([x, delta_I.unsqueeze(-1), delta_Q.unsqueeze(-1)], dim=-1)  # (B, T, 4)

        # C. SE增强激进下采样茎干
        x = x.permute(0, 2, 1)  # (B, 4, T)
        x = self.conv_stem(x)  # (B, hidden_dim, T/8)
        x = x.permute(0, 2, 1)  # (B, T/8, hidden_dim)

        # D. 膨胀门控混合器 (多尺度时序特征提取)
        x = self.mixer_blocks(x)

        # E. 轻量级GRU (全局序列记忆整合)
        x, _ = self.gru(x)

        # F. 注意力聚合 + 分类
        context, _ = self.attention(x)
        out = self.dropout(context)
        logits = self.classifier(out)

        return logits
