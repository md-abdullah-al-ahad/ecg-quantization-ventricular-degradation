"""
models.py - Microcontroller-Class 1D Temporal Neural Architectures for Arrhythmia Detection

Architectures:
1. TinyTransformer: Exact replica of Busia et al. (IEEE TBCAS 2024, Table II).
   Parameters: exactly 6,643 params.
   Uses explicit Linear + MatMul attention layers for clean INT8 quantization support.
2. ECG1DCNN: Standard 3-stage 1D CNN baseline with pooling & RR fusion.
   Parameters: ~12,000 params.
3. ECGTCN: Temporal Convolutional Network with dilated residual blocks & RR fusion.
   Parameters: ~11,000 params.
"""

import math
import torch
import torch.nn as nn


class TinyMHA(nn.Module):
    """
    Lightweight Multi-Head Self-Attention matching Busia et al. (Table II):
    - embed_dim = 16
    - num_heads = 8
    - head_dim = 2 (16 / 8 = 2)
    - Total parameters: 4 * (16 * 16 + 16) = 1,088 parameters.
    - Uses standard Linear + MatMul operations for full PTQ / QAT quantization compatibility.
    """
    def __init__(self, embed_dim: int = 16, num_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, E)
        B, S, E = x.shape

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, S, d)
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, S, d)
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, S, d)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale                    # (B, H, S, S)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)                                       # (B, H, S, d)

        # Transpose back and project
        context = context.transpose(1, 2).contiguous().view(B, S, E)                  # (B, S, E)
        out = self.out_proj(context)                                                  # (B, S, E)
        return out


class TinyTransformer(nn.Module):
    """
    Tiny Vision Transformer for 1D ECG signals as specified in Busia et al. (Table II):
    - Input: ECG window (198 samples) + RR intervals (2 values)
    - Embedding: Conv1d(1, 16, k=3, s=3) -> (16, 66) + Positional Embedding (16, 66)
    - Linear projection of RR: Dense(2, 2, bias=False)
    - 1 Encoder block:
        - LayerNorm(16)
        - Multi-Head Attention: embed_dim=16, num_heads=8, head_dim=2 (params: 1088)
        - LayerNorm(16)
        - FFN: Linear(16, 128) -> GELU -> Linear(128, 16) -> GELU (params: 4240)
    - Classification:
        - LayerNorm(16)
        - Global Average Pooling (66 -> 1)
        - Concatenate with 2 RR features -> 18 features
        - Final Dense: Linear(18, num_classes) (params: 95)
    Total parameters: exactly 6,643.
    """
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes

        # 1. Embedding Stage (Conv 1D + learnable pos embedding)
        # In Table II: Convolution 16 x 66 x 1, params: 64 (16 * 3 * 1 + 16 = 64)
        self.conv_embed = nn.Conv1d(1, 16, kernel_size=3, stride=3, bias=True)
        self.pos_embed = nn.Parameter(torch.zeros(1, 16, 66))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # RR Dense projection (Table II: Dense 1x2, params: 4 -> 2x2 = 4)
        self.rr_proj = nn.Linear(2, 2, bias=False)

        # 2. Encoder Stage
        self.ln1 = nn.LayerNorm(16)
        self.mha = TinyMHA(embed_dim=16, num_heads=8)
        self.ln2 = nn.LayerNorm(16)
        self.ffn = nn.Sequential(
            nn.Linear(16, 128),
            nn.GELU(),
            nn.Linear(128, 16),
            nn.GELU()
        )

        # 3. Classification Stage
        self.ln3 = nn.LayerNorm(16)
        self.classifier = nn.Linear(16 + 2, num_classes)  # 18 * 5 + 5 = 95 params

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        # x: (B, 198) or (B, 1, 198)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        # Embedding: (B, 1, 198) -> (B, 16, 66)
        x = self.conv_embed(x)
        x = x + self.pos_embed

        # Transpose to (B, 66, 16) for LayerNorm & Attention
        x = x.transpose(1, 2)

        # Pre-LN MHA with residual
        norm_x = self.ln1(x)
        attn_out = self.mha(norm_x)
        x = x + attn_out

        # Pre-LN FFN with residual
        x = x + self.ffn(self.ln2(x))

        # Final LayerNorm
        x = self.ln3(x)

        # Sequence average pooling: (B, 66, 16) -> (B, 16)
        feat = x.mean(dim=1)

        # Projected RR intervals: (B, 2)
        rr_feat = self.rr_proj(rr)

        # Concatenate: (B, 18)
        combined = torch.cat([feat, rr_feat], dim=-1)
        logits = self.classifier(combined)
        return logits


class ECG1DCNN(nn.Module):
    """
    Microcontroller-grade 3-stage 1D CNN baseline (~12k parameters).
    Fast temporal convolutions with pooling and RR fusion.
    """
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2)  # 198 -> 99 -> 49
        )
        self.stage2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)  # 49 -> 25 -> 12
        )
        self.stage3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # (B, 64, 1)
        )
        self.rr_fc = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 + 16, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x).squeeze(-1)  # (B, 64)

        rr_feat = self.rr_fc(rr)        # (B, 16)
        combined = torch.cat([x, rr_feat], dim=-1)
        logits = self.classifier(combined)
        return logits


class DilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + res)


class ECGTCN(nn.Module):
    """
    Temporal Convolutional Network baseline (~11k parameters) with dilated residual blocks.
    Captures multi-scale temporal context across the ECG waveform.
    """
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(24),
            nn.ReLU()
        )
        self.block1 = DilatedBlock(24, dilation=1)
        self.block2 = DilatedBlock(24, dilation=2)
        self.block3 = DilatedBlock(24, dilation=4)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.rr_fc = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(24 + 16, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).squeeze(-1)  # (B, 24)

        rr_feat = self.rr_fc(rr)
        combined = torch.cat([x, rr_feat], dim=-1)
        logits = self.classifier(combined)
        return logits


def get_model(model_name: str, num_classes: int = 5) -> nn.Module:
    models = {
        "transformer": TinyTransformer,
        "cnn": ECG1DCNN,
        "tcn": ECGTCN,
    }
    name_lower = model_name.lower()
    if name_lower not in models:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from: {list(models.keys())}")
    return models[name_lower](num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    dummy_x = torch.randn(4, 198)
    dummy_rr = torch.randn(4, 2)

    for name in ["transformer", "cnn", "tcn"]:
        m = get_model(name)
        n_params = count_parameters(m)
        out = m(dummy_x, dummy_rr)
        print(f"Model: {name:12s} | Parameters: {n_params:6d} | Output shape: {list(out.shape)}")
