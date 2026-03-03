"""
Mini U-Net for binary segmentation of material on conveyor belt cross-sections.
Input: (B, 3, 64, 256) — 3-channel rasterized scan image
Output: (B, 1, 64, 256) — binary material mask (sigmoid activated)
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive Conv2d-BN-ReLU blocks."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MiniUNet(nn.Module):
    """
    3-level U-Net encoder-decoder with skip connections.

    Architecture:
        Encoder: 3→32→64→128 (with MaxPool2d between levels)
        Bottleneck: 128→256
        Decoder: 256→128→64→32 (with skip connections)
        Output: 32→1 (sigmoid)

    Total params: ~1.9M
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.enc3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)  # 128 (upsampled) + 128 (skip) = 256

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)   # 64 + 64 = 128

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)    # 32 + 32 = 64

        # Output
        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)           # (B, 32, 64, 256)
        e2 = self.enc2(self.pool1(e1))  # (B, 64, 32, 128)
        e3 = self.enc3(self.pool2(e2))  # (B, 128, 16, 64)

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))  # (B, 256, 8, 32)

        # Decoder with skip connections
        d3 = self.up3(b)                           # (B, 128, 16, 64)
        d3 = self.dec3(torch.cat([d3, e3], dim=1)) # (B, 128, 16, 64)

        d2 = self.up2(d3)                          # (B, 64, 32, 128)
        d2 = self.dec2(torch.cat([d2, e2], dim=1)) # (B, 64, 32, 128)

        d1 = self.up1(d2)                          # (B, 32, 64, 256)
        d1 = self.dec1(torch.cat([d1, e1], dim=1)) # (B, 32, 64, 256)

        return torch.sigmoid(self.out_conv(d1))     # (B, 1, 64, 256)


def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = MiniUNet()
    print(f"MiniUNet parameters: {count_parameters(model):,}")
    x = torch.randn(2, 3, 64, 256)
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
    print(f"Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
