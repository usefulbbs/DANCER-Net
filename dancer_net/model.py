"""DANCER-Net network used for cross-distance spectral regression."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class ReverseLayerF(Function):
    """Gradient reversal layer for adversarial domain classification."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class SpatialSE(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, 1, kernel_size=1, bias=False)
        self.norm = nn.Sigmoid()

    def forward(self, x):
        return x * self.norm(self.conv(x))


class ChannelSE(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.relu = Mish()
        self.Conv_Squeeze = nn.Conv1d(
            in_channels, in_channels // 2, kernel_size=1, bias=False
        )
        self.norm = nn.Sigmoid()
        self.Conv_Excitation = nn.Conv1d(
            in_channels // 2, in_channels, kernel_size=1, bias=False
        )

    def forward(self, x):
        z = self.avgpool(x)
        z = self.Conv_Squeeze(z)
        z = self.relu(z)
        z = self.norm(self.Conv_Excitation(z))
        return x * z.expand_as(x)


class SCSE(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.cSE = ChannelSE(in_channels)
        self.sSE = SpatialSE(in_channels)

    def forward(self, x):
        return self.cSE(x) + self.sSE(x)


class AdaptiveInstanceNorm(nn.Module):
    """Generate affine normalization parameters from a spectrum-level hint."""

    def __init__(self):
        super().__init__()
        embedding_dim = 16
        self.conv = nn.Conv1d(1, 1, kernel_size=1, padding=0)
        self.instance_norm1 = nn.InstanceNorm1d(1, affine=False)
        self.gamam_net = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Linear(embedding_dim, 1),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Linear(embedding_dim, 1),
        )
        self.relu = Mish()

    def forward(self, x):
        x1 = self.conv(x)
        x2 = self.instance_norm1(x1)
        distance_hint = x.abs().mean(dim=(1, 2), keepdim=True)
        gamma = self.gamam_net(distance_hint)
        beta = self.beta_net(distance_hint)
        return self.relu(x2 * gamma + beta)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = Mish()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=True):
        super().__init__()
        self.convblock = ConvBlock(in_channels, out_channels)
        self.downsample = nn.AvgPool1d(2)
        self.fl = downsample

    def forward(self, x):
        x = self.convblock(x)
        if self.fl:
            x = self.downsample(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.convblock = ConvBlock(in_channels, out_channels)
        self.upsample = nn.ConvTranspose1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
        )

    def forward(self, x):
        return self.upsample(self.convblock(x))


class DANCERNet(nn.Module):
    """One-dimensional U-Net with regression-conditioned domain adaptation."""

    def __init__(self):
        super().__init__()
        self.adaptive_instance_norm = AdaptiveInstanceNorm()

        self.encoder1 = Encoder(1, 64)
        self.encoder2 = Encoder(64, 128)
        self.encoder3 = Encoder(128, 256)
        self.encoder4 = Encoder(256, 512)
        self.encoder5 = Encoder(512, 1024, downsample=False)

        self.conv01 = nn.Conv1d(1024, 512, kernel_size=1, padding=0)
        self.scse01 = SCSE(1024)
        self.decoder01 = Decoder(1024, 512)
        self.conv02 = nn.Conv1d(512, 256, kernel_size=1, padding=0)
        self.scse02 = SCSE(512)
        self.decoder02 = Decoder(512, 256)
        self.conv03 = nn.Conv1d(256, 128, kernel_size=1, padding=0)
        self.scse03 = SCSE(256)
        self.decoder03 = Decoder(256, 128)
        self.conv04 = nn.Conv1d(128, 64, kernel_size=1, padding=0)
        self.scse04 = SCSE(128)
        self.decoder04 = Decoder(128, 64)

        self.avg_pool = nn.AdaptiveAvgPool1d(16)
        self.max_pool = nn.AdaptiveMaxPool1d(16)
        self.scse05 = SCSE(64)
        self.regression0 = nn.Linear(64 * 16 * 2, 256)
        self.bn0 = nn.BatchNorm1d(256)
        self.regression1 = nn.Linear(256, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.regression2 = nn.Linear(64, 1)
        self.relu = Mish()

        self.domain_classifier0 = nn.Sequential(
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            Mish(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
        )
        self.domain_classifier1 = nn.Sequential(
            nn.Linear(512 + 1, 256),
            nn.BatchNorm1d(256),
            Mish(),
            nn.Dropout(0.3),
            nn.Linear(256, 3),
        )

    def forward(self, x, alpha=0.0):
        x = self.adaptive_instance_norm(x)

        x1 = self.encoder1(x)
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)
        x5 = self.encoder5(x4)

        x6 = self.conv01(x5)
        x8 = self.decoder01(self.scse01(torch.cat((x4, x6), dim=1)))
        x9 = self.conv02(x8)
        x11 = self.decoder02(self.scse02(torch.cat((x3, x9), dim=1)))
        x12 = self.conv03(x11)
        x14 = self.decoder03(self.scse03(torch.cat((x2, x12), dim=1)))
        x15 = self.conv04(x14)
        x17 = self.decoder04(self.scse04(torch.cat((x1, x15), dim=1)))

        pooled = torch.cat((self.avg_pool(x17), self.max_pool(x17)), dim=-1)
        pooled = self.scse05(pooled).view(x17.size(0), -1)
        reg_output = self.regression0(pooled)
        reg_output = self.relu(self.bn0(reg_output))
        reg_output = self.regression1(reg_output)
        reg_output = self.relu(self.bn1(reg_output))
        reg_output = self.regression2(reg_output)

        reverse_feature = ReverseLayerF.apply(x17, alpha)
        domain_feature = self.domain_classifier0(reverse_feature)
        domain_output = self.domain_classifier1(
            torch.cat((domain_feature, reg_output), dim=1)
        )
        return 0, reg_output, domain_output, domain_feature.view(x17.size(0), -1)


# Backward-compatible name used by the original training script.
Unet = DANCERNet
