"""Inference generator port from HistoChrome's ``src/models`` implementation.

SPADE-UNet conditioned on spatial foundation-model features and a class label.
Module/parameter names and tensor operations match the exported UNIStainNet
checkpoints. Training methods and external HistoChrome imports are omitted.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SPADEBlock(nn.Module):
    """Spatial foundation-feature modulation combined with class-conditioned FiLM."""

    def __init__(self, norm_channels, uni_channels, class_dim=64):
        super().__init__()
        self.norm = nn.InstanceNorm2d(norm_channels, affine=False)
        hidden = min(128, norm_channels)
        self.spade_shared = nn.Sequential(
            nn.Conv2d(uni_channels, hidden, 3, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )
        self.spade_gamma = nn.Conv2d(hidden, norm_channels, 3, padding=1)
        self.spade_beta = nn.Conv2d(hidden, norm_channels, 3, padding=1)
        self.film_gamma = nn.Linear(class_dim, norm_channels)
        self.film_beta = nn.Linear(class_dim, norm_channels)
        nn.init.zeros_(self.spade_gamma.weight)
        nn.init.zeros_(self.spade_gamma.bias)
        nn.init.zeros_(self.spade_beta.weight)
        nn.init.zeros_(self.spade_beta.bias)
        nn.init.ones_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

    def forward(self, x, uni_spatial, class_emb):
        normalized = self.norm(x)
        shared = self.spade_shared(uni_spatial)
        gamma_s = self.spade_gamma(shared)
        beta_s = self.spade_beta(shared)
        gamma_c = self.film_gamma(class_emb).unsqueeze(-1).unsqueeze(-1)
        beta_c = self.film_beta(class_emb).unsqueeze(-1).unsqueeze(-1)
        return (gamma_s + gamma_c) * normalized + (beta_s + beta_c)


class ResBlock(nn.Module):
    """Instance-normalized residual block used at the generator bottleneck."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class SelfAttention(nn.Module):
    """Bottleneck attention with the original exported parameter layout."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** (-0.5)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, C, H * W)
        q, k, v = (qkv[:, 0], qkv[:, 1], qkv[:, 2])
        attn = q.transpose(-1, -2) @ k * self.scale
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-1, -2)).reshape(B, C, H, W)
        return x + self.proj(out)


class EdgeEncoder(nn.Module):
    """Sequential Sobel edge pathway retained for exported v1 architectures."""

    def __init__(self, base_ch=32):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(-1, -2)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.enc1 = nn.Sequential(
            nn.Conv2d(2, base_ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, he_images):
        gray = ((he_images + 1) / 2).mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        edges = torch.cat([gx, gy], dim=1)
        e1 = self.enc1(edges)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        return {256: e1, 128: e2, 64: e3, 32: e4}


class MultiScaleEdgeEncoder(nn.Module):
    """Independent RGB/Sobel structure features at each decoder scale."""

    def __init__(self, base_ch=32):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(-1, -2)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        in_ch = 5
        self.scale_512 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.scale_256 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.scale_128 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch * 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.scale_64 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch * 4, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.scale_32 = nn.Sequential(
            nn.Conv2d(in_ch, base_ch * 4, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def _extract_edges_at_scale(self, he_01, size):
        if size < 512:
            h = F.interpolate(he_01, size=size, mode="bilinear", align_corners=False)
        else:
            h = he_01
        gray = h.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.cat([h, gx, gy], dim=1)

    def forward(self, he_images):
        he_01 = (he_images + 1) / 2
        return {
            512: self.scale_512(self._extract_edges_at_scale(he_01, 512)),
            256: self.scale_256(self._extract_edges_at_scale(he_01, 256)),
            128: self.scale_128(self._extract_edges_at_scale(he_01, 128)),
            64: self.scale_64(self._extract_edges_at_scale(he_01, 64)),
            32: self.scale_32(self._extract_edges_at_scale(he_01, 32)),
        }


class UNIFeatureProcessor(nn.Module):
    """Upsample a 4-by-4 foundation-token grid into decoder conditioning maps."""

    def __init__(self, uni_dim=1024, base_channels=512):
        super().__init__()
        self.base_channels = base_channels
        self.proj = nn.Sequential(nn.Linear(uni_dim, base_channels), nn.LeakyReLU(0.2, inplace=True))
        ch = base_channels
        self.up_16 = nn.Sequential(
            nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.up_32 = nn.Sequential(
            nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )
        ch_64 = base_channels // 2
        self.up_64 = nn.Sequential(
            nn.ConvTranspose2d(ch, ch_64, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )
        ch_128 = base_channels // 4
        self.up_128 = nn.Sequential(
            nn.ConvTranspose2d(ch_64, ch_128, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )
        ch_256 = base_channels // 8
        self.up_256 = nn.Sequential(
            nn.ConvTranspose2d(ch_128, ch_256, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, uni_features):
        B = uni_features.shape[0]
        x = self.proj(uni_features)
        x = x.permute(0, 2, 1).reshape(B, self.base_channels, 4, 4)
        feat_16 = self.up_16(x)
        feat_32 = self.up_32(feat_16)
        feat_64 = self.up_64(feat_32)
        feat_128 = self.up_128(feat_64)
        feat_256 = self.up_256(feat_128)
        return {16: feat_16, 32: feat_32, 64: feat_64, 128: feat_128, 256: feat_256}


class UNIFeatureProcessorHighRes(nn.Module):
    """Process a dense foundation-token grid into decoder conditioning maps."""

    def __init__(self, uni_dim=1024, base_channels=512, spatial_size=32, output_512=False):
        super().__init__()
        self.base_channels = base_channels
        self.spatial_size = spatial_size
        self.output_512 = output_512
        ch = base_channels
        self.proj = nn.Sequential(nn.Linear(uni_dim, ch), nn.LeakyReLU(0.2, inplace=True))
        self.proc_32 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down_16 = nn.Sequential(
            nn.Conv2d(ch, ch, 4, stride=2, padding=1), nn.InstanceNorm2d(ch), nn.LeakyReLU(0.2, inplace=True)
        )
        ch_64 = ch // 2
        self.up_64 = nn.Sequential(
            nn.ConvTranspose2d(ch, ch_64, 4, stride=2, padding=1),
            nn.InstanceNorm2d(ch_64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch_64, ch_64, 3, padding=1),
            nn.InstanceNorm2d(ch_64),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ch_128 = ch // 4
        self.up_128 = nn.Sequential(
            nn.ConvTranspose2d(ch_64, ch_128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(ch_128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch_128, ch_128, 3, padding=1),
            nn.InstanceNorm2d(ch_128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        ch_256 = ch // 8
        self.up_256 = nn.Sequential(
            nn.ConvTranspose2d(ch_128, ch_256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(ch_256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch_256, ch_256, 3, padding=1),
            nn.InstanceNorm2d(ch_256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        if output_512:
            ch_512 = ch // 16
            self.up_512 = nn.Sequential(
                nn.ConvTranspose2d(ch_256, ch_512, 4, stride=2, padding=1),
                nn.InstanceNorm2d(ch_512),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ch_512, ch_512, 3, padding=1),
                nn.InstanceNorm2d(ch_512),
                nn.LeakyReLU(0.2, inplace=True),
            )

    def forward(self, uni_features):
        B = uni_features.shape[0]
        S = self.spatial_size
        x = self.proj(uni_features)
        x = x.permute(0, 2, 1).reshape(B, self.base_channels, S, S)
        feat_32 = self.proc_32(x) + x
        feat_16 = self.down_16(feat_32)
        feat_64 = self.up_64(feat_32)
        feat_128 = self.up_128(feat_64)
        feat_256 = self.up_256(feat_128)
        out = {16: feat_16, 32: feat_32, 64: feat_64, 128: feat_128, 256: feat_256}
        if self.output_512:
            feat_512 = self.up_512(feat_256)
            out[512] = feat_512
        return out


class SPADEUNetGenerator(nn.Module):
    """H&E-to-RGB generator matching HistoChrome exported checkpoints."""

    def __init__(
        self,
        num_classes=5,
        class_dim=64,
        uni_dim=1024,
        input_skip=False,
        edge_encoder=False,
        edge_base_ch=32,
        uni_spatial_size=4,
        image_size=512,
        uni_spade_at_512=False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.class_dim = class_dim
        self.input_skip = input_skip
        self.edge_encoder_flag = edge_encoder
        self.uni_spatial_size = uni_spatial_size
        self.image_size = image_size
        self.uni_spade_at_512 = uni_spade_at_512
        self.class_embed = nn.Embedding(num_classes, class_dim)
        if uni_spatial_size >= 16:
            self.uni_processor = UNIFeatureProcessorHighRes(
                uni_dim=uni_dim,
                base_channels=512,
                spatial_size=uni_spatial_size,
                output_512=uni_spade_at_512 and image_size == 1024,
            )
        else:
            self.uni_processor = UNIFeatureProcessor(uni_dim=uni_dim, base_channels=512)
        self.edge_encoder_type = edge_encoder
        if edge_encoder == "v2":
            self.edge_encoder = MultiScaleEdgeEncoder(base_ch=edge_base_ch)
            edge_ch = {
                512: edge_base_ch,
                256: edge_base_ch,
                128: edge_base_ch * 2,
                64: edge_base_ch * 4,
                32: edge_base_ch * 4,
            }
        elif edge_encoder:
            self.edge_encoder = EdgeEncoder(base_ch=edge_base_ch)
            edge_ch = {
                512: 0,
                256: edge_base_ch,
                128: edge_base_ch * 2,
                64: edge_base_ch * 4,
                32: edge_base_ch * 4,
            }
        else:
            self.edge_encoder = None
            edge_ch = {512: 0, 256: 0, 128: 0, 64: 0, 32: 0}
        if image_size == 1024:
            self.enc0 = nn.Sequential(
                nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
            )
            enc1_in_ch = 32
        else:
            self.enc0 = None
            enc1_in_ch = 3
        self.enc1 = nn.Sequential(
            nn.Conv2d(enc1_in_ch, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc5 = nn.Sequential(
            nn.Conv2d(512, 512, 4, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.bottleneck = nn.Sequential(ResBlock(512), SelfAttention(512), ResBlock(512))
        self.dec5_conv = nn.Conv2d(512 + 512 + edge_ch[32], 512, 3, padding=1)
        self.dec5_spade = SPADEBlock(512, uni_channels=512, class_dim=class_dim)
        self.dec5_act = nn.LeakyReLU(0.2, inplace=True)
        self.dec4_conv = nn.Conv2d(512 + 256 + edge_ch[64], 256, 3, padding=1)
        self.dec4_spade = SPADEBlock(256, uni_channels=256, class_dim=class_dim)
        self.dec4_act = nn.LeakyReLU(0.2, inplace=True)
        self.dec3_conv = nn.Conv2d(256 + 128 + edge_ch[128], 128, 3, padding=1)
        self.dec3_spade = SPADEBlock(128, uni_channels=128, class_dim=class_dim)
        self.dec3_act = nn.LeakyReLU(0.2, inplace=True)
        self.dec2_conv = nn.Conv2d(128 + 64 + edge_ch[256], 64, 3, padding=1)
        self.dec2_spade = SPADEBlock(64, uni_channels=64, class_dim=class_dim)
        self.dec2_act = nn.LeakyReLU(0.2, inplace=True)
        if image_size == 1024:
            dec1_in_ch = 64 + 32 + edge_ch[512]
            if uni_spade_at_512:
                self.dec1_conv = nn.Conv2d(dec1_in_ch, 64, 3, padding=1)
                self.dec1_spade = SPADEBlock(64, uni_channels=32, class_dim=class_dim)
                self.dec1_act = nn.LeakyReLU(0.2, inplace=True)
            else:
                self.dec1_conv = nn.Sequential(
                    nn.Conv2d(dec1_in_ch, 64, 3, padding=1),
                    nn.InstanceNorm2d(64),
                    nn.LeakyReLU(0.2, inplace=True),
                )
                self.dec1_spade = None
                self.dec1_act = None
            output_in_ch = 64 + (3 if input_skip else 0)
            self.output = nn.Sequential(
                nn.Conv2d(output_in_ch, 64, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 3, 3, padding=1),
                nn.Tanh(),
            )
        else:
            self.dec1_conv = None
            output_in_ch = 64 + (3 if input_skip else 0) + edge_ch[512]
            self.output = nn.Sequential(
                nn.Conv2d(output_in_ch, 64, 3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 3, 3, padding=1),
                nn.Tanh(),
            )

    def forward(self, he_images, uni_features, labels):
        class_emb = self.class_embed(labels)
        uni_maps = self.uni_processor(uni_features)
        if self.edge_encoder_type:
            if self.image_size == 1024:
                he_512 = F.interpolate(he_images, size=512, mode="bilinear", align_corners=False)
                edge_maps = self.edge_encoder(he_512)
            else:
                edge_maps = self.edge_encoder(he_images)
        else:
            edge_maps = None
        if self.enc0 is not None:
            e0 = self.enc0(he_images)
            enc1_input = e0
        else:
            e0 = None
            enc1_input = he_images
        e1 = self.enc1(enc1_input)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        x = self.bottleneck(e5)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        skip5 = [x, e4] + ([edge_maps[32]] if edge_maps else [])
        x = torch.cat(skip5, dim=1)
        x = self.dec5_conv(x)
        x = self.dec5_spade(x, uni_maps[32], class_emb)
        x = self.dec5_act(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        skip4 = [x, e3] + ([edge_maps[64]] if edge_maps else [])
        x = torch.cat(skip4, dim=1)
        x = self.dec4_conv(x)
        x = self.dec4_spade(x, uni_maps[64], class_emb)
        x = self.dec4_act(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        skip3 = [x, e2] + ([edge_maps[128]] if edge_maps else [])
        x = torch.cat(skip3, dim=1)
        x = self.dec3_conv(x)
        x = self.dec3_spade(x, uni_maps[128], class_emb)
        x = self.dec3_act(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        skip2 = [x, e1] + ([edge_maps[256]] if edge_maps else [])
        x = torch.cat(skip2, dim=1)
        x = self.dec2_conv(x)
        x = self.dec2_spade(x, uni_maps[256], class_emb)
        x = self.dec2_act(x)
        if self.image_size == 1024:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            skip1 = [x, e0] + ([edge_maps[512]] if edge_maps else [])
            x = torch.cat(skip1, dim=1)
            x = self.dec1_conv(x)
            if self.dec1_spade is not None:
                x = self.dec1_spade(x, uni_maps[512], class_emb)
                x = self.dec1_act(x)
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            if self.input_skip:
                x = torch.cat([x, he_images], dim=1)
            x = self.output(x)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            skip1 = [x]
            if self.input_skip:
                skip1.append(he_images)
            if edge_maps and 512 in edge_maps:
                skip1.append(edge_maps[512])
            x = torch.cat(skip1, dim=1) if len(skip1) > 1 else x
            x = self.output(x)
        return x
