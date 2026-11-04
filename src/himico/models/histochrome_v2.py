"""HistoChrome v2: CRC H&E to RGB multiplex IHC using UNIStainNet and frozen UNI2-h.

Inference follows HistoChrome's infer_crc_himico_wsi.py and the v1.0 exported EMA
generator at measty/himico_CRC_he2ihc/uni2-h. Sixteen sub-crops per H&E tile provide
a spatial UNI2-h token grid; these are distinct from INSIGHT's pooled UNI features.
Whole-slide tiling, blending and pyramidal TIFF output use stages.virtual_stain.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from ..registry import register_model
from ._histochrome_v2 import SPADEUNetGenerator
from .base import VirtualStainer

CONFIG_KEY = "histochrome-v2/config.json"
WEIGHTS_KEY = "histochrome-v2/model.safetensors"
UNI2_KEY = "uni2-h/pytorch_model.bin"
_GENERATOR_KEYS = ("num_classes", "class_dim", "uni_dim", "input_skip", "edge_encoder", "edge_base_ch",
                   "uni_spatial_size", "image_size", "uni_spade_at_512")


def _load_encoder(weights_dir):
    """Construct UNI2-h without Hub access, then restore the resolved local checkpoint."""
    import timm

    encoder = timm.create_model(
        "vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14,
        depth=24, num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2,
        num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True,
    )
    state = torch.load(weights.resolve(UNI2_KEY, weights_dir), map_location="cpu", weights_only=True)
    encoder.load_state_dict(state, strict=True)
    return encoder.requires_grad_(False).eval()


def _autocast_dtype(device: torch.device) -> torch.dtype | None:
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
    return None


class UNIStainNet(nn.Module):
    """RGB BCHW tiles in [0, 1] to generated RGB, matching the upstream WSI adapter."""

    def __init__(self, generator: nn.Module, encoder: nn.Module, *, tile: int = 512, spatial_size: int = 32,
                 label: int = 0, null_class: int = 1, guidance_scale: float = 1.0,
                 foundation_batch_size: int = 64, autocast_dtype: torch.dtype | None = None):
        super().__init__()
        if tile <= 0 or tile % 4 or spatial_size <= 0 or foundation_batch_size <= 0:
            raise ValueError("tile must be positive and divisible by 4; "
                             "spatial_size and foundation_batch_size must be positive")
        if not math.isfinite(guidance_scale) or guidance_scale < 1:
            raise ValueError("guidance_scale must be finite and at least 1")
        if not (0 <= label < generator.num_classes and 0 <= null_class < generator.num_classes):
            raise ValueError("label and null_class must be valid generator class indices")
        self.generator, self.encoder = generator, encoder
        self.tile, self.spatial_size = tile, spatial_size
        self.label, self.null_class, self.guidance_scale = label, null_class, guidance_scale
        self.foundation_batch_size, self.autocast_dtype = foundation_batch_size, autocast_dtype
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _extract_features(self, images: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = images.shape
        h, w = height // 4, width // 4
        crops = torch.stack([images[:, :, y * h:(y + 1) * h, x * w:(x + 1) * w]
                             for y in range(4) for x in range(4)], dim=1).reshape(batch * 16, 3, h, w)
        crops = F.interpolate(crops, size=(224, 224), mode="bicubic", align_corners=False)
        crops = (crops - self.mean) / self.std
        parts = []
        for chunk in crops.split(self.foundation_batch_size):
            tokens = self.encoder.forward_features(chunk)
            if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 3
                    or tokens.shape[1] < 256 or tokens.shape[2] != 1536):
                raise RuntimeError("UNI2-h must return at least 256 patch tokens with 1536 features each")
            parts.append(tokens[:, -256:, :])  # exclude CLS and eight register tokens
        patches = torch.cat(parts)
        grid = patches.reshape(batch, 4, 4, 16, 16, 1536).permute(0, 1, 3, 2, 4, 5)
        grid = grid.reshape(batch, 64, 64, 1536)
        if self.spatial_size != 64:
            channels = grid.permute(0, 3, 1, 2)
            if self.spatial_size < 64:
                channels = F.adaptive_avg_pool2d(channels, self.spatial_size)
            else:
                channels = F.interpolate(channels, size=(self.spatial_size,) * 2, mode="bilinear", align_corners=False)
            grid = channels.permute(0, 2, 3, 1)
        return grid.reshape(batch, self.spatial_size ** 2, 1536)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, self.tile, self.tile):
            raise ValueError(f"expected RGB tiles with shape [B, 3, {self.tile}, {self.tile}]")
        with torch.autocast(device_type=images.device.type, dtype=self.autocast_dtype,
                            enabled=self.autocast_dtype is not None):
            images = images.clamp(0, 1)
            features = self._extract_features(images)
            he = images.mul(2).sub(1)
            labels = torch.full((len(images),), self.label, dtype=torch.long, device=images.device)
            generated = self.generator(he, features, labels)
            if self.guidance_scale > 1:
                unconditioned = self.generator(he, features, torch.full_like(labels, self.null_class))
                generated = unconditioned + self.guidance_scale * (generated - unconditioned)
            return generated.add(1).div(2).clamp(0, 1).float()


@register_model("histochrome-v2")
class HistoChromeV2(VirtualStainer):
    description = "CRC virtual multiplex IHC from H&E (UNIStainNet with frozen UNI2-h features)"
    paper = "https://huggingface.co/measty/himico_CRC_he2ihc"
    access = "runs locally; UNI2-h access required"
    weights = (CONFIG_KEY, WEIGHTS_KEY, UNI2_KEY)
    tile, mpp, overlap, min_tissue = 512, 0.5, 96, 0.2
    tile_batch_size, foundation_batch_size = 4, 64

    def __init__(self, device: torch.device, weights_dir: str | None = None):
        super().__init__(device, weights_dir)
        from safetensors.torch import load_file

        config = json.loads(weights.resolve(CONFIG_KEY, weights_dir).read_text())
        if not isinstance(config, dict) or config.get("format") != "unistainnet" or config.get("format_version") != 1:
            raise ValueError("HistoChrome v2 requires a unistainnet format_version 1 export")
        hp, settings = config["hparams"], config["inference"]
        if hp.get("foundation_model") != "uni2-h" or hp.get("uni_dim") != 1536:
            raise ValueError("HistoChrome v2 requires the 1536-dimensional UNI2-h encoder")
        if hp.get("lora_rank", 0) or config.get("foundation_adapter") is not None:
            raise ValueError("HistoChrome v2 expects a frozen encoder without LoRA adapters")
        if hp["image_size"] not in (512, 1024) or hp["uni_spatial_size"] not in (4, 32):
            raise ValueError("unsupported HistoChrome v2 tile or spatial feature size")
        self.tile, self.mpp = int(hp["image_size"]), float(settings["read_mpp"])
        if not math.isfinite(self.mpp) or self.mpp <= 0:
            raise ValueError("HistoChrome v2 read_mpp must be finite and positive")
        generator = SPADEUNetGenerator(**{k: hp[k] for k in _GENERATOR_KEYS})
        state = load_file(str(weights.resolve(WEIGHTS_KEY, weights_dir)))
        if not state or any(not k.startswith("generator.") for k in state):
            raise ValueError("HistoChrome v2 export must contain only generator.* tensors")
        generator.load_state_dict({k[len("generator."):]: v for k, v in state.items()}, strict=True)
        self.net = UNIStainNet(
            generator, _load_encoder(weights_dir), tile=self.tile, spatial_size=int(hp["uni_spatial_size"]),
            label=int(settings["label"]), null_class=int(hp["null_class"]),
            guidance_scale=float(settings["guidance_scale"]), foundation_batch_size=self.foundation_batch_size,
            autocast_dtype=_autocast_dtype(device),
        ).to(device).requires_grad_(False).eval()

    @torch.inference_mode()
    def __call__(self, tiles: torch.Tensor) -> torch.Tensor:
        """NHWC uint8 tiles to BCHW float32 RGB in [0, 1], with bounded GPU batches."""
        if tiles.ndim != 4 or tuple(tiles.shape[1:]) != (self.tile, self.tile, 3) or tiles.dtype != torch.uint8:
            raise ValueError(f"expected uint8 RGB tiles with shape [B, {self.tile}, {self.tile}, 3]")
        if not len(tiles):
            return torch.empty((0, 3, self.tile, self.tile), dtype=torch.float32, device=self.device)
        outputs = []
        for chunk in tiles.split(self.tile_batch_size):
            images = chunk.to(self.device).permute(0, 3, 1, 2).float() / 255.0
            outputs.append(self.net(images))
        return torch.cat(outputs)
