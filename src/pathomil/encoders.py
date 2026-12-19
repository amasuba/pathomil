"""Frozen tile encoders. Each returns one embedding per 224 x 224 tile.

| name           | model                                   | dim  | access                         |
|----------------|-----------------------------------------|------|--------------------------------|
| dinov2_vitb14  | DINOv2 ViT-B/14 (natural images)        | 768  | open (timm)                    |
| dinov2_vitl14  | DINOv2 ViT-L/14 (natural images)        | 1024 | open (timm)                    |
| uni            | UNI ViT-L/16 (pathology, Mahmood Lab)   | 1024 | gated: accept terms on HF      |
| uni2_h         | UNI2-h ViT-H/14 (pathology, Mahmood Lab)| 1536 | gated: accept terms on HF      |
| imagenet_vitb16| supervised ImageNet ViT-B/16 (control)  | 768  | open (timm)                    |

Gated weights are fetched with the token in the HF_TOKEN environment variable. Nothing here logs in
to Hugging Face or changes a shared login or cache.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class EncoderSpec:
    name: str
    dim: int
    family: str  # "natural" or "pathology"
    gated: bool


SPECS = {
    "dinov2_vitb14": EncoderSpec("dinov2_vitb14", 768, "natural", False),
    "dinov2_vitl14": EncoderSpec("dinov2_vitl14", 1024, "natural", False),
    "imagenet_vitb16": EncoderSpec("imagenet_vitb16", 768, "natural", False),
    "uni": EncoderSpec("uni", 1024, "pathology", True),
    "uni2_h": EncoderSpec("uni2_h", 1536, "pathology", True),
}


class transform:
    """Square tile -> resized float tensor (3, size, size), normalised with the ImageNet statistics
    that all the listed encoders expect. Written without torchvision to keep the install small."""

    def __init__(self, size: int = 224):
        self.size = size
        self.mean = np.asarray(IMAGENET_MEAN, np.float32)[:, None, None]
        self.std = np.asarray(IMAGENET_STD, np.float32)[:, None, None]

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        x = np.asarray(img.convert("RGB"), np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy((x - self.mean) / self.std)


def build(name: str) -> torch.nn.Module:
    """Create the frozen encoder in eval mode; its forward returns (B, dim) embeddings."""
    import timm

    if name not in SPECS:
        raise KeyError(f"unknown encoder {name!r}; choose from {sorted(SPECS)}")
    if name == "dinov2_vitb14":
        m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    elif name == "dinov2_vitl14":
        m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    elif name == "imagenet_vitb16":
        m = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=True, num_classes=0)
    elif name == "uni":
        m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5,
                              dynamic_img_size=True, num_classes=0)
    elif name == "uni2_h":
        m = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24,
            num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
            no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
            reg_tokens=8, dynamic_img_size=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def check_access(names: list[str]) -> dict[str, str]:
    """Try to fetch each encoder's config from the hub; report 'ok' or the reason it failed."""
    import os

    from huggingface_hub import hf_hub_download

    repos = {"uni": "MahmoodLab/uni", "uni2_h": "MahmoodLab/UNI2-h",
             "dinov2_vitb14": "timm/vit_base_patch14_dinov2.lvd142m",
             "dinov2_vitl14": "timm/vit_large_patch14_dinov2.lvd142m",
             "imagenet_vitb16": "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k"}
    out = {}
    for n in names:
        try:
            hf_hub_download(repos[n], "config.json", token=os.environ.get("HF_TOKEN"))
            out[n] = "ok"
        except Exception as e:
            out[n] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
    return out
