"""Build EQ-ICS with the configured DINOv3 backbone and settings."""

from pathlib import Path

import torch

from opts import DINO_MODELS
from .eqics import EQICS


def build_eqics_from_args(args):
    root = Path(__file__).resolve().parent.parent
    backbone, filename, _ = DINO_MODELS[args.model_size]
    weights = root / "pretrain" / filename
    if not weights.is_file():
        raise FileNotFoundError(f"DINOv3 {args.model_size} checkpoint not found: {weights}")
    encoder = torch.hub.load(
        str(root / "third_party" / "dinov3"),
        backbone, source="local", weights=str(weights),
    )
    return EQICS(encoder, device=args.device, image_size=args.image_size,
                  alpha=args.alpha, temperature=args.temperature,
                  threshold=args.threshold, svd_components=args.svd_comps)
