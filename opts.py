"""Data, backbone and hyperparameter options for the EQ-ICS framework."""

import argparse


DINO_MODELS = {
    "small": ("dinov3_vits16", "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", 384),
    "base": ("dinov3_vitb16", "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", 768),
    "large": ("dinov3_vitl16", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", 1024),
}


DATASET_FOLDS = {
    "coco": tuple(range(4)), "lvis": tuple(range(10)),
    "pascal_part": tuple(range(4)), "paco_part": tuple(range(4)),
    "isaid": tuple(range(3)), "isic": (0,), "lung": (0,),
    "suim": (0,), "permis": (0,),
}


def get_args_parser():
    parser = argparse.ArgumentParser("EQ-ICS in-context segmentation")
    parser.add_argument("--model-size", choices=DINO_MODELS, default="large")
    parser.add_argument("--image-size", type=int, default=1024,
                        help="Square input size in pixels; a positive multiple of 16.")
    parser.add_argument("--alpha", type=float, default=0.30,
                        help="RefDC contrast weight in [0,1]; prototype weight is 1-alpha.")
    parser.add_argument("--temperature", type=float, default=0.05,
                    help="Positive tanh temperature T in RefDC.")
    parser.add_argument("--threshold", type=float, default=0.70,
                    help="Initial TarFR foreground threshold tau in [0,1].")
    parser.add_argument("--svd-comps", type=int, default=500,
                        help="Positional components; Small requires a value below 384.")
    # The original entry evaluates one dataset and one fold per process.
    parser.add_argument("--dataset", choices=DATASET_FOLDS, default="coco")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--shots", default=1, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--exp-name", default="eqics-coco")
    parser.set_defaults(seed=0)
    return parser

