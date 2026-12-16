<div align="center">

# EQ-ICS: Efficient and  High-Quality Training-Free In-Context Segmentation

</div>

**Training-free:** only a single pretrained DINOv3 model is needed to perform segmentation. <br>
**Generalizes broadly:**  experiments are conducted on nine datasets, covering semantic, part, and personalized segmentation across natural, medical, underwater, and aerial domains.   <br>
**Efficient and High-Quality:**  our EQ-ICS achieves an average mIoU score of 60.0%, outperforming the existing training-free approach INSID3 by 4.9% while operating at 2.94× inference speedup. 

<p align="center">
  <img src="assets/lvis_paco_part_efficiency.png">
</p>

## Introduction

- We propose EQ-ICS, a simple yet effective training-free framework for in-context segmentation. By fully exploiting the intrinsic features and attentions of DINOv3, EQ-ICS minimizes the reliance on computationally intensive or complex processing, achieving efficient and high-quality segmentation.
- We introduce RefDC and RefAP to effectively exploit reference image information. RefDC adaptively generates initial mask logits by foreground-background dual-branch contrast, while RefAP dynamically selects the most effective attention heads to refine mask logits.
- We develop TarFR to exploit intra-target similarities for foreground recovery based on their similarities to foreground and background.
- Our method achieves superior performance across nine datasets. For instance, our method achieves the best accuracy-efficiency trade-off on both LVIS-92<sup>i</sup>
 and PACO-Part. Compared to INSID3, our EQ-ICS achieves 3.8% better in terms of mIoU on LVIS-92<sup>i</sup> while being 2.94× faster on LVIS-92<sup>i</sup>.

For further details and visualization results, please check out our paper.

<p align="center">
  <img src="assets/ICS_method_editable.png">
</p>


## ⚙️ Environment Setup

EQ-ICS can be set up with **Conda** .

To get started, create a Conda environment and install the required dependencies. The experiments were run with PyTorch 2.6.0 (CUDA 12.4), which we provide as a reference configuration.

To set up the environment using Conda, run:

```bash
conda create --name eqics python=3.10.20 -y
conda activate eqics
pip install -r requirements.txt
```


## 🧱 DINOv3 Weights

EQ-ICS relies on a **frozen DINOv3 backbone**. <br>
First, clone the official DINOv3 repository from the EQ-ICS project root:

```bash
git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
```
Then, download the pretrained weights from the official repository: 👉 https://github.com/facebookresearch/dinov3


Create the ```pretrain``` directory:

```bash
mkdir -p pretrain
```

Place the weights of the backbone you want to use in the ```pretrain/``` folder:

```
pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

## 📦 Data

Please refer to [docs/data.md](docs/data.md) for dataset preparation instructions.

## 🚀 In-Context Segmentation

Evaluate EQ-ICS:

```bash
conda activate eqics
CUDA_VISIBLE_DEVICES=0 python inference_segmentation.py \
  --model-size large --image-size 1024 --dataset coco --fold 0 --shots 1 \
  --alpha 0.30 --temperature 0.05 --threshold 0.70 \
  --device cuda --num-workers 0 \
  --output-dir output --exp-name eqics-coco-fold0
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--model-size` | `large` | DINOv3 backbone size (`small`, `base`, or `large`) |
| `--dataset` | `coco` | One dataset from the list below |
| `--fold` | `0` | One dataset fold |
| `--shots` | `1` | Number of reference images |
| `--image-size` | `1024` | Square input size, a positive multiple of 16 |
| `--alpha` | `0.30` | Contrast weight; prototype weight is `1-alpha` |
| `--temperature` | `0.05` | Tanh temperature |
| `--threshold` | `0.70` | Initial foreground threshold |
| `--device` | `cuda` | CUDA device |
| `--num-workers` | `0` | Data-loader workers |
| `--output-dir` | `output` | Parent result directory |
| `--exp-name` | `eqics-coco` | Prefix of the timestamped result directory |

Dataset names are `coco`, `lvis`, `pascal_part`, `paco_part`, `isaid`, `isic`,
`lung`, `suim`, and `permis`. COCO, Pascal-Part, and PACO-Part have four folds;
LVIS has ten and iSAID has three. Use fold 0 for the single-fold datasets.
The entry retains seed 0.


## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{Ma2026eqics,
  title     = {EQ-ICS: Efficient and  High-Quality Training-Free In-Context Segmentation},
  author    = {Chaofan Ma, Jiale Cao, Jin Xie, Aiping Yang and Yanwei Pang},
  year      = {2026}
}
```

## Acknowledgements

We gratefully acknowledge the contributions of the following open-source projects:

- [DINOv3](https://github.com/facebookresearch/dinov3)
- [INSID3](https://visinf.github.io/INSID3)

