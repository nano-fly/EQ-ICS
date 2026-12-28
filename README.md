<div align="center">

# EQ-ICS: Efficient and  High-Quality Training-Free In-Context Segmentation

</div>

⭕️**Training-free:** only a single pretrained DINOv3 model is needed to perform segmentation. <br>
⭕️**Generalizes broadly:**  experiments are conducted on nine datasets, covering semantic, part, and personalized segmentation across natural, medical, underwater, and aerial domains.   <br>
⭕️**Efficient and High-Quality:**  our EQ-ICS achieves an average mIoU score of 60.0%, outperforming the existing training-free approach INSID3 by 4.9% while operating at 2.94× inference speedup. 

<p align="center">
  <img src="assets/lvis_paco_part_efficiency.png" width="70%">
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
```

## 📦 Data

Please refer to [docs/data.md](docs/data.md) for dataset preparation instructions.

## 🚀 In-Context Segmentation

Evaluate EQ-ICS:

```bash
conda activate eqics
CUDA_VISIBLE_DEVICES=0 python inference_segmentation.py \
  --model-size large --image-size 1024 --dataset coco --fold 0  \
  --output-dir output --exp-name eqics-coco-fold0
```

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Argument&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Default | Meaning |
| --- | --- | --- |
| `--model-size` | `large` | DINOv3 backbone size |
| `--dataset` | `coco` | Dataset names are `coco`, `lvis`, `pascal_part`, `paco_part`,`isaid`, `isic`,`lung`, `suim`, and `permis`. |
| `--fold` | `0` | COCO, Pascal-Part, and PACO-Part have four folds; LVIS has ten and iSAID has three. Other dataset have one. |
| `--shots` | `1` | Number of reference images |
| `--image-size` | `1024` | Input resolution of both reference and target images |
| `--alpha` | `0.30` | Contrast weight; prototype weight is `1-alpha` |
| `--temperature` | `0.05` | Tanh temperature |
| `--threshold` | `0.70` | Initial foreground threshold |
| `--device` | `cuda` | CUDA device |
| `--num-workers` | `0` | Data-loader workers |
| `--output-dir` | `output` | Parent result directory |
| `--exp-name` | `eqics-coco` | Prefix of the timestamped result directory |


## Citation

If you find this work useful in your research, please cite:

```bibtex
@misc{Ma2026eqics,
  title     = {EQ-ICS: Efficient and  High-Quality Training-Free In-Context Segmentation},
  author    = {Chaofan Ma and Jiale Cao and Jin Xie and Aiping Yang and Yanwei Pang},
  journal   = {arXiv preprint arXiv:2612.40684},
  year      = {2026}
}
```

## Acknowledgements

We gratefully acknowledge the contributions of the following open-source projects:
- [INSID3](https://visinf.github.io/INSID3)
- [DINOv3](https://github.com/facebookresearch/dinov3)


