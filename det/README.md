# VimDet

## Envs.

- Python 3.9.19

  - `conda create -n your_env_name python=3.9.19`

  ```
  # some packages
  pip3 install numpy==1.23.4
  pip3 install iopath==0.1.9
  pip3 install cloudpickle==2.2.1
  pip3 install omegaconf==2.3.0
  pip3 install Pillow==8.2.0
  pip3 install requests==2.28.1
  pip3 install sympy==1.12.1
  pip3 install pycocotools==2.0.6
  pip3 install Shapely==1.8.1

  # install d2
  cd det
  pip3 install -e .

  # link datasets
  mkdir datasets
  cd datasets
  ln -s /path/to/coco ./
  ```

- Meet some problems of env? Requirements for reference: det-requirements.txt


## Train Your VimDet

`bash scripts/ft_vim_tiny_vimdet.sh`

## Test Your VimDet

`bash scripts/eval_vim_tiny_vimdet.sh`

## Train VimDet on a Custom (YOLO-format) Dataset

Works with recent torch / CUDA (tested target: Kaggle, torch 2.11 + CUDA 13, T4).
A ready-to-run Kaggle notebook is in [`notebooks/kaggle_vimdet_yolo.ipynb`](../notebooks/kaggle_vimdet_yolo.ipynb).

```bash
# 1. build causal-conv1d, mamba and detectron2 (optional argument: GPU compute capability, default = this GPU)
bash det/scripts/install_env.sh 7.5

# 2. convert YOLO labels to COCO json
python det/tools/yolo2coco.py --data-root /path/to/yolo_dataset --out-dir /path/to/coco

# 3. train (settings are read from environment variables, see the config header)
cd det
wget https://huggingface.co/hustvl/Vim-tiny/resolve/main/vim_tiny_73p1.pth
DATA_DIR=/path/to/coco PRETRAINED=vim_tiny_73p1.pth EPOCHS=30 \
  python tools/lazyconfig_train_net.py --num-gpus 1 --resume \
  --config-file projects/ViTDet/configs/Custom/vimdet_t_custom.py train.output_dir=./output

# 4. draw predictions
DATA_DIR=/path/to/coco python tools/predict.py \
  --config-file projects/ViTDet/configs/Custom/vimdet_t_custom.py \
  --weights output/model_final.pth --input /path/to/images --output vis/
```

## Low-light Detection: VimDet + LCE + DiffKD

Port of RT-DETR-DiffKD with VimDet-Tiny as the student (code: `detectron2/modeling/diffkd/`).

```text
 I_low ─┬─> Vim + feature pyramid ─> FiLM(1 − L_low) ─> RPN + Cascade heads ─> boxes
        ├─> LCE ─> L_low ─────────────┘        ▲ loss_kd (on p3 / p4 / p5)
        │            └──────> ⊕ ──> KD-Diffusion(F_s, F_t | cond)
        │                     ▲                ▲ F_t (teacher features)
        └─> Retinexformer (frozen) ─> I_enh ─> LCE ─> L_enh (to ⊕)
```

Copy the Retinexformer checkpoint `LOL_v2_real.pth` to `det/pretrained/` (or set `TEACHER`), then train as above with the
DiffKD config:

```bash
DATA_DIR=/path/to/coco PRETRAINED=vim_tiny_73p1.pth TEACHER=pretrained/LOL_v2_real.pth EPOCHS=30 \
  python tools/lazyconfig_train_net.py --num-gpus 1 --resume \
  --config-file projects/ViTDet/configs/Custom/vimdet_t_custom_diffkd.py train.output_dir=./output_diffkd
```

- To start from a trained VimDet baseline, add `train.init_checkpoint=output/model_final.pth`.
- Evaluation and `tools/predict.py` work with the same config. They do not need the teacher.
- Two losses are added to the log: `loss_darkness` (LCE supervision) and `loss_kd`. If `loss_kd` dominates, lower
  `model.distiller.loss_weight` (default 1.0).
- Ablations: `model.use_lce=False` (KD only), `model.distiller=null` (LCE only),
  `model.distiller.lce_fusion_mode=residual|add|diff|concat|both`.

---


# Detectron2 Part 

Detectron2 is Facebook AI Research's next generation library
that provides state-of-the-art detection and segmentation algorithms.
It is the successor of
[Detectron](https://github.com/facebookresearch/Detectron/)
and [maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark/).
It supports a number of computer vision research projects and production applications in Facebook.

<div align="center">
  <img src="https://user-images.githubusercontent.com/1381301/66535560-d3422200-eace-11e9-9123-5535d469db19.png"/>
</div>
<br>

## Learn More about Detectron2

Explain Like I’m 5: Detectron2            |  Using Machine Learning with Detectron2
:-------------------------:|:-------------------------:
[![Explain Like I’m 5: Detectron2](https://img.youtube.com/vi/1oq1Ye7dFqc/0.jpg)](https://www.youtube.com/watch?v=1oq1Ye7dFqc)  |  [![Using Machine Learning with Detectron2](https://img.youtube.com/vi/eUSgtfK4ivk/0.jpg)](https://www.youtube.com/watch?v=eUSgtfK4ivk)

## What's New
* Includes new capabilities such as panoptic segmentation, Densepose, Cascade R-CNN, rotated bounding boxes, PointRend,
  DeepLab, ViTDet, MViTv2 etc.
* Used as a library to support building [research projects](projects/) on top of it.
* Models can be exported to TorchScript format or Caffe2 format for deployment.
* It [trains much faster](https://detectron2.readthedocs.io/notes/benchmarks.html).

See our [blog post](https://ai.facebook.com/blog/-detectron2-a-pytorch-based-modular-object-detection-library-/)
to see more demos and learn about detectron2.

## Installation

See [installation instructions](https://detectron2.readthedocs.io/tutorials/install.html).

## Getting Started

See [Getting Started with Detectron2](https://detectron2.readthedocs.io/tutorials/getting_started.html),
and the [Colab Notebook](https://colab.research.google.com/drive/16jcaJoc6bCFAQ96jDe2HwtXj7BMD_-m5)
to learn about basic usage.

Learn more at our [documentation](https://detectron2.readthedocs.org).
And see [projects/](projects/) for some projects that are built on top of detectron2.

## Model Zoo and Baselines

We provide a large set of baseline results and trained models available for download in the [Detectron2 Model Zoo](MODEL_ZOO.md).

## License

Detectron2 is released under the [Apache 2.0 license](LICENSE).

## Citing Detectron2

If you use Detectron2 in your research or wish to refer to the baseline results published in the [Model Zoo](MODEL_ZOO.md), please use the following BibTeX entry.

```BibTeX
@misc{wu2019detectron2,
  author =       {Yuxin Wu and Alexander Kirillov and Francisco Massa and
                  Wan-Yen Lo and Ross Girshick},
  title =        {Detectron2},
  howpublished = {\url{https://github.com/facebookresearch/detectron2}},
  year =         {2019}
}
```
