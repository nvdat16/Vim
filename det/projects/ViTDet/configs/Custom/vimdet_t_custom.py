"""
VimDet-Tiny (Cascade R-CNN, boxes only) on a custom COCO-format dataset.

Settings are read from environment variables:
    DATA_DIR     folder with train.json, val.json and optionally test.json
                 (e.g. made by tools/yolo2coco.py; image paths must be absolute)   [required]
    PRETRAINED   ImageNet Vim-Tiny checkpoint, e.g. vim_tiny_73p1.pth              [default: none]
    EPOCHS       number of epochs                                                  [default: 30]
    BATCH_SIZE   images per iteration over all GPUs                                [default: number of GPUs]
    IMAGE_SIZE   training / test resolution, multiple of 32                        [default: 1024]
    LR           base learning rate (AdamW)                                        [default: 1e-4]
    EVAL_EVERY   evaluate on val and save a checkpoint every N epochs              [default: 2]

Other fields can be overridden on the command line, e.g. train.output_dir=./output
Datasets are registered as custom_train, custom_val and custom_test.
"""
import json
import os

import torch
from fvcore.common.param_scheduler import MultiStepParamScheduler

import detectron2.data.transforms as T
from detectron2.config import LazyCall as L
from detectron2.data import DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.solver import WarmupParamScheduler

from ..COCO.cascade_mask_rcnn_vimdet_t_100ep_adj1 import dataloader, model, optimizer, train

assert "DATA_DIR" in os.environ, "Set DATA_DIR to the folder containing train.json / val.json"
DATA_DIR = os.environ["DATA_DIR"]
EPOCHS = int(os.environ.get("EPOCHS", 30))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", max(1, torch.cuda.device_count())))
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", 1024))
LR = float(os.environ.get("LR", 1e-4))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 2))

# ---------------- dataset ----------------
for split in ["train", "val", "test"]:
    json_file = os.path.join(DATA_DIR, f"{split}.json")
    if os.path.exists(json_file) and f"custom_{split}" not in DatasetCatalog.list():
        register_coco_instances(f"custom_{split}", {}, json_file, "")

with open(os.path.join(DATA_DIR, "train.json")) as f:
    train_json = json.load(f)
NUM_CLASSES = len(train_json["categories"])
NUM_TRAIN_IMAGES = len({a["image_id"] for a in train_json["annotations"]})  # images without boxes are skipped
del train_json

dataloader.train.dataset.names = "custom_train"
dataloader.test.dataset.names = "custom_val"
dataloader.train.total_batch_size = BATCH_SIZE
dataloader.train.num_workers = 2
dataloader.test.num_workers = 2

# ---------------- model: boxes only ----------------
model.roi_heads.num_classes = NUM_CLASSES
for key in ["mask_in_features", "mask_pooler", "mask_head"]:
    model.roi_heads.pop(key)
dataloader.train.mapper.use_instance_mask = False
dataloader.train.mapper.recompute_boxes = False

model.backbone.net.pretrained = os.environ.get("PRETRAINED") or None
train.init_checkpoint = ""

# ---------------- resolution ----------------
assert IMAGE_SIZE % 32 == 0, "IMAGE_SIZE must be a multiple of 32"
model.backbone.net.img_size = IMAGE_SIZE
model.backbone.square_pad = IMAGE_SIZE
dataloader.train.mapper.augmentations = [
    L(T.RandomFlip)(horizontal=True),
    L(T.ResizeScale)(min_scale=0.1, max_scale=2.0, target_height=IMAGE_SIZE, target_width=IMAGE_SIZE),
    L(T.FixedSizeCrop)(crop_size=(IMAGE_SIZE, IMAGE_SIZE), pad=False),
]
dataloader.test.mapper.augmentations = [
    L(T.ResizeShortestEdge)(short_edge_length=IMAGE_SIZE, max_size=IMAGE_SIZE),
]

# ---------------- schedule ----------------
ITERS_PER_EPOCH = max(1, NUM_TRAIN_IMAGES // BATCH_SIZE)
train.max_iter = ITERS_PER_EPOCH * EPOCHS
train.eval_period = ITERS_PER_EPOCH * EVAL_EVERY
train.checkpointer.period = ITERS_PER_EPOCH * EVAL_EVERY
train.checkpointer.max_to_keep = 3
train.output_dir = "./output/vimdet_t_custom"
optimizer.lr = LR

# lr x0.1 at 80% and x0.01 at 95% of training, linear warmup over the first 500 iterations
lr_multiplier = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[int(train.max_iter * 0.8), int(train.max_iter * 0.95)],
        num_updates=train.max_iter,
    ),
    warmup_length=min(500, train.max_iter // 10) / train.max_iter,
    warmup_factor=0.001,
)
