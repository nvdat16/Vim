#!/usr/bin/env python
"""
Run a trained detector on images and save them with the predicted boxes drawn.

Usage:
    python tools/predict.py --config-file CONFIG --weights model_final.pth \
        --input img.jpg some/folder/ --output vis/ [--score 0.5] [--max-images 20]
"""
import argparse
import os
import random

import numpy as np
import torch

import detectron2.data.transforms as T
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import LazyConfig, instantiate
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.utils.visualizer import Visualizer

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(inputs, max_images):
    files = []
    for path in inputs:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                files += [os.path.join(root, n) for n in names if n.lower().endswith(IMG_EXTS)]
        else:
            files.append(path)
    random.seed(0)
    return random.sample(files, min(max_images, len(files)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", nargs="+", required=True, help="image files and/or folders")
    parser.add_argument("--output", required=True, help="folder for the drawn images")
    parser.add_argument("--score", type=float, default=0.5, help="minimum score to draw a box")
    parser.add_argument("--max-images", type=int, default=20)
    args = parser.parse_args()

    cfg = LazyConfig.load(args.config_file)
    cfg.model.backbone.net.pretrained = None  # all weights come from --weights
    model = instantiate(cfg.model).cuda().eval()
    DetectionCheckpointer(model).load(args.weights)

    # class names are stored in the metadata once the dataset is loaded
    dataset_name = cfg.dataloader.test.dataset.names
    DatasetCatalog.get(dataset_name)
    metadata = MetadataCatalog.get(dataset_name)
    augmentations = T.AugmentationList(instantiate(cfg.dataloader.test.mapper.augmentations))

    os.makedirs(args.output, exist_ok=True)
    for path in list_images(args.input, args.max_images):
        image = read_image(path, format=cfg.model.input_format)
        aug_input = T.AugInput(image)
        augmentations(aug_input)
        tensor = torch.as_tensor(np.ascontiguousarray(aug_input.image.transpose(2, 0, 1)).astype("float32"))

        with torch.no_grad():
            outputs = model([{"image": tensor, "height": image.shape[0], "width": image.shape[1]}])
        instances = outputs[0]["instances"].to("cpu")
        instances = instances[instances.scores >= args.score]

        rgb = image if cfg.model.input_format == "RGB" else image[:, :, ::-1]
        out_path = os.path.join(args.output, os.path.basename(path))
        Visualizer(rgb, metadata).draw_instance_predictions(instances).save(out_path)
        print(f"{os.path.basename(path)}: {len(instances)} boxes -> {out_path}")


if __name__ == "__main__":
    main()
