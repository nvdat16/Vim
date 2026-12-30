"""DiffKD for low-light detection: R-CNN student + Light Condition Encoder, Retinexformer teacher.

Ported from RT-DETR-DiffKD (rtdetrv2_pytorch/src/zoo/diffkd).
"""

from .distiller import DiffKDDistiller
from .light_rcnn import LightDistillRCNN
