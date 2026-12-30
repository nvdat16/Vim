"""R-CNN detector with a Light Condition Encoder (the "Object detection model" box of the diagram).

    image ─┬─> backbone ─> [p2 ... p5] ─> FiLM(D = 1 - L) ─> (p6) ─> RPN ─> ROI heads ─> detections
           └─> avg_pool(downsample) ─> LCE ─> L_low ──┘

In training mode two losses are added to the R-CNN losses:
    loss_darkness: L1(LCE(I_low), luminance(I_low))
    loss_kd:       KD-Diffusion(F_s, F_t | LCE(I_low) ⊕ LCE(I_enh)), see distiller.py
Inference only uses the detector, the LCE and the FiLM layers.
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..meta_arch.rcnn import GeneralizedRCNN
from .lce import LightConditionEncoder, LightModulation, darkness_loss

__all__ = ["LightDistillRCNN"]


class LightDistillRCNN(GeneralizedRCNN):
    def __init__(
        self,
        *,
        distiller=None,
        use_lce=True,
        lce_hidden_dim=32,
        modulation_dim=16,
        lce_downsample=4,
        modulate_features=("p2", "p3", "p4", "p5"),
        lce_loss_weight=1.0,
        **kwargs,
    ):
        """
        Args:
            distiller (DiffKDDistiller or None): training-only KD branch.
            use_lce: False removes the LCE and FiLM (plain detector + unconditional KD).
            lce_hidden_dim: LCE width.
            modulation_dim: FiLM hidden width.
            lce_downsample: the LCE runs on the image avg-pooled by this factor.
            modulate_features: pyramid levels modulated by FiLM.
            lce_loss_weight: weight of loss_darkness.
            kwargs: arguments of GeneralizedRCNN.
        """
        super().__init__(**kwargs)
        self.distiller = distiller
        self.use_lce = use_lce
        self.lce_downsample = lce_downsample
        self.lce_loss_weight = lce_loss_weight
        self._light_losses = {}
        if use_lce:
            self.lce = LightConditionEncoder(hidden_dim=lce_hidden_dim)
            shapes = self.backbone.output_shape()
            self.light_modulations = nn.ModuleDict(
                {name: LightModulation(shapes[name].channels, modulation_dim) for name in modulate_features}
            )

    def compute_illumination(self, images):
        """LCE on RGB images in [0, 1] (also used on the enhanced image by the distiller)."""
        return self.lce(F.avg_pool2d(images, self.lce_downsample))

    def _unnormalize(self, images):
        """Normalized ImageList -> RGB in [0, 1] with black padding, and the mask of image pixels."""
        x = images.tensor
        mask = x.new_zeros(x.shape[0], 1, *x.shape[-2:])
        for m, (h, w) in zip(mask, images.image_sizes):
            m[:, :h, :w] = 1
        rgb = (x * self.pixel_std + self.pixel_mean) / 255.0
        if self.input_format == "BGR":
            rgb = rgb.flip(1)
        return rgb.clamp(0, 1) * mask, mask

    def _modulate(self, features, illumination):
        features = dict(features)
        for name, film in self.light_modulations.items():
            features[name] = film(features[name], illumination)
        # the last levels (p6) are pooled from p5: recompute them from the modulated feature
        top_block = getattr(self.backbone, "top_block", None)
        if top_block is not None and top_block.in_feature in self.light_modulations:
            names = list(features)[-top_block.num_levels :]
            features.update(zip(names, top_block(features[top_block.in_feature])))
        return features

    def extract_features(self, images):
        features = super().extract_features(images)
        rgb, mask = self._unnormalize(images)

        illumination = None
        if self.use_lce:
            illumination = self.compute_illumination(rgb)
            features = self._modulate(features, illumination)

        if self.training:
            losses = {}
            if self.use_lce:
                losses["loss_darkness"] = self.lce_loss_weight * darkness_loss(illumination, rgb, mask)
            if self.distiller is not None:
                losses["loss_kd"] = self.distiller(
                    rgb,
                    features,
                    mask,
                    illumination,
                    self.compute_illumination if self.use_lce else None,
                )
            self._light_losses = losses
        return features

    def forward(self, batched_inputs):
        outputs = super().forward(batched_inputs)
        if self.training:
            outputs.update(self._light_losses)
            self._light_losses = {}
        return outputs
