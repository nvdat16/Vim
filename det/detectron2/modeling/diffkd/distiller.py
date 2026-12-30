"""DiffKD distiller: frozen low-light enhancement teacher (Retinexformer) -> detector feature pyramid.

    I_low ──> Retinexformer (frozen) ──> I_enh ──> LCE (student's, no grad) ──> L_enh ─┐
      │             └─ hooked features F_t                                            ⊕ ──> cond
      └──> student LCE ──> L_low ─────────────────────────────────────────────────────┘
    student features F_s ── KD-Diffusion(F_s, F_t | cond) ──> loss_kd

Same method as RT-DETR-DiffKD (src/zoo/diffkd/distiller.py). Differences:
  - it is a submodule of the detector, so the detectron2 trainer, DDP and checkpoints work unchanged;
  - padded regions are excluded from the feature-matching loss.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn

from .diffkd import DiffKD
from .lce import FUSION_CHANNELS, fuse_light_conditions
from .retinexformer import RetinexFormer

__all__ = ["DiffKDDistiller"]

logger = logging.getLogger(__name__)


def load_teacher_weights(model, path):
    """Load BasicSR (``params`` / ``params_ema``), ``state_dict`` / ``model`` or raw state-dict checkpoints."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("params", "params_ema", "state_dict", "model"):
        if isinstance(ckpt.get(key), dict):
            ckpt = ckpt[key]
            break
    model.load_state_dict(ckpt, strict=True)


class DiffKDDistiller(nn.Module):
    """Owns the frozen teacher and the trainable KD-Diffusion modules (one per distilled layer).

    Args:
        teacher_checkpoint: Retinexformer weights, read at the first training step
            (evaluation and inference do not need the file).
        teacher_args: Retinexformer constructor arguments.
        student_channels: number of channels of the distilled pyramid features.
        layers: list of ``{teacher: <module name>, student: <pyramid level>, weight: <float>}``.
        teacher_input_size: the teacher input is resized to (S, S), S divisible by 4.
        loss_weight: global weight of the KD loss.
        lce_guidance: condition KD-Diffusion on LCE(I_low) ⊕ LCE(I_enh).
        lce_fusion_mode: ⊕ operator, see ``fuse_light_conditions``.
        darkness_weight: weight the feature MSE by Delta_L = clamp(L_enh - L_low, 0).
        inference_steps, num_train_timesteps: DiffKD hyper-parameters.
    """

    def __init__(
        self,
        *,
        teacher_checkpoint,
        teacher_args,
        student_channels,
        layers,
        teacher_input_size=320,
        loss_weight=1.0,
        lce_guidance=True,
        lce_fusion_mode="residual",
        darkness_weight=True,
        inference_steps=5,
        num_train_timesteps=1000,
    ):
        super().__init__()
        self.teacher_checkpoint = teacher_checkpoint
        self.teacher_input_size = teacher_input_size
        self.loss_weight = loss_weight
        self.lce_guidance = lce_guidance
        self.lce_fusion_mode = lce_fusion_mode
        self.darkness_weight = darkness_weight
        self.student_names = [layer["student"] for layer in layers]
        self.layer_weights = [float(layer["weight"]) for layer in layers]

        # The teacher is deliberately not registered as a submodule: it stays in eval mode and out of
        # the optimizer, DDP and the checkpoints.
        teacher = RetinexFormer(**teacher_args).eval().requires_grad_(False)
        self.__dict__["teacher"] = teacher
        self._teacher_loaded = False
        self._teacher_feats = {}
        for i, layer in enumerate(layers):
            teacher.get_submodule(layer["teacher"]).register_forward_hook(self._make_hook(i))

        # a dummy forward gives the channels of the hooked layers
        with torch.no_grad():
            teacher(torch.zeros(1, 3, 64, 64))
        teacher_channels = [self._teacher_feats[i].shape[1] for i in range(len(layers))]
        self._teacher_feats.clear()

        self.kd_modules = nn.ModuleList(
            DiffKD(
                student_channels=student_channels,
                teacher_channels=t_ch,
                use_ae=t_ch > student_channels,
                inference_steps=inference_steps,
                num_train_timesteps=num_train_timesteps,
                cond_channels=FUSION_CHANNELS[lce_fusion_mode] if lce_guidance else 0,
            )
            for t_ch in teacher_channels
        )

    def _make_hook(self, idx):
        def hook(module, inputs, output):
            self._teacher_feats[idx] = output.detach()

        return hook

    @torch.no_grad()
    def teacher_forward(self, images):
        """Returns the enhanced image and the list of hooked features."""
        if not self._teacher_loaded:
            load_teacher_weights(self.teacher, self.teacher_checkpoint)
            self.teacher.to(images.device)
            self._teacher_loaded = True
            logger.info(f"[DiffKD] loaded teacher from {self.teacher_checkpoint}")

        size = (self.teacher_input_size, self.teacher_input_size)
        x = F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)
        enhanced = self.teacher(x).clamp(0, 1)
        feats = [self._teacher_feats[i] for i in range(len(self.kd_modules))]
        self._teacher_feats.clear()
        return enhanced, feats

    def forward(self, images, student_feats, mask, illumination=None, illumination_fn=None):
        """Returns the scalar KD loss.

        images: (B, 3, H, W) RGB in [0, 1], padded with 0.
        student_feats: dict of pyramid features of the detector.
        mask: (B, 1, H, W), 1 on image pixels and 0 on padding.
        illumination: L_low of the student; None if the student has no LCE.
        illumination_fn: the student's LCE, applied to the enhanced image.
        """
        # fp32 outside AMP: the KD convs are not bounded and may overflow in fp16
        with torch.autocast(device_type=images.device.type, enabled=False):
            enhanced, teacher_feats = self.teacher_forward(images.float())

            cond, darkness = None, None
            if illumination is not None:
                with torch.no_grad():
                    l_enh = illumination_fn(enhanced).float()
                fused, delta = fuse_light_conditions(
                    illumination.detach().float(), l_enh, mode=self.lce_fusion_mode
                )
                cond = fused if self.lce_guidance else None
                darkness = delta if self.darkness_weight else None

            total = 0.0
            for kd, name, layer_weight, t in zip(
                self.kd_modules, self.student_names, self.layer_weights, teacher_feats
            ):
                s = student_feats[name].float()
                size = s.shape[-2:]
                t = F.interpolate(t, size=size, mode="bilinear", align_corners=False, antialias=True)

                weight = F.adaptive_avg_pool2d(mask, size)
                if darkness is not None:
                    weight = weight * F.adaptive_avg_pool2d(darkness, size)
                weight = weight / (weight.mean() + 1e-6)  # mean weight 1 keeps the KD loss scale

                _, _, kd_loss, ae_loss = kd(s, t, weight=weight, cond=cond)
                total = total + layer_weight * kd_loss
                if ae_loss is not None:
                    total = total + ae_loss

        return self.loss_weight * total
