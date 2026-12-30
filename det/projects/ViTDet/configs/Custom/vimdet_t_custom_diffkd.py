"""
VimDet-Tiny + Light Condition Encoder + DiffKD (Retinexformer teacher) for low-light detection.

Same dataset, resolution and schedule as vimdet_t_custom.py (same environment variables), plus:
    TEACHER      Retinexformer checkpoint (LOL-v2-real)   [default: pretrained/LOL_v2_real.pth]

Same KD settings as RT-DETR-DiffKD/.../rtdetrv2_r18vd_retinexformer.yml, with p3 / p4 / p5 in place of
S3 / S4 / S5 (stride 8 / 16 / 32). They can be overridden on the command line, e.g.
    model.distiller.loss_weight=0.5  model.distiller.lce_fusion_mode=concat  model.use_lce=False
"""
import os

from detectron2.config import LazyCall as L
from detectron2.modeling.diffkd import DiffKDDistiller, LightDistillRCNN

from .vimdet_t_custom import dataloader, lr_multiplier, model, optimizer, train

train.output_dir = "./output/vimdet_t_custom_diffkd"

# ---------------- student: VimDet + LCE + FiLM ----------------
model._target_ = LightDistillRCNN
model.use_lce = True
model.lce_hidden_dim = 32
model.modulation_dim = 16
model.lce_downsample = 4
model.modulate_features = ["p2", "p3", "p4", "p5"]  # every level used by the ROI heads
model.lce_loss_weight = 1.0

# ---------------- KD-Diffusion, training only ----------------
model.distiller = L(DiffKDDistiller)(
    teacher_checkpoint=os.environ.get("TEACHER", "pretrained/LOL_v2_real.pth"),
    # = Retinexformer/Options/RetinexFormer_LOL_v2_real.yml
    teacher_args=dict(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2]),
    teacher_input_size=320,
    student_channels="${..backbone.out_channels}",
    layers=[
        dict(teacher="body.0.denoiser.encoder_layers.0.0", student="p3", weight=1.0),  # 40 ch
        dict(teacher="body.0.denoiser.decoder_layers.0.2", student="p4", weight=1.25),  # 80 ch
        dict(teacher="body.0.denoiser.bottleneck", student="p5", weight=1.5),  # 160 ch
    ],
    loss_weight=1.0,
    lce_guidance="${..use_lce}",  # condition KD-Diffusion on LCE(I_low) ⊕ LCE(I_enh)
    lce_fusion_mode="residual",  # residual | add | diff | concat | both
    darkness_weight=True,
    inference_steps=5,
    num_train_timesteps=1000,
)
