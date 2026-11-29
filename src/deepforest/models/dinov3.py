from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoImageProcessor, AutoModel, PreTrainedConfig


class LayerNorm2d(nn.LayerNorm):
    """Channel-first LayerNorm for 2D feature maps [B, C, H, W]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class SimpleFeaturePyramid(nn.Module):
    """ViTDet simple feature pyramid built from 1/16-scale ViT patch features.

    Produces four normalized pyramid levels (P3-P6, 1/8 to 1/64 scale), with
    P6 strided down from P5.

    Args:
        in_channels: Channel dimension of the input ViT feature map.
        out_channels: Channel dimension of each output pyramid level.
    """

    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels

        self.p3 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1, bias=False),
            LayerNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_channels),
        )  # 1/8 scale
        self.p4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            LayerNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_channels),
        )  # 1/16 scale
        self.p5 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            LayerNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_channels),
        )  # 1/32 scale
        self.p6 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            LayerNorm2d(out_channels),
        )  # 1/64 scale

        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="linear"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> OrderedDict:
        """Compute the four-level feature pyramid from [B, C, H/16, W/16]."""
        p3 = self.p3(x)
        p4 = self.p4(x)
        p5 = self.p5(x)
        p6 = self.p6(p5)

        return OrderedDict(
            feat_0=p3,
            feat_1=p4,
            feat_2=p5,
            feat_3=p6,
        )


class Dinov3Model(nn.Module):
    """DINOv3 vision transformer backbone for torchvision detectors.

    The final layer patch tokens are turned into a four level feature
    pyramid (1/8 to 1/64 scale) following the ViTDet simple feature
    pyramid. The output matches the torchvision backbone interface for
    RetinaNet: an OrderedDict of feature maps and an ``out_channels``
    attribute.

    Args:
        repo_id: Hugging Face repository ID or local path of the DINOv3 model.
            Required when ``load_backbone_weights=True``.
        backbone_config: Transformer config dict or ``PreTrainedConfig`` used
            to build the encoder skeleton without network calls when
            ``load_backbone_weights=False``.
        load_backbone_weights: If True, load pretrained encoder weights from
            ``repo_id``. If False, initialize the encoder skeleton from
            ``backbone_config`` with zero network calls.
        image_mean: Per-channel normalization mean. Loaded from the Hub
            image processor when ``load_backbone_weights=True`` and omitted.
        image_std: Per-channel normalization std. Loaded from the Hub
            image processor when ``load_backbone_weights=True`` and omitted.
        out_channels: Number of channels in each pyramid level.
        freeze_backbone: If True, freeze encoder parameters and keep the
            encoder in eval mode during training and validation.
        **hf_kwargs: Extra kwargs forwarded to Hugging Face ``from_pretrained``
            calls (e.g., ``revision``, ``token``, ``cache_dir``,
            ``local_files_only``, ``force_download``).
    """

    def __init__(
        self,
        repo_id: str | None = None,
        *,
        backbone_config: dict | PreTrainedConfig | None = None,
        load_backbone_weights: bool = True,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        out_channels: int = 256,
        freeze_backbone: bool = False,
        **hf_kwargs,
    ):
        super().__init__()

        self.repo_id = repo_id
        self.out_channels = out_channels
        self.freeze_backbone = freeze_backbone

        if not load_backbone_weights:
            if backbone_config is None:
                raise ValueError(
                    "backbone_config must be provided when load_backbone_weights=False."
                )
            cfg = (
                backbone_config
                if isinstance(backbone_config, PreTrainedConfig)
                else AutoConfig.for_model(**backbone_config)
            )
            self.model = AutoModel.from_config(cfg)
        else:
            if repo_id is None:
                raise ValueError(
                    "repo_id must be provided when load_backbone_weights=True."
                )
            self.model = AutoModel.from_pretrained(repo_id, **hf_kwargs)
            if image_mean is None or image_std is None:
                processor = AutoImageProcessor.from_pretrained(repo_id, **hf_kwargs)
                if image_mean is None:
                    image_mean = list(processor.image_mean)
                if image_std is None:
                    image_std = list(processor.image_std)

        self.image_mean = list(image_mean) if image_mean is not None else None
        self.image_std = list(image_std) if image_std is not None else None

        # The mask token is only used in masked pretraining. Freeze to
        # avoid warnings about unused parameters during training.
        if getattr(self.model.embeddings, "mask_token", None) is not None:
            self.model.embeddings.mask_token.requires_grad_(False)

        if self.freeze_backbone:
            self.model.requires_grad_(False)
            self.model.eval()
        elif hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        hidden_size = self.model.config.hidden_size
        self.fpn = SimpleFeaturePyramid(hidden_size, out_channels)

    def train(self, mode: bool = True) -> "Dinov3Model":
        """Set training mode while keeping the encoder in eval mode when frozen."""
        super().train(mode)
        if self.freeze_backbone:
            self.model.eval()
        return self

    def _get_patch_size(self) -> tuple[int, int]:
        """Return (patch_height, patch_width) from the encoder config."""
        patch_size = self.model.config.patch_size
        if isinstance(patch_size, int):
            return patch_size, patch_size
        return int(patch_size[0]), int(patch_size[1])

    def _reshape_to_spatial(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Reshape the token sequence to a [B, C, H, W] feature map."""
        num_register_tokens = getattr(self.model.config, "num_register_tokens", 0)
        # Skip the CLS token and register tokens, keep only patch tokens
        patch_tokens = x[:, 1 + num_register_tokens :, :]
        patch_tokens = patch_tokens.contiguous().view(x.shape[0], h, w, -1)
        return patch_tokens.permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> OrderedDict:
        """Compute the feature pyramid.

        Args:
            x: Image batch [B, C, H, W], already normalized by RetinaNet.

        Returns:
            OrderedDict of four feature maps, highest resolution first.
        """
        patch_h, patch_w = self._get_patch_size()
        h_patches = x.shape[2] // patch_h
        w_patches = x.shape[3] // patch_w

        # Use the normalized output. hidden_states[-1] skips the final norm
        # layer, which leaves its parameters unused and breaks DDP training.
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and self.training and not self.freeze_backbone
        ):
            tokens = self.model(pixel_values=x).last_hidden_state
        base_features = self._reshape_to_spatial(tokens, h_patches, w_patches)

        return self.fpn(base_features)
