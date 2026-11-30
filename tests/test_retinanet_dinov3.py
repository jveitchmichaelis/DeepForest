import os
from unittest.mock import patch

import pytest
import torch
from transformers import AutoModel

from deepforest import get_data, main
from deepforest.models import retinanet_dinov3


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_train_from_config(dinov3_encoder, tmp_path, freeze_backbone):
    csv_file = get_data("OSBS_029.csv")
    m = main.deepforest(
        config="dinov3",
        config_args={
            "model": {"name": dinov3_encoder},
            "train": {
                "csv_file": csv_file,
                "root_dir": os.path.dirname(csv_file),
                "fast_dev_run": True,
                "freeze_backbone": freeze_backbone,
            },
            "accelerator": "cpu",
            "devices": 1,
            "log_root": str(tmp_path),
        },
    )
    assert isinstance(m.model, retinanet_dinov3.RetinaNetDinov3Hub)

    encoder_weight = m.model.backbone.model.embeddings.patch_embeddings.weight
    pyramid_weight = m.model.backbone.fpn.p4[0].weight
    encoder_before = encoder_weight.detach().clone()
    pyramid_before = pyramid_weight.detach().clone()

    m.create_trainer()
    m.trainer.fit(m)

    assert torch.isfinite(m.trainer.callback_metrics["train_loss"])
    # Check pyramid weights changed, but backbone only does if unfrozen.
    assert not torch.equal(pyramid_before, pyramid_weight)
    assert torch.equal(encoder_before, encoder_weight) == freeze_backbone


@pytest.mark.parametrize("num_classes", [1, 2, 10])
def test_create_model(dinov3_encoder, config, num_classes):
    config.num_classes = num_classes
    config.label_dict = {f"{i}": i for i in range(num_classes)}
    retinanet_model = retinanet_dinov3.Model(config).create_model(
        pretrained=dinov3_encoder
    )
    retinanet_model.eval()
    x = [torch.rand(3, 300, 400), torch.rand(3, 500, 400)]
    predictions = retinanet_model(x)
    assert len(predictions) == 2


def test_from_encoder_needs_labels(dinov3_encoder):
    with pytest.raises(ValueError, match="Set num_classes and label_dict"):
        retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(dinov3_encoder)


def test_hub_roundtrip_zero_encoder_downloads_and_parity(dinov3_encoder, tmp_path):
    hub_dir = tmp_path / "hub_ckpt"
    model = retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(
        dinov3_encoder,
        num_classes=1,
        label_dict={"Tree": 0},
        freeze_backbone=True,
    )
    model.eval()
    model.save_pretrained(hub_dir)

    with patch.object(
        AutoModel,
        "from_pretrained",
        side_effect=AssertionError("from_pretrained should not download encoder"),
    ) as spy:
        reloaded = retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(hub_dir)
        assert spy.call_count == 0

    reloaded.eval()
    assert model.state_dict().keys() == reloaded.state_dict().keys()
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, reloaded.state_dict()[key]), f"Mismatch on {key}"

    x = [torch.rand(3, 400, 400)]
    with torch.no_grad():
        pred_before = model(x)[0]
        pred_after = reloaded(x)[0]
    assert torch.allclose(pred_before["boxes"], pred_after["boxes"])
    assert torch.allclose(pred_before["scores"], pred_after["scores"])


def test_multiclass_hub_adapt_and_preserve(dinov3_encoder, tmp_path):
    one_cls_dir = tmp_path / "one_cls"
    three_cls_dir = tmp_path / "three_cls"

    model = retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(
        dinov3_encoder, num_classes=1, label_dict={"Tree": 0}
    )
    model.save_pretrained(one_cls_dir)

    with pytest.warns(UserWarning, match="differs"):
        adapted = retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(
            one_cls_dir,
            num_classes=3,
            label_dict={"A": 0, "B": 1, "C": 2},
        )
    assert adapted.num_classes == 3
    assert adapted.label_dict == {"A": 0, "B": 1, "C": 2}
    adapted.save_pretrained(three_cls_dir)

    reloaded = retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(three_cls_dir)
    assert reloaded.num_classes == 3
    assert reloaded.label_dict == {"A": 0, "B": 1, "C": 2}


def test_frozen_encoder_stays_eval_and_excluded_from_optimizer(dinov3_encoder, tmp_path):
    m = main.deepforest(
        config="dinov3",
        config_args={
            "model": {"name": dinov3_encoder},
            "train": {"freeze_backbone": True},
            "accelerator": "cpu",
            "devices": 1,
            "log_root": str(tmp_path),
        },
    )
    m.train()
    assert m.model.backbone.model.training is False
    assert m.model.backbone.fpn.training is True

    opt = m.configure_optimizers()
    opt_param_ids = {id(p) for group in opt.param_groups for p in group["params"]}
    assert all(id(p) not in opt_param_ids for p in m.model.backbone.model.parameters())
    assert all(id(p) in opt_param_ids for p in m.model.backbone.fpn.parameters())


def test_pyramid_exact_integer_strides(dinov3_encoder):
    model = retinanet_dinov3.RetinaNetDinov3Hub.from_pretrained(
        dinov3_encoder, num_classes=1, label_dict={"Tree": 0}
    )
    assert model.transform.size_divisible == 64

    images, _ = model.transform([torch.rand(3, 400, 400)])
    feats = model.backbone(images.tensors)
    strides = [images.tensors.shape[-1] / f.shape[-1] for f in feats.values()]
    assert strides == [8.0, 16.0, 32.0, 64.0]


def test_differential_backbone_lr_and_no_decay_1d(dinov3_encoder, tmp_path):
    m = main.deepforest(
        config="dinov3",
        config_args={
            "model": {"name": dinov3_encoder},
            "train": {
                "freeze_backbone": False,
                "lr": 1e-4,
                "backbone_lr": 1e-5,
                "optimizer": {"type": "AdamW", "weight_decay": 0.01},
            },
            "accelerator": "cpu",
            "devices": 1,
            "log_root": str(tmp_path),
        },
    )
    opt = m.configure_optimizers()
    bb_ids = {id(p) for p in m.model.backbone.model.parameters() if p.requires_grad}
    head_ids = {id(p) for p in m.model.backbone.fpn.parameters() if p.requires_grad}

    seen_bb = set()
    seen_head = set()
    for group in opt.param_groups:
        for p in group["params"]:
            if p.ndim < 2:
                assert group["weight_decay"] == 0.0
            else:
                assert group["weight_decay"] == 0.01
            if id(p) in bb_ids:
                assert group["lr"] == 1e-5
                seen_bb.add(id(p))
            elif id(p) in head_ids:
                assert group["lr"] == 1e-4
                seen_head.add(id(p))

    assert seen_bb == bb_ids
    assert seen_head == head_ids
