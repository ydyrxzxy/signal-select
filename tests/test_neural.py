"""神经组件测试（需 torch；缺失时跳过）。"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_dualpath_forward_and_losses():
    from newsig.models import dualpath as dp

    m = dp.DualPathNet(n_classes=3)
    spec = torch.randn(4, 1, *m.spec_shape)
    lag = torch.randn(4, 1, m.lag_bins)
    o = m(spec, lag)
    assert o["logits"].shape == (4, 3) and o["embed_norm"].shape == (4, m.emb_dim)
    labels = torch.tensor([0, 1, 2, 0])
    l1 = dp.symmetric_ce_loss(o["logits"], labels)
    l2 = dp.supcon_loss(o["embed_norm"], labels)
    l3 = dp.arcface_logits(o["embed_norm"], labels, m.arc_weight)
    assert torch.isfinite(l1) and torch.isfinite(l2) and l3.shape == (4, 3)


def test_detector_encode_decode():
    from newsig.models import detector as det

    boxes = [{"t0": 0.002, "t1": 0.01, "f0": 0.1, "f1": 0.4}]
    img = (boxes[0]["t1"] * 1.0, boxes[0]["f1"])
    # 手动构造 xyxy 像素框
    px = [np.array([[20.0, 10.0, 60.0, 50.0]], np.float32)]
    enc = det.encode_targets(px, img_size=96, stride=4)
    assert enc["hm"].shape == (24, 24) and enc["wh"].shape == (24, 24, 2)
    assert float(enc["mask"].sum()) == 1.0
    model = det.CenterNetLite()
    spec = torch.randn(1, 1, 96, 96)
    out = model(spec)
    assert out["hm"].shape == (1, 1, 24, 24)
    loss = det.det_loss(out, {k: torch.tensor(v)[None] for k, v in enc.items()})
    assert torch.isfinite(loss)
    dec = det.decode_boxes(out["hm"][0, 0].detach().numpy(),
                           out["wh"][0].permute(1, 2, 0).detach().numpy(),
                           out["off"][0].permute(1, 2, 0).detach().numpy(), stride=4, topk=5, thr=0.0)
    assert isinstance(dec, list)


def test_detector_rect_shape():
    from newsig.data import multisig
    from newsig.models import detector as det

    enc = det.encode_targets([np.array([[20.0, 10.0, 60.0, 90.0]], np.float32)],
                             img_size=(192, 96), stride=4)
    assert enc["hm"].shape == (48, 24) and enc["wh"].shape == (48, 24, 2)
    assert float(enc["mask"].sum()) == 1.0
    out = det.CenterNetLite()(torch.randn(1, 1, 192, 96))
    assert out["hm"].shape == (1, 1, 48, 24)
    dec = det.decode_boxes(out["hm"][0, 0].detach().numpy(),
                           out["wh"][0].permute(1, 2, 0).detach().numpy(),
                           out["off"][0].permute(1, 2, 0).detach().numpy(), stride=4, topk=5, thr=0.0)
    assert isinstance(dec, list)
    b = multisig.boxes_to_xyxy([{"t0": 0.0, "t1": 0.5, "f0": 0.0, "f1": 1.0}], (192, 96))
    assert np.allclose(b, [[0.0, 0.0, 48.0, 192.0]])


def test_multi_stream_import_and_events():
    from newsig import pipeline
    from newsig.detect import stream

    assert hasattr(pipeline, "analyze_multi") and hasattr(stream, "stream_detect")
