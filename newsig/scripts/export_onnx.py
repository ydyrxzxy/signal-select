"""导出双路神经模型为 ONNX（设计 §9 部署）。onnxruntime 缺失时只导出不校验。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS


def export(model_path: str, out_path: str, *, opset: int = 17) -> dict:
    import torch

    try:
        import onnx  # noqa: F401
    except ImportError as exc:  # torch 导出链依赖 onnx / onnxscript
        raise RuntimeError("ONNX 导出需要当前解释器安装 onnx（及 torch>=2.5 的 onnxscript）；"
                           "本 venv 未安装，导出跳过。") from exc

    from ..models import dualpath as dp

    model, meta = dp.load_dualpath(model_path)
    model.eval()

    class _Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, spec, lag):
            o = self.m(spec, lag)
            return o["logits"], o["embed_norm"], o["params"]

    wrap = _Wrap(model)
    spec = torch.zeros(1, 1, *model.spec_shape)
    lag = torch.zeros(1, 1, model.lag_bins)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(input_names=["spec", "lag"],
                  output_names=["logits", "embed", "params"], dynamic_axes={
                      "spec": {0: "batch"}, "lag": {0: "batch"},
                      "logits": {0: "batch"}, "embed": {0: "batch"}, "params": {0: "batch"}},
                  opset_version=opset)
    try:
        torch.onnx.export(wrap, (spec, lag), str(out), **kwargs)
    except (ImportError, ModuleNotFoundError):
        # torch>=2.5 的 dynamo 导出器依赖 onnxscript；回退到旧版 TorchScript 导出器
        torch.onnx.export(wrap, (spec, lag), str(out), dynamo=False, **kwargs)
    res = {"onnx": str(out), "classes": meta.get("classes"), "bytes": out.stat().st_size,
           "opset": opset}
    try:
        import onnxruntime as ort
    except Exception:  # noqa: BLE001
        res["onnxruntime"] = "missing（仅导出，未做一致性校验）"
        return res
    # 与 PyTorch 前向做数值一致性校验（随机输入）
    rng = np.random.default_rng(0)
    spec_np = rng.standard_normal((1, 1, *model.spec_shape)).astype(np.float32)
    lag_np = rng.standard_normal((1, 1, model.lag_bins)).astype(np.float32)
    with torch.no_grad():
        ref = wrap(torch.from_numpy(spec_np), torch.from_numpy(lag_np))
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"spec": spec_np, "lag": lag_np})
    diffs = [float(np.max(np.abs(r.numpy() - g))) for r, g in zip(ref, got)]
    res["onnxruntime"] = f"available {ort.__version__}"
    res["max_abs_diff"] = {"logits": diffs[0], "embed": diffs[1], "params": diffs[2]}
    res["parity_ok"] = bool(max(diffs) < 1e-4)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ARTIFACTS / "dualpath_v1.pt"))
    ap.add_argument("--out", default=str(ARTIFACTS / "dualpath_v1.onnx"))
    a = ap.parse_args()
    try:
        print(json.dumps(export(a.model, a.out), ensure_ascii=False, indent=1))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=1))
        raise SystemExit(2)
