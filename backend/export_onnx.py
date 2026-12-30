"""
Export the E75 student network to a compact ONNX file for the API.

The training checkpoint is about 370 MB because it also stores the teacher and
the optimizer. The export keeps only the student weights, stored in half
precision and expanded to 32-bit when the model loads, for a file under 50 MB.

Usage (needs torch, torchvision and onnx):
    python -m backend.export_onnx checkpoints/EXP-MLUA-003_E75_BEST.pth
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from backend.inference_service import MODEL_PATH
from src.mlua.models.fpn import Net


class FusedOnly(torch.nn.Module):
    def __init__(self, net: Net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image)[0]


def store_weights_as_float16(model: onnx.ModelProto) -> None:
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < 1024:
            continue
        name = tensor.name
        half = numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), f"{name}__f16")
        tensor.CopyFrom(half)
        casts.append(helper.make_node("Cast", [half.name], [name], to=TensorProto.FLOAT))
    for node in reversed(casts):
        model.graph.node.insert(0, node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = Net(in_c=1, out_c=1, encoder_weights=None)
    net.load_state_dict(checkpoint["model_stu_state_dict"])

    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "model.onnx"
        torch.onnx.export(
            FusedOnly(net).eval(), (torch.zeros(1, 1, 384, 384),), str(raw), dynamo=False, opset_version=17,
            input_names=["image"], output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        )
        model = onnx.load(str(raw))
    store_weights_as_float16(model)
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
