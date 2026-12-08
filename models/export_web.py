"""Export the trained models for the in-browser app (web/).

Usage (from the repo root):
    python -m models.export_web            # every slice in models/weights/ -> web/models/

No extra packages are needed: weights are written as raw little-endian float32 and
run by the small dependency-free JavaScript implementation in web/nn.js.

For each slice <S>-<E> this writes
  web/models/<S>-<E>.json   categories + the layer list (with offsets into the .bin)
  web/models/<S>-<E>.bin    all weights (MobileNet, and the GRU if gru_<S>-<E>.pt exists)

BatchNorm layers are folded into the preceding convolution (eval mode), which gives
the same outputs with fewer operations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from recognizer import WEIGHTS_DIR, SliceModel  # noqa: E402

OUT = ROOT / "web" / "models"


class Packer:
    """Collects float32 arrays into one buffer and records their offsets."""

    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.size = 0

    def add(self, arr) -> dict:
        a = np.ascontiguousarray(np.asarray(arr, dtype="<f4")).ravel()
        ref = {"offset": self.size, "length": int(a.size)}
        self.parts.append(a)
        self.size += a.size
        return ref

    def bytes(self) -> bytes:
        return np.concatenate(self.parts).tobytes()


def act_name(m: nn.Module | None) -> str | None:
    if m is None:
        return None
    return {nn.ReLU: "relu", nn.Hardswish: "hardswish"}[type(m)]


def fold_conv_bn(cna: nn.Sequential, pk: Packer) -> dict:
    """Conv2dNormActivation (conv, bn[, act]) -> one conv op with folded weights."""
    conv, bn = cna[0], cna[1]
    act = cna[2] if len(cna) > 2 else None
    w = conv.weight.detach().double()
    scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = w * scale[:, None, None, None]
    b = bn.bias.detach().double() - bn.running_mean.double() * scale
    return {
        "op": "conv",
        "cin": conv.in_channels, "cout": conv.out_channels,
        "k": conv.kernel_size[0], "stride": conv.stride[0], "pad": conv.padding[0],
        "groups": conv.groups, "act": act_name(act),
        "w": pk.add(w.numpy()), "b": pk.add(b.numpy()),
    }


def se_op(se: nn.Module, pk: Packer) -> dict:
    return {
        "op": "se",
        "c": se.fc1.in_channels, "squeeze": se.fc1.out_channels,
        "w1": pk.add(se.fc1.weight.detach()[:, :, 0, 0]), "b1": pk.add(se.fc1.bias.detach()),
        "w2": pk.add(se.fc2.weight.detach()[:, :, 0, 0]), "b2": pk.add(se.fc2.bias.detach()),
    }


def export_mobilenet(model: nn.Module, pk: Packer) -> list[dict]:
    from torchvision.ops.misc import Conv2dNormActivation, SqueezeExcitation

    ops = []
    for f in model.features:
        if isinstance(f, Conv2dNormActivation):
            ops.append(fold_conv_bn(f, pk))
            continue
        # InvertedResidual
        if f.use_res_connect:
            ops.append({"op": "save"})
        for part in f.block:
            if isinstance(part, SqueezeExcitation):
                ops.append(se_op(part, pk))
            else:
                ops.append(fold_conv_bn(part, pk))
        if f.use_res_connect:
            ops.append({"op": "add_saved"})
    ops.append({"op": "global_avg_pool"})
    l1, act, _drop, l2 = model.classifier
    ops.append({"op": "linear", "in": l1.in_features, "out": l1.out_features, "act": act_name(act),
                "w": pk.add(l1.weight.detach()), "b": pk.add(l1.bias.detach())})
    ops.append({"op": "linear", "in": l2.in_features, "out": l2.out_features, "act": None,
                "w": pk.add(l2.weight.detach()), "b": pk.add(l2.bias.detach())})
    return ops


def export_gru(gru: nn.Module, pk: Packer) -> dict:
    convs = [{"cin": c.in_channels, "cout": c.out_channels, "k": c.kernel_size[0], "pad": p,
              "w": pk.add(c.weight.detach()), "b": pk.add(c.bias.detach())}
             for c, p in zip(gru.convs, gru.pads)]
    g = gru.gru
    layers = []
    for l in range(g.num_layers):
        layers.append({
            "in": g.input_size if l == 0 else g.hidden_size,
            "w_ih": pk.add(getattr(g, f"weight_ih_l{l}").detach()),
            "w_hh": pk.add(getattr(g, f"weight_hh_l{l}").detach()),
            "b_ih": pk.add(getattr(g, f"bias_ih_l{l}").detach()),
            "b_hh": pk.add(getattr(g, f"bias_hh_l{l}").detach()),
        })
    return {
        "convs": convs, "hidden": g.hidden_size, "layers": layers,
        "fc": {"in": gru.fc.in_features, "out": gru.fc.out_features,
               "w": pk.add(gru.fc.weight.detach()), "b": pk.add(gru.fc.bias.detach())},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for path in sorted(WEIGHTS_DIR.glob("mobilenet_*.pt")):
        sl = SliceModel.load(path)
        pk = Packer()
        manifest = {
            "slice": sl.tag,
            "categories": sl.categories,
            "mobilenet": export_mobilenet(sl.mobilenet, pk),
            "gru": export_gru(sl.gru, pk) if sl.gru is not None else None,
        }
        data = pk.bytes()
        manifest["bin"] = f"{sl.tag}.bin"
        manifest["floats"] = pk.size
        (OUT / f"{sl.tag}.bin").write_bytes(data)
        (OUT / f"{sl.tag}.json").write_text(json.dumps(manifest, separators=(",", ":")))
        index.append({"slice": sl.tag, "categories": sl.categories, "gru": sl.gru is not None,
                      "bytes": len(data)})
        print(f"{sl.tag}: {len(sl.categories)} categories, gru={sl.gru is not None}, "
              f"{len(data) / 1e6:.1f} MB")
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
