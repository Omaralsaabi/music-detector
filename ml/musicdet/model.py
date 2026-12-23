"""The detector network in PyTorch: FireRedVAD's DFSMN, loadable from (and exportable to) ONNX.

The architecture follows fireredvad/core/detect_model.py (Copyright 2026 Xiaohongshu, Apache-2.0),
rewritten here without the streaming caches and masks, which fine-tuning does not use. Module names
match the original, so the ONNX initializers map onto them one to one.

FireRedVAD AED: 80 inputs, 8 FSMN layers (hidden 256, projection 128, each reaching 20 frames back
(19 + the frame) and 20 ahead), one 128 -> 256 layer, then 3 sigmoid outputs (speech, singing, music).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    idim: int = 80
    R: int = 8        # FSMN layers
    M: int = 1        # DNN layers after them
    H: int = 256      # hidden size
    P: int = 128      # projection size
    N1: int = 20      # lookback order
    S1: int = 1       # lookback stride
    N2: int = 20      # lookahead order
    S2: int = 1       # lookahead stride
    odim: int = 3
    dropout: float = 0.1


class FSMN(nn.Module):
    def __init__(self, P, N1, S1, N2, S2):
        super().__init__()
        self.N1, self.S1, self.N2, self.S2 = N1, S1, N2, S2
        self.lookback_filter = nn.Conv1d(P, P, N1, padding=(N1 - 1) * S1, dilation=S1, groups=P, bias=False)
        self.lookahead_filter = nn.Conv1d(P, P, N2, padding=(N2 - 1) * S2, dilation=S2, groups=P, bias=False)

    def forward(self, x):  # [N, T, P]
        x = x.transpose(1, 2)
        lookback = self.lookback_filter(x)
        if self.N1 > 1:
            lookback = lookback[:, :, :-(self.N1 - 1) * self.S1]
        memory = x + lookback
        if self.N2 > 0 and x.size(2) > 1:
            lookahead = self.lookahead_filter(x)
            memory = memory + F.pad(lookahead[:, :, self.N2 * self.S2:], (0, self.S2))
        return memory.transpose(1, 2)


class DFSMNBlock(nn.Module):
    def __init__(self, H, P, N1, S1, N2, S2, dropout):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(P, H), nn.ReLU(), nn.Dropout(dropout))
        self.fc2 = nn.Linear(H, P, bias=False)
        self.fsmn = FSMN(P, N1, S1, N2, S2)

    def forward(self, x):
        return self.fsmn(self.fc2(self.fc1(x))) + x


class DFSMN(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(c.idim, c.H), nn.ReLU(), nn.Dropout(c.dropout))
        self.fc2 = nn.Sequential(nn.Linear(c.H, c.P), nn.ReLU(), nn.Dropout(c.dropout))
        self.fsmn1 = FSMN(c.P, c.N1, c.S1, c.N2, c.S2)
        self.fsmns = nn.ModuleList([DFSMNBlock(c.H, c.P, c.N1, c.S1, c.N2, c.S2, c.dropout) for _ in range(c.R - 1)])
        layers = [nn.Linear(c.P, c.H), nn.ReLU(), nn.Dropout(c.dropout)]
        for _ in range(c.M - 1):
            layers += [nn.Linear(c.H, c.H), nn.ReLU(), nn.Dropout(c.dropout)]
        self.dnns = nn.Sequential(*layers)

    def forward(self, x):
        memory = self.fsmn1(self.fc2(self.fc1(x)))
        for block in self.fsmns:
            memory = block(memory)
        return self.dnns(memory)


class DetectModel(nn.Module):
    """Normalised features [N, T, 80] -> logits [N, T, 3] (forward) or probabilities (probs)."""

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.dfsmn = DFSMN(config)
        self.out = nn.Linear(config.H, config.odim)

    def forward(self, feat):
        return self.out(self.dfsmn(feat))

    def probs(self, feat):
        return torch.sigmoid(self.forward(feat))

    @classmethod
    def from_onnx(cls, path: Path) -> "DetectModel":
        """FireRedVAD's ONNX export -> this module, weights only (no pickle involved)."""
        import onnx
        from onnx import numpy_helper

        graph = onnx.load(str(path)).graph
        tensors = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
        model = cls()
        state = model.state_dict()
        loaded = {}
        for name, value in tensors.items():
            if name.startswith("model.") and name[len("model."):] in state:
                loaded[name[len("model."):]] = torch.from_numpy(value.copy())
        # The Linear weights are anonymous MatMul initializers ([in, out]), in graph order.
        linears = ["dfsmn.fc1.0", "dfsmn.fc2.0"]
        for i in range(model.config.R - 1):
            linears += [f"dfsmn.fsmns.{i}.fc1.0", f"dfsmn.fsmns.{i}.fc2"]
        linears += [f"dfsmn.dnns.{3 * i}" for i in range(model.config.M)] + ["out"]
        matmuls = [n.input[1] for n in graph.node if n.op_type == "MatMul" and n.input[1] in tensors]
        if len(matmuls) != len(linears):
            raise ValueError(f"expected {len(linears)} MatMul weights, found {len(matmuls)}")
        for module, weight in zip(linears, matmuls):
            loaded[f"{module}.weight"] = torch.from_numpy(tensors[weight].T.copy())
        missing = set(state) - set(loaded)
        if missing:
            raise ValueError(f"ONNX file lacks {sorted(missing)}")
        model.load_state_dict(loaded, strict=True)
        return model.eval()

    def export_onnx(self, path: Path, opset: int = 18):
        """Same interface as FireRedVAD's: input `feat` [batch, time, 80], output `probs` [batch, time, 3]."""
        wrapper = _ProbsWrapper(self).eval()
        example = torch.zeros(1, 400, self.config.idim)
        torch.onnx.export(wrapper, (example,), str(path), input_names=["feat"], output_names=["probs"],
                          dynamic_axes={"feat": {0: "batch", 1: "time"}, "probs": {0: "batch", 1: "time"}},
                          opset_version=opset, dynamo=False)


class _ProbsWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, feat):
        return self.model.probs(feat)


def onnx_parity(model: DetectModel, onnx_path: Path, frames: int = 1000, seed: int = 0) -> float:
    """Max |torch - onnx| probability on random normalised features."""
    import onnxruntime as ort

    feat = np.random.default_rng(seed).normal(size=(1, frames, model.config.idim)).astype(np.float32)
    with torch.no_grad():
        expected = model.probs(torch.from_numpy(feat)).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"feat": feat})[0]
    return float(np.abs(expected - actual).max())
