"""Times both separation models on one full 512-frame window, ONNX Runtime CPU, one thread.

Usage: time_spleeter.py MODELS_DIR   (the folder holding <sha256>-vocals.onnx and -accompaniment.onnx)
"""
import sys, time
from pathlib import Path

import numpy as np
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 1
sessions = [ort.InferenceSession(str(m), options, providers=["CPUExecutionProvider"])
            for m in sorted(Path(sys.argv[1]).glob("*.onnx"))]
x = np.random.rand(2, 1, 512, 1024).astype(np.float32)
for s in sessions:
    s.run(None, {s.get_inputs()[0].name: x})
runs = 5
start = time.perf_counter()
for _ in range(runs):
    for s in sessions:
        s.run(None, {s.get_inputs()[0].name: x})
ms = (time.perf_counter() - start) / runs * 1000
audio = 512 * 1024 / 44100
print(f"both models, one 512-frame window ({audio:.2f} s), 1 thread: {ms:.0f} ms -> "
      f"{audio * 1000 / ms:.0f}x realtime (models only, no STFT)")
