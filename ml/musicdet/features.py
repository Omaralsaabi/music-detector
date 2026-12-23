"""The detector's front-end: 16 kHz mono in, normalised 80-band Kaldi fbank out (100 frames per second).

- fbank: kaldi-native-fbank, 25 ms frames every 10 ms, snip_edges, dither 0, int16-scaled samples.
- CMVN: global mean and variance from FireRedVAD's cmvn.ark (a Kaldi binary double matrix).
"""
import struct
import subprocess
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np

from . import SAMPLE_RATE

MEL_BINS = 80


def fbank(samples: np.ndarray) -> np.ndarray:
    """Log mel energies, frames x 80. `samples`: 16 kHz mono, float in ±1 or int16."""
    if samples.dtype != np.int16:
        samples = samples.astype(np.float32) * 32768
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = MEL_BINS
    opts.mel_opts.debug_mel = False
    online = knf.OnlineFbank(opts)
    online.accept_waveform(SAMPLE_RATE, samples.astype(np.float32).tolist())
    if online.num_frames_ready == 0:
        return np.zeros((0, MEL_BINS), np.float32)
    return np.vstack([online.get_frame(i) for i in range(online.num_frames_ready)]).astype(np.float32)


def read_cmvn(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mean and 1 / standard deviation from a Kaldi binary CMVN stats matrix (2 x (dim + 1))."""
    raw = Path(path).read_bytes()
    if raw[:5] != b"\0BDM ":
        raise ValueError(f"{path} is not a Kaldi binary double matrix")
    rows, cols = struct.unpack("<i", raw[6:10])[0], struct.unpack("<i", raw[11:15])[0]
    stats = np.frombuffer(raw[15:15 + rows * cols * 8], dtype="<f8").reshape(rows, cols)
    dim = cols - 1
    mean = stats[0, :dim] / stats[0, dim]
    var = np.maximum(stats[1, :dim] / stats[0, dim] - mean * mean, 1e-20)
    return mean.astype(np.float32), (1 / np.sqrt(var)).astype(np.float32)


def load_audio(path: Path, start: float = 0, duration: float | None = None) -> np.ndarray:
    """Any audio or video file as 16 kHz mono float32 in ±1, through ffmpeg (channels averaged)."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start}"]
    if duration is not None:
        command += ["-t", f"{duration}"]
    command += ["-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    data = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(data, dtype="<f4").copy()
