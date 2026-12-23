"""Synthetic training examples with exact labels: speech, music, noise and a cappella singing mixed at
random levels, with per-frame targets on the detector's 100 frames-per-second grid.

The music target is what the app needs: 1 where music is audible in the mix (its level within
`audible_db` of the mix and above `floor_dbfs`), at any level relative to speech, including the quiet
background music generic detectors miss. A cappella singing is a negative for music (the separator
keeps voices) and a positive for singing.
"""
from dataclasses import dataclass, field

import numpy as np

from . import SAMPLE_RATE
from .bank import Bank

HOP, WIN = 160, 400


@dataclass
class MixConfig:
    seconds: float = 8.0
    p_speech: float = 0.85
    p_music: float = 0.65
    p_noise: float = 0.5
    p_acappella: float = 0.12
    p_partial_music: float = 0.5   # music starts and/or stops inside the example
    p_duck: float = 0.3            # music level dips under speech, as editors do
    p_eq: float = 0.5
    music_db: tuple = (-42.0, 10.0)   # music RMS relative to speech RMS
    noise_db: tuple = (-40.0, -8.0)
    acappella_db: tuple = (-15.0, 5.0)
    level_dbfs: tuple = (-38.0, -14.0)  # final mix RMS
    audible_db: float = -35.0
    floor_dbfs: float = -62.0
    smooth_frames: int = 50        # music level smoothed over 0.5 s, so rests inside music stay music


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def frame_db(x: np.ndarray, frames: int, smooth: int = 1) -> np.ndarray:
    """Level in dBFS of each detector frame (400 samples every 160), optionally averaged over `smooth` frames."""
    power = np.square(x.astype(np.float64))
    cumulative = np.concatenate([[0.0], np.cumsum(power)])
    starts = np.arange(frames) * HOP
    energy = (cumulative[starts + WIN] - cumulative[starts]) / WIN
    if smooth > 1:
        energy = np.convolve(energy, np.ones(smooth) / smooth, mode="same")
    return 10 * np.log10(energy + 1e-12)


def envelope(n: int, rng: np.random.Generator, partial: bool) -> np.ndarray:
    """1 where a stem plays; with `partial`, it starts and/or stops inside the example, with short fades."""
    env = np.ones(n, np.float32)
    if not partial:
        return env
    a, b = sorted(rng.integers(0, n, size=2))
    kind = rng.integers(0, 3)
    if kind == 0:
        env[:a] = 0            # starts at a
    elif kind == 1:
        env[b:] = 0            # stops at b
    else:
        env[:a] = 0
        env[b:] = 0            # a..b
    fade = int(rng.uniform(0.02, 0.6) * SAMPLE_RATE)
    kernel = np.ones(max(1, fade)) / max(1, fade)
    return np.convolve(env, kernel, mode="same").astype(np.float32)


def random_eq(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A smooth random tilt and a band boost or cut, in the frequency domain."""
    spectrum = np.fft.rfft(x)
    f = np.linspace(0, 1, len(spectrum))
    tilt = rng.uniform(-9, 6) * (f - 0.3)
    center, width, gain = rng.uniform(0.02, 0.6), rng.uniform(0.02, 0.2), rng.uniform(-9, 9)
    band = gain * np.exp(-0.5 * ((f - center) / width) ** 2)
    return np.fft.irfft(spectrum * 10 ** ((tilt + band) / 20), n=len(x)).astype(np.float32)


@dataclass
class Mixer:
    speech: Bank | None
    music: Bank
    noise: Bank | None = None
    acappella: Bank | None = None
    config: MixConfig = field(default_factory=MixConfig)

    def sample(self, rng: np.random.Generator):
        """(audio [n] in ±1, targets {music, speech, singing, mask} [frames])."""
        c = self.config
        n = int(c.seconds * SAMPLE_RATE)
        frames = 1 + (n - WIN) // HOP
        stems = {}
        if self.speech is not None and rng.random() < c.p_speech:
            stems["speech"] = self.speech.crop(c.seconds, rng) * envelope(n, rng, rng.random() < 0.3)
        reference = rms(stems["speech"]) if "speech" in stems and rms(stems["speech"]) > 1e-4 else 0.05
        if rng.random() < c.p_music:
            music = self.music.crop(c.seconds, rng)
            music *= envelope(n, rng, rng.random() < c.p_partial_music)
            if "speech" in stems and rng.random() < c.p_duck:
                speaking = np.convolve(np.abs(stems["speech"]), np.ones(4000) / 4000, mode="same")
                music *= 1 - rng.uniform(0.5, 0.9) * (speaking > 0.3 * speaking.max())
            stems["music"] = music * (reference * 10 ** (rng.uniform(*c.music_db) / 20) / max(rms(music), 1e-6))
        if self.acappella is not None and rng.random() < c.p_acappella:
            voice = self.acappella.crop(c.seconds, rng) * envelope(n, rng, rng.random() < 0.5)
            stems["singing"] = voice * (reference * 10 ** (rng.uniform(*c.acappella_db) / 20) / max(rms(voice), 1e-6))
        if self.noise is not None and rng.random() < c.p_noise:
            noise = self.noise.crop(c.seconds, rng)
            stems["noise"] = noise * (reference * 10 ** (rng.uniform(*c.noise_db) / 20) / max(rms(noise), 1e-6))
        if not stems:
            stems["noise"] = rng.normal(0, 1e-4, n).astype(np.float32)

        mix = np.sum(list(stems.values()), axis=0).astype(np.float32)
        if rng.random() < c.p_eq:
            # The same EQ on every stem, so the targets still describe the mix.
            seed = rng.integers(1 << 31)
            stems = {k: random_eq(v, np.random.default_rng(seed)) for k, v in stems.items()}
            mix = np.sum(list(stems.values()), axis=0).astype(np.float32)
        gain = 10 ** (rng.uniform(*c.level_dbfs) / 20) / max(rms(mix), 1e-6)
        peak = np.abs(mix).max() * gain
        if peak > 0.99:
            gain *= 0.99 / peak
        mix *= gain
        stems = {k: v * gain for k, v in stems.items()}

        mix_db = frame_db(mix, frames, c.smooth_frames)
        def audible(name, smooth):
            if name not in stems:
                return np.zeros(frames, np.float32)
            level = frame_db(stems[name], frames, smooth)
            return (level > np.maximum(c.floor_dbfs, mix_db + c.audible_db)).astype(np.float32)
        targets = {
            "music": audible("music", c.smooth_frames),
            "speech": audible("speech", 5),
            "singing": audible("singing", 20),
            "mask": np.ones(frames, np.float32),
        }
        return mix, targets
