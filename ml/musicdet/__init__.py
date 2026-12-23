"""Musicless music detector: the reference front-end, inference, labelling and fine-tuning tools.

The model is FireRedVAD's audio event detector (AED, Apache-2.0): a DFSMN over 80-band Kaldi fbank
features at 100 frames per second, with three outputs per frame: speech, singing, music.
The same front-end is ported to Swift (Packages/MusiclessCore/Sources/MusiclessCore/KaldiFbank.swift)
and tested against fixtures from this code (tools/music_detector_fixture.py).
"""

SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 100
OUTPUTS = ("speech", "singing", "music")
MUSIC = 2
