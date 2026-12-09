"""Reconocimiento local de palabras mediante MFCC y DTW."""

import wave
from pathlib import Path
import numpy as np

from src.communication.voice_commands import COMMANDS


RATE = 16000
FRAME = 400
HOP = 160
NFFT = 512
N_MELS = 26
N_MFCC = 13


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2:
            raise ValueError("Se requiere PCM de 16 bits")

        rate = f.getframerate()
        channels = f.getnchannels()

        x = np.frombuffer(
            f.readframes(f.getnframes()),
            dtype="<i2"
        ).astype(np.float32) / 32768.0

    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)

    if rate != RATE:
        size = max(1, round(len(x) * RATE / rate))
        x = np.interp(
            np.arange(size) * rate / RATE,
            np.arange(len(x)),
            x
        ).astype(np.float32)

    return x


def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


def mel_filters():
    points = mel_to_hz(np.linspace(
        hz_to_mel(80),
        hz_to_mel(7600),
        N_MELS + 2
    ))

    freqs = np.fft.rfftfreq(NFFT, 1 / RATE)
    filters = []

    for a, b, c in zip(
        points[:-2], points[1:-1], points[2:]
    ):
        triangle = np.maximum(
            0,
            np.minimum(
                (freqs - a) / (b - a),
                (c - freqs) / (c - b)
            )
        )

        filters.append(triangle)

    return np.asarray(filters)


FILTERS = mel_filters()

DCT = np.cos(
    np.pi / N_MELS
    * np.arange(1, N_MFCC + 1)[:, None]
    * (np.arange(N_MELS)[None, :] + 0.5)
)


def features(samples):
    x = np.asarray(samples, dtype=np.float32).reshape(-1)

    if len(x) < RATE * 0.15:
        raise ValueError("Audio demasiado corto")

    if not np.isfinite(x).all():
        raise ValueError("Audio invalido")

    x = x - np.mean(x)
    peak = float(np.max(np.abs(x)))

    if peak < 0.003:
        raise ValueError("Silencio")

    starts = np.arange(0, len(x) - FRAME + 1, HOP)

    frames = x[
        starts[:, None] + np.arange(FRAME)
    ]

    energy = np.sqrt(np.mean(frames ** 2, axis=1))

    active = np.flatnonzero(
        energy >= max(0.001, float(energy.max()) * 0.12)
    )

    if len(active) < 8:
        raise ValueError("Sin voz suficiente")

    first = max(0, int(active[0]) - 3)
    last = min(len(frames), int(active[-1]) + 4)

    x = x[
        first * HOP:
        (last - 1) * HOP + FRAME
    ]

    if len(x) > RATE * 3:
        raise ValueError("Audio demasiado largo")

    x = x / max(float(np.max(np.abs(x))), 1e-8)

    x = np.concatenate((
        x[:1],
        x[1:] - 0.97 * x[:-1]
    ))

    starts = np.arange(0, len(x) - FRAME + 1, HOP)

    frames = x[
        starts[:, None] + np.arange(FRAME)
    ] * np.hamming(FRAME)

    spectrum = np.abs(
        np.fft.rfft(frames, n=NFFT)
    ) ** 2 / NFFT

    mel = np.log(
        np.maximum(spectrum @ FILTERS.T, 1e-10)
    )

    mfcc = mel @ DCT.T

    mfcc -= mfcc.mean(axis=0, keepdims=True)

    scale = max(
        float(np.sqrt(np.mean(mfcc ** 2))),
        1e-6
    )

    return (mfcc / scale).astype(np.float32)


def dtw(a, b):
    n, m = len(a), len(b)

    if not n or not m:
        return float("inf")

    costs = np.sqrt(
        np.mean(
            (a[:, None, :] - b[None, :, :]) ** 2,
            axis=2
        )
    )

    previous = np.full(m + 1, np.inf)
    previous[0] = 0.0

    for i in range(n):
        current = np.full(m + 1, np.inf)

        for j in range(1, m + 1):
            current[j] = costs[i, j - 1] + min(
                previous[j],
                current[j - 1],
                previous[j - 1]
            )

        previous = current

    return float(previous[m] / (n + m))


class VoiceRecognizer:

    def __init__(
        self,
        directory,
        max_distance=0.55,
        min_margin=0.12
    ):
        self.references = {}
        self.max_distance = max_distance
        self.min_margin = min_margin

        directory = Path(directory)

        for word in COMMANDS:
            examples = []

            for path in sorted(
                (directory / word).glob("*.wav")
            ):
                examples.append(
                    features(read_wav(path))
                )

            if examples:
                self.references[word] = examples

    def recognize(self, samples, allowed):
        allowed = set(allowed)

        if not allowed:
            return None, {}

        try:
            candidate = features(samples)
        except ValueError:
            return None, {}

        scores = {}

        for word, references in self.references.items():
            distances = sorted(
                dtw(candidate, ref)
                for ref in references
            )

            scores[word] = float(np.mean(distances[:2]))

        if len(scores) < 2:
            return None, scores

        ranking = sorted(
            scores.items(),
            key=lambda item: item[1]
        )

        word, distance = ranking[0]
        second = ranking[1][1]

        margin = (
            (second - distance)
            / max(second, 1e-8)
        )

        if word not in allowed:
            return None, scores

        if distance > self.max_distance:
            return None, scores

        if margin < self.min_margin:
            return None, scores

        return word, scores
