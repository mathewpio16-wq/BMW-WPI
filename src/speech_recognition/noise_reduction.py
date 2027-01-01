"""Offline spectral gate for stationary noise in mono 16 kHz recordings."""
import numpy as np


def suppress_noise(audio):
    """Estimate the noise floor from quiet frames without removing any samples."""
    size, hop = 512, 128
    window = np.hanning(size)
    padded = np.pad(audio, (size // 2, size))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    spectrum = np.fft.rfft(frames * window)
    power = np.abs(spectrum) ** 2
    # Estimate per-bin noise from the quietest fifth of complete frames.
    inner = power[2:2 + max(0, 1 + (len(audio) - size) // hop)]
    if len(inner) < 5:
        return audio.copy()
    energy = inner.sum(axis=1)
    floor = inner[energy <= np.quantile(energy, 0.2)].mean(axis=0)
    # Smooth the power estimate across time and frequency to limit musical noise.
    smooth = np.pad(power, ((2, 2), (0, 0)), mode="edge")
    smooth = sum(smooth[i:i + len(power)] for i in range(5)) / 5
    gain = np.sqrt(np.clip(1 - 1.25 * floor / (smooth + 1e-15), 0.04, 1))
    edges = np.pad(gain, ((0, 0), (1, 1)), mode="edge")
    gain = (edges[:, :-2] + 2 * gain + edges[:, 2:]) / 4
    filtered = np.fft.irfft(spectrum * gain) * window
    output = np.zeros_like(padded, dtype=float)
    weights = np.zeros_like(output)
    for i, frame in enumerate(filtered):
        span = slice(i * hop, i * hop + size)
        output[span] += frame
        weights[span] += window ** 2
    keep = slice(size // 2, size // 2 + len(audio))
    return (output[keep] / weights[keep]).astype(np.float32)
