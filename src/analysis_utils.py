from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
from scipy.signal import chirp, correlate

EPS = 1e-12


def coerce_stereo_2xN(signal: np.ndarray) -> np.ndarray:
    sig = np.asarray(signal)
    if sig.ndim == 1:
        return np.stack([sig, sig], axis=0)
    if sig.ndim == 2 and sig.shape[0] == 2:
        return sig
    if sig.ndim == 2 and sig.shape[1] == 2:
        return sig.T
    raise ValueError(f"Expected mono (N,), stereo (2,N) or (N,2); got shape {sig.shape}")


def add_stereo_signal(room, stereo_signal, fs, left_pos, right_pos):
    stereo = coerce_stereo_2xN(stereo_signal)
    room.add_source(position=left_pos, signal=stereo[0], delay=0.0)
    room.add_source(position=right_pos, signal=stereo[1], delay=0.0)


def generate_test_signal(
    signal_type: str = "sine_sweep_log",
    duration: float = 5.0,
    fs: int = 48000,
    f_start: float = 20.0,
    f_end: float = 20000.0,
    stereo: bool = True,
    normalize: bool = True,
    apply_fade: bool = True,
    fade_percent: float = 0.01,
    preview: bool = False,
):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)

    if signal_type == "sine":
        mono = np.sin(2 * np.pi * 440.0 * t)
    elif signal_type == "sine_sweep_log":
        mono = np.sin(
            2 * np.pi * f_start * duration / np.log(f_end / f_start)
            * (np.exp(t * np.log(f_end / f_start) / duration) - 1)
        )
    elif signal_type == "sine_sweep_linear":
        mono = chirp(t, f0=f_start, f1=f_end, t1=duration, method="linear")
    elif signal_type == "noise":
        mono = np.random.normal(0, 1, len(t))
    else:
        raise ValueError(f"Unsupported signal_type: {signal_type}")

    if apply_fade:
        fade_len = int(len(mono) * fade_percent)
        window = np.ones_like(mono)
        window[:fade_len] = np.linspace(0, 1, fade_len)
        window[-fade_len:] = np.linspace(1, 0, fade_len)
        mono *= window

    if normalize:
        peak = np.max(np.abs(mono))
        if peak > 0:
            mono = mono / peak

    signal = np.stack([mono, mono], axis=0) if stereo else mono

    if preview:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 2))
        if signal.ndim == 1:
            plt.plot(np.arange(len(signal)) / fs, signal)
        else:
            plt.plot(np.arange(signal.shape[1]) / fs, signal[0], label="L")
            plt.plot(np.arange(signal.shape[1]) / fs, signal[1], label="R")
            plt.legend()
        plt.title("Generated signal")
        plt.grid(True)
        plt.tight_layout()
        plt.show(block=False)

    return signal, fs


def save_signal_to_wav(filename, signal, fs=48000):
    from scipy.io.wavfile import write

    folder = os.path.dirname(filename)
    if folder:
        os.makedirs(folder, exist_ok=True)

    sig = np.asarray(signal, dtype=float)
    if sig.ndim == 2 and sig.shape[0] == 2:
        sig = sig.T
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = sig / peak
    sig_i16 = (sig * 32767).astype(np.int16)
    write(filename, fs, sig_i16)


def align_signals(
    ref: np.ndarray,
    est: np.ndarray,
    max_lag_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    ref = np.asarray(ref, dtype=float).flatten()
    est = np.asarray(est, dtype=float).flatten()

    n = min(len(ref), len(est))
    ref = ref[:n]
    est = est[:n]

    ref0 = ref - np.mean(ref)
    est0 = est - np.mean(est)

    corr = correlate(est0, ref0, mode="full", method="fft")
    lags = np.arange(-len(ref0) + 1, len(est0))

    if max_lag_samples is not None:
        keep = np.abs(lags) <= int(max_lag_samples)
        corr = corr[keep]
        lags = lags[keep]

    lag = int(lags[np.argmax(np.abs(corr))])

    if lag > 0:
        est_aligned = est[lag:]
        ref_aligned = ref[:len(est_aligned)]
    elif lag < 0:
        ref_aligned = ref[-lag:]
        est_aligned = est[:len(ref_aligned)]
    else:
        ref_aligned = ref
        est_aligned = est

    n = min(len(ref_aligned), len(est_aligned))
    return ref_aligned[:n], est_aligned[:n], lag


def fit_scalar_gain(ref: np.ndarray, est: np.ndarray) -> Tuple[np.ndarray, float]:
    denom = float(np.dot(est, est)) + EPS
    gain = float(np.dot(ref, est) / denom)
    return gain * est, gain


def crop_window(
    ref: np.ndarray,
    est: np.ndarray,
    fs: int,
    t_start: float = 0.25,
    t_end: Optional[float] = 4.75,
) -> Tuple[np.ndarray, np.ndarray]:
    i0 = max(0, int(round(t_start * fs)))
    i1 = min(len(ref), len(est)) if t_end is None else min(len(ref), len(est), int(round(t_end * fs)))
    if i1 <= i0:
        raise ValueError(f"Invalid analysis window: start={t_start}, end={t_end}")
    return ref[i0:i1], est[i0:i1]


def compute_metrics_optional(
    ref_signal: np.ndarray,
    est_signal: np.ndarray,
    fs: int,
    *,
    analysis_start_s: float = 0.25,
    analysis_end_s: Optional[float] = 4.75,
    fft_size: int = 32768,
    fmin_hz: float = 20.0,
    fmax_hz: float = 20000.0,
    max_lag_s: float = 0.02,
    enable_lag_alignment: bool = True,
    enable_gain_fit: bool = True,
    enable_crop_window: bool = True,
    remove_linear_phase: bool = True,
):
    ref = np.asarray(ref_signal, dtype=float).flatten()
    est = np.asarray(est_signal, dtype=float).flatten()
    n = min(len(ref), len(est))
    ref = ref[:n]
    est = est[:n]

    lag = 0
    if enable_lag_alignment:
        max_lag_samples = int(round(max_lag_s * fs)) if max_lag_s is not None else None
        ref, est, lag = align_signals(ref, est, max_lag_samples=max_lag_samples)

    gain = 1.0
    if enable_gain_fit:
        est, gain = fit_scalar_gain(ref, est)

    if enable_crop_window:
        ref, est = crop_window(ref, est, fs, t_start=analysis_start_s, t_end=analysis_end_s)

    error = ref - est
    mse = float(np.mean(error ** 2))
    snr = float(10.0 * np.log10(np.mean(ref ** 2) / (np.mean(error ** 2) + EPS)))
    corr = float(np.dot(ref, est) / ((np.linalg.norm(ref) * np.linalg.norm(est)) + EPS))

    window = np.hanning(len(ref))
    ref_fft = np.fft.rfft(ref * window, n=fft_size)
    est_fft = np.fft.rfft(est * window, n=fft_size)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / fs)
    valid = (freqs >= fmin_hz) & (freqs <= fmax_hz)

    freqs_valid = freqs[valid]
    ref_mag = np.maximum(np.abs(ref_fft), EPS)
    est_mag = np.maximum(np.abs(est_fft), EPS)
    mag_err_db = np.abs(20.0 * np.log10(est_mag) - 20.0 * np.log10(ref_mag))
    mag_err_db_valid = mag_err_db[valid]
    mean_mag_err_db = float(np.mean(mag_err_db_valid))

    phase_diff = np.unwrap(np.angle(est_fft[valid] * np.conj(ref_fft[valid])))
    if remove_linear_phase and len(phase_diff) >= 2:
        weights = np.sqrt(np.maximum(ref_mag[valid] * est_mag[valid], EPS))
        coeffs = np.polyfit(freqs_valid, phase_diff, deg=1, w=weights)
        phase_diff = phase_diff - np.polyval(coeffs, freqs_valid)

    phase_err = np.abs(np.angle(np.exp(1j * phase_diff)))
    mean_phase_err_rad = float(np.mean(phase_err))
    combined_score = float(mean_mag_err_db + mean_phase_err_rad - snr)

    return {
        "lag_samples": lag,
        "gain": gain,
        "mse": mse,
        "snr_db": snr,
        "correlation": corr,
        "freq_error_db": mean_mag_err_db,
        "phase_error_rad": mean_phase_err_rad,
        "combined_score": combined_score,
        "freqs_hz": freqs_valid.astype(np.float32),
        "mag_error_db_curve": mag_err_db_valid.astype(np.float32),
        "phase_error_rad_curve": phase_err.astype(np.float32),
    }
