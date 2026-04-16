from __future__ import annotations

import numpy as np
import pyroomacoustics as pra
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import art3d
from scipy.signal import stft, istft
from scipy.fft import fft, ifft


class VirtualMicSimulation:
    """
    Cluster plane sweep simulation class.
    No stochastic geometry code.
    """
    def __init__(self, dataset_checkpoint_path, room_dims=(12, 10, 4.0)):
        self.dataset_checkpoint_path = dataset_checkpoint_path
        self.room_dims = list(room_dims)
        self.fs = 48000

    def generate_array_geometry(self, center, geometry_type='tetrahedral', radius=0.25, num_mics=4, seed=None):
        center = np.asarray(center, dtype=float).reshape(3,)

        if geometry_type == 'tetrahedral':
            scale = radius / np.sqrt(3.0)
            positions = scale * np.array([
                [1,  1,  1],
                [-1, -1,  1],
                [-1,  1, -1],
                [1, -1, -1]
            ], dtype=float).T
        elif geometry_type == 'spherical_uniform':
            n = int(num_mics)
            indices = np.arange(0, n, dtype=float) + 0.5
            phi = np.arccos(1.0 - 2.0 * indices / n)
            theta = np.pi * (1.0 + 5.0**0.5) * indices
            x = radius * np.sin(phi) * np.cos(theta)
            y = radius * np.sin(phi) * np.sin(theta)
            z = radius * np.cos(phi)
            positions = np.vstack((x, y, z))
        else:
            raise ValueError(f"Unsupported geometry type: {geometry_type}")

        return positions + center.reshape(3, 1)

    def create_simulation_room(self, room_dims, fs, absorption=0.3, max_order=5, use_reflections=True):
        if not use_reflections:
            max_order = 0
        room = pra.ShoeBox(
            p=room_dims,
            fs=fs,
            materials=pra.Material(absorption),
            max_order=max_order,
        )
        return room

    def compute_virtual_microphone_delay_sum_time_beamformer(self, room, virtual_position, array_positions, window_type="hamming"):
        def fractional_delay(signal, delay, filter_length=101):
            n = np.arange(-filter_length // 2, filter_length // 2 + 1)
            h = np.sinc(n - delay)
            if window_type == "hamming":
                h *= np.hamming(len(h))
            elif window_type == "blackman":
                h *= np.blackman(len(h))
            else:
                raise ValueError(f"Unsupported window type: {window_type}")
            h /= np.sum(h)
            return np.convolve(signal, h, mode='same')

        speed_of_sound = 343.0
        fs = room.fs
        n_mics = array_positions.shape[1]
        mic_signals = room.mic_array.signals[:n_mics]

        delays = []
        for mic_pos in array_positions.T:
            d = np.linalg.norm(mic_pos - virtual_position)
            delay_samples = (d / speed_of_sound) * fs
            delays.append(delay_samples)

        max_delay = max(delays)
        aligned_signals = []
        for i in range(n_mics):
            fractional_shift = max_delay - delays[i]
            delayed = fractional_delay(mic_signals[i], fractional_shift)
            aligned_signals.append(delayed)

        virtual_signal = np.mean(aligned_signals, axis=0)

        ref_rms = np.sqrt(np.mean(mic_signals[0] ** 2))
        vm_rms = np.sqrt(np.mean(virtual_signal ** 2))
        if vm_rms > 0:
            virtual_signal *= ref_rms / vm_rms

        return virtual_signal

    def compute_virtual_microphone_delay_sum_freq_beamformer(self, room, virtual_position, array_positions):
        speed_of_sound = 343.0
        fs = room.fs
        n_mics = array_positions.shape[1]
        signals = room.mic_array.signals[:n_mics]
        signal_len = signals.shape[1]

        n_fft = 2**int(np.ceil(np.log2(signal_len)))
        freqs = np.fft.rfftfreq(n_fft, d=1/fs)
        omega = 2 * np.pi * freqs

        X = np.array([fft(sig, n=n_fft)[:len(freqs)] for sig in signals])

        steering = np.zeros((n_mics, len(freqs)), dtype=complex)
        for i, mic_pos in enumerate(array_positions.T):
            d = np.linalg.norm(mic_pos - virtual_position)
            tau = d / speed_of_sound
            steering[i, :] = np.exp(-1j * omega * tau)

        Y = np.sum(X * steering.conj(), axis=0) / n_mics
        virtual_full = ifft(Y, n=n_fft).real
        virtual_signal = virtual_full[:signal_len]

        ref_rms = np.sqrt(np.mean(room.mic_array.signals[0]**2))
        vm_rms = np.sqrt(np.mean(virtual_signal**2))
        if vm_rms > 0:
            virtual_signal *= ref_rms / vm_rms

        return virtual_signal

    def compute_virtual_microphone_mvdr_beamformer(self, room, virtual_position, array_positions, n_fft=1024, diagonal_loading=1e-6):
        c = 343.0
        fs = room.fs
        n_mics = array_positions.shape[1]
        mic_signals = room.mic_array.signals[:n_mics]

        window = pra.hamming(n_fft)
        X = []
        for sig in mic_signals:
            _, _, Zxx = stft(sig, fs=fs, nperseg=n_fft, noverlap=n_fft // 2, window=window)
            X.append(Zxx)
        X = np.stack(X)

        n_bins, n_frames = X.shape[1], X.shape[2]
        freqs = np.fft.rfftfreq(n_fft, d=1/fs)
        omega = 2 * np.pi * freqs

        steering = np.zeros((n_mics, n_bins), dtype=complex)
        for i, pos in enumerate(array_positions.T):
            delay = np.linalg.norm(pos - virtual_position) / c
            steering[i, :] = np.exp(-1j * omega * delay)

        Y = np.zeros((n_bins, n_frames), dtype=complex)

        for f in range(n_bins):
            d = steering[:, f].reshape(-1, 1)
            for t in range(n_frames):
                x_f = X[:, f, t].reshape(-1, 1)
                R = x_f @ x_f.conj().T + diagonal_loading * np.eye(n_mics)
                w = np.linalg.solve(R, d)
                norm = np.conj(d.T) @ w
                w /= norm + 1e-10
                Y[f, t] = np.conj(w.T) @ x_f

        _, y_time = istft(Y, fs=fs, nperseg=n_fft, noverlap=n_fft // 2, window=window)

        ref_rms = np.sqrt(np.mean(room.mic_array.signals[0] ** 2))
        y_rms = np.sqrt(np.mean(y_time ** 2))
        if y_rms > 0:
            y_time *= ref_rms / y_rms

        return y_time

    def compute_virtual_microphone(self, room, method, virtual_position, array_positions, **kwargs):
        if method == "delay_sum_time":
            return self.compute_virtual_microphone_delay_sum_time_beamformer(
                room, virtual_position, array_positions, window_type=kwargs.get("window_type", "hamming")
            )
        if method == "delay_sum_freq":
            return self.compute_virtual_microphone_delay_sum_freq_beamformer(room, virtual_position, array_positions)
        if method == "mvdr":
            return self.compute_virtual_microphone_mvdr_beamformer(room, virtual_position, array_positions)
        raise ValueError(f"Unsupported beamforming method: {method}")

    def get_room_style_positions(self, room_dims):
        L, W, H = room_dims
        height_ref = 1.5
        height_array = H - 0.75

        y_left = W / 4
        y_right = 3 * W / 4
        y_center = W / 2

        spacing = y_right - y_left
        triangle_height = (np.sqrt(3) / 2) * spacing
        x_src = L * 0.9
        x_ref = x_src - triangle_height

        ref_position = [x_ref, y_center, height_ref]
        mic_array_centre = [x_ref, y_center, height_array]

        left_src = [x_src, min(y_left, y_right), height_ref]
        right_src = [x_src, max(y_left, y_right), height_ref]

        return {
            'source_positions': [left_src, right_src],
            'ref_mic_pos': ref_position,
            'mic_array_centre': mic_array_centre,
        }

    def get_room_evaluation_positions(self, center_pos, radius=1.0):
        cx, cy, cz = center_pos
        offsets = [
            (0.0, 0.0),
            (radius, 0.0),
            (-radius, 0.0),
            (0.0, radius),
            (0.0, -radius),
        ]
        return [[cx + dx, cy + dy, cz] for dx, dy in offsets]

    def plot_room_configuration(self, room_positions, eval_positions=None, mic_positions=None, room_dims=None, title="Room Configuration"):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        mac = room_positions['mic_array_centre']
        ax.scatter(*mac, color='orange', marker='o', s=40, label='Nominal Centre')

        if mic_positions is not None:
            ax.scatter(mic_positions[0], mic_positions[1], mic_positions[2],
                       color='blue', marker='.', s=30, label='Array Mics')

        if mic_positions is not None and eval_positions is not None:
            mic_centre = np.mean(mic_positions, axis=1)
            for ref_pos in eval_positions:
                ax.plot(
                    [mic_centre[0], ref_pos[0]],
                    [mic_centre[1], ref_pos[1]],
                    [mic_centre[2], ref_pos[2]],
                    linestyle='dotted', linewidth=1, color='blue', alpha=0.6
                )

        if eval_positions is not None:
            for i, pos in enumerate(eval_positions):
                ax.scatter(*pos, color='red', marker='^', s=60)
                ax.text(pos[0], pos[1], pos[2] + 0.1, f"Ref{i}", color='red', fontsize=9)

            if len(eval_positions) >= 2:
                center = np.array(eval_positions[0])
                radius = np.linalg.norm(np.array(eval_positions[1]) - center)
                circle = mpatches.Circle(
                    (center[0], center[1]), radius,
                    linestyle='dotted', linewidth=1, edgecolor='red', fill=False, label="Evaluation Radius"
                )
                ax.add_patch(circle)
                art3d.pathpatch_2d_to_3d(circle, z=center[2], zdir="z")

        src1, src2 = room_positions['source_positions']
        srcL, srcR = (src1, src2) if src1[1] <= src2[1] else (src2, src1)
        ref = room_positions['ref_mic_pos']
        ax.scatter(*srcL, color='green', marker='s', s=80, label='Source L')
        ax.scatter(*srcR, color='green', marker='s', s=80, label='Source R')
        ax.text(srcL[0], srcL[1], srcL[2] + 0.3, "Source L", color='green', fontsize=9)
        ax.text(srcR[0], srcR[1], srcR[2] + 0.3, "Source R", color='green', fontsize=9)

        for src in [srcL, srcR]:
            ax.plot(
                [src[0], ref[0]],
                [src[1], ref[1]],
                [src[2], ref[2]],
                linestyle='dashed', color='gray', linewidth=1, alpha=0.7
            )
        ax.plot(
            [srcL[0], srcR[0]],
            [srcL[1], srcR[1]],
            [srcL[2], srcR[2]],
            linestyle='dashed', color='gray', linewidth=1, alpha=0.7
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        ax.view_init(elev=20, azim=130)

        if room_dims:
            ax.set_xlim(0, room_dims[0])
            ax.set_ylim(0, room_dims[1])
            ax.set_zlim(0, room_dims[2])
            ax.set_box_aspect([room_dims[0], room_dims[1], room_dims[2]])

        plt.tight_layout()
