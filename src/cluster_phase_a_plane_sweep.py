from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyroomacoustics as pra
from tqdm import tqdm

from analysis_utils import (
    add_stereo_signal,
    coerce_stereo_2xN,
    compute_metrics_optional,
)


def generate_centroid_plane_offsets(
    nominal_centre,
    x_offsets_m: Sequence[float],
    y_offsets_m: Sequence[float],
    z_offsets_m: Sequence[float] = (0.0,),
) -> np.ndarray:
    c = np.asarray(nominal_centre, dtype=float).reshape(3,)
    centroids = []
    for dx in x_offsets_m:
        for dy in y_offsets_m:
            for dz in z_offsets_m:
                centroids.append([c[0] + float(dx), c[1] + float(dy), c[2] + float(dz)])
    return np.asarray(centroids, dtype=float)


def get_layout_variants_for_cluster_count(cluster_count: int) -> List[str]:
    if cluster_count == 1:
        return ["point"]
    if cluster_count == 2:
        return ["pair_x", "pair_y"]
    if cluster_count == 3:
        return ["triangle"]
    if cluster_count == 4:
        return ["square"]
    raise ValueError("cluster_count must be in [1, 2, 3, 4]")


def generate_cluster_layout_centres(
    centroid,
    num_centres: int,
    spacing_m: float,
    layout_variant: str,
) -> np.ndarray:
    c = np.asarray(centroid, dtype=float).reshape(3,)
    s = float(spacing_m)

    if num_centres == 1 and layout_variant == "point":
        offsets = np.array([[0.0, 0.0, 0.0]], dtype=float)

    elif num_centres == 2 and layout_variant == "pair_x":
        offsets = np.array([[-s / 2.0, 0.0, 0.0], [s / 2.0, 0.0, 0.0]], dtype=float)

    elif num_centres == 2 and layout_variant == "pair_y":
        offsets = np.array([[0.0, -s / 2.0, 0.0], [0.0, s / 2.0, 0.0]], dtype=float)

    elif num_centres == 3 and layout_variant == "triangle":
        radius = s / np.sqrt(3.0)
        angles = np.deg2rad([90.0, 210.0, 330.0])
        offsets = np.stack(
            [radius * np.cos(angles), radius * np.sin(angles), np.zeros(3)],
            axis=1,
        )

    elif num_centres == 4 and layout_variant == "square":
        h = s / 2.0
        offsets = np.array(
            [
                [-h, -h, 0.0],
                [h, -h, 0.0],
                [h, h, 0.0],
                [-h, h, 0.0],
            ],
            dtype=float,
        )
    else:
        raise ValueError(f"Unsupported combination: num_centres={num_centres}, layout_variant={layout_variant}")

    return c + offsets


def get_rotation_angles_deg(rotation_count: int) -> List[float]:
    rotation_count = int(rotation_count)
    if rotation_count < 1:
        raise ValueError("rotation_count must be >= 1")
    return np.linspace(0.0, 360.0, rotation_count, endpoint=False).tolist()


def rotate_points_about_nominal_centre(points_xyz, nominal_centre, angle_deg: float) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=float)
    c = np.asarray(nominal_centre, dtype=float).reshape(1, 3)

    theta = np.deg2rad(float(angle_deg))
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta),  np.cos(theta), 0.0],
            [0.0,            0.0,           1.0],
        ],
        dtype=float,
    )

    shifted = pts - c
    rotated = shifted @ rot.T
    return rotated + c


def build_cluster_tetrahedral_positions(vms, centres: np.ndarray, subarray_radius_m: float):
    subarrays = []
    for centre in centres:
        subarrays.append(
            vms.generate_array_geometry(
                center=centre,
                geometry_type="tetrahedral",
                radius=subarray_radius_m,
                num_mics=4,
            )
        )
    return subarrays


def stack_cluster_mic_positions(subarray_positions) -> np.ndarray:
    return np.concatenate(subarray_positions, axis=1)


def _metric_kwargs_signature(metric_kwargs: dict) -> Tuple:
    return tuple(sorted(metric_kwargs.items()))


def _checkpoint_ok(
    checkpoint: dict,
    *,
    metric_kwargs: dict,
    subarray_radius_m: float,
    methods: Sequence[str],
    cluster_counts: Sequence[int],
    cluster_spacing_list: Sequence[float],
    centroid_x_offsets_m: Sequence[float],
    centroid_y_offsets_m: Sequence[float],
    centroid_z_offsets_m: Sequence[float],
    cluster_layout_rotation_count: int,
) -> bool:
    meta = checkpoint.get("cluster_plane_phase_a", {})
    return (
        tuple(meta.get("methods", [])) == tuple(methods)
        and tuple(meta.get("cluster_counts", [])) == tuple(cluster_counts)
        and tuple(meta.get("cluster_spacing_list", [])) == tuple(cluster_spacing_list)
        and tuple(meta.get("centroid_x_offsets_m", [])) == tuple(centroid_x_offsets_m)
        and tuple(meta.get("centroid_y_offsets_m", [])) == tuple(centroid_y_offsets_m)
        and tuple(meta.get("centroid_z_offsets_m", [])) == tuple(centroid_z_offsets_m)
        and int(meta.get("cluster_layout_rotation_count", -1)) == int(cluster_layout_rotation_count)
        and float(meta.get("subarray_radius_m", -1.0)) == float(subarray_radius_m)
        and tuple(meta.get("metric_kwargs_signature", ())) == _metric_kwargs_signature(metric_kwargs)
    )


def _simulate_single_array_estimate(
    vms,
    room_dims,
    stereo_signal_2xn,
    source_positions,
    ref_position,
    mic_positions,
    method="delay_sum_time",
    fs=48000,
    use_reflections=True,
    absorption=0.3,
    max_order_reflections=5,
):
    room = vms.create_simulation_room(
        room_dims=room_dims,
        fs=fs,
        absorption=absorption,
        max_order=max_order_reflections,
        use_reflections=use_reflections,
    )
    add_stereo_signal(room, stereo_signal_2xn, fs, source_positions[0], source_positions[1])
    room.add_microphone_array(pra.MicrophoneArray(np.asarray(mic_positions), fs))
    room.add_microphone_array(pra.MicrophoneArray(np.asarray(ref_position).reshape(3, 1), fs))
    room.compute_rir()
    room.simulate()

    ref_signal = room.mic_array.signals[-1]
    virtual_signal = vms.compute_virtual_microphone(
        room,
        method,
        np.asarray(ref_position),
        np.asarray(mic_positions),
    )
    n = min(len(ref_signal), len(virtual_signal))
    return ref_signal[:n], virtual_signal[:n]


def _fuse_cluster_estimates(cluster_estimates, mode="mean") -> np.ndarray:
    min_len = min(len(x) for x in cluster_estimates)
    stack = np.stack([np.asarray(x)[:min_len] for x in cluster_estimates], axis=0)
    if mode == "mean":
        return np.mean(stack, axis=0)
    raise ValueError(f"Unsupported fusion mode: {mode}")


def summarize_cluster_plane_phase_a(
    dataset: Dict[str, dict],
    room_positions: dict,
    per_position_csv: str,
    ranking_csv: str,
):
    records = []
    mac = np.asarray(room_positions["mic_array_centre"], dtype=float).reshape(3,)

    for label, data in dataset.items():
        analysis = data["analysis"]
        ref_pos = np.asarray(data["ref_position"], dtype=float).reshape(3,)
        euclid = float(np.linalg.norm(ref_pos - mac))

        records.append({
            "label": label,
            "config_label": data["config_label"],
            "method": data["method"],
            "subarray_geometry": data["subarray_geometry"],
            "subarray_radius_m": data["subarray_radius_m"],
            "num_subarrays": data["num_subarrays"],
            "mics_per_subarray": data["mics_per_subarray"],
            "total_mics": data["total_mics"],
            "cluster_layout_variant": data["cluster_layout_variant"],
            "cluster_spacing_m": data["cluster_spacing_m"],
            "cluster_centroid_x_offset_m": data["cluster_centroid_x_offset_m"],
            "cluster_centroid_y_offset_m": data["cluster_centroid_y_offset_m"],
            "cluster_centroid_z_offset_m": data["cluster_centroid_z_offset_m"],
            "cluster_layout_rotation_deg": data["cluster_layout_rotation_deg"],
            "fusion_mode": data["fusion_mode"],
            "snr_db": round(float(analysis["snr_db"]), 4),
            "freq_error_db": round(float(analysis["freq_error_db"]), 4),
            "phase_error_rad": round(float(analysis["phase_error_rad"]), 4),
            "combined_score": round(float(analysis["combined_score"]), 4),
            "mse": round(float(analysis["mse"]), 6),
            "correlation": round(float(analysis["correlation"]), 4),
            "lag_samples": int(analysis["lag_samples"]),
            "gain": round(float(analysis["gain"]), 6),
            "ref_mic_position": data["ref_mic_position"],
            "mic_array_position": data.get("mic_array_position", "room_fixed"),
            "euclidean_distance": round(euclid, 4),
        })

    per_position_df = pd.DataFrame(records)

    group_cols = [
        "config_label",
        "method",
        "subarray_geometry",
        "subarray_radius_m",
        "num_subarrays",
        "mics_per_subarray",
        "total_mics",
        "cluster_layout_variant",
        "cluster_spacing_m",
        "cluster_centroid_x_offset_m",
        "cluster_centroid_y_offset_m",
        "cluster_centroid_z_offset_m",
        "cluster_layout_rotation_deg",
        "fusion_mode",
    ]
    ranking_df = (
        per_position_df
        .groupby(group_cols, dropna=False)
        .agg({
            "snr_db": "mean",
            "freq_error_db": "mean",
            "phase_error_rad": "mean",
            "combined_score": "mean",
            "mse": "mean",
            "correlation": "mean",
            "lag_samples": "mean",
            "gain": "mean",
            "euclidean_distance": "mean",
        })
        .reset_index()
        .sort_values("combined_score", ascending=True)
        .reset_index(drop=True)
    )
    ranking_df["rank"] = np.arange(1, len(ranking_df) + 1)

    os.makedirs(os.path.dirname(per_position_csv), exist_ok=True)
    per_position_df.to_csv(per_position_csv, index=False)
    ranking_df.to_csv(ranking_csv, index=False)
    return per_position_df, ranking_df


def run_cluster_plane_phase_a_optional(
    vms,
    room_dims,
    test_signal,
    dataset_checkpoint_path,
    *,
    fs=48000,
    subarray_radius_m=0.25,
    cluster_counts=(1, 2, 3, 4),
    cluster_spacing_list=(0.25, 0.5),
    centroid_x_offsets_m=(-0.5, 0.0, 0.5),
    centroid_y_offsets_m=(-0.5, 0.0, 0.5),
    centroid_z_offsets_m=(0.0,),
    cluster_layout_rotation_count=1,
    method_list=("mvdr", "delay_sum_time", "delay_sum_freq"),
    fusion_mode="mean",
    use_reflections=True,
    absorption=0.3,
    max_order_reflections=5,
    eval_radius=1.0,
    metric_kwargs: Optional[dict] = None,
    force_rerun=False,
    out_dir="test_files/csv/cluster_plane_phase_a",
):
    stereo_signal = coerce_stereo_2xN(test_signal)
    method_list = list(method_list)
    cluster_counts = list(cluster_counts)
    cluster_spacing_list = list(cluster_spacing_list)
    centroid_x_offsets_m = list(centroid_x_offsets_m)
    centroid_y_offsets_m = list(centroid_y_offsets_m)
    centroid_z_offsets_m = list(centroid_z_offsets_m)
    rotation_angles_deg = get_rotation_angles_deg(cluster_layout_rotation_count)
    metric_kwargs = metric_kwargs or {}

    if os.path.exists(dataset_checkpoint_path) and not force_rerun:
        with open(dataset_checkpoint_path, "rb") as f:
            checkpoint = pickle.load(f)
        if _checkpoint_ok(
            checkpoint,
            metric_kwargs=metric_kwargs,
            subarray_radius_m=subarray_radius_m,
            methods=method_list,
            cluster_counts=cluster_counts,
            cluster_spacing_list=cluster_spacing_list,
            centroid_x_offsets_m=centroid_x_offsets_m,
            centroid_y_offsets_m=centroid_y_offsets_m,
            centroid_z_offsets_m=centroid_z_offsets_m,
            cluster_layout_rotation_count=cluster_layout_rotation_count,
        ):
            dataset = checkpoint["dataset"]
            room_positions = checkpoint["room_positions"]
            return summarize_cluster_plane_phase_a(
                dataset,
                room_positions,
                os.path.join(out_dir, "summary_per_position_cluster_plane_phase_a.csv"),
                os.path.join(out_dir, "ranking_cluster_plane_phase_a.csv"),
            )

    room_positions = vms.get_room_style_positions(room_dims)
    nominal_centre = np.asarray(room_positions["mic_array_centre"], dtype=float)
    source_positions = room_positions["source_positions"]
    eval_positions = vms.get_room_evaluation_positions(room_positions["ref_mic_pos"], radius=eval_radius)
    candidate_centroids = generate_centroid_plane_offsets(
        nominal_centre,
        centroid_x_offsets_m,
        centroid_y_offsets_m,
        centroid_z_offsets_m,
    )

    dataset: Dict[str, dict] = {}
    index_by_config: Dict[str, list] = {}

    configs = []
    for cluster_count in cluster_counts:
        layouts = get_layout_variants_for_cluster_count(int(cluster_count))
        if int(cluster_count) == 1:
            for centroid in candidate_centroids:
                for rotation_deg in rotation_angles_deg:
                    configs.append({
                        "cluster_count": 1,
                        "layout_variant": "point",
                        "spacing_m": 0.0,
                        "centroid": centroid,
                        "rotation_deg": float(rotation_deg),
                    })
        else:
            for spacing_m in cluster_spacing_list:
                for layout_variant in layouts:
                    for centroid in candidate_centroids:
                        for rotation_deg in rotation_angles_deg:
                            configs.append({
                                "cluster_count": int(cluster_count),
                                "layout_variant": layout_variant,
                                "spacing_m": float(spacing_m),
                                "centroid": centroid,
                                "rotation_deg": float(rotation_deg),
                            })

    for cfg in tqdm(configs, desc="Cluster plane Phase A configs"):
        base_centres = generate_cluster_layout_centres(
            centroid=cfg["centroid"],
            num_centres=cfg["cluster_count"],
            spacing_m=cfg["spacing_m"],
            layout_variant=cfg["layout_variant"],
        )
        centres = rotate_points_about_nominal_centre(
            base_centres,
            nominal_centre=nominal_centre,
            angle_deg=cfg["rotation_deg"],
        )
        subarray_positions = build_cluster_tetrahedral_positions(vms, centres, subarray_radius_m)
        centroid_dx = float(cfg["centroid"][0] - nominal_centre[0])
        centroid_dy = float(cfg["centroid"][1] - nominal_centre[1])
        centroid_dz = float(cfg["centroid"][2] - nominal_centre[2])

        for method in method_list:
            config_label = (
                f"method={method},subarray_geometry=regular_tetrahedron,subarray_radius_m={subarray_radius_m},"
                f"num_subarrays={cfg['cluster_count']},mics_per_subarray=4,total_mics={cfg['cluster_count'] * 4},"
                f"cluster_layout_variant={cfg['layout_variant']},cluster_spacing_m={cfg['spacing_m']},"
                f"cluster_centroid_x_offset_m={centroid_dx},cluster_centroid_y_offset_m={centroid_dy},"
                f"cluster_centroid_z_offset_m={centroid_dz},cluster_layout_rotation_deg={cfg['rotation_deg']},"
                f"fusion_mode={fusion_mode}"
            )
            index_by_config[config_label] = []

            for i, ref_position in enumerate(eval_positions):
                cluster_virtuals = []
                ref_signal = None

                for mic_positions in subarray_positions:
                    ref_sig_k, virtual_sig_k = _simulate_single_array_estimate(
                        vms=vms,
                        room_dims=room_dims,
                        stereo_signal_2xn=stereo_signal,
                        source_positions=source_positions,
                        ref_position=ref_position,
                        mic_positions=mic_positions,
                        method=method,
                        fs=fs,
                        use_reflections=use_reflections,
                        absorption=absorption,
                        max_order_reflections=max_order_reflections,
                    )
                    if ref_signal is None:
                        ref_signal = ref_sig_k
                    cluster_virtuals.append(virtual_sig_k)

                fused_virtual = _fuse_cluster_estimates(cluster_virtuals, mode=fusion_mode)
                n = min(len(ref_signal), len(fused_virtual))
                ref_signal = ref_signal[:n]
                fused_virtual = fused_virtual[:n]

                analysis = compute_metrics_optional(ref_signal, fused_virtual, fs, **metric_kwargs)
                label = f"{config_label},ref=room_pos{i}"
                index_by_config[config_label].append(label)

                dataset[label] = {
                    "label": label,
                    "config_label": config_label,
                    "ref": ref_signal,
                    "virtual": fused_virtual,
                    "analysis": analysis,
                    "method": method,
                    "subarray_geometry": "regular_tetrahedron",
                    "subarray_radius_m": float(subarray_radius_m),
                    "num_subarrays": int(cfg["cluster_count"]),
                    "mics_per_subarray": 4,
                    "total_mics": int(cfg["cluster_count"]) * 4,
                    "cluster_layout_variant": cfg["layout_variant"],
                    "cluster_spacing_m": float(cfg["spacing_m"]),
                    "cluster_centroid_x_offset_m": centroid_dx,
                    "cluster_centroid_y_offset_m": centroid_dy,
                    "cluster_centroid_z_offset_m": centroid_dz,
                    "cluster_layout_rotation_deg": float(cfg["rotation_deg"]),
                    "fusion_mode": fusion_mode,
                    "cluster_centres": centres,
                    "ref_position": ref_position,
                    "ref_mic_position": f"room_pos{i}",
                    "mic_array_position": "room_fixed",
                }

    os.makedirs(os.path.dirname(dataset_checkpoint_path), exist_ok=True)
    with open(dataset_checkpoint_path, "wb") as f:
        pickle.dump({
            "dataset": dataset,
            "room_dims": room_dims,
            "room_positions": room_positions,
            "signal_stereo": stereo_signal,
            "fs": fs,
            "index_by_config": index_by_config,
            "cluster_plane_phase_a": {
                "subarray_radius_m": float(subarray_radius_m),
                "cluster_counts": list(cluster_counts),
                "cluster_spacing_list": list(cluster_spacing_list),
                "centroid_x_offsets_m": list(centroid_x_offsets_m),
                "centroid_y_offsets_m": list(centroid_y_offsets_m),
                "centroid_z_offsets_m": list(centroid_z_offsets_m),
                "cluster_layout_rotation_count": int(cluster_layout_rotation_count),
                "methods": list(method_list),
                "fusion_mode": fusion_mode,
                "use_reflections": use_reflections,
                "absorption": absorption,
                "max_order_reflections": max_order_reflections,
                "eval_radius": eval_radius,
                "metric_kwargs_signature": _metric_kwargs_signature(metric_kwargs),
            }
        }, f)

    return summarize_cluster_plane_phase_a(
        dataset,
        room_positions,
        os.path.join(out_dir, "summary_per_position_cluster_plane_phase_a.csv"),
        os.path.join(out_dir, "ranking_cluster_plane_phase_a.csv"),
    )
