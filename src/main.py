from analysis_utils import generate_test_signal, save_signal_to_wav
from cluster_phase_a_plane_sweep import (
    build_cluster_tetrahedral_positions,
    generate_centroid_plane_offsets,
    generate_cluster_layout_centres,
    get_layout_variants_for_cluster_count,
    get_rotation_angles_deg,
    rotate_points_about_nominal_centre,
    run_cluster_plane_phase_a_optional,
    stack_cluster_mic_positions,
)
from virtual_mic_simulation import VirtualMicSimulation
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    fs = 48000
    room_dims = [14, 12, 5]

    SUBARRAY_RADIUS_M = 0.1
    CLUSTER_COUNTS = [1, 2, 3, 4]
    CLUSTER_SPACING_LIST_M = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]
    CENTROID_X_OFFSETS_M = [-2, -1, 0, 1, 2]
    CENTROID_Y_OFFSETS_M = [-2, -1, 0, 1, 2]
    CENTROID_Z_OFFSETS_M = [1, 0, 1]
    CLUSTER_LAYOUT_ROTATION_COUNT = 3
    METHODS = ["delay_sum_time"]

    USE_REFLECTIONS = True
    ABSORPTION = 0.3
    MAX_ORDER_REFLECTIONS = 5
    EVAL_RADIUS = 1.0
    FUSION_MODE = "mean"

    FORCE_RERUN = True
    PLOT_EXAMPLE_LAYOUTS = True

    dataset_checkpoint_path = "test_files/bin/checkpoint_cluster_plane_phase_a.pkl"
    output_sweep_path = "test_files/wav_inputs/test_sweep.wav"

    metric_kwargs = {
        "analysis_start_s": 0.25,
        "analysis_end_s": 4.75,
        "fft_size": 32768,
        "fmin_hz": 20.0,
        "fmax_hz": 20000.0,
        "max_lag_s": 0.02,
        "enable_lag_alignment": False,
        "enable_gain_fit": False,
        "enable_crop_window": True,
        "remove_linear_phase": False,
    }

    signal = generate_test_signal(
        signal_type="sine_sweep_log",
        duration=5.0,
        fs=fs,
        f_start=20,
        f_end=20000,
        apply_fade=True,
        preview=False,
    )[0]

    stereo = np.asarray(signal, dtype=float)
    save_signal_to_wav(output_sweep_path, stereo, fs)

    vms = VirtualMicSimulation(dataset_checkpoint_path, room_dims)
    room_positions = vms.get_room_style_positions(room_dims)
    eval_positions = vms.get_room_evaluation_positions(room_positions["ref_mic_pos"], radius=EVAL_RADIUS)

    if PLOT_EXAMPLE_LAYOUTS:
        example_centroids = generate_centroid_plane_offsets(
            room_positions["mic_array_centre"],
            [0.0],
            [0.0],
            [0.0],
        )
        example_angles = get_rotation_angles_deg(CLUSTER_LAYOUT_ROTATION_COUNT)
        for cluster_count in CLUSTER_COUNTS:
            centroid = example_centroids[0]
            layout_variant = get_layout_variants_for_cluster_count(cluster_count)[0]
            spacing = 0.0 if cluster_count == 1 else 0.5
            angle_deg = example_angles[0]

            base_centres = generate_cluster_layout_centres(
                centroid=centroid,
                num_centres=cluster_count,
                spacing_m=spacing,
                layout_variant=layout_variant,
            )
            centres = rotate_points_about_nominal_centre(
                base_centres,
                nominal_centre=room_positions["mic_array_centre"],
                angle_deg=angle_deg,
            )
            subarrays = build_cluster_tetrahedral_positions(vms, centres, SUBARRAY_RADIUS_M)
            all_mics = stack_cluster_mic_positions(subarrays)

            vms.plot_room_configuration(
                room_positions=room_positions,
                eval_positions=eval_positions,
                mic_positions=all_mics,
                room_dims=room_dims,
                title=(
                    f"Example Layout | {cluster_count} x Regular Tetrahedral | "
                    f"{layout_variant} | spacing={spacing} m | rotation={angle_deg:.1f} deg"
                ),
            )

    per_position_df, ranking_df = run_cluster_plane_phase_a_optional(
        vms=vms,
        room_dims=room_dims,
        test_signal=stereo,
        dataset_checkpoint_path=dataset_checkpoint_path,
        fs=fs,
        subarray_radius_m=SUBARRAY_RADIUS_M,
        cluster_counts=CLUSTER_COUNTS,
        cluster_spacing_list=CLUSTER_SPACING_LIST_M,
        centroid_x_offsets_m=CENTROID_X_OFFSETS_M,
        centroid_y_offsets_m=CENTROID_Y_OFFSETS_M,
        centroid_z_offsets_m=CENTROID_Z_OFFSETS_M,
        cluster_layout_rotation_count=CLUSTER_LAYOUT_ROTATION_COUNT,
        method_list=METHODS,
        fusion_mode=FUSION_MODE,
        use_reflections=USE_REFLECTIONS,
        absorption=ABSORPTION,
        max_order_reflections=MAX_ORDER_REFLECTIONS,
        eval_radius=EVAL_RADIUS,
        metric_kwargs=metric_kwargs,
        force_rerun=FORCE_RERUN,
        out_dir="test_files/csv/cluster_plane_phase_a",
    )

    print("\nTop 10 cluster-plane Phase A results:")
    print(ranking_df.head(10))

    print("\nBest result by method:")
    print(
        ranking_df.sort_values("combined_score")
        .groupby("method", dropna=False)
        .first()[[
            "subarray_geometry",
            "num_subarrays",
            "total_mics",
            "cluster_layout_variant",
            "cluster_spacing_m",
            "cluster_centroid_x_offset_m",
            "cluster_centroid_y_offset_m",
            "cluster_centroid_z_offset_m",
            "cluster_layout_rotation_deg",
            "snr_db",
            "freq_error_db",
            "phase_error_rad",
            "lag_samples",
            "gain",
            "combined_score",
            "rank",
        ]]
    )

    plt.show()
