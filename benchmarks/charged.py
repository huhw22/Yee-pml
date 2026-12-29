from __future__ import annotations
from time import perf_counter
import numpy as np
from binomial3_xyz_solver import (
    BorisParticleB3,
    StaticBoxB3,
    build_open_state_b3,
    build_pure_static_open_arrays_b3,
    deposit_charge_b3,
    deposit_current_b3,
    exact_field_b3,
    infinite_lattice_straight_history_b3,
    multi_static_sampler_b3,
)
from cpml import PmlBox
from bench_common import Q
from entry_orbit import guide_b
from general_matched_solver import (
    DT,
    SHAPE,
    _Block,
    cached_lattice_green,
    clone_general_pec,
    divergence,
    install_general,
    links_for_layers,
)
from wave_case import (
    HALO_LONG,
    SHAPE_LONG,
    SHIFT_X,
    SHIFT_Y,
    SHIFT_Z,
    STEPS_LONG,
    ZERO_LONG,
    GeneralFastReference,
    fields6,
    guide_b_long,
    make_masks,
)
from particle_cases import clone_cpml
from static_source import START, TARGET
from bulk import snapshot

LAYERS = 12


def make_particles_b3(specs: list[dict], magnet_fn) -> list[BorisParticleB3]:
    out = []
    for sp in specs:
        vx = sp["m_shift"] / (sp["n_period"] * DT)
        gam = 1.0 / np.sqrt(1.0 - vx**2)
        u_half = np.array([gam * vx, 0.0, 0.0])
        out.append(BorisParticleB3(sp["pos0"], u_half, sp["q"], sp["mass"], magnet_fn))
    return out


def build_causal_references_b3(
    shape: tuple[int, int, int],
    specs: list[dict],
    states_pos: np.ndarray,
    halo: int,
    steps: int,
    pad: int,
    magnet_fn,
    label: str = "",
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[float]]:
    center = tuple(slice(halo, halo + n) for n in shape)
    outer = tuple(slice(halo - 1, halo + n + 1) for n in shape)
    refs = []
    residuals = []

    for magnet in (True, False):
        arm_name = "entry" if magnet else "drift"
        t_arm = perf_counter()
        corr = GeneralFastReference(shape, pad=pad, layers=6, dt=DT)
        first = 1 + 6 + pad
        corr_outer = tuple(slice(first - 1, first + n + 1) for n in shape)
        data = np.empty((steps + 1, 6, *shape))
        positions = np.empty((steps + 1, len(specs), 3))
        bunch = make_particles_b3(specs, magnet_fn if magnet else np.zeros(3))

        native = _Block((0, 0, 0), shape, float)
        halo_mask = np.ones(native.b.shape[1:], bool)
        halo_mask[1:-1, 1:-1, 1:-1] = False
        local_peak = 0.0

        for n in range(steps + 1):
            surface = states_pos[n]
            data[n, :3] = surface[(slice(None, 3), *center)] + corr.E
            data[n, 3:] = surface[(slice(3, None), *center)] + corr.B
            for p_i, part in enumerate(bunch):
                positions[n, p_i] = part.x.copy()
            if n == steps:
                break

            j_sc = np.zeros((3, *shape))
            j_lin = np.zeros((3, *shape))
            for sp, part in zip(specs, bunch):
                j_sc += part.current_step(data[n, :3], data[n, 3:], DT)
                vx = sp["m_shift"] / (sp["n_period"] * DT)
                p0 = np.asarray(sp["pos0"], dtype=float)
                deposit_current_b3(
                    j_lin,
                    p0 + [n * DT * vx, 0.0, 0.0],
                    p0 + [(n + 1) * DT * vx, 0.0, 0.0],
                    DT,
                    sp["q"],
                )

            do_audit = (n < 4) or (n % 20 == 0) or (n == steps - 1)
            if do_audit:
                native.e[:] = (
                    surface[(slice(None, 3), *outer)] + corr._e[(slice(None), *corr_outer)]
                )
                native.b[:] = (
                    surface[(slice(3, None), *outer)] + corr._b[(slice(None), *corr_outer)]
                )
                native.curl_step(True, -DT)
            corr.step(j_sc - j_lin)
            if do_audit:
                next_b = (
                    states_pos[n + 1][(slice(3, None), *outer)]
                    + corr._b[(slice(None), *corr_outer)]
                )
                native.b[:, halo_mask] = next_b[:, halo_mask]
                native.curl_step(False, DT)
                native.E -= DT * j_sc
                next_e = states_pos[n + 1][(slice(None, 3), *center)] + corr.E
                local_peak = max(
                    local_peak,
                    float(abs(native.E - next_e).max()),
                    float(abs(native.B - next_b[:, 1:-1, 1:-1, 1:-1]).max()),
                )

        assert local_peak < 1.0e-13, f"Reference B3 native audit failed: {local_peak}"
        refs.append((data, positions))
        residuals.append(local_peak)
        del corr
        print(
            f"      {label} B3 ref ({arm_name}, {steps} steps, pad={pad}) in {perf_counter() - t_arm:.1f}s (audit={local_peak:.2e})",
            flush=True,
        )

    return refs, residuals


def evaluate_pair_b3(
    initial_box,
    cloner,
    shape: tuple[int, int, int],
    specs: list[dict],
    references,
    steps: int,
    magnet_fn,
    check_gauss: bool = True,
    save_series: bool = True,
) -> dict:
    shell, core, full = make_masks(shape)
    q_total = sum(p["q"] for p in specs)
    q_abs = sum(abs(p["q"]) for p in specs)
    boxes = [cloner(initial_box), cloner(initial_box)]
    bunches = [make_particles_b3(specs, magnet_fn if m else np.zeros(3)) for m in (True, False)]
    rows = {key: [] for key in ("wall", "core", "full")}
    masks = (shell, core, full)
    pos_peak = np.zeros((2, len(specs)))
    div_peak = np.zeros((2, 3))

    for n in range(steps + 1):
        tests = [fields6(b) for b in boxes]
        vacuum = [data[n] for data, _ in references]
        test_inc = tests[0] - tests[1]
        ref_inc = vacuum[0] - vacuum[1]
        samples = [tests[0] - vacuum[0], tests[1] - vacuum[1], test_inc - ref_inc, *vacuum, ref_inc]
        for series, mask in zip(rows.values(), masks):
            series.append([float(np.linalg.norm(a[:, mask])) for a in samples])

        for arm_i, (box, bunch, (_, ref_pos)) in enumerate(zip(boxes, bunches, references)):
            rho = np.zeros(shape)
            for p_i, part in enumerate(bunch):
                pos_peak[arm_i, p_i] = max(
                    pos_peak[arm_i, p_i], float(np.linalg.norm(part.x - ref_pos[n, p_i]))
                )
                if check_gauss:
                    deposit_charge_b3(rho, part.x, part.charge)
            if check_gauss:
                div_e = divergence(box, True)
                div_peak[arm_i] = np.maximum(
                    div_peak[arm_i],
                    [
                        np.max(abs(div_e - rho)),
                        np.max(abs(divergence(box, False))),
                        abs(div_e.sum() - q_total),
                    ],
                )
            if n < steps:
                j_tot = np.zeros((3, *shape))
                for part in bunch:
                    j_tot += part.current_step(box.E, box.B, DT)
                box.step(j_tot)

    out = {
        "max_particle_trajectory_diff_cells": pos_peak.tolist(),
        "max_any_particle_trajectory_diff_cells": [
            float(pos_peak[0].max()),
            float(pos_peak[1].max()),
        ],
        "max_gaussE_divB_netflux_over_Qabs": (div_peak / q_abs).tolist() if check_gauss else None,
    }
    for key, raw_list in rows.items():
        raw = np.asarray(raw_list)
        scales = raw[:, 3:].max(axis=0)
        rel = raw[:, :3] / scales
        entry_d = {
            "scales": scales.tolist(),
            "step5_rel": rel[5].tolist(),
            "step9_rel": rel[9].tolist(),
            "max_rel": rel.max(axis=0).tolist(),
            "peak_steps": rel.argmax(axis=0).tolist(),
            "final_rel": rel[-1].tolist(),
        }
        if save_series:
            entry_d["all_steps_rel"] = rel.tolist()
        out[key] = entry_d
    return out


def run_static() -> dict:
    t0 = perf_counter()
    print("Stationary charge, 80 steps", flush=True)
    shell, _, _ = make_masks(SHAPE)

    cases_spec = {
        "single_q0p02": [{"pos0": START.tolist(), "q": float(Q)}],
    }
    hold_out = {}
    for name, plist in cases_spec.items():
        arrays, frame = build_pure_static_open_arrays_b3(plist, layers=LAYERS, shape=SHAPE)
        box, meta = install_general(arrays, frame, layers=LAYERS, shape=SHAPE)
        e0 = box.E.copy()
        wall_norm = float(np.linalg.norm(e0[:, shell]))
        matched_rel = [0.0]
        for _ in range(80):
            box.step(None)
            err = np.hypot(np.linalg.norm((box.E - e0)[:, shell]), np.linalg.norm(box.B[:, shell]))
            matched_rel.append(float(err / wall_norm))

        cpml_rel = None
        if name == "single_q0p02":
            sampler = multi_static_sampler_b3(plist, max_extent=max(SHAPE) + 2 * LAYERS + 14)
            cpml = PmlBox(SHAPE, DT, layers=LAYERS)
            cpml.initialize(sampler)
            cpml_rel = [
                float(
                    np.hypot(
                        np.linalg.norm((cpml.E - e0)[:, shell]), np.linalg.norm(cpml.B[:, shell])
                    )
                    / wall_norm
                )
            ]
            for _ in range(80):
                cpml.step(None)
                err_c = np.hypot(
                    np.linalg.norm((cpml.E - e0)[:, shell]), np.linalg.norm(cpml.B[:, shell])
                )
                cpml_rel.append(float(err_c / wall_norm))

        hold_out[name] = {
            "inferred_net_charge": meta["inferred_initial_net_charge"],
            "gauss_divB_flux_after_closure": meta["gauss_divB_flux_after_closure"],
            "matched_max_rel_80steps": float(max(matched_rel)),
            "matched_all_steps_rel": matched_rel,
            "cpml_all_steps_rel": cpml_rel,
            "cpml_max_rel_80steps": float(max(cpml_rel)) if cpml_rel is not None else None,
        }

    print(f"Completed in {perf_counter() - t0:.1f}s", flush=True)
    return {"stationary_hold_80steps": hold_out}


def run_bunch() -> dict:
    t0 = perf_counter()
    print(
        f"Running B3 {STEPS_LONG}-step 4-particle non-neutral bunch ({SHAPE_LONG}, L=12)...",
        flush=True,
    )
    specs = [
        {
            "id": 1,
            "pos0": [5.25 + SHIFT_X, 6.35 + SHIFT_Y, 7.15 + SHIFT_Z],
            "q": +0.020,
            "mass": 1.00,
            "m_shift": 3,
            "n_period": 20,
        },
        {
            "id": 2,
            "pos0": [6.15 + SHIFT_X, 9.65 + SHIFT_Y, 8.85 + SHIFT_Z],
            "q": -0.012,
            "mass": 0.60,
            "m_shift": 1,
            "n_period": 8,
        },
        {
            "id": 3,
            "pos0": [6.85 + SHIFT_X, 5.45 + SHIFT_Y, 9.25 + SHIFT_Z],
            "q": +0.016,
            "mass": 0.80,
            "m_shift": 1,
            "n_period": 10,
        },
        {
            "id": 4,
            "pos0": [4.45 + SHIFT_X, 7.85 + SHIFT_Y, 5.65 + SHIFT_Z],
            "q": +0.011,
            "mass": 0.55,
            "m_shift": 1,
            "n_period": 8,
        },
    ]

    states_all = infinite_lattice_straight_history_b3(
        specs, range(-12, STEPS_LONG + 1), halo=HALO_LONG, order=128, shape=SHAPE_LONG
    )
    frame_zero = states_all[ZERO_LONG]
    refs, residuals = build_causal_references_b3(
        SHAPE_LONG,
        specs,
        states_all[ZERO_LONG:],
        halo=HALO_LONG,
        steps=STEPS_LONG,
        pad=90,
        magnet_fn=guide_b_long,
        label="FourParticle",
    )

    cpml_box = PmlBox(SHAPE_LONG, DT, layers=LAYERS)
    cpml_box.initialize(snapshot(frame_zero, HALO_LONG))
    res_cpml = evaluate_pair_b3(
        cpml_box,
        clone_cpml,
        SHAPE_LONG,
        specs,
        refs,
        STEPS_LONG,
        guide_b_long,
        check_gauss=False,
        save_series=True,
    )

    t_ld = perf_counter()
    open_arrays = build_open_state_b3(specs, layers=LAYERS, order=192, shape=SHAPE_LONG)
    matched_box, matched_meta = install_general(
        open_arrays, frame_zero, layers=LAYERS, shape=SHAPE_LONG
    )
    matched_meta["loader_seconds_order192"] = perf_counter() - t_ld
    res_matched = evaluate_pair_b3(
        matched_box,
        clone_general_pec,
        SHAPE_LONG,
        specs,
        refs,
        STEPS_LONG,
        guide_b_long,
        check_gauss=True,
        save_series=True,
    )
    res_matched["startup"] = matched_meta

    print(
        f"      Done in {perf_counter() - t0:.1f}s | B3 4-particle max_rel: matched={res_matched['wall']['max_rel']}, cpml={res_cpml['wall']['max_rel']}",
        flush=True,
    )
    return {
        "shape": list(SHAPE_LONG),
        "layers": LAYERS,
        "steps": STEPS_LONG,
        "particles": specs,
        "net_charge": float(sum(p["q"] for p in specs)),
        "abs_charge_sum": float(sum(abs(p["q"]) for p in specs)),
        "reference_audit_abs": residuals,
        "trajectories_entry": refs[0][1].tolist(),
        "trajectories_drift": refs[1][1].tolist(),
        "cases": {
            "cpml_vacuum_zero_memory": res_cpml,
            "matched_six_face_compatible": res_matched,
        },
    }


def run_layers() -> dict:
    t0 = perf_counter()
    steps = 80
    halo = 7
    layers_list = (4, 6, 8, 10, 12, 14)
    print(
        f"Running B3 layer thickness scaling L in {layers_list} (20x16x16, 0..80 steps)...",
        flush=True,
    )
    spec = [{"pos0": START.tolist(), "q": float(Q), "mass": 1.0, "m_shift": 3, "n_period": 20}]
    states_0_80 = infinite_lattice_straight_history_b3(
        spec, range(0, steps + 1), halo=halo, order=144, shape=SHAPE
    )
    refs, residuals = build_causal_references_b3(
        SHAPE,
        spec,
        states_0_80,
        halo=halo,
        steps=steps,
        pad=44,
        magnet_fn=guide_b,
        label="LayerScale",
    )

    green = cached_lattice_green(max(SHAPE) + 40, 144)
    shell, _, _ = make_masks(SHAPE)
    old_wall = exact_field_b3(START, green, Q, SHAPE)[:, shell]
    new_wall = exact_field_b3(TARGET, green, Q, SHAPE)[:, shell]
    shift_scale = float(np.linalg.norm(new_wall - old_wall))

    records = []
    for L_val in layers_list:
        q_order = 128 if L_val <= 8 else 192
        t_ld = perf_counter()
        open_arr = build_open_state_b3(spec, layers=L_val, order=q_order, shape=SHAPE)
        box, meta = install_general(open_arr, states_0_80[0], layers=L_val, shape=SHAPE)
        ld_sec = perf_counter() - t_ld
        dyn = evaluate_pair_b3(
            box,
            clone_general_pec,
            SHAPE,
            spec,
            refs,
            steps,
            guide_b,
            check_gauss=True,
            save_series=False,
        )

        links, dual = links_for_layers(L_val)
        pred_ch, ell_res = StaticBoxB3(links, dual, SHAPE, centered=True).change(START, TARGET, Q)
        shift_rel = float(np.linalg.norm(old_wall + pred_ch - new_wall) / shift_scale)

        rec = {
            "L": L_val,
            "quadrature_order": q_order,
            "loader_seconds": ld_sec,
            "entry_wall_max_rel": dyn["wall"]["max_rel"][0],
            "drift_wall_max_rel": dyn["wall"]["max_rel"][1],
            "increment_wall_max_rel": dyn["wall"]["max_rel"][2],
            "static_shift_wall_rel": shift_rel,
            "static_poisson_res": ell_res,
            "max_trajectory_diff_cells": dyn["max_any_particle_trajectory_diff_cells"],
            "max_gauss_divB_flux": dyn["max_gaussE_divB_netflux_over_Qabs"],
        }
        records.append(rec)
        print(
            f"      L={L_val:2d}: entry={rec['entry_wall_max_rel']:.3e}, drift={rec['drift_wall_max_rel']:.3e}, "
            f"inc={rec['increment_wall_max_rel']:.3e}, shift={rec['static_shift_wall_rel']:.3e} (load {ld_sec:.1f}s)",
            flush=True,
        )

    return {
        "shape": list(SHAPE),
        "steps": steps,
        "reference_audit_abs": residuals,
        "layers_tested": list(layers_list),
        "records": records,
        "elapsed_seconds": perf_counter() - t0,
    }
