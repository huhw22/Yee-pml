"""Export paper data, redraw figures, or recompute individual experiments."""

from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "benchmarks"
RESULTS = ROOT / "reproduced"
GROUPS = ("wave", "static", "bunch", "layers", "timing")


def saved(use_runs=False):
    data = {}
    for name in GROUPS:
        src = ROOT / "data" / (name + ".json")
        run = RESULTS / src.name
        if use_runs and run.is_file():
            src = run
        print("Using", src.relative_to(ROOT))
        data[name] = json.loads(src.read_text(encoding="utf-8"))
    return data


def export(data, folder):
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, header, rows):
        with (folder / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(rows)

    def traces(name, header, *series):
        write(
            name, "step " + header, ((i, *row) for i, row in enumerate(zip(*series, strict=True)))
        )

    wave = data["wave"]["cases"]
    traces(
        "5.1-wave.csv",
        "matched cpml_default cpml_tuned",
        *(wave[k]["wall"]["all_steps_rel"] for k in ("matched12", "cpml_default", "cpml_tuned")),
    )
    hold = data["static"]["stationary_hold_80steps"]["single_q0p02"]
    traces(
        "5.2-static.csv", "matched cpml", hold["matched_all_steps_rel"], hold["cpml_all_steps_rel"]
    )
    bunch = data["bunch"]["cases"]
    traces(
        "5.3-bunch.csv",
        "matched cpml_zero_memory",
        *(
            [v[0] for v in bunch[k]["wall"]["all_steps_rel"]]
            for k in ("matched_six_face_compatible", "cpml_vacuum_zero_memory")
        ),
    )
    write(
        "5.3-trajectories.csv",
        "step particle x_h y_h z_h",
        (
            (n, i, *pos)
            for n, positions in enumerate(data["bunch"]["trajectories_entry"])
            for i, pos in enumerate(positions, start=1)
        ),
    )
    write(
        "5.4-layers.csv",
        "L quadrature_order entry_peak drift_peak",
        (
            (r["L"], r["quadrature_order"], r["entry_wall_max_rel"], r["drift_wall_max_rel"])
            for r in data["layers"]["records"]
        ),
    )
    rows = []
    for r in data["timing"]["records"]:
        p, ops = r["performance"], r["operation_counts"]
        rows.append(
            (
                r["L"],
                p["matched_step_median_ms"],
                p["cpml_step_median_ms"],
                p["matched_over_cpml_time_ratio"],
                ops["matched"],
                ops["cpml"],
                ops["matched"] / ops["cpml"],
                p["matched_memory_bytes"]["total_active_bytes"] / 1e6,
                p["cpml_memory_bytes"]["total_active_bytes"] / 1e6,
                p["matched_over_cpml_total_memory_ratio"],
            )
        )
    write(
        "5.4-cost.csv",
        "L matched_ms cpml_ms time_ratio matched_ops cpml_ops ops_ratio matched_MB cpml_MB memory_ratio",
        rows,
    )


def verify(folder):
    expected = sorted((ROOT / "tables").glob("*.csv"))
    if len(expected) != 6:
        raise SystemExit("Expected six archived tables.")
    for ref in expected:
        path = folder / ref.name
        if ref.read_text(encoding="utf-8") != path.read_text(encoding="utf-8"):
            raise SystemExit(f"Table differs from archive: {path.name}")
    print("All six CSV tables match the archived results.")


def figures():
    output = RESULTS / "figures"
    output.mkdir(exist_ok=True)
    for script in sorted((ROOT / "plots").glob("plot_*.py")):
        subprocess.run([sys.executable, str(script)], check=True)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "tables", "figures", *GROUPS])
    parser.add_argument("--cpu", type=int, help="logical CPU for timing on Linux")
    parser.add_argument(
        "--use-runs",
        action="store_true",
        help="use local JSON runs when rebuilding tables or figures",
    )
    args = parser.parse_args()
    key = args.action
    if args.use_runs and key not in ("tables", "figures"):
        parser.error("--use-runs requires tables or figures")
    if args.cpu is not None and key != "timing":
        parser.error("--cpu requires timing")
    RESULTS.mkdir(exist_ok=True)
    if key in ("verify", "tables", "figures"):
        folder = RESULTS / "tables"
        export(saved(args.use_runs), folder)
        print(folder)
        if key == "verify":
            verify(folder)
        elif key == "figures":
            figures()
        return

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    target = RESULTS / (key + ".json")
    if key == "timing":
        cpu = args.cpu
        if cpu is None:
            allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else {0}
            cpu = 5 if 5 in allowed else min(allowed)
        subprocess.run(
            [
                sys.executable,
                str(BENCH / "run_compiled_timing.py"),
                "--cpu",
                str(cpu),
                "--output",
                str(target),
            ],
            check=True,
        )
    else:
        sys.path.insert(0, str(BENCH))
        import charged as core
        from wave_case import run_wave

        run = {
            "wave": run_wave,
            "static": core.run_static,
            "bunch": core.run_bunch,
            "layers": core.run_layers,
        }
        result = run[key]()
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
