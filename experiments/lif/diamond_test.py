from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np

from scmbn_phi.motors import (
    MotorOutput,
    available_motors,
    build_motor,
    save_motor_output,
)

DIAMOND_NODES = 4
DIAMOND_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
)


def build_diamond_drive(
    n_nodes: int,
    n_steps: int,
    drive_amplitude: float,
    pulse_start_ms: float,
    pulse_end_ms: float,
    dt: float,
) -> np.ndarray:
    """Construye una estimulación externa sobre el nodo fuente (0) del motivo diamante."""
    drive = np.zeros((n_nodes, n_steps), dtype=float)
    times = np.arange(n_steps, dtype=float) * dt
    mask = (times >= pulse_start_ms) & (times <= pulse_end_ms)
    drive[0, mask] = float(drive_amplitude)
    return drive


def build_diamond_coupling(n_nodes: int, weight: float) -> np.ndarray:
    """Matriz de adyacencia dirigida para el diamante de 4 nodos."""
    adj = np.zeros((n_nodes, n_nodes), dtype=float)
    for src, dst in DIAMOND_EDGES:
        if src < n_nodes and dst < n_nodes:
            adj[dst, src] = float(weight)
    return adj


def motor_params_for(
    motor_kind: str,
    threshold_override: float | None,
    coupling_weight: float,
) -> dict[str, Any]:
    """Devuelve parámetros por defecto específicos para cada motor."""
    key = motor_kind.strip().lower()
    if key == "lif":
        params: dict[str, Any] = {
            "tau_m": 20.0,
            "R_m": 10.0,
            "v_reset": -70.0,
            "theta": -50.0 if threshold_override is None else float(threshold_override),
        }
        return params
    if key == "fhn":
        params = {
            "a": 0.7,
            "b": 0.8,
            "tau": 0.08,
            "threshold": 1.0 if threshold_override is None else float(threshold_override),
            "v_init": -1.2,
            "w_init": 0.0,
            "coupling_matrix": build_diamond_coupling(DIAMOND_NODES, coupling_weight),
        }
        return params
    raise ValueError(f"Motor no soportado: '{motor_kind}'.")


def run_diamond_for_motor(
    motor_kind: str,
    duration_ms: float,
    dt: float,
    delta_t: float,
    seed: int,
    drive_amplitude: float,
    pulse_start_ms: float,
    pulse_end_ms: float,
    coupling_weight: float,
    threshold_override: float | None,
    output_dir: Path,
    tag: str | None,
) -> dict[str, Any]:
    """Ejecuta el test del diamante para un motor y guarda sus artefactos separados."""
    key = motor_kind.strip().lower()
    params = motor_params_for(
        motor_kind=key,
        threshold_override=threshold_override,
        coupling_weight=coupling_weight,
    )
    motor = build_motor(motor=key, n_nodes=DIAMOND_NODES, params=params, seed=seed)

    # Estimación de pasos alineada al horizonte de simulación
    n_steps_probe = max(2, int(round(duration_ms / dt)) + (1 if key == "fhn" else 0))
    external_drive = build_diamond_drive(
        n_nodes=DIAMOND_NODES,
        n_steps=n_steps_probe,
        drive_amplitude=drive_amplitude,
        pulse_start_ms=pulse_start_ms,
        pulse_end_ms=pulse_end_ms,
        dt=dt,
    )

    output: MotorOutput = motor.run(
        duration_ms=duration_ms,
        dt=dt,
        external_drive=external_drive,
        seed=seed,
    )
    projected_trace = motor.project_phi(
        output=output,
        delta_t=delta_t,
        threshold=threshold_override,
    )

    # Actualizar traza proyectada con el delta_t solicitado para el experimento
    aligned_output = MotorOutput(
        motor=output.motor,
        n_nodes=output.n_nodes,
        dt=output.dt,
        times=output.times,
        voltages=output.voltages,
        boolean_trace=projected_trace,
        spikes=output.spikes,
        recovery=output.recovery,
        metadata={
            **output.metadata,
            "experiment": "diamond_test",
            "delta_t": float(delta_t),
            "drive_amplitude": float(drive_amplitude),
            "pulse_window_ms": [float(pulse_start_ms), float(pulse_end_ms)],
            "coupling_weight": float(coupling_weight),
            "edges": [list(e) for e in DIAMOND_EDGES],
        },
    )

    stem = f"diamond_{key}" if not tag else f"diamond_{key}_{tag}"
    npz_path = save_motor_output(aligned_output, output_dir / stem)

    summary = aligned_output.to_summary_dict()
    summary.update(
        {
            "artifact_npz": str(npz_path),
            "delta_t": float(delta_t),
            "drive_amplitude": float(drive_amplitude),
            "pulse_window_ms": [float(pulse_start_ms), float(pulse_end_ms)],
            "coupling_weight": float(coupling_weight),
            "node_active_fractions": np.mean(aligned_output.boolean_trace, axis=1).tolist(),
        }
    )

    summary_path = output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experimento motivo diamante usando la fábrica unificada build_motor."
    )
    parser.add_argument(
        "--motors",
        nargs="+",
        default=["lif"],
        choices=list(available_motors()),
        help="Uno o más motores a ejecutar (por defecto: lif).",
    )
    parser.add_argument("--duration-ms", type=float, default=50.0)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--delta-t", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drive-amplitude", type=float, default=2.5)
    parser.add_argument("--pulse-start-ms", type=float, default=5.0)
    parser.add_argument("--pulse-end-ms", type=float, default=25.0)
    parser.add_argument("--coupling-weight", type=float, default=0.15)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/diamond"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for motor_kind in args.motors:
        summary = run_diamond_for_motor(
            motor_kind=motor_kind,
            duration_ms=args.duration_ms,
            dt=args.dt,
            delta_t=args.delta_t,
            seed=args.seed,
            drive_amplitude=args.drive_amplitude,
            pulse_start_ms=args.pulse_start_ms,
            pulse_end_ms=args.pulse_end_ms,
            coupling_weight=args.coupling_weight,
            threshold_override=args.threshold,
            output_dir=args.output_dir,
            tag=args.tag,
        )
        results.append(summary)
        print(
            f"[{summary['motor']}] npz={summary['artifact_npz']} "
            f"bins={summary['n_bins']} active={summary['active_fraction']:.4f} "
            f"spikes={summary['spike_counts']}"
        )

    manifest_path = args.output_dir / (
        "manifest.json" if not args.tag else f"manifest_{args.tag}.json"
    )
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()