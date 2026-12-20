from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np

from scmbn_phi.motors import MotorOutput, align_outputs, load_motor_output


def compute_motor_metrics(output: MotorOutput) -> dict[str, Any]:
    """Calcula métricas intrínsecas de voltaje, espigas y proyección booleana Phi."""
    voltages = np.asarray(output.voltages, dtype=float)
    boolean_trace = np.asarray(output.boolean_trace, dtype=int)

    n_nodes, n_bins = boolean_trace.shape
    node_active_fractions = (
        np.mean(boolean_trace, axis=1).tolist() if n_bins > 0 else [0.0] * n_nodes
    )
    node_active_bins = (
        np.sum(boolean_trace, axis=1).tolist() if n_bins > 0 else [0] * n_nodes
    )

    if output.spikes is not None:
        spike_counts = [
            int(np.asarray(output.spikes[i]).size) if i < len(output.spikes) else 0
            for i in range(n_nodes)
        ]
    else:
        spike_counts = [0] * n_nodes

    has_recovery = output.recovery is not None
    recovery_stats: dict[str, float] | None = None
    if has_recovery and output.recovery is not None:
        rec = np.asarray(output.recovery, dtype=float)
        recovery_stats = {
            "mean": float(np.mean(rec)),
            "std": float(np.std(rec)),
            "min": float(np.min(rec)),
            "max": float(np.max(rec)),
        }

    return {
        "motor": output.motor,
        "n_nodes": int(n_nodes),
        "dt": float(output.dt),
        "n_steps_voltage": int(voltages.shape[1]) if voltages.ndim == 2 else 0,
        "n_bins_raw": int(n_bins),
        "duration_ms_estimated": float(output.times[-1] + output.dt) if output.times.size > 0 else 0.0,
        "active_fraction_raw": float(np.mean(boolean_trace)) if boolean_trace.size > 0 else 0.0,
        "node_active_bins_raw": node_active_bins,
        "node_active_fractions_raw": node_active_fractions,
        "spike_counts": spike_counts,
        "total_spikes": int(sum(spike_counts)),
        "voltage_stats": {
            "mean": float(np.mean(voltages)),
            "std": float(np.std(voltages)),
            "min": float(np.min(voltages)),
            "max": float(np.max(voltages)),
        },
        "recovery_stats": recovery_stats,
        "metadata": dict(output.metadata),
    }


def compute_aligned_metrics(
    out_a: MotorOutput,
    out_b: MotorOutput,
    trace_a: np.ndarray,
    trace_b: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Calcula métricas alineadas para cada motor y métricas cruzadas en el horizonte común."""
    n_nodes, aligned_bins = trace_a.shape
    assert trace_b.shape == (n_nodes, aligned_bins)

    diff = trace_a != trace_b
    both_active = (trace_a == 1) & (trace_b == 1)
    union_active = (trace_a == 1) | (trace_b == 1)

    hamming_distance = int(np.sum(diff))
    hamming_rate = float(np.mean(diff)) if diff.size > 0 else 0.0
    jaccard_phi = (
        float(np.sum(both_active) / np.sum(union_active))
        if np.sum(union_active) > 0
        else 1.0
    )

    per_node_agreement: list[float] = []
    per_node_jaccard: list[float] = []
    for i in range(n_nodes):
        agree_i = float(np.mean(trace_a[i] == trace_b[i])) if aligned_bins > 0 else 1.0
        union_i = int(np.sum((trace_a[i] == 1) | (trace_b[i] == 1)))
        inter_i = int(np.sum((trace_a[i] == 1) & (trace_b[i] == 1)))
        jacc_i = float(inter_i / union_i) if union_i > 0 else 1.0
        per_node_agreement.append(agree_i)
        per_node_jaccard.append(jacc_i)

    aligned_a = {
        "aligned_bins": int(aligned_bins),
        "active_fraction_aligned": float(np.mean(trace_a)) if trace_a.size > 0 else 0.0,
        "node_active_fractions_aligned": np.mean(trace_a, axis=1).tolist(),
    }
    aligned_b = {
        "aligned_bins": int(aligned_bins),
        "active_fraction_aligned": float(np.mean(trace_b)) if trace_b.size > 0 else 0.0,
        "node_active_fractions_aligned": np.mean(trace_b, axis=1).tolist(),
    }
    pair_metrics = {
        "motors": [out_a.motor, out_b.motor],
        "alignment_mode": "min",
        "raw_bins": {out_a.motor: int(out_a.n_bins), out_b.motor: int(out_b.n_bins)},
        "aligned_bins": int(aligned_bins),
        "truncated_bins": {
            out_a.motor: int(max(0, out_a.n_bins - aligned_bins)),
            out_b.motor: int(max(0, out_b.n_bins - aligned_bins)),
        },
        "hamming_distance": hamming_distance,
        "hamming_rate": hamming_rate,
        "jaccard_phi": jaccard_phi,
        "active_fraction_delta": float(
            aligned_b["active_fraction_aligned"] - aligned_a["active_fraction_aligned"]
        ),
        "per_node_agreement": per_node_agreement,
        "per_node_jaccard": per_node_jaccard,
    }
    return aligned_a, aligned_b, pair_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula y guarda métricas separadas para salidas LIF y FHN alineadas."
    )
    parser.add_argument(
        "--lif-npz",
        type=Path,
        default=Path("outputs/diamond/diamond_lif_run01_active.npz"),
        help="Ruta al archivo .npz del motor LIF.",
    )
    parser.add_argument(
        "--fhn-npz",
        type=Path,
        default=Path("outputs/diamond/diamond_fhn_run01_active.npz"),
        help="Ruta al archivo .npz del motor FHN.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/diamond/metrics"),
        help="Directorio donde se guardarán los JSON separados.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="run01_active",
        help="Etiqueta para nombrar metrics_lif_<tag>.json, metrics_fhn_<tag>.json y metrics_pair_<tag>.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    out_lif = load_motor_output(args.lif_npz)
    out_fhn = load_motor_output(args.fhn_npz)

    aligned_lif_trace, aligned_fhn_trace = align_outputs([out_lif, out_fhn], mode="min")

    metrics_lif = compute_motor_metrics(out_lif)
    metrics_fhn = compute_motor_metrics(out_fhn)

    aligned_lif, aligned_fhn, pair_metrics = compute_aligned_metrics(
        out_a=out_lif,
        out_b=out_fhn,
        trace_a=aligned_lif_trace,
        trace_b=aligned_fhn_trace,
    )

    metrics_lif["source_npz"] = str(args.lif_npz)
    metrics_lif["aligned"] = aligned_lif

    metrics_fhn["source_npz"] = str(args.fhn_npz)
    metrics_fhn["aligned"] = aligned_fhn

    pair_metrics["source_npz"] = {
        out_lif.motor: str(args.lif_npz),
        out_fhn.motor: str(args.fhn_npz),
    }

    lif_path = args.output_dir / f"metrics_lif_{args.tag}.json"
    fhn_path = args.output_dir / f"metrics_fhn_{args.tag}.json"
    pair_path = args.output_dir / f"metrics_pair_{args.tag}.json"

    lif_path.write_text(json.dumps(metrics_lif, indent=2), encoding="utf-8")
    fhn_path.write_text(json.dumps(metrics_fhn, indent=2), encoding="utf-8")
    pair_path.write_text(json.dumps(pair_metrics, indent=2), encoding="utf-8")

    print(f"Guardado LIF : {lif_path} (active_aligned={aligned_lif['active_fraction_aligned']:.4f})")
    print(f"Guardado FHN : {fhn_path} (active_aligned={aligned_fhn['active_fraction_aligned']:.4f})")
    print(
        f"Guardado PAIR: {pair_path} "
        f"(bins={pair_metrics['aligned_bins']}, hamming={pair_metrics['hamming_rate']:.4f}, "
        f"jaccard={pair_metrics['jaccard_phi']:.4f})"
    )


if __name__ == "__main__":
    main()