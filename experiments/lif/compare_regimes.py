from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

from scmbn_phi.motors import align_outputs, load_motor_output

BASE_DIR = Path("outputs/diamond")
OUT_DIR = BASE_DIR / "metrics"


def _spikes_total(output) -> int:
    if output.spikes is None:
        return 0
    return int(sum(np.asarray(sp).size for sp in output.spikes))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    runs = {
        (motor, tag): load_motor_output(BASE_DIR / f"diamond_{motor}_{tag}.npz")
        for motor in ("lif", "fhn")
        for tag in ("run01", "run01_active")
    }

    rows: list[dict[str, object]] = []
    for tag, drive in (("run01", 2.5), ("run01_active", 4.0)):
        out_lif = runs[("lif", tag)]
        out_fhn = runs[("fhn", tag)]
        lif_al, fhn_al = align_outputs([out_lif, out_fhn], mode="min")

        diff = lif_al != fhn_al
        inter = np.sum((lif_al == 1) & (fhn_al == 1))
        union = np.sum((lif_al == 1) | (fhn_al == 1))
        jaccard = float(inter / union) if union > 0 else 1.0
        hamming = float(np.mean(diff))

        for motor, raw, aligned in (
            ("lif", out_lif, lif_al),
            ("fhn", out_fhn, fhn_al),
        ):
            rows.append(
                {
                    "tag": tag,
                    "drive": drive,
                    "motor": motor,
                    "bins_raw": int(raw.n_bins),
                    "bins_aligned": int(aligned.shape[1]),
                    "active_raw": float(np.mean(raw.boolean_trace)),
                    "active_aligned": float(np.mean(aligned)),
                    "total_spikes": _spikes_total(raw),
                    "mean_voltage": float(np.mean(raw.voltages)),
                    "pair_hamming": hamming,
                    "pair_jaccard": jaccard,
                }
            )

    for motor in ("lif", "fhn"):
        r0 = next(r for r in rows if r["tag"] == "run01" and r["motor"] == motor)
        r1 = next(r for r in rows if r["tag"] == "run01_active" and r["motor"] == motor)
        rows.append(
            {
                "tag": "delta_active_vs_run01",
                "drive": 1.5,
                "motor": motor,
                "bins_raw": int(r1["bins_raw"]) - int(r0["bins_raw"]),
                "bins_aligned": int(r1["bins_aligned"]) - int(r0["bins_aligned"]),
                "active_raw": float(r1["active_raw"]) - float(r0["active_raw"]),
                "active_aligned": float(r1["active_aligned"]) - float(r0["active_aligned"]),
                "total_spikes": int(r1["total_spikes"]) - int(r0["total_spikes"]),
                "mean_voltage": float(r1["mean_voltage"]) - float(r0["mean_voltage"]),
                "pair_hamming": float(r1["pair_hamming"]) - float(r0["pair_hamming"]),
                "pair_jaccard": float(r1["pair_jaccard"]) - float(r0["pair_jaccard"]),
            }
        )

    csv_path = OUT_DIR / "comparison_run01_vs_active.csv"
    json_path = OUT_DIR / "comparison_run01_vs_active.json"

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"CSV : {csv_path}\nJSON: {json_path}")


if __name__ == "__main__":
    main()