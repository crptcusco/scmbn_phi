from __future__ import annotations

from typing import Any
import numpy as np

from scmbn_phi.motors.base import (
    BaseNeuralMotor,
    MotorConfigurationError,
    MotorContractError,
    MotorOutput,
)
from scmbn_phi.motors.lif.engine import LIFNetwork, phi_operator

__all__ = [
    "DEFAULT_LIF_PARAMS",
    "LIFMotorAdapter",
]

DEFAULT_LIF_PARAMS: dict[str, float] = {
    "tau_m": 20.0,
    "R_m": 10.0,
    "v_reset": -70.0,
    "theta": -50.0,
}


class LIFMotorAdapter(BaseNeuralMotor):
    """Adaptador estándar (regla) para el motor LIF bajo el contrato de BaseNeuralMotor."""

    motor_name: str = "lif"

    def __init__(self, n_nodes: int, params: dict[str, Any] | None = None) -> None:
        incoming: dict[str, Any] = dict(params or {})
        if "theta" not in incoming and "v_thresh" in incoming:
            incoming["theta"] = incoming["v_thresh"]

        merged_params: dict[str, Any] = {**DEFAULT_LIF_PARAMS, **incoming}
        super().__init__(n_nodes=n_nodes, params=merged_params)
        self.network: LIFNetwork = self._build_network()

    def _build_network(self) -> LIFNetwork:
        """Instancia LIFNetwork con n_nodes y params validados."""
        required = ("v_reset", "R_m", "tau_m", "theta")
        missing = [k for k in required if k not in self.params]
        if missing:
            raise MotorConfigurationError(
                f"Faltan parámetros requeridos para LIFNetwork: {missing}."
            )
        try:
            return LIFNetwork(self.n_nodes, self.params)
        except Exception as exc:
            raise MotorConfigurationError(
                f"No se pudo instanciar LIFNetwork con n_nodes={self.n_nodes}."
            ) from exc

    def reset(self, seed: int | None = None) -> None:
        """Reinicia RNG, semilla y reconstruye la red LIF."""
        super().reset(seed=seed)
        if seed is not None and "seed" not in self.params:
            self.params["seed"] = seed
        self.network = self._build_network()

    def _extract_simulation(
        self,
        duration_ms: float,
        dt: float,
        external_drive: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Ejecuta LIFNetwork.step(t, dt, I_ext) y extrae times, voltages y spikes."""
        n_steps = max(1, int(round(duration_ms / dt)))
        times = np.arange(n_steps, dtype=float) * dt
        voltages = np.zeros((self.n_nodes, n_steps), dtype=float)

        for k in range(n_steps):
            t_curr = float(times[k])
            i_ext = (
                np.zeros(self.n_nodes, dtype=float)
                if external_drive is None
                else np.asarray(external_drive[:, k], dtype=float)
            )
            self.network.step(t_curr, float(dt), i_ext)
            voltages[:, k] = np.asarray(self.network.v, dtype=float)

        spike_lists = [
            np.sort(np.asarray(self.network.spikes[i], dtype=float))
            if i < len(self.network.spikes)
            else np.array([], dtype=float)
            for i in range(self.n_nodes)
        ]
        return times, voltages, spike_lists

    def project_phi(
        self,
        output: MotorOutput,
        delta_t: float,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Proyecta las espigas de output al espacio booleano usando phi_operator."""
        if delta_t <= 0 or not np.isfinite(delta_t):
            raise MotorContractError(f"delta_t debe ser finito y positivo; recibido {delta_t}.")

        t_max = float(output.times[-1] + output.dt) if output.times.size > 0 else float(delta_t)
        spike_source = output.spikes
        rows: list[np.ndarray] = []

        for i in range(self.n_nodes):
            sp_i = (
                np.asarray(spike_source[i], dtype=float).reshape(-1)
                if spike_source is not None and i < len(spike_source)
                else np.array([], dtype=float)
            )
            phi_i = np.asarray(phi_operator(sp_i, t_max, delta_t)).reshape(-1)
            row_i = (phi_i >= threshold).astype(int) if threshold is not None else (phi_i > 0).astype(int)
            rows.append(row_i)

        if not rows:
            return np.zeros((self.n_nodes, 0), dtype=int)

        target_bins = max(r.size for r in rows)
        aligned = [
            r if r.size == target_bins else np.concatenate([r, np.zeros(target_bins - r.size, dtype=int)])
            for r in rows
        ]
        return np.vstack(aligned)

    def run(
        self,
        duration_ms: float,
        dt: float,
        external_drive: np.ndarray | None = None,
        seed: int | None = None,
    ) -> MotorOutput:
        """Ejecuta la simulación LIF y devuelve un MotorOutput validado."""
        if duration_ms <= 0 or not np.isfinite(duration_ms):
            raise MotorContractError(f"duration_ms debe ser finito y positivo; recibido {duration_ms}.")
        if dt <= 0 or not np.isfinite(dt):
            raise MotorContractError(f"dt debe ser finito y positivo; recibido {dt}.")

        if seed is not None or self._seed is not None:
            effective_seed = seed if seed is not None else self._seed
            self.reset(seed=effective_seed)

        n_steps = max(1, int(round(duration_ms / dt)))
        validated_drive = self._validate_drive(external_drive, n_steps)

        times, voltages, spike_lists = self._extract_simulation(
            duration_ms=duration_ms,
            dt=dt,
            external_drive=validated_drive,
        )
        spikes_arr = np.empty(self.n_nodes, dtype=object)
        for i, sp in enumerate(spike_lists):
            spikes_arr[i] = sp

        output = MotorOutput(
            motor=self.motor_name,
            n_nodes=self.n_nodes,
            dt=float(dt),
            times=times,
            voltages=voltages,
            boolean_trace=np.zeros((self.n_nodes, n_steps), dtype=int),
            spikes=spikes_arr,
            recovery=None,
            metadata={
                "seed": self._seed,
                "params": dict(self.params),
                "has_external_drive": validated_drive is not None,
            },
        )
        output.boolean_trace = self.project_phi(output, delta_t=float(dt))
        return output