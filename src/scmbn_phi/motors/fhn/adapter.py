from __future__ import annotations

from typing import Any
import numpy as np

from scmbn_phi.motors.base import (
    BaseNeuralMotor,
    MotorConfigurationError,
    MotorContractError,
    MotorOutput,
)
from scmbn_phi.motors.fhn.integrator import FHNIntegrator
from scmbn_phi.operators.phi_fhn import PhiMapping

__all__ = [
    "DEFAULT_FHN_PARAMS",
    "FHNMotorAdapter",
]

DEFAULT_FHN_PARAMS: dict[str, Any] = {
    "a": 0.7,
    "b": 0.8,
    "tau": 0.08,
    "threshold": 1.0,
    "v_init": -1.2,
    "w_init": 0.0,
    "coupling_matrix": None,
}


class FHNMotorAdapter(BaseNeuralMotor):
    """Adaptador para el motor FHN alineado al contrato común de BaseNeuralMotor."""

    motor_name: str = "fhn"

    def __init__(self, n_nodes: int, params: dict[str, Any] | None = None) -> None:
        merged_params: dict[str, Any] = {**DEFAULT_FHN_PARAMS, **(params or {})}
        super().__init__(n_nodes=n_nodes, params=merged_params)
        self.integrator: FHNIntegrator = self._build_integrator()
        self.phi_mapper: PhiMapping = self._build_phi_mapper(float(self.params["threshold"]))

    def _build_integrator(self) -> FHNIntegrator:
        """Instancia FHNIntegrator con los parámetros configurados."""
        try:
            return FHNIntegrator(
                a=float(self.params["a"]),
                b=float(self.params["b"]),
                tau=float(self.params["tau"]),
            )
        except Exception as exc:
            raise MotorConfigurationError(
                f"No se pudo instanciar FHNIntegrator con params={self.params}."
            ) from exc

    def _build_phi_mapper(self, threshold: float) -> PhiMapping:
        """Instancia PhiMapping con el umbral indicado."""
        try:
            return PhiMapping(threshold=float(threshold))
        except Exception as exc:
            raise MotorConfigurationError(
                f"No se pudo instanciar PhiMapping con threshold={threshold}."
            ) from exc

    def _resolve_coupling(self) -> np.ndarray | None:
        """Valida y devuelve la matriz de acoplamiento A (n_nodes x n_nodes) o None."""
        coupling = self.params.get("coupling_matrix")
        if coupling is None:
            return None
        mat = np.asarray(coupling, dtype=float)
        if mat.shape != (self.n_nodes, self.n_nodes):
            raise MotorContractError(
                f"coupling_matrix debe tener forma ({self.n_nodes}, {self.n_nodes}); "
                f"recibido {mat.shape}."
            )
        return mat

    def reset(self, seed: int | None = None) -> None:
        """Reinicia RNG, semilla y reconstruye integrador y mapeador Phi."""
        super().reset(seed=seed)
        if seed is not None and "seed" not in self.params:
            self.params["seed"] = seed
        self.integrator = self._build_integrator()
        self.phi_mapper = self._build_phi_mapper(float(self.params["threshold"]))

    def _map_voltage_row(self, v_row: np.ndarray, mapper: PhiMapping) -> np.ndarray:
        """Aplica PhiMapping a la trayectoria de voltaje de un nodo."""
        threshold = float(getattr(mapper, "threshold", self.params["threshold"]))
        mapped: Any = None

        map_to_boolean_fn = getattr(mapper, "map_to_boolean", None)
        transform_fn = getattr(mapper, "transform", None)
        map_fn = getattr(mapper, "map", None)
        project_fn = getattr(mapper, "project", None)

        if callable(map_to_boolean_fn):
            mapped = map_to_boolean_fn(v_row)
        elif callable(transform_fn):
            mapped = transform_fn(v_row)
        elif callable(map_fn):
            mapped = map_fn(v_row)
        elif callable(project_fn):
            mapped = project_fn(v_row)
        elif callable(mapper):
            mapped = mapper(v_row)
        else:
            return (v_row >= threshold).astype(int)

        arr = np.asarray(mapped).reshape(-1)
        if arr.size != v_row.size:
            return (v_row > threshold).astype(int)
        return (arr > 0).astype(int)

    def project_phi(
        self,
        output: MotorOutput,
        delta_t: float,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Proyecta output.voltages al espacio booleano (n_nodes, n_bins) usando PhiMapping."""
        if delta_t <= 0 or not np.isfinite(delta_t):
            raise MotorContractError(f"delta_t debe ser finito y positivo; recibido {delta_t}.")

        mapper = (
            self.phi_mapper
            if threshold is None
            else self._build_phi_mapper(float(threshold))
        )

        rows: list[np.ndarray] = []
        if output.times.size > 1:
            dt_obs = float(np.median(np.diff(output.times)))
            ratio = delta_t / dt_obs
            stride = int(round(ratio))
            if dt_obs > 0 and np.isclose(ratio, stride, rtol=1e-12, atol=1e-12):
                for i in range(self.n_nodes):
                    mapped_i = self._map_voltage_row(output.voltages[i], mapper)
                    rows.append(mapped_i[::stride].astype(int))
            else:
                t_end = float(output.times[-1] + output.dt)
                t_grid = np.arange(float(output.times[0]), t_end, delta_t)
                for i in range(self.n_nodes):
                    v_grid = np.interp(t_grid, output.times, output.voltages[i])
                    mapped_i = self._map_voltage_row(v_grid, mapper)
                    rows.append(mapped_i.astype(int))
        else:
            for i in range(self.n_nodes):
                mapped_i = self._map_voltage_row(output.voltages[i], mapper)
                rows.append(mapped_i.astype(int))

        if not rows:
            return np.zeros((self.n_nodes, 0), dtype=int)

        target_bins = min(r.size for r in rows)
        return np.vstack([r[:target_bins] for r in rows])

    def _integrate_trajectory(
        self,
        times: np.ndarray,
        dt: float,
        validated_drive: np.ndarray | None,
        coupling: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integra FHN usando integrate_rk4 (drive constante/nulo) o rk4_step (variable)."""
        n_steps = times.size
        v_init = np.full(self.n_nodes, float(self.params["v_init"]), dtype=float)
        w_init = np.full(self.n_nodes, float(self.params["w_init"]), dtype=float)
        initial_state = np.concatenate([v_init, w_init])

        if n_steps == 1:
            return v_init[:, None], w_init[:, None]

        if validated_drive is None:
            i_vec = np.zeros(self.n_nodes, dtype=float)
            sol = self.integrator.integrate_rk4(times, initial_state, i_vec, A=coupling)
        elif np.allclose(validated_drive, validated_drive[:, :1]):
            i_vec = np.asarray(validated_drive[:, 0], dtype=float)
            sol = self.integrator.integrate_rk4(times, initial_state, i_vec, A=coupling)
        else:
            sol = np.zeros((n_steps, 2 * self.n_nodes), dtype=float)
            sol[0] = initial_state
            state = initial_state.copy()
            for k in range(1, n_steps):
                i_step = np.asarray(validated_drive[:, k - 1], dtype=float)
                state = self.integrator.rk4_step(state, dt, i_step, coupling)
                sol[k] = state

        sol_arr = np.asarray(sol, dtype=float)
        voltages = sol_arr[:, : self.n_nodes].T
        recovery = sol_arr[:, self.n_nodes : 2 * self.n_nodes].T
        return voltages, recovery

    def run(
        self,
        duration_ms: float,
        dt: float,
        external_drive: np.ndarray | None = None,
        seed: int | None = None,
    ) -> MotorOutput:
        """Ejecuta la integración FHN y devuelve un MotorOutput validado."""
        if duration_ms <= 0 or not np.isfinite(duration_ms):
            raise MotorContractError(
                f"duration_ms debe ser finito y positivo; recibido {duration_ms}."
            )
        if dt <= 0 or not np.isfinite(dt):
            raise MotorContractError(f"dt debe ser finito y positivo; recibido {dt}.")

        if seed is not None or self._seed is not None:
            effective_seed = seed if seed is not None else self._seed
            self.reset(seed=effective_seed)

        n_steps = max(2, int(round(duration_ms / dt)) + 1)
        times = np.arange(n_steps, dtype=float) * float(dt)
        validated_drive = self._validate_drive(external_drive, n_steps)
        coupling = self._resolve_coupling()

        voltages, recovery = self._integrate_trajectory(
            times=times,
            dt=float(dt),
            validated_drive=validated_drive,
            coupling=coupling,
        )

        output = MotorOutput(
            motor=self.motor_name,
            n_nodes=self.n_nodes,
            dt=float(dt),
            times=times,
            voltages=voltages,
            boolean_trace=np.zeros((self.n_nodes, n_steps), dtype=int),
            spikes=None,
            recovery=recovery,
            metadata={
                "seed": self._seed,
                "params": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in self.params.items()
                },
                "has_external_drive": validated_drive is not None,
                "has_coupling_matrix": coupling is not None,
            },
        )
        output.boolean_trace = self.project_phi(output, delta_t=float(dt))
        return output