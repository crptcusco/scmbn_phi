from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable
import numpy as np

__all__ = [
    "MotorContractError",
    "MotorConfigurationError",
    "MotorOutput",
    "NeuralMotor",
    "BaseNeuralMotor",
    "align_outputs",
    "save_motor_output",
    "load_motor_output",
]


class MotorContractError(ValueError):
    """Error cuando una salida, entrada o proyección viola el contrato común de motores."""


class MotorConfigurationError(TypeError):
    """Error cuando la configuración o el motor subyacente no son compatibles."""


def _normalize_spikes(
    spikes: Sequence[np.ndarray | Sequence[float]] | np.ndarray | None,
    n_nodes: int,
) -> np.ndarray | None:
    """Normaliza espigas a un arreglo objeto 1D de longitud n_nodes (o None)."""
    if spikes is None:
        return None

    normalized: list[np.ndarray] = []
    for i in range(n_nodes):
        if isinstance(spikes, np.ndarray) and spikes.dtype == object:
            raw_i = spikes[i] if i < spikes.size else np.array([], dtype=float)
        elif isinstance(spikes, (list, tuple)):
            raw_i = spikes[i] if i < len(spikes) else np.array([], dtype=float)
        else:
            raw_i = np.array([], dtype=float)

        arr_i = np.asarray(raw_i, dtype=float).reshape(-1)
        normalized.append(np.sort(arr_i))

    out = np.empty(n_nodes, dtype=object)
    for i, arr_i in enumerate(normalized):
        out[i] = arr_i
    return out


@dataclass
class MotorOutput:
    """Salida unificada y validada para motores LIF y FHN bajo el mismo contrato."""

    motor: str
    n_nodes: int
    dt: float
    times: np.ndarray                      # forma (n_steps,)
    voltages: np.ndarray                   # forma (n_nodes, n_steps)
    boolean_trace: np.ndarray              # forma (n_nodes, n_bins), valores en {0, 1}
    spikes: np.ndarray | None = None       # arreglo objeto de longitud n_nodes (LIF)
    recovery: np.ndarray | None = None     # variable w u otra auxiliar (FHN/estados)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.motor = str(self.motor).strip().lower()
        if not self.motor:
            raise MotorContractError("El nombre del motor no puede estar vacío.")
        if self.n_nodes <= 0:
            raise MotorContractError(f"n_nodes debe ser positivo; recibido {self.n_nodes}.")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise MotorContractError(f"dt debe ser finito y positivo; recibido {self.dt}.")

        self.times = np.asarray(self.times, dtype=float).reshape(-1)
        self.voltages = np.asarray(self.voltages, dtype=float)
        self.boolean_trace = np.asarray(self.boolean_trace, dtype=int)

        if self.voltages.ndim != 2 or self.voltages.shape[0] != self.n_nodes:
            raise MotorContractError(
                f"voltages debe tener forma ({self.n_nodes}, n_steps); "
                f"recibido {self.voltages.shape}."
            )
        if self.times.size != self.voltages.shape[1]:
            raise MotorContractError(
                f"times ({self.times.size}) y voltages ({self.voltages.shape[1]}) "
                "no coinciden en longitud temporal."
            )

        if self.boolean_trace.size > 0:
            if self.boolean_trace.ndim != 2 or self.boolean_trace.shape[0] != self.n_nodes:
                raise MotorContractError(
                    f"boolean_trace debe tener forma ({self.n_nodes}, n_bins); "
                    f"recibido {self.boolean_trace.shape}."
                )
            uniq = set(np.unique(self.boolean_trace).tolist())
            if not uniq.issubset({0, 1}):
                raise MotorContractError(
                    f"boolean_trace debe ser binaria {{0, 1}}; encontrados {sorted(uniq)}."
                )
        else:
            self.boolean_trace = np.zeros((self.n_nodes, 0), dtype=int)

        if self.recovery is not None:
            self.recovery = np.asarray(self.recovery, dtype=float)
            if self.recovery.shape != self.voltages.shape:
                raise MotorContractError(
                    f"recovery debe tener la misma forma que voltages {self.voltages.shape}; "
                    f"recibido {self.recovery.shape}."
                )

        self.spikes = _normalize_spikes(self.spikes, self.n_nodes)
        self.metadata = dict(self.metadata)

    @classmethod
    def empty(
        cls,
        motor: str,
        n_nodes: int,
        dt: float,
        duration_ms: float,
        metadata: dict[str, Any] | None = None,
    ) -> MotorOutput:
        """Crea una salida vacía válida para preasignación o pruebas."""
        if duration_ms < 0:
            raise MotorContractError(f"duration_ms no puede ser negativo; recibido {duration_ms}.")
        n_steps = max(1, int(round(duration_ms / dt)))
        times = np.arange(n_steps, dtype=float) * dt
        voltages = np.zeros((n_nodes, n_steps), dtype=float)
        boolean_trace = np.zeros((n_nodes, n_steps), dtype=int)
        return cls(
            motor=motor,
            n_nodes=n_nodes,
            dt=dt,
            times=times,
            voltages=voltages,
            boolean_trace=boolean_trace,
            spikes=None,
            recovery=None,
            metadata=metadata or {},
        )

    @classmethod
    def from_voltages(
        cls,
        motor: str,
        voltages: np.ndarray,
        dt: float,
        threshold: float = 0.0,
        spikes: Sequence[np.ndarray | Sequence[float]] | np.ndarray | None = None,
        recovery: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MotorOutput:
        """Construye un MotorOutput binarizando voltages con un umbral directo."""
        v_arr = np.asarray(voltages, dtype=float)
        if v_arr.ndim != 2:
            raise MotorContractError(f"voltages debe ser 2D; recibido {v_arr.shape}.")
        n_nodes, n_steps = v_arr.shape
        times = np.arange(n_steps, dtype=float) * dt
        boolean_trace = (v_arr >= threshold).astype(int)
        return cls(
            motor=motor,
            n_nodes=n_nodes,
            dt=dt,
            times=times,
            voltages=v_arr,
            boolean_trace=boolean_trace,
            spikes=spikes,
            recovery=recovery,
            metadata=metadata or {},
        )

    @property
    def duration_ms(self) -> float:
        if self.times.size == 0:
            return 0.0
        return float(self.times[-1] - self.times[0]) + self.dt

    @property
    def n_steps(self) -> int:
        return int(self.voltages.shape[1])

    @property
    def n_bins(self) -> int:
        return int(self.boolean_trace.shape[1]) if self.boolean_trace.ndim == 2 else 0

    def spike_counts(self) -> list[int]:
        """Conteo de espigas por nodo (0 si el motor no produce espigas discretas)."""
        if self.spikes is None:
            return [0] * self.n_nodes
        return [int(np.asarray(self.spikes[i]).size) for i in range(self.n_nodes)]

    def align_boolean_trace(self, target_bins: int) -> np.ndarray:
        """Recorta o rellena con ceros boolean_trace a target_bins para comparaciones."""
        if target_bins < 0:
            raise MotorContractError("target_bins no puede ser negativo.")
        current = self.boolean_trace
        if current.shape[1] == target_bins:
            return current.copy()
        if current.shape[1] > target_bins:
            return current[:, :target_bins].copy()
        pad = np.zeros((self.n_nodes, target_bins - current.shape[1]), dtype=int)
        return np.hstack([current, pad])

    def to_summary_dict(self) -> dict[str, Any]:
        """Resumen serializable para logs, CSV, JSON o auditoría de corridas."""
        return {
            "motor": self.motor,
            "n_nodes": self.n_nodes,
            "dt": self.dt,
            "n_steps": self.n_steps,
            "n_bins": self.n_bins,
            "duration_ms": self.duration_ms,
            "spike_counts": self.spike_counts(),
            "mean_voltage": float(np.mean(self.voltages)) if self.voltages.size else 0.0,
            "active_fraction": float(np.mean(self.boolean_trace)) if self.boolean_trace.size else 0.0,
            "seed": self.metadata.get("seed"),
        }


def align_outputs(outputs: Sequence[MotorOutput], mode: str = "min") -> list[np.ndarray]:
    """Alinea múltiples MotorOutput en el eje temporal booleano para métricas cruzadas."""
    if not outputs:
        return []
    n_nodes = {out.n_nodes for out in outputs}
    if len(n_nodes) != 1:
        raise MotorContractError(
            "Todos los MotorOutput deben tener el mismo n_nodes; "
            f"recibidos {sorted(n_nodes)}."
        )
    lengths = [out.n_bins for out in outputs]
    if mode == "min":
        target = min(lengths)
    elif mode == "max":
        target = max(lengths)
    else:
        raise MotorContractError(f"Modo de alineación no soportado: '{mode}'. Usa 'min' o 'max'.")
    return [out.align_boolean_trace(target) for out in outputs]


def save_motor_output(output: MotorOutput, path: str | Path) -> Path:
    """Guarda un MotorOutput en formato .npz (incluye metadata en JSON)."""
    target = Path(path)
    if target.suffix != ".npz":
        target = target.with_suffix(".npz")
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "motor": np.array([output.motor]),
        "n_nodes": np.array([output.n_nodes], dtype=int),
        "dt": np.array([output.dt], dtype=float),
        "times": output.times,
        "voltages": output.voltages,
        "boolean_trace": output.boolean_trace,
        "has_spikes": np.array([output.spikes is not None]),
        "has_recovery": np.array([output.recovery is not None]),
        "metadata_json": np.array([json.dumps(output.metadata, default=str)]),
    }
    if output.spikes is not None:
        payload["spikes"] = output.spikes
    if output.recovery is not None:
        payload["recovery"] = output.recovery

    np.savez_compressed(target, **payload)
    return target


def load_motor_output(path: str | Path) -> MotorOutput:
    """Carga un MotorOutput previamente guardado con save_motor_output."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"No existe el archivo de salida: {source}")

    with np.load(source, allow_pickle=True) as data:
        motor = str(data["motor"][0])
        n_nodes = int(data["n_nodes"][0])
        dt = float(data["dt"][0])
        times = data["times"]
        voltages = data["voltages"]
        boolean_trace = data["boolean_trace"]
        has_spikes = bool(data["has_spikes"][0]) if "has_spikes" in data else False
        has_recovery = bool(data["has_recovery"][0]) if "has_recovery" in data else False
        spikes = data["spikes"] if (has_spikes and "spikes" in data) else None
        recovery = data["recovery"] if (has_recovery and "recovery" in data) else None
        metadata = (
            json.loads(str(data["metadata_json"][0]))
            if "metadata_json" in data
            else {}
        )

    return MotorOutput(
        motor=motor,
        n_nodes=n_nodes,
        dt=dt,
        times=times,
        voltages=voltages,
        boolean_trace=boolean_trace,
        spikes=spikes,
        recovery=recovery,
        metadata=metadata,
    )


@runtime_checkable
class NeuralMotor(Protocol):
    """Interfaz común que deben cumplir LIFMotorAdapter y FHNMotorAdapter."""

    motor_name: str
    n_nodes: int
    params: dict[str, Any]

    def reset(self, seed: int | None = None) -> None:
        ...

    def run(
        self,
        duration_ms: float,
        dt: float,
        external_drive: np.ndarray | None = None,
        seed: int | None = None,
    ) -> MotorOutput:
        ...

    def project_phi(
        self,
        output: MotorOutput,
        delta_t: float,
        threshold: float | None = None,
    ) -> np.ndarray:
        ...


class BaseNeuralMotor(ABC):
    """Base concreta opcional para compartir RNG, validación de drive y metadatos."""

    motor_name: str = "base"

    def __init__(self, n_nodes: int, params: dict[str, Any] | None = None) -> None:
        if n_nodes <= 0:
            raise MotorContractError(f"n_nodes debe ser positivo; recibido {n_nodes}.")
        self.n_nodes = n_nodes
        self.params: dict[str, Any] = dict(params or {})
        self._seed: int | None = None
        self._rng: np.random.Generator = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        self._seed = seed
        self._rng = np.random.default_rng(seed)

    def _validate_drive(
        self,
        external_drive: np.ndarray | None,
        n_steps: int,
    ) -> np.ndarray | None:
        if external_drive is None:
            return None
        arr = np.asarray(external_drive, dtype=float)
        if arr.ndim == 1:
            if arr.size != self.n_nodes:
                raise MotorContractError(
                    f"external_drive 1D debe tener longitud {self.n_nodes}; recibido {arr.size}."
                )
            return np.repeat(arr[:, None], n_steps, axis=1)
        if arr.shape != (self.n_nodes, n_steps):
            raise MotorContractError(
                f"external_drive debe tener forma ({self.n_nodes}, {n_steps}); "
                f"recibido {arr.shape}."
            )
        return arr

    @abstractmethod
    def run(
        self,
        duration_ms: float,
        dt: float,
        external_drive: np.ndarray | None = None,
        seed: int | None = None,
    ) -> MotorOutput:
        ...

    @abstractmethod
    def project_phi(
        self,
        output: MotorOutput,
        delta_t: float,
        threshold: float | None = None,
    ) -> np.ndarray:
        ...