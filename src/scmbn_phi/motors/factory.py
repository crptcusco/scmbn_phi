from __future__ import annotations

from typing import Any

from scmbn_phi.motors.base import (
    BaseNeuralMotor,
    MotorConfigurationError,
    MotorContractError,
    NeuralMotor,
)
from scmbn_phi.motors.fhn.adapter import FHNMotorAdapter
from scmbn_phi.motors.lif.adapter import LIFMotorAdapter

__all__ = [
    "MOTOR_REGISTRY",
    "available_motors",
    "build_motor",
]

MOTOR_REGISTRY: dict[str, type[BaseNeuralMotor]] = {
    "lif": LIFMotorAdapter,
    "fhn": FHNMotorAdapter,
}


def available_motors() -> tuple[str, ...]:
    """Devuelve los identificadores de motores registrados en orden canónico."""
    return tuple(MOTOR_REGISTRY.keys())


def build_motor(
    motor: str = "lif",
    n_nodes: int = 4,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
) -> NeuralMotor:
    """Construye un motor neuronal bajo el contrato común (LIF como regla por defecto)."""
    if not isinstance(motor, str) or not motor.strip():
        raise MotorContractError("El identificador 'motor' debe ser un string no vacío.")
    if n_nodes <= 0:
        raise MotorContractError(f"n_nodes debe ser positivo; recibido {n_nodes}.")

    key = motor.strip().lower()
    adapter_cls = MOTOR_REGISTRY.get(key)
    if adapter_cls is None:
        supported = ", ".join(available_motors())
        raise ValueError(f"Motor no soportado: '{motor}'. Motores disponibles: {supported}.")

    try:
        instance = adapter_cls(n_nodes=n_nodes, params=params)
    except Exception as exc:
        raise MotorConfigurationError(
            f"Error al construir el adaptador para el motor '{key}'."
        ) from exc

    if seed is not None:
        instance.reset(seed=seed)

    if not isinstance(instance, NeuralMotor):
        raise MotorConfigurationError(
            f"El adaptador {adapter_cls.__name__} no cumple el protocolo NeuralMotor."
        )

    return instance