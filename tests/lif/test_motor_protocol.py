from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from scmbn_phi.motors import (
    MotorContractError,
    MotorOutput,
    NeuralMotor,
    align_outputs,
    available_motors,
    build_motor,
    load_motor_output,
    save_motor_output,
)

def test_available_motors_and_default_rule() -> None:
    motors = available_motors()
    assert "lif" in motors
    assert "fhn" in motors

    default_motor = build_motor(n_nodes=3, seed=7)
    assert isinstance(default_motor, NeuralMotor)
    out = default_motor.run(duration_ms=10.0, dt=0.5)
    assert out.motor == "lif"


@pytest.mark.parametrize("motor_kind", ["lif", "fhn"])
def test_motor_contract_and_shapes(motor_kind: str) -> None:
    n_nodes = 4
    dt = 0.5
    duration_ms = 10.0

    motor = build_motor(motor_kind, n_nodes=n_nodes, seed=42)
    assert isinstance(motor, NeuralMotor)

    out = motor.run(duration_ms=duration_ms, dt=dt)
    assert isinstance(out, MotorOutput)
    assert out.motor == motor_kind
    assert out.n_nodes == n_nodes
    assert out.dt == pytest.approx(dt)
    assert out.voltages.shape[0] == n_nodes
    assert out.times.shape == (out.voltages.shape[1],)
    assert out.boolean_trace.shape[0] == n_nodes
    assert set(np.unique(out.boolean_trace).tolist()).issubset({0, 1})

    if motor_kind == "lif":
        assert out.spikes is not None
        assert len(out.spikes) == n_nodes
        assert out.recovery is None
    else:
        assert out.spikes is None
        assert out.recovery is not None
        assert out.recovery.shape == out.voltages.shape


@pytest.mark.parametrize("motor_kind", ["lif", "fhn"])
def test_reset_reproducibility_and_invalid_inputs(motor_kind: str) -> None:
    motor = build_motor(motor_kind, n_nodes=3, seed=123)
    out_a = motor.run(duration_ms=8.0, dt=0.5, seed=123)
    out_b = motor.run(duration_ms=8.0, dt=0.5, seed=123)

    np.testing.assert_allclose(out_a.voltages, out_b.voltages)
    np.testing.assert_array_equal(out_a.boolean_trace, out_b.boolean_trace)

    with pytest.raises(MotorContractError):
        motor.run(duration_ms=0.0, dt=0.5)

    with pytest.raises(MotorContractError):
        motor.run(duration_ms=5.0, dt=0.5, external_drive=np.ones(99))


def test_align_outputs_between_lif_and_fhn() -> None:
    out_lif = build_motor("lif", n_nodes=4, seed=42).run(duration_ms=10.0, dt=0.5)
    out_fhn = build_motor("fhn", n_nodes=4, seed=42).run(duration_ms=10.0, dt=0.5)

    aligned_min = align_outputs([out_lif, out_fhn], mode="min")
    target_min = min(out_lif.n_bins, out_fhn.n_bins)
    assert len(aligned_min) == 2
    assert aligned_min[0].shape == (4, target_min)
    assert aligned_min[1].shape == (4, target_min)

    aligned_max = align_outputs([out_lif, out_fhn], mode="max")
    target_max = max(out_lif.n_bins, out_fhn.n_bins)
    assert aligned_max[0].shape == (4, target_max)
    assert aligned_max[1].shape == (4, target_max)

    padded = out_lif.align_boolean_trace(target_max + 3)
    assert padded.shape == (4, target_max + 3)
    assert set(np.unique(padded).tolist()).issubset({0, 1})

    with pytest.raises(MotorContractError):
        align_outputs([out_lif, out_fhn], mode="invalid")


def test_align_outputs_rejects_different_node_counts() -> None:
    out_two = MotorOutput(
        motor="lif",
        n_nodes=2,
        dt=0.5,
        times=np.array([0.0, 0.5]),
        voltages=np.zeros((2, 2)),
        boolean_trace=np.zeros((2, 2), dtype=int),
    )
    out_three = MotorOutput(
        motor="fhn",
        n_nodes=3,
        dt=0.5,
        times=np.array([0.0, 0.5]),
        voltages=np.zeros((3, 2)),
        boolean_trace=np.zeros((3, 2), dtype=int),
    )

    with pytest.raises(MotorContractError, match="mismo n_nodes"):
        align_outputs([out_two, out_three])


def test_fhn_project_phi_rejects_exact_threshold() -> None:
    motor = build_motor("fhn", n_nodes=1, params={"threshold": 1.0})
    output = MotorOutput(
        motor="fhn",
        n_nodes=1,
        dt=0.5,
        times=np.array([0.0, 0.5]),
        voltages=np.array([[1.0, 2.0]]),
        boolean_trace=np.zeros((1, 2), dtype=int),
    )

    projected = motor.project_phi(output, delta_t=0.5)
    np.testing.assert_array_equal(projected, np.array([[0, 1]]))


def test_fhn_project_phi_interpolates_non_multiple_delta_t() -> None:
    motor = build_motor("fhn", n_nodes=1, params={"threshold": 0.5})
    output = MotorOutput(
        motor="fhn",
        n_nodes=1,
        dt=0.5,
        times=np.array([0.0, 0.5, 1.0, 1.5, 2.0]),
        voltages=np.array([[0.0, 0.0, 1.0, 1.0, 2.0]]),
        boolean_trace=np.zeros((1, 5), dtype=int),
    )

    projected = motor.project_phi(output, delta_t=0.75)
    np.testing.assert_array_equal(projected, np.array([[0, 0, 1, 1]]))


@pytest.mark.parametrize("motor_kind", ["lif", "fhn"])
def test_npz_persistence_roundtrip(tmp_path: Path, motor_kind: str) -> None:
    params = {"theta": -55.0} if motor_kind == "lif" else {"threshold": 0.5}
    motor = build_motor(motor_kind, n_nodes=3, params=params, seed=21)
    out = motor.run(duration_ms=10.0, dt=0.5)

    saved_path = save_motor_output(out, tmp_path / f"{motor_kind}_run")
    assert saved_path.exists()

    loaded = load_motor_output(saved_path)
    out_summary = out.to_summary_dict()
    loaded_summary = loaded.to_summary_dict()
    assert loaded_summary["mean_voltage"] == pytest.approx(
        out_summary["mean_voltage"], rel=1e-12, abs=1e-12
    )
    out_summary.pop("mean_voltage")
    loaded_summary.pop("mean_voltage")
    assert loaded_summary == out_summary
    np.testing.assert_allclose(loaded.voltages, out.voltages)
    np.testing.assert_array_equal(loaded.boolean_trace, out.boolean_trace)

    if out.recovery is not None:
        assert loaded.recovery is not None
        np.testing.assert_allclose(loaded.recovery, out.recovery)
    if out.spikes is not None:
        assert loaded.spikes is not None
        for i in range(out.n_nodes):
            np.testing.assert_allclose(loaded.spikes[i], out.spikes[i])

def test_lif_v_thresh_alias_overrides_default_theta() -> None:
    motor_alias = build_motor("lif", n_nodes=2, params={"v_thresh": -40.0}, seed=42)
    motor_theta = build_motor("lif", n_nodes=2, params={"theta": -40.0}, seed=42)

    assert motor_alias.params["theta"] == pytest.approx(-40.0)

    out_alias = motor_alias.run(duration_ms=10.0, dt=0.5)
    out_theta = motor_theta.run(duration_ms=10.0, dt=0.5)

    np.testing.assert_allclose(out_alias.voltages, out_theta.voltages)
    np.testing.assert_array_equal(out_alias.boolean_trace, out_theta.boolean_trace)


def test_lif_explicit_theta_wins_over_v_thresh() -> None:
    motor = build_motor(
        "lif",
        n_nodes=2,
        params={"theta": -55.0, "v_thresh": -40.0},
        seed=42,
    )
    assert motor.params["theta"] == pytest.approx(-55.0)

from scmbn_phi.motors.lif.adapter import LIFMotorAdapter

def test_lif_reset_preserves_theta_resolved_from_v_thresh() -> None:
    motor = build_motor("lif", n_nodes=2, params={"v_thresh": -40.0}, seed=42)
    assert isinstance(motor, LIFMotorAdapter)
    assert motor.params["theta"] == pytest.approx(-40.0)
    assert motor.network.params["theta"] == pytest.approx(-40.0)

    out_before = motor.run(duration_ms=10.0, dt=0.5, seed=42)

    motor.reset(seed=99)
    assert motor.params["theta"] == pytest.approx(-40.0)
    assert motor.network.params["theta"] == pytest.approx(-40.0)

    out_after = motor.run(duration_ms=10.0, dt=0.5, seed=99)
    assert out_after.metadata["params"]["theta"] == pytest.approx(-40.0)

    motor_ref = build_motor("lif", n_nodes=2, params={"theta": -40.0}, seed=99)
    assert isinstance(motor_ref, LIFMotorAdapter)
    out_ref = motor_ref.run(duration_ms=10.0, dt=0.5, seed=99)

    np.testing.assert_allclose(out_before.voltages, out_after.voltages)
    np.testing.assert_allclose(out_after.voltages, out_ref.voltages)
    np.testing.assert_array_equal(out_after.boolean_trace, out_ref.boolean_trace)