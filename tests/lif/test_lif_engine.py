import inspect
import numpy as np
from scmbn_phi.motors.lif.engine import LIFNetwork, phi_operator


def _build_default_params():
    sig = inspect.signature(LIFNetwork.__init__)
    param_spec = sig.parameters.get("params")
    if param_spec and param_spec.annotation is not inspect.Parameter.empty:
        ann = param_spec.annotation
        if callable(ann) and ann is not dict:
            try:
                return ann()
            except TypeError:
                pass
    return {
        "tau_m": 20.0,
        "v_rest": -65.0,
        "v_reset": -70.0,
        "v_thresh": -50.0,
        "dt": 0.1,
    }


def test_lif_network_instantiation_and_phi_binary():
    params = _build_default_params()
    net = LIFNetwork(n_nodes=3, params=params)
    assert net is not None

    spikes = np.array([0.0, 1.0, 2.5, 5.0])
    sig_phi = inspect.signature(phi_operator)
    kwargs = {}
    if "t_max" in sig_phi.parameters:
        kwargs["t_max"] = 6.0
    if "delta_t" in sig_phi.parameters:
        kwargs["delta_t"] = 1.0
    elif "dt" in sig_phi.parameters:
        kwargs["dt"] = 1.0
    bins = phi_operator(spikes, **kwargs) if kwargs else phi_operator(spikes, 6.0, 1.0)
    arr = np.asarray(bins)
    assert arr.size > 0
    assert set(np.unique(arr)).issubset({0, 1, False, True})