import sys
import os
import numpy as np
from sklearn.metrics import mutual_info_score
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt

# Path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '..'))
from scmbn_phi.motors.lif.engine import LIFNetwork, phi_operator

# --- METRIC FUNCTIONS ---

def calculate_dwell_times(spike_times, t_max):
    """Compute inter-spike intervals (ISIs), the continuous equivalent of dwell time."""
    if len(spike_times) < 2:
        return np.array([t_max])
    return np.diff(spike_times)

def calculate_boolean_dwell_times(b_vector, delta_t):
    """Compute dwell time in discrete space (duration spent consecutively in state 0 or 1)."""
    # Find indices where state transitions occur (0 -> 1 or 1 -> 0)
    transitions = np.where(np.diff(b_vector) != 0)[0]
    if len(transitions) == 0:
        return np.array([len(b_vector) * delta_t])
    
    # State duration is the index difference multiplied by delta_t
    durations = np.diff(np.concatenate(([0], transitions, [len(b_vector)]))) * delta_t
    return durations

def compute_metrics_for_topology(delta_t=10.0, lambda_p=0.05, naive_threshold=0.5):
    """Run a simulation and return comparative metrics."""
    T_MAX = 600.0
    DT = 0.1
    steps = int(T_MAX / DT)
    params = {'tau_m': 20.0, 'v_reset': 0.0, 'theta': 1.0, 'R_m': 1.0}
    net = LIFNetwork(n_nodes=4, params=params)

    # Simulation (condensed version of diamond_test.py)
    v_history = np.zeros((4, steps))
    for i, t in enumerate(np.linspace(0, T_MAX, steps)):
        poisson_noise = np.random.random(size=4) < (lambda_p * DT)
        net.v += poisson_noise * 0.1 
        currents = np.zeros(4)
        if (t % 120) < 5: currents[0] = 25.0
        fired = net.step(t, DT, currents)
        v_history[:, i] = net.v
        
        if fired[0]:
            net.v[1] += 0.45; net.v[2] += 0.40
        if fired[1]: net.v[3] += 0.45 
        if fired[2]: net.v[3] += 0.45

    # 1. Our Phi Operator (Integrator node n4)
    b_phi = phi_operator(net.spikes[3], T_MAX, delta_t)

    # 2. Naive Thresholding (direct voltage-to-Boolean mapping)
    # Subsample at the same delta_t for a fair comparison
    subsample_step = int(delta_t / DT)
    v_subsampled = v_history[3, ::subsample_step][:len(b_phi)] 
    b_naive = (v_subsampled >= naive_threshold).astype(int)

    # --- METRIC COMPUTATION ---
    
    # A) Mutual Information (temporal fidelity relative to original pacemaker n1)
    # Map pacemaker (n1) with Phi as the "ideal reference signal"
    b_ideal_input = phi_operator(net.spikes[0], T_MAX, delta_t)
    
    # Ensure equal vector lengths
    min_len = min(len(b_ideal_input), len(b_phi), len(b_naive))
    b_ideal_input, b_phi, b_naive = b_ideal_input[:min_len], b_phi[:min_len], b_naive[:min_len]

    mi_phi = mutual_info_score(b_ideal_input, b_phi)
    mi_naive = mutual_info_score(b_ideal_input, b_naive)

    # B) Dwell-Time Distribution Error (Wasserstein Distance)
    # Compute continuous real ISIs of the integrator
    real_dwells = calculate_dwell_times(net.spikes[3], T_MAX)
    # Compute discrete dwell-time distributions for Phi and Naive
    phi_dwells = calculate_boolean_dwell_times(b_phi, delta_t)
    naive_dwells = calculate_boolean_dwell_times(b_naive, delta_t)
    
    # Wasserstein distance (lower is better)
    wd_phi = wasserstein_distance(real_dwells, phi_dwells)
    wd_naive = wasserstein_distance(real_dwells, naive_dwells)

    # C) Symbolic False Nearest Neighbors (Proxy: causal jitter / false positives)
    # An FNN event occurs here when the threshold is crossed due to noise without a real causal spike.
    # Compare discrete activations against actual spike count.
    real_spike_count = len(net.spikes[3])
    phi_activation_count = np.sum(b_phi)
    naive_activation_count = np.sum(np.diff(np.concatenate(([0], b_naive))) == 1) # Count 0 -> 1 crossings

    fnn_phi_error = abs(phi_activation_count - real_spike_count) / max(1, real_spike_count)
    fnn_naive_error = abs(naive_activation_count - real_spike_count) / max(1, real_spike_count)

    return (mi_phi, mi_naive), (wd_phi, wd_naive), (fnn_phi_error, fnn_naive_error)

# --- EXECUTION AND RESULT GENERATION ---

if __name__ == "__main__":
    print("Running comparative analysis...")
    
    # Base parameters
    delta_t = 15.0 # Same as in the paper
    lambda_p = 0.08
    
    (mi_phi, mi_naive), (wd_phi, wd_naive), (fnn_phi, fnn_naive) = compute_metrics_for_topology(delta_t=delta_t, lambda_p=lambda_p)

    # 1. Print summary table to console for quick inspection
    print("\n" + "="*50)
    print(" QUANTITATIVE METRICS TABLE (Generating LaTeX...)")
    print("="*50)
    print(f"Metric\t\t\tPhi_Operator\tNaive Threshold")
    print("-" * 50)
    print(f"Mutual Info (Bits) \t{mi_phi:.4f}\t\t{mi_naive:.4f}")
    print(f"Dwell-Time Error (W-D)\t{wd_phi:.2f}\t\t{wd_naive:.2f}")
    print(f"Topology Error (FNN) \t{fnn_phi:.1%}\t\t{fnn_naive:.1%}")
    print("="*50)

    # 2. Automatic LaTeX table generation
    latex_code = f"""\\begin{{table}}[ht]
\\centering
\\caption{{Quantitative Performance Metrics ($\\Delta t = {delta_t}ms$, Poisson Noise $\\lambda = {lambda_p}$)}}
\\label{{tab:quantitative_metrics}}
\\begin{{tabular}}{{@{{}}lcc@{{}}}}
\\toprule
\\textbf{{Metric}} & \\textbf{{$\\Phi_{{\\Delta t}}$ (Ours)}} & \\textbf{{Naive Thresholding}} \\\\ \\midrule
Mutual Information $\\uparrow$ & {mi_phi:.4f} & {mi_naive:.4f} \\\\
Dwell-Time Error (W.D.) $\\downarrow$ & {wd_phi:.2f} & {wd_naive:.2f} \\\\
Topology Error (FNN Proxy) $\\downarrow$ & {fnn_phi*100:.1f}\\% & {fnn_naive*100:.1f}\\% \\\\ \\bottomrule
\\end{{tabular}}
\\end{{table}}
"""

    # 3. Save .tex file to results/ directory
    results_dir = os.path.join(BASE_DIR, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    tex_path = os.path.join(results_dir, 'quantitative_metrics.tex')
    
    with open(tex_path, 'w') as f:
        f.write(latex_code)
        
    print(f"\nSuccess! LaTeX file generated at: {tex_path}")
    print("You can include it in your document using: \\input{results/quantitative_metrics.tex}")