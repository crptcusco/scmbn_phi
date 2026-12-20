import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '..'))
from scmbn_phi.motors.lif.engine import LIFNetwork, phi_operator

# --- 1. CONFIGURATION ---
T_MAX = 600.0   # ms
DT = 0.1        # Time step
DELTA_T = 10.0  # Boolean window (reduced to show finer detail)
steps = int(T_MAX / DT)

params = {'tau_m': 20.0, 'v_reset': 0.0, 'theta': 1.0, 'R_m': 1.0}
net = LIFNetwork(n_nodes=4, params=params)

# Storage for membrane voltage traces
v_history = np.zeros((4, steps))
time_axis = np.linspace(0, T_MAX, steps)

# --- 2. SIMULATION ---
for i, t in enumerate(time_axis):
    # --- POISSON NOISE ADJUSTMENT ---
    # lambda_p is the firing rate (spikes/ms). 0.05 corresponds to ~50 spikes per second.
    lambda_p = 0.05 
    # Generate a Poisson noise mask: 1 (True) if noise occurs in this DT, 0 (False) otherwise.
    poisson_noise = np.random.random(size=4) < (lambda_p * DT)

    # If a noise "spike" occurs, apply a small voltage kick
    net.v += poisson_noise * 0.1  # 0.1 mV per random input
    
    currents = np.zeros(4)
    # --- LOOP ADJUSTMENTS ---
    if (t % 120) < 5:  # Reduced pulse duration from 15 ms to 5 ms
        currents[0] = 25.0 # Strong, very brief input pulse
    
    fired = net.step(t, DT, currents)
    v_history[:, i] = net.v
    
    # 2. Break synaptic weight symmetry
    # If n2 and n3 have different weights, they will not always fire simultaneously
    if fired[0]:
        net.v[1] += 0.45  # Lower weight so it needs a bit more autonomous buildup
        net.v[2] += 0.40
        
    # 3. Coincidence detection rule for n4
    # n4 requires BOTH (2 and 3) to contribute in order to reach the 1.0 threshold
    if fired[1]: net.v[3] += 0.45 
    if fired[2]: net.v[3] += 0.45

print(f"Detected spikes: {[len(s) for s in net.spikes]}")

# --- 3. BOOLEAN PROCESSING ---
boolean_matrix = []
for i in range(4):
    b_vec = phi_operator(net.spikes[i], T_MAX, DELTA_T)
    boolean_matrix.append(b_vec)

# --- 4. TRIPLE VISUALIZATION ---
# Use subplots with height_ratios so the first panel is twice as tall
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), 
                                     gridspec_kw={'height_ratios': [2, 1, 1]})

# PANEL 1: Membrane Potential (Voltage Traces)
ax1.plot(time_axis, v_history[0], label='n1 (Pacemaker)', color='C0', lw=1.2, alpha=0.8)
ax1.plot(time_axis, v_history[3], label='n4 (Integrator)', color='C3', lw=1.5)
ax1.axhline(y=1.0, color='red', linestyle='--', alpha=0.6, label='Threshold')
ax1.set_ylabel("Voltage $V_m(t)$")
ax1.set_title("Continuous Dynamics: Membrane Potential (Temporal Summation)")
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, T_MAX)

# PANEL 2: Raster Plot (Spike Events)
for i in range(4):
    if len(net.spikes[i]) > 0:
        ax2.vlines(net.spikes[i], i + 0.6, i + 1.4, color=f'C{i}', lw=2)
ax2.set_yticks([1, 2, 3, 4])
ax2.set_yticklabels(['n1', 'n2', 'n3', 'n4'])
ax2.set_ylabel("Neuron Index")
ax2.set_title("Event Dynamics: Spike Raster Plot")
ax2.set_xlim(0, T_MAX)
ax2.grid(True, axis='x', alpha=0.2)

# PANEL 3: Boolean Matrix (CBN Mapping)
ax3.imshow(boolean_matrix, aspect='auto', cmap='binary', origin='lower', extent=[0, T_MAX, 0.5, 4.5])
ax3.set_yticks([1, 2, 3, 4])
ax3.set_yticklabels(['n1', 'n2', 'n3', 'n4'])
ax3.set_title(rf"Discrete Dynamics: Boolean Mapping $\Phi$ ($\Delta t = {DELTA_T}ms$)")
ax3.set_xlabel("Time (ms)")
ax3.set_xlim(0, T_MAX)

plt.tight_layout()
save_path = os.path.join(BASE_DIR, '..', 'results', 'diamond_validation.png')
plt.savefig(save_path, dpi=300)
print(f"Scientific figure saved to: {save_path}")