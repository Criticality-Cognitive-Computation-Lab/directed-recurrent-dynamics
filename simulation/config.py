from dataclasses import dataclass, field
from pathlib import Path
import torch
import numpy as np
import random
from typing import List, Optional

@dataclass
class STDPConfig:
    ## Simulation parameters
    dt: float = 0.1
    steps: int = 3000
    grid_size: int = 250
    
    ## Neurons parameters
    Cm: float = 1.0     # nF
    g_lk: float = 0.05  # μS
    V_lk: float = -70.0
    V_ex: float = 0.0
    V_in: float = -80.0
    V_th: float = -40.0
    V_rt: float = -75.625
    tau_ref: float = 5.0
    ELIF_VT: float = -60.625
    ELIF_delT: float = 6.5625

    ## Connectivity parameters
    WE: float = 0.18
    WI: float = 0.0578
    SigmaE: float = 18.0
    SigmaI: float = 9e9
    FE: float = 0.01
    FI: float = 0.01
    tauE_rs: float = 0.3
    tauI_rs: float = 0.3
    tauE_dc: float = 2.0
    tauI_dc: float = 3.0
    DE: float = 45.0
    DI: float = 45.0
    is_pbc: bool = True

    ## STDP parameters
    A_plus: float = 0.015
    A_minus: float = 0.005
    tau_plus: float = 20.0    # ms
    tau_minus: float = 30.0   # ms
    use_stdp: bool = True

    ## Experiment parameters
    random_seed: int = 42
    stable_since: int = 1500
    save_interval: int = 1
    input_cycle: int = 1000
    
    ## [NEW] Analysis Monitors (Default to False to save space)
    save_v_traces: bool = False
    save_weights: bool = True
    save_final_weights: bool = False
    save_firing_rate: int = -1  # Bin size for firing rate recording (-1 = disabled)
    
    ## Runtime holders (Do not set manually)
    patterns: list = None
    phase_ends: list = None
    I_ex: torch.Tensor = None    # nA
    init_weights: str = None
    results_dir: str = str(Path(__file__).resolve().parents[1] / "results")

    def __post_init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.n_neurons = self.grid_size ** 2
        
    def set_random_seed(self):
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if str(self.device).startswith('cuda'):
            torch.cuda.manual_seed(self.random_seed)
            torch.cuda.manual_seed_all(self.random_seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
