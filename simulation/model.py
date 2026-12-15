import torch
import torch.nn as nn
import numpy as np
import os
import time
from config import STDPConfig
import neuroflow_backend

class STDPNetwork(nn.Module):
    def __init__(self, cfg: STDPConfig, device=None):
        super().__init__()
        self.cfg = cfg
        self.device = cfg.device
        
        # Ensure input cycle aligns with save interval
        if self.cfg.steps > self.cfg.stable_since:
            assert (self.cfg.steps - self.cfg.stable_since) % self.cfg.input_cycle == 0, "Steps mismatch."
        
        # Config Mapping (Python -> CUDA)
        self.cpp_cfg = neuroflow_backend.SimulationConfig()
        for key in dir(self.cpp_cfg):
            if not key.startswith('__') and hasattr(cfg, key):
                setattr(self.cpp_cfg, key, getattr(cfg, key))

        print("[Py] Initializing C++ Backend...", flush=True)
        self.core = neuroflow_backend.NeuroFlowCore(self.cpp_cfg)
        self.core.init_network()
        print("[Py] Network Initialized.", flush=True)
        
        # Load initial potentials if specified
        if hasattr(cfg, 'init_potentials') and cfg.init_potentials is not None:
            if os.path.exists(cfg.init_potentials):
                print(f"[Py] Loading initial potentials from {cfg.init_potentials}...", flush=True)
                try:
                    v_init = np.fromfile(cfg.init_potentials, dtype=np.float32)
                    self.core.set_initial_potentials(v_init.tolist())
                except Exception as e:
                    print(f"[Py] Error loading initial potentials: {e}", flush=True)
                    exit(1)
            else:
                print(f"[Py] Warning: Init potentials file not found: {cfg.init_potentials}", flush=True)

        start_time = time.time()
        if self.cfg.init_weights is not None:
            if os.path.exists(self.cfg.init_weights):
                print(f"[Py] Loading initial weights from {self.cfg.init_weights}...", flush=True)
                try:
                    np_w = np.fromfile(self.cfg.init_weights, dtype=np.float16)
                    w_gpu = torch.from_numpy(np_w).to(torch.float32).to(self.device)
                    self.core.set_weights_from_ptr(w_gpu.data_ptr(), w_gpu.numel())
                    del np_w, w_gpu
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"[Py] Error loading weights: {e}", flush=True)
                    exit(1)
            else:
                print(f"[Py] Error: Init weights file not found: {self.cfg.init_weights}", flush=True)
                exit(1)
        print(f"[Py] Weights loaded. Time elapsed: {(time.time()-start_time):.2f}s", flush=True)
        
        torch.manual_seed(self.cfg.random_seed)
    
    def forward(self, Inp):
        torch.manual_seed(self.cfg.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.cfg.random_seed)
        
        # Handle suffixes for Replay mode (e.g. "_replay")
        suffix = getattr(self.cfg, 'file_suffix', "")
        
        # Switched from dense V_trace.bin to sparse Spikes.bin
        full_spikes_path = os.path.join(self.cfg.results_dir, f"Spikes{suffix}.bin")
        full_v_path = os.path.join(self.cfg.results_dir, f"V_trace{suffix}.bin")
        full_w_path = os.path.join(self.cfg.results_dir, f"Weights{suffix}.bin")
        final_w_path = os.path.join(self.cfg.results_dir, f"Weights_final{suffix}.bin")
        firing_rate_path = os.path.join(self.cfg.results_dir, f"Firing_rate{suffix}.bin")
        # wee_init_path = os.path.join(self.cfg.results_dir, f"WEE_init{suffix}.bin")
        # wee_final_path = os.path.join(self.cfg.results_dir, f"WEE_final{suffix}.bin")
        
        # Clean up existing files ONLY if they match the exact name (prevents deleting V_trace.bin when running replay)
        if os.path.exists(full_spikes_path):
            os.remove(full_spikes_path)
        if os.path.exists(full_v_path):
            os.remove(full_v_path)
        if os.path.exists(full_w_path):
            os.remove(full_w_path)
        if os.path.exists(final_w_path):
            os.remove(final_w_path)
        if os.path.exists(firing_rate_path):
            os.remove(firing_rate_path)
        # if os.path.exists(wee_init_path):
        #     os.remove(wee_init_path)
        # print(f"[Py] Saving Exc->Exc weights to {wee_init_path} and {wee_final_path}", flush=True)
        # if os.path.exists(wee_final_path):
        #     os.remove(wee_final_path)
        
        if self.cfg.save_v_traces:
            print(f"[Py] Saving V traces to {full_v_path}", flush=True)
        print(f"[Py] Saving sparse spikes to {full_spikes_path}", flush=True)
        if self.cfg.save_weights:
             print(f"[Py] Saving weights to {full_w_path}", flush=True)
        elif self.cfg.save_final_weights:
             print(f"[Py] Saving ONLY final weights to {final_w_path}", flush=True)
        
        # Save initial Exc->Exc weights
        # print(f"[Py] Saving initial Exc->Exc weights...", flush=True)
        # self.core.flush_wee_to_file_async(wee_init_path)
        # self.core.wait_for_io_completion()
        # print(f"[Py] Initial Exc->Exc weights saved to {wee_init_path}", flush=True)

        # Pre-allocate spike output ring buffer on device and initialize direct I/O path.
        self.core.setup_spike_recording(full_spikes_path, int(max(self.cfg.n_neurons * 16, 1 << 20)))
        
        # Setup firing rate recording if enabled
        if self.cfg.save_firing_rate > 0:
            print(f"[Py] Saving firing rates (bin size={self.cfg.save_firing_rate}) to {firing_rate_path}", flush=True)
            self.core.setup_firing_rate_recording(self.cfg.save_firing_rate, firing_rate_path)
             
        current_step = 0
        total_steps = self.cfg.steps
        
        if Inp is not None:
            Inp = Inp.to(self.device)
        
        start_time = time.time()
        
        # === Phase 1: Stabilization ===
        if self.cfg.stable_since > 0:
            chunk_size = self.cfg.stable_since
            print(f"[Py] Phase 1: Stabilizing for {chunk_size} steps...", flush=True)
            I_series = torch.zeros((chunk_size, self.cfg.n_neurons), device=self.device, dtype=torch.float32)
            self.core.set_input(I_series.flatten().tolist(), 0)
            self.core.run_steps(chunk_size, self.cfg.save_v_traces, False)
            current_step += chunk_size
            print(f"[Py] Stabilization complete. Time elapsed: {(time.time()-start_time):.2f}s", flush=True)

        # === Phase 2: Input Cycles ===
        cycle_idx = 0
        if Inp is not None:
            cycle_input = Inp.flatten().tolist()
        else:
            cycle_input = [0.0] * (self.cfg.input_cycle * self.cfg.n_neurons)
            
        while current_step < total_steps:
            chunk_size = self.cfg.input_cycle
            noise_chunk = torch.randn((chunk_size, self.cfg.n_neurons), device=self.device) * 0.005
            self.core.set_pregen_noise(noise_chunk.flatten().tolist())
            
            self.core.set_input(cycle_input, 0)
            self.core.run_steps(chunk_size, self.cfg.save_v_traces, False)
            if self.cfg.save_v_traces:
                self.core.flush_v_history_to_file(full_v_path)
            self.core.flush_spike_history_to_file(False)
            
            if self.cfg.save_weights and (cycle_idx + 1) % 10 == 0:
                self.core.flush_weights_to_file_async(full_w_path)
            
            current_step += chunk_size
            cycle_idx += 1
            print(f"  Step {current_step}/{total_steps} | {(time.time()-start_time):.2f}s", flush=True)
        
        self.core.flush_spike_history_to_file(True)

        if self.cfg.save_final_weights:
            print("[Py] Flushing final weights...", flush=True)
            self.core.flush_weights_to_file_async(final_w_path)
            self.core.wait_for_io_completion()
        
        # Save final Exc->Exc weights
        # if self.cfg.use_stdp:
        #     print("[Py] Saving final Exc->Exc weights...", flush=True)
        #     self.core.flush_wee_to_file_async(wee_final_path)
        #     self.core.wait_for_io_completion()
        #     print(f"[Py] Final Exc->Exc weights saved to {wee_final_path}", flush=True)
        
        print("[Py] Simulation finished.", flush=True)
        print("[Py] I/O Complete, saving summary...", flush=True)
       
        config_dict = self.cfg.__dict__.copy()
        if 'patterns' in config_dict:
            del config_dict['patterns']
            del config_dict['phase_ends']
            del config_dict['I_ex']

        summary = {
            "config": config_dict,
            "spike_dtype": np.dtype([("step", "u4"), ("neuron_id", "u4")]).descr,
        }
        summary_path = os.path.join(self.cfg.results_dir, f"summary{suffix}.pt")
        
        torch.save(summary, summary_path)
        print(f"[DONE] Results saved to {summary_path}", flush=True)