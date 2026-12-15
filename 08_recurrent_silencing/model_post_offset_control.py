#!/usr/bin/env python3
"""Single-trial NeuroFlow wrapper for post-offset E->E silencing.

The compensating input is a positive lognormal stochastic current, sampled
independently for every neuron and time step. Its E- and I-population means are
calibrated separately for every trained network. The intact and silenced trials
share initial conditions, stimulus, and the ordinary background-noise seed.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import neuroflow_backend

from control_analysis_utils import CONTROL_VERSION


class PostOffsetControlNetwork(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.cpp_cfg = neuroflow_backend.SimulationConfig()
        for key in dir(self.cpp_cfg):
            if not key.startswith("__") and hasattr(cfg, key):
                setattr(self.cpp_cfg, key, getattr(cfg, key))

        print("[Py] Initializing C++ backend...", flush=True)
        self.core = neuroflow_backend.NeuroFlowCore(self.cpp_cfg)
        self.core.init_network()
        print("[Py] Network initialized.", flush=True)

        self.full_weights = self._load_weights(Path(cfg.init_weights), "full")
        self.silenced_weights = None
        if str(cfg.ee_silence_mode) in {"post_offset", "all"}:
            self.silenced_weights = self._load_weights(Path(cfg.silenced_weights), "E->E-silenced")
            if self.full_weights.numel() != self.silenced_weights.numel():
                raise ValueError("full and silenced weight files have different lengths")
        self._set_full()

        grid = int(cfg.grid_size)
        idx = torch.arange(grid * grid, device=self.device)
        row = idx // grid
        col = idx % grid
        inhibitory = ((row % 2) == 1) & ((col % 2) == 1)
        self.exc_mask = ~inhibitory
        self.inh_mask = inhibitory
        self.n_exc = int(self.exc_mask.sum().item())
        self.n_inh = int(self.inh_mask.sum().item())

    def _load_weights(self, path: Path, label: str) -> torch.Tensor:
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        print(f"[Py] Loading {label} weights: {path}", flush=True)
        arr = np.fromfile(path, dtype=np.float16)
        tensor = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32)
        del arr
        torch.cuda.empty_cache()
        print(f"[Py] {label} weights: {tensor.numel():,} values", flush=True)
        return tensor

    def _set_full(self) -> None:
        self.core.set_weights_from_ptr(self.full_weights.data_ptr(), self.full_weights.numel())

    def _set_silenced(self) -> None:
        if self.silenced_weights is None:
            raise RuntimeError("silenced weights were not loaded")
        self.core.set_weights_from_ptr(self.silenced_weights.data_ptr(), self.silenced_weights.numel())

    def _positive_stochastic_drive(self, base: torch.Tensor) -> torch.Tensor:
        """Add independent positive lognormal current to E and I neurons.

        For z~N(0,1), exp(sigma*z-sigma^2/2) has expectation one. Therefore
        drive_mean_e and drive_mean_i are the expected current amplitudes, while
        sigma controls temporal/cell-to-cell fluctuations without adding a
        deterministic spatial pattern.
        """
        out = base.clone()
        sigma = float(self.cfg.drive_log_sigma)
        drive_seed = int(self.cfg.random_seed) + int(self.cfg.drive_seed_offset)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(drive_seed % (2**63 - 1))
        correction = -0.5 * sigma * sigma
        n_time = int(out.shape[0])

        mean_e = float(self.cfg.drive_mean_e)
        if mean_e > 0:
            z_e = torch.randn((n_time, self.n_exc), device=self.device, generator=generator)
            drive_e = torch.exp(sigma * z_e + correction).mul_(mean_e)
            out[:, self.exc_mask] += drive_e
            del z_e, drive_e

        mean_i = float(self.cfg.drive_mean_i)
        if mean_i > 0:
            z_i = torch.randn((n_time, self.n_inh), device=self.device, generator=generator)
            drive_i = torch.exp(sigma * z_i + correction).mul_(mean_i)
            out[:, self.inh_mask] += drive_i
            del z_i, drive_i
        return out

    def _run_chunk(self, input_chunk: torch.Tensor, noise_chunk: torch.Tensor, *, silenced: bool) -> None:
        if input_chunk.shape[0] == 0:
            return
        self._set_silenced() if silenced else self._set_full()
        self.core.set_pregen_noise(noise_chunk.flatten().tolist())
        self.core.set_input(input_chunk.flatten().tolist(), 0)
        self.core.run_steps(int(input_chunk.shape[0]), bool(self.cfg.save_v_traces), False)

    @torch.no_grad()
    def forward(self, inp: torch.Tensor | None) -> None:
        suffix = getattr(self.cfg, "file_suffix", "")
        out_dir = Path(self.cfg.results_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        spikes_path = out_dir / f"Spikes{suffix}.bin"
        v_path = out_dir / f"V_trace{suffix}.bin"
        summary_path = out_dir / f"summary{suffix}.pt"
        for path in (spikes_path, v_path, summary_path):
            path.unlink(missing_ok=True)

        self.core.setup_spike_recording(str(spikes_path), int(max(self.cfg.n_neurons * 16, 1 << 20)))
        if int(self.cfg.save_firing_rate) > 0:
            self.core.setup_firing_rate_recording(
                int(self.cfg.save_firing_rate), str(out_dir / f"Firing_rate{suffix}.bin")
            )

        start = time.time()
        self._set_full()
        stable = int(self.cfg.stable_since)
        if stable > 0:
            zero = torch.zeros((stable, self.cfg.n_neurons), device=self.device, dtype=torch.float32)
            self.core.set_input(zero.flatten().tolist(), 0)
            self.core.run_steps(stable, bool(self.cfg.save_v_traces), False)
            print(f"[Py] stabilization complete ({stable} steps)", flush=True)

        cycle = int(self.cfg.input_cycle)
        if int(self.cfg.steps) != stable + cycle:
            raise ValueError("This control requires exactly one independent trial per process")
        if inp is None:
            cycle_input = torch.zeros((cycle, self.cfg.n_neurons), device=self.device, dtype=torch.float32)
        else:
            cycle_input = inp.to(self.device, dtype=torch.float32)
            if cycle_input.shape != (cycle, self.cfg.n_neurons):
                raise ValueError(f"input shape {cycle_input.shape} != {(cycle, self.cfg.n_neurons)}")

        # Dedicated generator makes the ordinary background-noise realization
        # independent of whether compensating stochastic drive is generated.
        noise_generator = torch.Generator(device=self.device)
        noise_generator.manual_seed(int(self.cfg.random_seed) % (2**63 - 1))
        noise = torch.randn((cycle, self.cfg.n_neurons), device=self.device, generator=noise_generator) * 0.005

        mode = str(self.cfg.ee_silence_mode)
        cue_offset = int(getattr(self.cfg, "cue_offset_steps", cycle))
        if mode == "post_offset":
            if not (0 < cue_offset < cycle):
                raise ValueError(f"post_offset mode needs 0 < cue_offset < cycle; got {cue_offset}/{cycle}")
            self._run_chunk(cycle_input[:cue_offset], noise[:cue_offset], silenced=False)
            hidden = self._positive_stochastic_drive(cycle_input[cue_offset:])
            self._run_chunk(hidden, noise[cue_offset:], silenced=True)
        elif mode == "none":
            self._run_chunk(cycle_input, noise, silenced=False)
        elif mode == "all":
            driven = self._positive_stochastic_drive(cycle_input)
            self._run_chunk(driven, noise, silenced=True)
        else:
            raise ValueError(f"unknown ee_silence_mode={mode}")

        self.core.flush_spike_history_to_file(True)
        if bool(self.cfg.save_v_traces):
            self.core.flush_v_history_to_file(str(v_path))
        self._set_full()

        config_dict = self.cfg.__dict__.copy()
        for key in ("patterns", "phase_ends", "I_ex"):
            config_dict.pop(key, None)
        torch.save(
            {
                "config": config_dict,
                "spike_dtype": np.dtype([("step", "u4"), ("neuron_id", "u4")]).descr,
                "control": {
                    "version": CONTROL_VERSION,
                    "mode": mode,
                    "independent_trials_per_process": 1,
                    "intervention": (
                        "E->E recurrent weights set to zero only after cue offset"
                        if mode == "post_offset" else "intact recurrent weights throughout the trial"
                    ),
                    "drive_distribution": "positive_lognormal_current_independent_by_neuron_and_step",
                    "drive_mean_e": float(self.cfg.drive_mean_e),
                    "drive_mean_i": float(self.cfg.drive_mean_i),
                    "drive_log_sigma": float(self.cfg.drive_log_sigma),
                    "drive_seed": int(self.cfg.random_seed) + int(self.cfg.drive_seed_offset),
                    "paired_background_noise_seed": int(self.cfg.random_seed),
                },
            },
            summary_path,
        )
        print(f"[DONE] {summary_path}; elapsed={time.time() - start:.1f}s", flush=True)
