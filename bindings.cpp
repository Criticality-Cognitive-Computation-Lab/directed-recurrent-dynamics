#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include "neuroflow.h"

namespace py = pybind11;

PYBIND11_MODULE(neuroflow_backend, m)
{
     m.doc() = "GPU-Accelerated Spiking Neural Network Backend";

     py::class_<SimulationConfig>(m, "SimulationConfig")
         .def(py::init<>())
         // Simulation parameters
         .def_readwrite("dt", &SimulationConfig::dt)
         .def_readwrite("steps", &SimulationConfig::steps)
         .def_readwrite("grid_size", &SimulationConfig::grid_size)
         // Neuron parameters
         .def_readwrite("Cm", &SimulationConfig::Cm)
         .def_readwrite("g_lk", &SimulationConfig::g_lk)
         .def_readwrite("V_lk", &SimulationConfig::V_lk)
         .def_readwrite("V_ex", &SimulationConfig::V_ex)
         .def_readwrite("V_in", &SimulationConfig::V_in)
         .def_readwrite("V_th", &SimulationConfig::V_th)
         .def_readwrite("V_rt", &SimulationConfig::V_rt)
         .def_readwrite("tau_ref", &SimulationConfig::tau_ref)
         .def_readwrite("ELIF_VT", &SimulationConfig::ELIF_VT)
         .def_readwrite("ELIF_delT", &SimulationConfig::ELIF_delT)
         // Connectivity parameters
         .def_readwrite("WE", &SimulationConfig::WE)
         .def_readwrite("WI", &SimulationConfig::WI)
         .def_readwrite("SigmaE", &SimulationConfig::SigmaE)
         .def_readwrite("SigmaI", &SimulationConfig::SigmaI)
         .def_readwrite("FE", &SimulationConfig::FE)
         .def_readwrite("FI", &SimulationConfig::FI)
         .def_readwrite("tauE_rs", &SimulationConfig::tauE_rs)
         .def_readwrite("tauE_dc", &SimulationConfig::tauE_dc)
         .def_readwrite("tauI_rs", &SimulationConfig::tauI_rs)
         .def_readwrite("tauI_dc", &SimulationConfig::tauI_dc)
         .def_readwrite("DE", &SimulationConfig::DE)
         .def_readwrite("DI", &SimulationConfig::DI)
         .def_readwrite("is_pbc", &SimulationConfig::is_pbc)
         // STDP parameters
         .def_readwrite("A_plus", &SimulationConfig::A_plus)
         .def_readwrite("A_minus", &SimulationConfig::A_minus)
         .def_readwrite("tau_plus", &SimulationConfig::tau_plus)
         .def_readwrite("tau_minus", &SimulationConfig::tau_minus)
         .def_readwrite("use_stdp", &SimulationConfig::use_stdp)
         // Experiment parameters
         .def_readwrite("random_seed", &SimulationConfig::random_seed)
         .def_readwrite("save_interval", &SimulationConfig::save_interval)
         .def_readwrite("save_firing_rate", &SimulationConfig::save_firing_rate)
         .def_readwrite("save_final_weights", &SimulationConfig::save_final_weights)
         .def_readwrite("save_v_traces", &SimulationConfig::save_v_traces)
         .def_readwrite("stable_since", &SimulationConfig::stable_since);

     py::class_<NeuroFlowCore>(m, "NeuroFlowCore")
         .def(py::init<const SimulationConfig &>())
         .def("init_network", &NeuroFlowCore::init_network)
         .def("get_membrane_potentials", &NeuroFlowCore::get_membrane_potentials)
         .def("set_input", &NeuroFlowCore::set_input)
         .def("run_steps", &NeuroFlowCore::run_steps,
              py::arg("n_steps"), py::arg("record_v"), py::arg("record_weights"))
         .def("flush_v_history_to_file", &NeuroFlowCore::flush_v_history_to_file)
         .def("setup_spike_recording", &NeuroFlowCore::setup_spike_recording,
              py::arg("filename"), py::arg("buffer_capacity_records"))
         .def("flush_spike_history_to_file", &NeuroFlowCore::flush_spike_history_to_file,
              py::arg("force_flush"))
         .def("setup_firing_rate_recording", &NeuroFlowCore::setup_firing_rate_recording,
              py::arg("bin_size"), py::arg("filename"))
         .def("flush_wee_to_file_async", &NeuroFlowCore::flush_wee_to_file_async)
         .def("flush_weights_to_file_async", &NeuroFlowCore::flush_weights_to_file_async)
         .def("wait_for_io_completion", &NeuroFlowCore::wait_for_io_completion)
         .def("set_pregen_noise", &NeuroFlowCore::set_pregen_noise)
         .def("get_exc_indices", &NeuroFlowCore::get_exc_indices)
         .def("set_weights_from_ptr", &NeuroFlowCore::set_weights_from_ptr,
              py::arg("d_ptr"), py::arg("numel"))
         .def("set_initial_potentials", &NeuroFlowCore::set_initial_potentials, py::arg("init_V"));
}