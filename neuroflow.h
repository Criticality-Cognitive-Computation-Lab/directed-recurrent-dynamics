#pragma once
#include <vector>
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

// for float16 file I/O
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <cuda_fp16.h>
#include <string>
#include <cstdint>

#if defined(__linux__) && defined(NF_ENABLE_GDS) && __has_include(<cufile.h>)
#include <cufile.h>
#define NF_HAS_CUFILE 1
#else
#define NF_HAS_CUFILE 0
#endif

#define CUDA_CHECK(call)                                               \
    do                                                                 \
    {                                                                  \
        cudaError_t err = call;                                        \
        if (err != cudaSuccess)                                        \
        {                                                              \
            fprintf(stderr, "CUDA error at %s:%d code=%d(%s) \n",      \
                    __FILE__, __LINE__, err, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE);                                        \
        }                                                              \
    } while (0)

struct SimulationConfig
{
    float dt;
    int steps;
    int grid_size;

    float Cm, g_lk, V_lk, V_ex, V_in, V_th, V_rt, tau_ref;
    float ELIF_VT, ELIF_delT;
    float WE, WI, SigmaE, SigmaI, FE, FI;
    float tauE_rs, tauE_dc, tauI_rs, tauI_dc;
    float DE, DI;
    bool is_pbc;

    float A_plus, A_minus, tau_plus, tau_minus;
    bool use_stdp;

    int random_seed;

    int save_interval;
    int save_firing_rate; // Bin size for firing rate recording (-1 = disabled)
    int stable_since;     // STDP only applied after this many steps

    float decayE_rs, decayE_dc, decayI_rs, decayI_dc;
    float decay_stdp_pre, decay_stdp_post;

    float normE, normI;
    bool save_final_weights;
    bool save_v_traces;
};

struct SpikeRecord
{
    uint32_t step;
    uint32_t neuron_id;
};

class NeuroFlowCore
{
public:
    NeuroFlowCore(const SimulationConfig &cfg);
    ~NeuroFlowCore();

    void init_network();
    void set_pregen_noise(const std::vector<float> &noise_flat);
    void set_input(const std::vector<float> &input_flat, int step_offset);

    void run_steps(int n_steps, bool record_v, bool record_weights);

    std::vector<int> get_exc_indices();
    void flush_v_history_to_file(const std::string &filename);
    void setup_spike_recording(const std::string &filename, size_t buffer_capacity_records);
    void flush_spike_history_to_file(bool force_flush);
    void flush_weights_to_file_async(const std::string &filename);
    void flush_wee_to_file_async(const std::string &filename);
    void setup_firing_rate_recording(int bin_size, const std::string &filename);

    void wait_for_io_completion();
    std::vector<float> get_membrane_potentials();
    void set_initial_potentials(const std::vector<float> &init_V);
    void set_weights_from_ptr(uintptr_t d_ptr, int numel);

private:
    SimulationConfig cfg;
    int n_neurons;
    int global_step_counter; // Track total steps across all run_steps calls
    int n_exc, n_inh;
    int n_edges;

    std::vector<int> h_exc_idx;
    std::vector<int> h_inh_idx;
    std::vector<int> h_type_map;

    float *d_V, *d_ref_timer;
    float *d_gE_r, *d_gE_d, *d_gI_r, *d_gI_d;
    float *d_input_gE_r, *d_input_gE_d;
    float *d_input_gI_r, *d_input_gI_d;

    bool *d_spikes;
    int *d_type_map;
    float *d_current_input;

    float *d_pregen_noise;

    // CSR Connectivity
    int *d_csr_row_ptr;
    int *d_csr_col_ind;
    float *d_weights;
    float *d_w_min;
    float *d_w_max;

    // CSC Connectivity (for STDP)
    int *d_csc_col_ptr;
    int *d_csc_row_ind;
    int *d_csc_map;

    float *d_pre_trace;
    float *d_post_trace;
    int *spike_count_ptr;
    int *d_spike_queue;
    int *d_spike_count;

    // Trace buffers for recording
    float *d_weight_trace_buffer;
    float *d_spike_trace_buffer;
    int trace_buffer_steps;
    int spike_trace_buffer_steps;

    float *d_v_history_buffer;
    size_t v_history_buffer_capacity;

    half *d_v_history_fp16;
    size_t v_history_fp16_capacity;

    half *h_pinned_v_buffer_fp16;
    size_t pinned_v_capacity;

    int recorded_frames_in_buffer;

    // Sparse spike output
    SpikeRecord *d_spike_out_buffer;
    uint64_t *d_spike_out_count;
    size_t spike_out_capacity_records;
    bool spike_recording_enabled;
    std::string spike_output_filename;
    uint64_t spike_file_offset_bytes;
    int spike_output_fd;
    bool cufile_initialized;
#if NF_HAS_CUFILE
    CUfileHandle_t cufile_handle;
    CUfileDescr_t cufile_descr;
#endif
    SpikeRecord *h_spike_flush_buffer;

    // Firing rate recording
    int firing_rate_bin_size;
    std::string firing_rate_filename;
    unsigned short *d_spike_counts; // Device array for spike counts
    unsigned short *h_spike_counts; // Host pinned memory for spike counts
                                    // Exc->Exc connectivity
    int n_wee_edges;
    int *d_wee_edge_indices; // Indices of exc->exc edges in CSR format
    float *d_wee_weights;    // Weights for exc->exc edges

    // STDP helper mapping (global neuron index -> local exc neuron index)
    int *d_exc_to_local; // Maps global neuron idx to local exc idx (-1 if not exc)

    void build_connectivity_gpu();
    void free_gpu();

    // STDP update (called during run_steps when cfg.use_stdp is true)
    void apply_stdp();

    // for async I/O (float16)
    half *d_weights_fp16;
    half *h_io_buffer_A;
    half *h_io_buffer_B;
    bool use_buffer_A;

    std::thread io_thread;
    std::mutex io_mutex;
    std::condition_variable io_cv;
    std::atomic<bool> io_running;
    std::atomic<bool> has_pending_work;

    half *buffer_to_write;
    std::string current_filename;
    size_t current_write_size;

    cudaStream_t stream_io;

    void launch_compress_weights();
    void io_worker_loop();
    bool initialize_spike_file_io();
    void shutdown_spike_file_io();
    bool write_spike_records_direct(size_t record_count);
    bool write_spike_records_fallback(size_t record_count);
};