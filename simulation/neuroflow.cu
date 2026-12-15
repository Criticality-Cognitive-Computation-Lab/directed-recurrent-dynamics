#include "neuroflow.h"
#include <random>
#include <cmath>
#include <algorithm>
#include <vector>
#include <map>
#include <set>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#endif

#include <thrust/device_vector.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>

#ifndef M_E
#define M_E 2.71828182845904523536
#endif

// Using float 16 for output, to accelerate file I/O and save disk space
__device__ __forceinline__ unsigned short atomicAdd(unsigned short *address, unsigned short val)
{
    unsigned int *base_address = (unsigned int *)((size_t)address & ~2);
    unsigned int long_val = ((size_t)address & 2) ? ((unsigned int)val << 16) : (unsigned int)val;
    unsigned int long_old = atomicAdd(base_address, long_val);
    if ((size_t)address & 2)
    {
        return (unsigned short)(long_old >> 16);
    }
    else
    {
        return (unsigned short)(long_old & 0xffff);
    }
}

__constant__ SimulationConfig d_cfg_const;
static_assert(sizeof(SpikeRecord) == 8, "SpikeRecord must be 8 bytes");

__global__ void k_compress_weights(int n, const float *__restrict__ src, half *__restrict__ dst)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        dst[idx] = __float2half(src[idx]);
    }
}

__global__ void k_reset_spike_out_counter(uint64_t *__restrict__ counter)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        *counter = 0ULL;
    }
}

// Extract WEE weights from main weights array using edge indices
__global__ void k_extract_wee_weights(
    int n_wee_edges,
    const int *__restrict__ wee_edge_indices,
    const float *__restrict__ weights,
    float *__restrict__ wee_weights)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_wee_edges)
    {
        int edge_idx = wee_edge_indices[idx];
        wee_weights[idx] = weights[edge_idx];
    }
}

// Calculate squared distance with periodic boundary conditions
__device__ __forceinline__ float get_dist_sq(int r1, int c1, int r2, int c2, int grid_size, bool is_pbc)
{
    float dx = (float)(c1 - c2);
    float dy = (float)(r1 - r2);

    if (is_pbc)
    {
        float h_sz = grid_size / 2.0f;
        if (dx > h_sz)
            dx -= grid_size;
        else if (dx < -h_sz)
            dx += grid_size;
        if (dy > h_sz)
            dy -= grid_size;
        else if (dy < -h_sz)
            dy += grid_size;
    }
    return dx * dx + dy * dy;
}

// =========================================================
//  Connectivity Kernels
// =========================================================

// k_count_edges: output [n_neuron]
// For each neuron, count how many outgoing edges it has based on the distance criteria
__global__ void k_count_edges(
    int grid_size,
    int *out_degrees,
    float DE, float DI,
    bool is_pbc)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_neurons = grid_size * grid_size;
    if (idx >= n_neurons)
        return;

    int r = idx / grid_size; // Row index
    int c = idx % grid_size; // Column index

    bool is_inh = (r % 2 != 0 && c % 2 != 0);
    float range = is_inh ? DI : DE;
    float r2_lim = range * range;

    int R_box = (int)ceilf(range);
    if (is_pbc)
    {
        int max_R = grid_size / 2;
        if (R_box > max_R)
            R_box = max_R;
    }

    int count = 0;

    for (int dy = -R_box; dy <= R_box; ++dy)
    {
        for (int dx = -R_box; dx <= R_box; ++dx)
        {
            if (is_pbc && (grid_size % 2 == 0))
            {
                int half = grid_size / 2;
                if (dx == -half || dy == -half)
                    continue;
            }
            int nr = r + dy;
            int nc = c + dx;

            if (is_pbc)
            {
                nr = (nr % grid_size + grid_size) % grid_size;
                nc = (nc % grid_size + grid_size) % grid_size;
            }
            else
            {
                if (nr < 0 || nr >= grid_size || nc < 0 || nc >= grid_size)
                    continue;
            }

            int target_idx = nr * grid_size + nc;
            if (target_idx == idx)
                continue;

            float d2 = get_dist_sq(r, c, nr, nc, grid_size, is_pbc);
            if (d2 <= r2_lim)
            {
                count++;
            }
        }
    }
    out_degrees[idx] = count;
}

// row_ptr: output [n_neuron+1]
// [row_ptr[i], row_ptr[i+1]) stores the outgoing edges of neuron i.

// k_fill_edges: output [n_edges]
// For each neuron, fill n_edges[idx:idx+out_degree] as its outgoing weights,
__global__ void k_fill_edges(
    int grid_size,
    const int *__restrict__ row_ptr,
    int *col_ind,
    float *weights,
    float *w_min,
    float *w_max,
    float DE, float DI,
    float SigmaE, float SigmaI,
    float WE, float WI,
    bool is_pbc)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_neurons = grid_size * grid_size;
    if (idx >= n_neurons)
        return;

    int r = idx / grid_size;
    int c = idx % grid_size;
    bool is_inh = (r % 2 != 0 && c % 2 != 0);

    float range = is_inh ? DI : DE;
    float sigma = is_inh ? SigmaI : SigmaE;
    float W_base = is_inh ? WI : WE;
    float r2_lim = range * range;

    int R_box = (int)ceilf(range);
    if (is_pbc)
    {
        int max_R = grid_size / 2;
        if (R_box > max_R)
            R_box = max_R;
    }

    // Initialize the write cursor.
    int write_ptr = row_ptr[idx];

    for (int dy = -R_box; dy <= R_box; ++dy)
    {
        for (int dx = -R_box; dx <= R_box; ++dx)
        {
            if (is_pbc && (grid_size % 2 == 0))
            {
                int half = grid_size / 2;
                if (dx == -half || dy == -half)
                    continue;
            }
            int nr = r + dy;
            int nc = c + dx;
            if (is_pbc)
            {
                nr = (nr % grid_size + grid_size) % grid_size;
                nc = (nc % grid_size + grid_size) % grid_size;
            }
            else
            {
                if (nr < 0 || nr >= grid_size || nc < 0 || nc >= grid_size)
                    continue;
            }

            int target_idx = nr * grid_size + nc;
            if (target_idx == idx)
                continue;

            float d2 = get_dist_sq(r, c, nr, nc, grid_size, is_pbc);
            if (d2 <= r2_lim)
            {
                // SigmaI: WI=0.0578, SigmaE: WE * exp(-d^2/SigmaE)
                float w = (sigma > 1e6f) ? W_base : W_base * expf(-d2 / sigma);

                col_ind[write_ptr] = target_idx; // Target neuron index
                weights[write_ptr] = w;          // Synaptic weight
                w_min[write_ptr] = w * 0.5f;     // Lower bound for STDP
                w_max[write_ptr] = w * 1.5f;

                write_ptr++;
            }
        }
    }
}
// Rows in col_ind are grouped by presynaptic neuron and hold postsynaptic indices.

// k_fill_coo_rows: extract presynaptic neuron indices.
// Example: row_ptr = [0, 2, 5, 5, 7] (4 neurons) and col_ind = [1, 3, 0, 2, 3, 2, 3] (7 edges).
// Presynaptic indices: coo_rows = [0, 0, 1, 1, 1, 3, 3].
// Postsynaptic indices: coo_cols = col_ind = [1, 3, 0, 2, 3, 2, 3].

__global__ void k_fill_coo_rows(
    int n_neurons,
    const int *__restrict__ row_ptr,
    int *coo_rows)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_neurons)
        return;

    int start = row_ptr[idx];
    int end = row_ptr[idx + 1];

    for (int i = start; i < end; ++i)
    {
        coo_rows[i] = idx;
    }
}

// COO representation:
// - coo_rows[i]: presynaptic neuron index
// - col_ind[i]: postsynaptic neuron index
// - weights[i]: synaptic weight

// STDP：
// LTD traverses edges by presynaptic neuron using row_ptr.
// LTP traverses edges by postsynaptic neuron using the reverse CSC graph.

__global__ void k_calc_csc_ptrs(
    int n_edges,
    const int *__restrict__ sorted_cols,
    int *csc_col_ptr,
    int n_neurons)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_edges)
        return;

    int col = sorted_cols[idx];
    if (idx == 0)
    {
        for (int k = 0; k <= col; ++k)
            csc_col_ptr[k] = 0;
    }
    else
    {
        int prev_col = sorted_cols[idx - 1];
        if (col != prev_col)
        {
            for (int k = prev_col + 1; k <= col; ++k)
            {
                csc_col_ptr[k] = idx;
            }
        }
    }

    if (idx == n_edges - 1)
    {
        for (int k = col + 1; k <= n_neurons; ++k)
        {
            csc_col_ptr[k] = n_edges;
        }
    }
}

// =========================================================
//  Event-Driven Propagation
// =========================================================

__global__ void k_spike_and_reset(
    int n,
    float *__restrict__ V,
    float *__restrict__ ref,
    bool *__restrict__ spikes,
    float *__restrict__ gE_r, float *__restrict__ gE_d,
    float *__restrict__ gI_r, float *__restrict__ gI_d,
    float *__restrict__ input_gE_r, float *__restrict__ input_gE_d,
    float *__restrict__ input_gI_r, float *__restrict__ input_gI_d,
    const int *__restrict__ types,
    int *__restrict__ spike_queue,
    int *__restrict__ spike_count,
    unsigned short *__restrict__ spike_counts_bin,
    SpikeRecord *__restrict__ spike_out_buffer,
    uint64_t *__restrict__ spike_out_count,
    uint64_t spike_out_capacity,
    int global_step)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    // Spike detect
    float v = V[idx];
    float r_time = ref[idx];
    bool can_fire = (r_time <= 0.0f);
    bool fired_now = can_fire && (v >= d_cfg_const.V_th);

    // Refractory timer && Voltage update
    float r_new = fired_now ? d_cfg_const.tau_ref : r_time;
    float v_new = fired_now ? d_cfg_const.V_rt : v;

    V[idx] = v_new;
    ref[idx] = r_new;
    spikes[idx] = fired_now;

    // Decay propagated input buffers (conductance state from previous inputs)
    input_gE_r[idx] *= d_cfg_const.decayE_rs;
    input_gE_d[idx] *= d_cfg_const.decayE_dc;
    input_gI_r[idx] *= d_cfg_const.decayI_rs;
    input_gI_d[idx] *= d_cfg_const.decayI_dc;

    if (fired_now)
    {
        if (spike_out_buffer != nullptr && spike_out_count != nullptr)
        {
            uint64_t out_idx = static_cast<uint64_t>(
                atomicAdd(reinterpret_cast<unsigned long long *>(spike_out_count), 1ULL));
            if (out_idx < spike_out_capacity)
            {
                spike_out_buffer[out_idx].step = static_cast<uint32_t>(global_step);
                spike_out_buffer[out_idx].neuron_id = static_cast<uint32_t>(idx);
            }
        }

        // for firing rate recording (if enabled)
        if (spike_counts_bin != nullptr)
        {
            atomicAdd(&spike_counts_bin[idx], (unsigned short)1);
        }

        unsigned int mask = __activemask();
        unsigned int leader = __ffs(mask) - 1;
        unsigned int lane_id = threadIdx.x % 32;
        int popc = __popc(mask);
        int base_idx = 0;
        if (lane_id == leader)
            base_idx = atomicAdd(spike_count, popc);
        base_idx = __shfl_sync(mask, base_idx, leader);
        int my_offset = __popc(mask & ((1U << lane_id) - 1));
        spike_queue[base_idx + my_offset] = idx;
    }
}

__global__ void k_propagate_event_driven_warp(
    const int *__restrict__ spike_count_ptr,
    const int *__restrict__ spike_queue,
    const int *__restrict__ csr_row_ptr,
    const int *__restrict__ csr_col_ind,
    const float *__restrict__ weights,
    const int *__restrict__ type_map,
    float *__restrict__ input_gE_r, float *__restrict__ input_gE_d,
    float *__restrict__ input_gI_r, float *__restrict__ input_gI_d)
{
    int n_spikes = *spike_count_ptr;
    if (n_spikes == 0)
        return;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = threadIdx.x % 32;

    if (warp_id >= n_spikes)
        return;

    int pre_idx = spike_queue[warp_id];
    int type = type_map[pre_idx];

    int start = csr_row_ptr[pre_idx];
    int end = csr_row_ptr[pre_idx + 1];

    for (int i = start + lane_id; i < end; i += 32)
    {
        int post_idx = csr_col_ind[i];
        float w = weights[i];
        if (type == 0)
        {
            atomicAdd(&input_gE_r[post_idx], w);
            atomicAdd(&input_gE_d[post_idx], w);
        }
        else
        {
            atomicAdd(&input_gI_r[post_idx], w);
            atomicAdd(&input_gI_d[post_idx], w);
        }
    }
}

__global__ void k_integrate(
    int n,
    float *__restrict__ V,
    float *__restrict__ ref,
    const float *__restrict__ input_gE_r, const float *__restrict__ input_gE_d,
    const float *__restrict__ input_gI_r, const float *__restrict__ input_gI_d,
    const float *__restrict__ ext_inp,
    const int *__restrict__ types,
    const float *__restrict__ noise_table,
    int step)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    float normE = d_cfg_const.normE;
    float normI = d_cfg_const.normI;

    float i_ger = input_gE_r[idx];
    float i_ged = input_gE_d[idx];
    float i_gir = input_gI_r[idx];
    float i_gid = input_gI_d[idx];

    float total_gE = (i_ged - i_ger) * normE;
    float total_gI = (i_gid - i_gir) * normI;

    // Noise disabled for alignment verification
    float noise = (noise_table) ? noise_table[step * n + idx] : 0.0f;
    float bgE = d_cfg_const.FE + noise;
    float bgI = d_cfg_const.FI + noise;

    float I_ext = ext_inp[step * n + idx];
    float v = V[idx];
    float r_time = ref[idx];

    if (r_time <= 0.0f)
    {
        // ELIF Dynamics
        float exp_term = expf(fminf((v - d_cfg_const.ELIF_VT) / d_cfg_const.ELIF_delT, 20.0f));
        float dt = d_cfg_const.dt;
        float current_term = -d_cfg_const.g_lk * (v - d_cfg_const.V_lk) + d_cfg_const.g_lk * d_cfg_const.ELIF_delT * exp_term - (total_gE + bgE) * (v - d_cfg_const.V_ex) - (total_gI + bgI) * (v - d_cfg_const.V_in) + I_ext;
        float dV = (dt / d_cfg_const.Cm) * current_term;
        V[idx] = v + dV;
    }

    // Decrement refractory timer for all neurons
    ref[idx] = fmaxf(0.0f, ref[idx] - d_cfg_const.dt);
}

// =========================================================
//  STDP Kernels
// =========================================================

// k_decay_and_update_traces: Decay pre/post traces and update firing neurons
__global__ void k_decay_and_update_traces(
    int n_exc,
    float *__restrict__ pre_trace,
    float *__restrict__ post_trace,
    const bool *__restrict__ spikes,
    const int *__restrict__ exc_idx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_exc)
        return;

    pre_trace[idx] *= d_cfg_const.decay_stdp_pre;
    post_trace[idx] *= d_cfg_const.decay_stdp_post;

    int neuron_id = exc_idx[idx];
    if (spikes[neuron_id])
    {
        pre_trace[idx] += 1.0f;
        post_trace[idx] += 1.0f;
    }
}

// k_stdp_ltd_csr: LTD update using CSR (Pre->Post)
// Multiplicative Soft Bounds Implemented
__global__ void k_stdp_ltd_csr(
    const int *__restrict__ spike_queue,
    const int *__restrict__ spike_count_ptr,
    const int *__restrict__ csr_row_ptr,
    const int *__restrict__ csr_col_ind,
    float *__restrict__ weights,
    const float *__restrict__ w_min,
    const float *__restrict__ w_max,
    const int *__restrict__ exc_to_local,
    const float *__restrict__ post_trace)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_spikes = *spike_count_ptr;

    if (tidx >= n_spikes)
        return;
    int pre_neuron_global = spike_queue[tidx];       // Global index of the spiking neuron
    int pre_local = exc_to_local[pre_neuron_global]; // Index within the excitatory population

    if (pre_local < 0)
        return; // Not an excitatory neuron

    int edge_start = csr_row_ptr[pre_neuron_global];
    int edge_end = csr_row_ptr[pre_neuron_global + 1];

    for (int edge_idx = edge_start; edge_idx < edge_end; ++edge_idx)
    {
        int post_neuron_global = csr_col_ind[edge_idx];    // Global index of the postsynaptic neuron
        int post_local = exc_to_local[post_neuron_global]; // Index within the excitatory population
        if (post_local >= 0)
        {
            float current_w = weights[edge_idx];
            float w_lo = w_min[edge_idx];
            float w_hi = w_max[edge_idx];
            float range = w_hi - w_lo;

            if (range < 1e-8f)
                continue;

            float delta = d_cfg_const.A_minus * post_trace[post_local];

            // Soft Bound: Multiplicative LTD
            // Depression weakens as the weight approaches its lower bound.
            // The update factor tends to zero at the lower bound.
            weights[edge_idx] = current_w - delta * ((current_w - w_lo) / range);
        }
    }
}

// k_stdp_ltp_csc: LTP update using CSC (Pre<-Post)
// Multiplicative Soft Bounds Implemented
__global__ void k_stdp_ltp_csc(
    const int *__restrict__ spike_queue,
    const int *__restrict__ spike_count_ptr,
    const int *__restrict__ csc_col_ptr,
    const int *__restrict__ csc_row_ind,
    const int *__restrict__ csc_map,
    float *__restrict__ weights,
    const float *__restrict__ w_max,
    const float *__restrict__ w_min,
    const int *__restrict__ exc_to_local,
    const float *__restrict__ pre_trace)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_spikes = *spike_count_ptr;

    if (tidx >= n_spikes)
        return;
    int post_neuron_global = spike_queue[tidx];
    int post_local = exc_to_local[post_neuron_global];

    if (post_local < 0)
        return; // Not an excitatory neuron

    int edge_start = csc_col_ptr[post_neuron_global];
    int edge_end = csc_col_ptr[post_neuron_global + 1];

    for (int edge_idx = edge_start; edge_idx < edge_end; ++edge_idx)
    {
        int pre_neuron_global = csc_row_ind[edge_idx];   // Global index of the presynaptic neuron
        int pre_local = exc_to_local[pre_neuron_global]; // Index within the excitatory population

        if (pre_local >= 0)
        {
            int csr_idx = csc_map[edge_idx]; // Map back to CSR index
            float current_w = weights[csr_idx];
            float w_hi = w_max[csr_idx];
            float w_lo = w_min[csr_idx];
            float range = w_hi - w_lo;

            if (range < 1e-8f)
                continue;

            float delta = d_cfg_const.A_plus * pre_trace[pre_local];

            // Soft Bound: Multiplicative LTP
            // Potentiation weakens as the weight approaches its upper bound.
            // The update factor tends to zero at the upper bound.
            weights[csr_idx] = current_w + delta * ((w_hi - current_w) / range);
        }
    }
}

// k_clip_weights: Clip weights to [0.5*base, 1.5*base]
// Retained as a robust fail-safe mechanism against float inaccuracies.
__global__ void k_clip_weights(
    int n_edges,
    float *__restrict__ weights,
    const float *__restrict__ w_min,
    const float *__restrict__ w_max)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_edges)
        return;

    float w = weights[idx];
    float w_lo = w_min[idx];
    float w_hi = w_max[idx];

    if (isnan(w))
    {
        weights[idx] = w_lo;
        return;
    }

    if (w < w_lo)
        weights[idx] = w_lo;
    else if (w > w_hi)
        weights[idx] = w_hi;
}

NeuroFlowCore::NeuroFlowCore(const SimulationConfig &config) : cfg(config)
{
    n_neurons = cfg.grid_size * cfg.grid_size;
    global_step_counter = 0; // Initialize global step counter
    // Init pointers to null
    d_V = nullptr;
    d_ref_timer = nullptr;
    d_gE_r = nullptr;
    d_gE_d = nullptr;
    d_gI_r = nullptr;
    d_gI_d = nullptr;

    d_input_gE_r = nullptr;
    d_input_gE_d = nullptr;
    d_input_gI_r = nullptr;
    d_input_gI_d = nullptr;
    d_current_input = nullptr;

    d_spikes = nullptr;
    d_type_map = nullptr;
    d_pregen_noise = nullptr;

    d_csr_row_ptr = nullptr;
    d_csr_col_ind = nullptr;
    d_weights = nullptr;
    d_w_min = nullptr;
    d_w_max = nullptr;

    d_csc_col_ptr = nullptr;
    d_csc_row_ind = nullptr;
    d_csc_map = nullptr;

    d_pre_trace = nullptr;
    d_post_trace = nullptr;
    d_spike_queue = nullptr;
    d_spike_count = nullptr;

    d_v_history_buffer = nullptr;
    v_history_buffer_capacity = 0;
    d_v_history_fp16 = nullptr;
    v_history_fp16_capacity = 0;
    h_pinned_v_buffer_fp16 = nullptr;
    pinned_v_capacity = 0;
    d_spike_out_buffer = nullptr;
    d_spike_out_count = nullptr;
    spike_out_capacity_records = 0;
    spike_recording_enabled = false;
    spike_file_offset_bytes = 0;
    spike_output_fd = -1;
    cufile_initialized = false;
    h_spike_flush_buffer = nullptr;
#if NF_HAS_CUFILE
    std::memset(&cufile_handle, 0, sizeof(cufile_handle));
    std::memset(&cufile_descr, 0, sizeof(cufile_descr));
#endif

    // Exc->Exc connectivity
    n_wee_edges = 0;
    d_wee_edge_indices = nullptr;
    d_wee_weights = nullptr;

    // STDP helper mapping
    d_exc_to_local = nullptr;

    double dt = (double)cfg.dt;
    cfg.decayE_rs = (float)std::exp(-dt / (double)cfg.tauE_rs);
    cfg.decayE_dc = (float)std::exp(-dt / (double)cfg.tauE_dc);
    cfg.decayI_rs = (float)std::exp(-dt / (double)cfg.tauI_rs);
    cfg.decayI_dc = (float)std::exp(-dt / (double)cfg.tauI_dc);

    double tE_dc = (double)cfg.tauE_dc;
    double tE_rs = (double)cfg.tauE_rs;
    double tI_dc = (double)cfg.tauI_dc;
    double tI_rs = (double)cfg.tauI_rs;

    cfg.normE = (float)(1.0 / (tE_dc - tE_rs));
    cfg.normI = (float)(1.0 / (tI_dc - tI_rs));

    cfg.decay_stdp_pre = (float)std::exp(-dt / (double)cfg.tau_plus);
    cfg.decay_stdp_post = (float)std::exp(-dt / (double)cfg.tau_minus);

    d_weights_fp16 = nullptr;
    d_v_history_fp16 = nullptr;

    h_io_buffer_A = nullptr;
    h_io_buffer_B = nullptr;
    use_buffer_A = true;
    buffer_to_write = nullptr;

    // Initialize firing rate recording
    firing_rate_bin_size = -1;
    d_spike_counts = nullptr;
    h_spike_counts = nullptr;

    CUDA_CHECK(cudaStreamCreate(&stream_io));

    io_running = true;
    has_pending_work = false;
    io_thread = std::thread(&NeuroFlowCore::io_worker_loop, this);
}

NeuroFlowCore::~NeuroFlowCore()
{
    free_gpu();
}

void NeuroFlowCore::free_gpu()
{
    if (spike_recording_enabled)
    {
        flush_spike_history_to_file(true);
    }
    shutdown_spike_file_io();

    wait_for_io_completion();
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        io_running = false;
        io_cv.notify_all();
    }
    if (io_thread.joinable())
        io_thread.join();

    CUDA_CHECK(cudaStreamDestroy(stream_io));

    void *ptrs[] = {
        d_V, d_ref_timer, d_gE_r, d_gE_d, d_gI_r, d_gI_d,
        d_input_gE_r, d_input_gE_d, d_input_gI_r, d_input_gI_d,
        d_spikes, d_type_map, d_current_input,
        d_csr_row_ptr, d_csr_col_ind, d_weights, d_w_min, d_w_max,
        d_csc_col_ptr, d_csc_row_ind, d_csc_map,
        d_pre_trace, d_post_trace, d_spike_queue, d_spike_count,
        d_v_history_buffer, d_pregen_noise,
        d_weights_fp16, d_v_history_fp16,
        d_wee_edge_indices, d_wee_weights, d_exc_to_local,
        d_spike_out_buffer, d_spike_out_count};

    for (void *p : ptrs)
        if (p)
            cudaFree(p);

    if (h_pinned_v_buffer_fp16)
    {
        CUDA_CHECK(cudaFreeHost(h_pinned_v_buffer_fp16));
        h_pinned_v_buffer_fp16 = nullptr;
    }
    if (h_io_buffer_A)
    {
        CUDA_CHECK(cudaFreeHost(h_io_buffer_A));
        h_io_buffer_A = nullptr;
    }
    if (h_io_buffer_B)
    {
        CUDA_CHECK(cudaFreeHost(h_io_buffer_B));
        h_io_buffer_B = nullptr;
    }
    if (d_spike_counts)
    {
        cudaFree(d_spike_counts);
        d_spike_counts = nullptr;
    }
    if (h_spike_counts)
    {
        CUDA_CHECK(cudaFreeHost(h_spike_counts));
        h_spike_counts = nullptr;
    }
    if (h_spike_flush_buffer)
    {
        CUDA_CHECK(cudaFreeHost(h_spike_flush_buffer));
        h_spike_flush_buffer = nullptr;
    }
}

void NeuroFlowCore::init_network()
{
    h_type_map.resize(n_neurons);
    h_exc_idx.clear();
    h_inh_idx.clear();
    h_exc_idx.reserve(n_neurons);
    h_inh_idx.reserve(n_neurons);
    for (int i = 0; i < n_neurons; ++i)
    {
        int r = i / cfg.grid_size, c = i % cfg.grid_size;
        bool is_inh = (r % 2 != 0 && c % 2 != 0);
        h_type_map[i] = is_inh ? 1 : 0;
        if (is_inh)
            h_inh_idx.push_back(i);
        else
            h_exc_idx.push_back(i);
    }
    n_exc = h_exc_idx.size();
    n_inh = h_inh_idx.size();

    size_t f_sz = n_neurons * sizeof(float);
    size_t i_sz = n_neurons * sizeof(int);
    size_t b_sz = n_neurons * sizeof(bool);

    CUDA_CHECK(cudaMalloc(&d_V, f_sz));
    CUDA_CHECK(cudaMalloc(&d_ref_timer, f_sz));
    CUDA_CHECK(cudaMalloc(&d_gE_r, f_sz));
    CUDA_CHECK(cudaMalloc(&d_gE_d, f_sz));
    CUDA_CHECK(cudaMalloc(&d_gI_r, f_sz));
    CUDA_CHECK(cudaMalloc(&d_gI_d, f_sz));
    CUDA_CHECK(cudaMalloc(&d_input_gE_r, f_sz));
    CUDA_CHECK(cudaMalloc(&d_input_gE_d, f_sz));
    CUDA_CHECK(cudaMalloc(&d_input_gI_r, f_sz));
    CUDA_CHECK(cudaMalloc(&d_input_gI_d, f_sz));
    // d_current_input allocated on demand
    CUDA_CHECK(cudaMalloc(&d_spikes, b_sz));
    CUDA_CHECK(cudaMalloc(&d_type_map, i_sz));
    CUDA_CHECK(cudaMalloc(&d_pre_trace, f_sz));
    CUDA_CHECK(cudaMalloc(&d_post_trace, f_sz));
    CUDA_CHECK(cudaMalloc(&d_spike_queue, i_sz));
    CUDA_CHECK(cudaMalloc(&d_spike_count, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_type_map, h_type_map.data(), i_sz, cudaMemcpyHostToDevice));

    std::vector<float> h_V(n_neurons);
    std::mt19937 gen(cfg.random_seed);
    std::uniform_real_distribution<float> dis(cfg.V_rt, cfg.V_th);
    for (int i = 0; i < n_neurons; ++i)
        h_V[i] = dis(gen);
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), f_sz, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_ref_timer, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_gE_r, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_gE_d, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_gI_r, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_gI_d, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_input_gE_r, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_input_gE_d, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_input_gI_r, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_input_gI_d, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_spikes, 0, b_sz));
    CUDA_CHECK(cudaMemset(d_pre_trace, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_post_trace, 0, f_sz));
    CUDA_CHECK(cudaMemset(d_spike_count, 0, sizeof(int)));

    build_connectivity_gpu();
}

void NeuroFlowCore::build_connectivity_gpu()
{
    std::cout << "[GPU] Building Connectivity..." << std::endl;

    thrust::device_vector<int> d_out_degree(n_neurons);
    int block_size = 128;
    int grid_blocks = (n_neurons + block_size - 1) / block_size;

    k_count_edges<<<grid_blocks, block_size>>>(
        cfg.grid_size,
        thrust::raw_pointer_cast(d_out_degree.data()),
        cfg.DE, cfg.DI, cfg.is_pbc);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMalloc(&d_csr_row_ptr, (n_neurons + 1) * sizeof(int)));
    thrust::device_ptr<int> d_ptr_row(d_csr_row_ptr);
    thrust::exclusive_scan(d_out_degree.begin(), d_out_degree.end(), d_ptr_row);

    int last_cnt = d_out_degree[n_neurons - 1];
    int last_off;
    CUDA_CHECK(cudaMemcpy(&last_off, &d_csr_row_ptr[n_neurons - 1], sizeof(int), cudaMemcpyDeviceToHost));
    n_edges = last_off + last_cnt;
    CUDA_CHECK(cudaMemcpy(&d_csr_row_ptr[n_neurons], &n_edges, sizeof(int), cudaMemcpyHostToDevice));

    std::cout << "[GPU] Total Edges: " << n_edges << std::endl;

    CUDA_CHECK(cudaMalloc(&d_csr_col_ind, n_edges * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_weights, n_edges * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_min, n_edges * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_max, n_edges * sizeof(float)));

    k_fill_edges<<<grid_blocks, block_size>>>(
        cfg.grid_size,
        d_csr_row_ptr, d_csr_col_ind, d_weights, d_w_min, d_w_max,
        cfg.DE, cfg.DI, cfg.SigmaE, cfg.SigmaI, cfg.WE, cfg.WI, cfg.is_pbc);
    CUDA_CHECK(cudaGetLastError());

    if (cfg.use_stdp)
    {
        std::cout << "[GPU] STDP is ON. Allocating and building CSC (Reverse Graph)..." << std::endl;

        thrust::device_vector<int> temp_coo_rows(n_edges);
        k_fill_coo_rows<<<grid_blocks, block_size>>>(
            n_neurons, d_csr_row_ptr, thrust::raw_pointer_cast(temp_coo_rows.data()));

        CUDA_CHECK(cudaMalloc(&d_csc_row_ind, n_edges * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_csc_map, n_edges * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_csc_col_ptr, (n_neurons + 1) * sizeof(int)));

        thrust::device_vector<int> t_csc_cols(d_csr_col_ind, d_csr_col_ind + n_edges);
        thrust::device_vector<int> t_csc_rows = temp_coo_rows;
        thrust::device_vector<int> t_csc_map(n_edges);
        thrust::sequence(t_csc_map.begin(), t_csc_map.end());

        thrust::sort_by_key(
            t_csc_cols.begin(), t_csc_cols.end(),
            thrust::make_zip_iterator(thrust::make_tuple(t_csc_rows.begin(), t_csc_map.begin())));

        CUDA_CHECK(cudaMemcpy(d_csc_row_ind, thrust::raw_pointer_cast(t_csc_rows.data()), n_edges * sizeof(int), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_csc_map, thrust::raw_pointer_cast(t_csc_map.data()), n_edges * sizeof(int), cudaMemcpyDeviceToDevice));

        int edge_blocks = (n_edges + block_size - 1) / block_size;
        CUDA_CHECK(cudaMemset(d_csc_col_ptr, 0, (n_neurons + 1) * sizeof(int)));
        if (n_edges > 0)
        {
            k_calc_csc_ptrs<<<edge_blocks, block_size>>>(
                n_edges, thrust::raw_pointer_cast(t_csc_cols.data()), d_csc_col_ptr, n_neurons);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    else
    {
        std::cout << "[GPU] STDP is OFF. Skipping CSC allocation to save memory." << std::endl;
        d_csc_row_ind = nullptr;
        d_csc_map = nullptr;
        d_csc_col_ptr = nullptr;
    }

    // =========================================================
    // Extract Exc -> Exc edges for separate storage (always needed)
    // =========================================================
    std::cout << "[GPU] Extracting Exc->Exc connectivity..." << std::endl;
    std::set<int> exc_set(h_exc_idx.begin(), h_exc_idx.end());

    if (n_exc > 0 && n_edges > 0 && d_csr_col_ind && d_weights && d_csr_row_ptr)
    {
        std::vector<std::tuple<int, int, int, float>> edges_with_coords; // (post_idx, pre_idx, csr_idx, weight)

        std::vector<int> h_csr_row_ptr(n_neurons + 1);
        CUDA_CHECK(cudaMemcpy(h_csr_row_ptr.data(), d_csr_row_ptr, (n_neurons + 1) * sizeof(int), cudaMemcpyDeviceToHost));

        for (int pre_idx : h_exc_idx)
        {
            int start = h_csr_row_ptr[pre_idx];
            int end = h_csr_row_ptr[pre_idx + 1];

            if (end <= start || start < 0 || end > n_edges)
                continue; // No outgoing edges or invalid range

            std::vector<int> col_ind_batch(end - start);
            std::vector<float> weights_batch(end - start);

            CUDA_CHECK(cudaMemcpy(col_ind_batch.data(), &d_csr_col_ind[start], (end - start) * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(weights_batch.data(), &d_weights[start], (end - start) * sizeof(float), cudaMemcpyDeviceToHost));

            for (int i = 0; i < (end - start); ++i)
            {
                int post_idx = col_ind_batch[i];
                if (exc_set.find(post_idx) != exc_set.end())
                {
                    edges_with_coords.push_back(
                        std::make_tuple(post_idx, pre_idx, start + i, weights_batch[i]));
                }
            }
        }

        std::sort(edges_with_coords.begin(), edges_with_coords.end());

        std::vector<int> h_wee_edge_indices;
        std::vector<float> h_wee_weights;

        for (const auto &edge : edges_with_coords)
        {
            h_wee_edge_indices.push_back(std::get<2>(edge)); // csr_idx
            h_wee_weights.push_back(std::get<3>(edge));      // weight
        }

        n_wee_edges = h_wee_weights.size();
        std::cout << "[GPU] Found " << n_wee_edges << " Exc->Exc edges out of " << n_edges << " total edges" << std::endl;

        if (n_wee_edges > 0)
        {
            CUDA_CHECK(cudaMalloc(&d_wee_edge_indices, n_wee_edges * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_wee_weights, n_wee_edges * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_wee_edge_indices, h_wee_edge_indices.data(), n_wee_edges * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wee_weights, h_wee_weights.data(), n_wee_edges * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    if (cfg.use_stdp && n_exc > 0)
    {
        std::cout << "[GPU] Building exc_to_local mapping for STDP..." << std::endl;

        std::vector<int> h_exc_to_local(n_neurons, -1);
        for (int i = 0; i < n_exc; ++i)
        {
            h_exc_to_local[h_exc_idx[i]] = i;
        }

        CUDA_CHECK(cudaMalloc(&d_exc_to_local, n_neurons * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_exc_to_local, h_exc_to_local.data(), n_neurons * sizeof(int), cudaMemcpyHostToDevice));
    }
}

bool NeuroFlowCore::initialize_spike_file_io()
{
#if defined(__linux__)
    bool opened_with_odirect = true;
    int flags = O_CREAT | O_TRUNC | O_WRONLY | O_DIRECT;
    spike_output_fd = ::open(spike_output_filename.c_str(), flags, 0644);
    if (spike_output_fd < 0)
    {
        opened_with_odirect = false;
        std::cerr << "[C++] Warning: O_DIRECT open failed for " << spike_output_filename
                  << ", retrying without O_DIRECT. errno=" << errno << std::endl;
        spike_output_fd = ::open(spike_output_filename.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    }
    if (spike_output_fd < 0)
    {
        std::cerr << "[C++] Error: cannot open spike output file: " << spike_output_filename << std::endl;
        return false;
    }

#if NF_HAS_CUFILE
    CUfileError_t status = cuFileDriverOpen();
    if (status.err == CU_FILE_SUCCESS)
    {
        std::memset(&cufile_descr, 0, sizeof(cufile_descr));
        cufile_descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        cufile_descr.handle.fd = spike_output_fd;

        status = cuFileHandleRegister(&cufile_handle, &cufile_descr);
        if (status.err == CU_FILE_SUCCESS)
        {
            cufile_initialized = true;
        }
        else
        {
            std::cerr << "[C++] Warning: cuFileHandleRegister failed, using POSIX fallback." << std::endl;
            cufile_initialized = false;
        }
    }
    else
    {
        std::cerr << "[C++] Warning: cuFileDriverOpen failed, using POSIX fallback." << std::endl;
        cufile_initialized = false;
    }
#else
    cufile_initialized = false;
#endif
    if (!cufile_initialized && opened_with_odirect)
    {
        ::close(spike_output_fd);
        spike_output_fd = ::open(spike_output_filename.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (spike_output_fd < 0)
        {
            std::cerr << "[C++] Error: fallback open failed for spike output file: " << spike_output_filename << std::endl;
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

void NeuroFlowCore::shutdown_spike_file_io()
{
#if NF_HAS_CUFILE
    if (cufile_initialized)
    {
        cuFileBufDeregister(d_spike_out_buffer);
        cuFileHandleDeregister(cufile_handle);
        cuFileDriverClose();
    }
#endif
    cufile_initialized = false;
#if defined(__linux__)
    if (spike_output_fd >= 0)
    {
        ::close(spike_output_fd);
        spike_output_fd = -1;
    }
#endif
}

void NeuroFlowCore::setup_spike_recording(const std::string &filename, size_t buffer_capacity_records)
{
    shutdown_spike_file_io();
    spike_output_filename = filename;
    spike_recording_enabled = true;
    spike_file_offset_bytes = 0;
    spike_out_capacity_records = std::max<size_t>(buffer_capacity_records, static_cast<size_t>(1 << 20));

    if (!d_spike_out_buffer || !d_spike_out_count)
    {
        CUDA_CHECK(cudaMalloc(&d_spike_out_buffer, spike_out_capacity_records * sizeof(SpikeRecord)));
        CUDA_CHECK(cudaMalloc(&d_spike_out_count, sizeof(uint64_t)));
    }
    if (h_spike_flush_buffer)
    {
        CUDA_CHECK(cudaFreeHost(h_spike_flush_buffer));
        h_spike_flush_buffer = nullptr;
    }
    k_reset_spike_out_counter<<<1, 1>>>(d_spike_out_count);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMallocHost(&h_spike_flush_buffer, spike_out_capacity_records * sizeof(SpikeRecord)));

    if (!initialize_spike_file_io())
    {
        std::cerr << "[C++] Warning: Direct spike file I/O initialization failed; sparse output disabled." << std::endl;
        spike_recording_enabled = false;
        return;
    }

#if NF_HAS_CUFILE
    if (cufile_initialized)
    {
        CUfileError_t status = cuFileBufRegister(d_spike_out_buffer, spike_out_capacity_records * sizeof(SpikeRecord), 0);
        if (status.err != CU_FILE_SUCCESS)
        {
            std::cerr << "[C++] Warning: cuFileBufRegister failed, switching to POSIX fallback." << std::endl;
            cufile_initialized = false;
        }
    }
#endif
}

bool NeuroFlowCore::write_spike_records_direct(size_t record_count)
{
#if NF_HAS_CUFILE
    if (!cufile_initialized || record_count == 0)
        return false;

    size_t bytes = record_count * sizeof(SpikeRecord);
    ssize_t written = cuFileWrite(cufile_handle, d_spike_out_buffer, bytes, spike_file_offset_bytes, 0);
    if (written < 0 || static_cast<size_t>(written) != bytes)
    {
        std::cerr << "[C++] Warning: cuFileWrite failed, falling back to pwrite." << std::endl;
        return false;
    }
    spike_file_offset_bytes += static_cast<uint64_t>(written);
    return true;
#else
    (void)record_count;
    return false;
#endif
}

bool NeuroFlowCore::write_spike_records_fallback(size_t record_count)
{
#if defined(__linux__)
    if (record_count == 0 || spike_output_fd < 0)
        return true;

    size_t bytes = record_count * sizeof(SpikeRecord);
    CUDA_CHECK(cudaMemcpy(h_spike_flush_buffer, d_spike_out_buffer, bytes, cudaMemcpyDeviceToHost));
    ssize_t written = ::pwrite(spike_output_fd, h_spike_flush_buffer, bytes, static_cast<off_t>(spike_file_offset_bytes));
    if (written < 0 || static_cast<size_t>(written) != bytes)
    {
        std::cerr << "[C++] Error: pwrite failed for spike output." << std::endl;
        return false;
    }
    spike_file_offset_bytes += static_cast<uint64_t>(written);
    return true;
#else
    (void)record_count;
    return false;
#endif
}

void NeuroFlowCore::flush_spike_history_to_file(bool force_flush)
{
    if (!spike_recording_enabled || !d_spike_out_count || !d_spike_out_buffer)
        return;

    uint64_t h_count = 0;
    CUDA_CHECK(cudaMemcpy(&h_count, d_spike_out_count, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (h_count == 0)
        return;
    if (!force_flush && h_count < spike_out_capacity_records)
        return;

    size_t to_write = static_cast<size_t>(std::min<uint64_t>(h_count, static_cast<uint64_t>(spike_out_capacity_records)));
    bool direct_ok = write_spike_records_direct(to_write);
    if (!direct_ok)
    {
        write_spike_records_fallback(to_write);
    }
    k_reset_spike_out_counter<<<1, 1>>>(d_spike_out_count);
    CUDA_CHECK(cudaGetLastError());
}

void NeuroFlowCore::run_steps(int n_steps, bool record_v, bool record_weights)
{
    CUDA_CHECK(cudaMemcpyToSymbol(d_cfg_const, &cfg, sizeof(SimulationConfig), 0, cudaMemcpyHostToDevice));

    int blk = 128;
    int grd = (n_neurons + blk - 1) / blk;
    int prop_blk = 128;
    int warps_per_block = prop_blk / 32;
    int prop_grd = (n_neurons + warps_per_block - 1) / warps_per_block;

    int save_intv = (cfg.save_interval > 0) ? cfg.save_interval : 1;
    int n_frames = (n_steps + save_intv - 1) / save_intv;

    if (record_v && cfg.save_v_traces)
    {
        size_t needed_bytes = (size_t)n_frames * n_neurons * sizeof(float);
        if (d_v_history_buffer == nullptr || needed_bytes > v_history_buffer_capacity)
        {
            if (d_v_history_buffer)
                cudaFree(d_v_history_buffer);
            size_t alloc_bytes = (size_t)(needed_bytes * 1.2);
            CUDA_CHECK(cudaMalloc(&d_v_history_buffer, alloc_bytes));
            v_history_buffer_capacity = alloc_bytes;
        }
        recorded_frames_in_buffer = 0;
    }

    int current_frame = 0;

    for (int t = 0; t < n_steps; ++t)
    {
        CUDA_CHECK(cudaMemset(d_spike_count, 0, sizeof(int)));

        k_spike_and_reset<<<grd, blk>>>(
            n_neurons, d_V, d_ref_timer, d_spikes,
            d_gE_r, d_gE_d, d_gI_r, d_gI_d,
            d_input_gE_r, d_input_gE_d, d_input_gI_r, d_input_gI_d,
            d_type_map, d_spike_queue, d_spike_count,
            d_spike_counts, d_spike_out_buffer, d_spike_out_count,
            static_cast<uint64_t>(spike_out_capacity_records), global_step_counter);

        k_propagate_event_driven_warp<<<prop_grd, prop_blk>>>(
            d_spike_count, d_spike_queue, d_csr_row_ptr, d_csr_col_ind, d_weights, d_type_map,
            d_input_gE_r, d_input_gE_d, d_input_gI_r, d_input_gI_d);

        k_integrate<<<grd, blk>>>(
            n_neurons, d_V, d_ref_timer,
            d_input_gE_r, d_input_gE_d, d_input_gI_r, d_input_gI_d,
            d_current_input, d_type_map, d_pregen_noise, t);

        // Only apply STDP after stabilization period
        if (cfg.use_stdp && global_step_counter >= cfg.stable_since)
        {
            apply_stdp();
        }

        global_step_counter++; // Increment global step counter

        if (record_v && cfg.save_v_traces && (t % save_intv == 0))
        {
            if (current_frame < n_frames)
            {
                size_t offset = (size_t)current_frame * n_neurons;
                CUDA_CHECK(cudaMemcpy(d_v_history_buffer + offset, d_V, n_neurons * sizeof(float), cudaMemcpyDeviceToDevice));
                current_frame++;
            }
        }

        // Firing rate binning logic
        if (firing_rate_bin_size > 0 && d_spike_counts != nullptr)
        {
            if ((t + 1) % firing_rate_bin_size == 0)
            {
                CUDA_CHECK(cudaMemcpy(h_spike_counts, d_spike_counts,
                                      n_neurons * sizeof(unsigned short),
                                      cudaMemcpyDeviceToHost));

                FILE *fp = fopen(firing_rate_filename.c_str(), "ab");
                if (fp)
                {
                    fwrite(h_spike_counts, sizeof(unsigned short), n_neurons, fp);
                    fclose(fp);
                }
                else
                {
                    std::cerr << "[C++] Error: Cannot open " << firing_rate_filename
                              << " for appending." << std::endl;
                }

                CUDA_CHECK(cudaMemset(d_spike_counts, 0, n_neurons * sizeof(unsigned short)));
            }
        }

        if (spike_recording_enabled && ((t & 63) == 63))
        {
            flush_spike_history_to_file(false);
        }
    }
    recorded_frames_in_buffer = current_frame;
    if (spike_recording_enabled)
    {
        flush_spike_history_to_file(false);
    }
}

std::vector<int> NeuroFlowCore::get_exc_indices() { return h_exc_idx; }
void NeuroFlowCore::flush_v_history_to_file(const std::string &filename)
{
    if (!cfg.save_v_traces)
        return;
    if (recorded_frames_in_buffer == 0 || !d_v_history_buffer)
        return;

    size_t num_elements = (size_t)recorded_frames_in_buffer * n_neurons;
    size_t data_size_bytes_fp16 = num_elements * sizeof(half);

    if (!d_v_history_fp16 || v_history_fp16_capacity < num_elements)
    {
        if (d_v_history_fp16)
            cudaFree(d_v_history_fp16);
        size_t alloc_elements = (size_t)(num_elements * 1.2);
        CUDA_CHECK(cudaMalloc(&d_v_history_fp16, alloc_elements * sizeof(half)));
        v_history_fp16_capacity = alloc_elements;
    }
    if (!h_pinned_v_buffer_fp16 || pinned_v_capacity < num_elements)
    {
        if (h_pinned_v_buffer_fp16)
            CUDA_CHECK(cudaFreeHost(h_pinned_v_buffer_fp16));

        size_t alloc_elements = (size_t)(num_elements * 1.2);
        CUDA_CHECK(cudaMallocHost(&h_pinned_v_buffer_fp16, alloc_elements * sizeof(half)));
        pinned_v_capacity = alloc_elements;
    }

    int blk = 256;
    int grd = (num_elements + blk - 1) / blk;
    k_compress_weights<<<grd, blk>>>(num_elements, d_v_history_buffer, d_v_history_fp16);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // Wait for kernel to complete

    CUDA_CHECK(cudaMemcpy(h_pinned_v_buffer_fp16, d_v_history_fp16, data_size_bytes_fp16, cudaMemcpyDeviceToHost));

    FILE *fp = fopen(filename.c_str(), "ab");
    if (fp)
    {
        fwrite(h_pinned_v_buffer_fp16, sizeof(half), num_elements, fp);
        fclose(fp);
    }
    else
    {
        std::cerr << "[Error] Cannot open file " << filename << " for appending." << std::endl;
    }
}

void NeuroFlowCore::flush_weights_to_file_async(const std::string &filename)
{
    if (!d_weights || n_edges == 0)
        return;

    if (!d_weights_fp16)
    {
        CUDA_CHECK(cudaMalloc(&d_weights_fp16, n_edges * sizeof(half)));
        CUDA_CHECK(cudaMallocHost(&h_io_buffer_A, n_edges * sizeof(half)));
        CUDA_CHECK(cudaMallocHost(&h_io_buffer_B, n_edges * sizeof(half)));
    }

    wait_for_io_completion();

    int blk = 256;
    int grd = (n_edges + blk - 1) / blk;
    k_compress_weights<<<grd, blk, 0, stream_io>>>(n_edges, d_weights, d_weights_fp16);
    half *target_host_buffer = use_buffer_A ? h_io_buffer_A : h_io_buffer_B;
    CUDA_CHECK(cudaMemcpyAsync(target_host_buffer, d_weights_fp16, n_edges * sizeof(half), cudaMemcpyDeviceToHost, stream_io));
    CUDA_CHECK(cudaStreamSynchronize(stream_io));
    {
        std::lock_guard<std::mutex> lock(io_mutex);
        buffer_to_write = target_host_buffer;
        current_filename = filename;
        current_write_size = n_edges;
        has_pending_work = true;
        use_buffer_A = !use_buffer_A; // Move inside lock to prevent race condition
    }
    io_cv.notify_one();
}

void NeuroFlowCore::flush_wee_to_file_async(const std::string &filename)
{
    if (!d_wee_weights || n_wee_edges == 0)
    {
        std::cout << "[C++] Warning: No Exc->Exc weights to save (n_wee_edges=" << n_wee_edges << ")" << std::endl;
        return;
    }

    // Allocate device fp16 buffer for wee weights if not done
    static half *d_wee_weights_fp16 = nullptr;
    static half *h_wee_io_buffer_A = nullptr;
    static half *h_wee_io_buffer_B = nullptr;
    static bool use_wee_buffer_A = true;

    if (!d_wee_weights_fp16)
    {
        CUDA_CHECK(cudaMalloc(&d_wee_weights_fp16, n_wee_edges * sizeof(half)));
        CUDA_CHECK(cudaMallocHost(&h_wee_io_buffer_A, n_wee_edges * sizeof(half)));
        CUDA_CHECK(cudaMallocHost(&h_wee_io_buffer_B, n_wee_edges * sizeof(half)));
    }

    wait_for_io_completion();

    // First, extract current WEE weights from main weights array
    int blk = 256;
    int grd = (n_wee_edges + blk - 1) / blk;
    k_extract_wee_weights<<<grd, blk, 0, stream_io>>>(
        n_wee_edges, d_wee_edge_indices, d_weights, d_wee_weights);
    CUDA_CHECK(cudaGetLastError());

    // Compress wee weights to fp16 using stream_io
    k_compress_weights<<<grd, blk, 0, stream_io>>>(n_wee_edges, d_wee_weights, d_wee_weights_fp16);

    half *target_host_buffer = use_wee_buffer_A ? h_wee_io_buffer_A : h_wee_io_buffer_B;
    CUDA_CHECK(cudaMemcpyAsync(target_host_buffer, d_wee_weights_fp16, n_wee_edges * sizeof(half), cudaMemcpyDeviceToHost, stream_io));
    CUDA_CHECK(cudaStreamSynchronize(stream_io));

    {
        std::lock_guard<std::mutex> lock(io_mutex);
        buffer_to_write = target_host_buffer;
        current_filename = filename;
        current_write_size = n_wee_edges;
        has_pending_work = true;
        use_wee_buffer_A = !use_wee_buffer_A; // Move inside lock to prevent race condition
    }
    io_cv.notify_one();

    std::cout << "[C++] Flushing " << n_wee_edges << " Exc->Exc weights to " << filename << std::endl;
}

void NeuroFlowCore::setup_firing_rate_recording(int bin_size, const std::string &filename)
{
    if (bin_size <= 0)
    {
        std::cerr << "[C++] Warning: Invalid bin_size for firing rate recording: " << bin_size << std::endl;
        return;
    }

    firing_rate_bin_size = bin_size;
    firing_rate_filename = filename;

    // Allocate device memory for spike counts (unsigned short to save memory, max value 65535)
    CUDA_CHECK(cudaMalloc(&d_spike_counts, n_neurons * sizeof(unsigned short)));
    CUDA_CHECK(cudaMemset(d_spike_counts, 0, n_neurons * sizeof(unsigned short)));

    // Allocate pinned host memory for fast transfers
    CUDA_CHECK(cudaMallocHost(&h_spike_counts, n_neurons * sizeof(unsigned short)));

    std::cout << "[C++] Firing rate recording enabled: bin_size=" << bin_size
              << ", output=" << filename << std::endl;
}

void NeuroFlowCore::io_worker_loop()
{
    while (true)
    {
        std::unique_lock<std::mutex> lock(io_mutex);
        io_cv.wait(lock, [this]
                   { return has_pending_work || !io_running; });

        if (!io_running && !has_pending_work)
            break;

        if (has_pending_work)
        {
            half *buf = buffer_to_write;
            std::string fname = current_filename;
            size_t count = current_write_size;
            lock.unlock();

            FILE *fp = fopen(fname.c_str(), "ab");
            if (fp)
            {
                fwrite(buf, sizeof(half), count, fp);
                fclose(fp);
            }
            else
            {
                fprintf(stderr, "IO Thread Error: Cannot open %s\n", fname.c_str());
            }

            lock.lock();
            has_pending_work = false;
            io_cv.notify_all();
        }
    }
}

void NeuroFlowCore::wait_for_io_completion()
{
    std::unique_lock<std::mutex> lock(io_mutex);
    io_cv.wait(lock, [this]
               { return !has_pending_work; });
}

void NeuroFlowCore::set_weights_from_ptr(uintptr_t d_ptr, int numel)
{
    if (numel != n_edges)
    {
        throw std::runtime_error("Weight size mismatch! Expected " + std::to_string(n_edges) + " but got " + std::to_string(numel));
    }
    CUDA_CHECK(cudaMemcpy(d_weights, reinterpret_cast<void *>(d_ptr), n_edges * sizeof(float), cudaMemcpyDeviceToDevice));
    std::cout << "[GPU] Successfully loaded " << n_edges << " weights directly from GPU pointer." << std::endl;
}

void NeuroFlowCore::set_pregen_noise(const std::vector<float> &noise_flat)
{
    if (d_pregen_noise)
        cudaFree(d_pregen_noise);
    size_t sz = noise_flat.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_pregen_noise, sz));
    CUDA_CHECK(cudaMemcpy(d_pregen_noise, noise_flat.data(), sz, cudaMemcpyHostToDevice));
}

void NeuroFlowCore::set_input(const std::vector<float> &input_flat, int step_offset)
{
    size_t req_sz = input_flat.size() * sizeof(float);
    if (req_sz == 0)
        return;

    static size_t current_capacity = 0;

    if (!d_current_input || req_sz > current_capacity)
    {
        if (d_current_input)
            cudaFree(d_current_input);
        CUDA_CHECK(cudaMalloc(&d_current_input, req_sz));
        current_capacity = req_sz;
    }

    CUDA_CHECK(cudaMemcpy(d_current_input, input_flat.data(), req_sz, cudaMemcpyHostToDevice));
}

// TEMP: For alignment with Python.
std::vector<float> NeuroFlowCore::get_membrane_potentials()
{
    std::vector<float> host_V(n_neurons);
    CUDA_CHECK(cudaMemcpy(host_V.data(), d_V, n_neurons * sizeof(float), cudaMemcpyDeviceToHost));
    return host_V;
}

void NeuroFlowCore::set_initial_potentials(const std::vector<float> &init_V)
{
    if (init_V.size() != (size_t)n_neurons)
    {
        std::cerr << "[ERROR] Initial potential size mismatch: expected " << n_neurons
                  << ", got " << init_V.size() << std::endl;
        return;
    }
    CUDA_CHECK(cudaMemcpy(d_V, init_V.data(), n_neurons * sizeof(float), cudaMemcpyHostToDevice));
    std::cout << "[GPU] Set initial potentials from vector (" << n_neurons << " neurons)" << std::endl;
}

void NeuroFlowCore::apply_stdp()
{
    // 1. Decay and update traces based on spikes
    int blk = 128;
    int grd = (n_exc + blk - 1) / blk;

    static int *d_exc_idx = nullptr;
    if (!d_exc_idx && n_exc > 0)
    {
        CUDA_CHECK(cudaMalloc(&d_exc_idx, n_exc * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_exc_idx, h_exc_idx.data(), n_exc * sizeof(int), cudaMemcpyHostToDevice));
    }

    if (n_exc > 0)
    {
        k_decay_and_update_traces<<<grd, blk>>>(
            n_exc, d_pre_trace, d_post_trace, d_spikes, d_exc_idx);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2. Get spike count from device
    int spike_count_h = 0;
    CUDA_CHECK(cudaMemcpy(&spike_count_h, d_spike_count, sizeof(int), cudaMemcpyDeviceToHost));

    if (spike_count_h == 0)
        return; // No spikes, skip STDP

    // 3. LTD: For each firing pre-neuron, decrease weights to post neurons
    // [MODIFIED] Added d_w_min parameter for soft bound calculation
    if (d_csr_row_ptr && d_csr_col_ind && d_weights && d_w_min && d_w_max && d_exc_to_local)
    {
        int prop_blk = 128;
        int prop_grd = (spike_count_h + prop_blk - 1) / prop_blk;

        k_stdp_ltd_csr<<<prop_grd, prop_blk>>>(
            d_spike_queue, d_spike_count, d_csr_row_ptr, d_csr_col_ind,
            d_weights, d_w_min, d_w_max, d_exc_to_local, d_post_trace);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 4. LTP: For each firing post-neuron, increase weights from pre neurons
    // [MODIFIED] Added d_w_max parameter for soft bound calculation
    if (d_csc_col_ptr && d_csc_row_ind && d_csc_map && d_weights && d_w_max && d_w_min && d_exc_to_local)
    {
        int prop_blk = 128;
        int prop_grd = (spike_count_h + prop_blk - 1) / prop_blk;

        k_stdp_ltp_csc<<<prop_grd, prop_blk>>>(
            d_spike_queue, d_spike_count, d_csc_col_ptr, d_csc_row_ind,
            d_csc_map, d_weights, d_w_max, d_w_min, d_exc_to_local, d_pre_trace);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // 5. Clip weights to [0.5*base, 1.5*base]
    if (d_weights && d_w_min && d_w_max && n_edges > 0)
    {
        int clip_blk = 256;
        int clip_grd = (n_edges + clip_blk - 1) / clip_blk;

        k_clip_weights<<<clip_grd, clip_blk>>>(n_edges, d_weights, d_w_min, d_w_max);
        CUDA_CHECK(cudaGetLastError());
    }
}