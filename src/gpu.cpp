#include "gpu.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "profile.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// The kernels (OpenCL C, compiled for the GPU when the trainer starts).
// Every array is passed as (buffer, offset in floats), so one buffer can hold
// many matrices (all weights live in one, which makes Adam a single launch).
// ---------------------------------------------------------------------------
static const char* KERNELS = R"CLC(
// gemm: a GX x GY group of threads computes a TM x TN tile of c, going
// through k TK values at a time. Each thread computes WM x WN values of the
// tile (rows ty, ty + GY, ...; columns tx, tx + GX, ...), and loads LA
// numbers of each a slice and LB of each b slice. Sizes picked by timing
// the 12M model's training step on a Vega 8 (gfx90c).
#define GX 16
#define GY 16
#define TM 128
#define TN 64
#define TK 8
#define NT (GX * GY)
#define WM (TM / GY)
#define WN (TN / GX)
#define LA (TM * TK / NT)
#define LB (TK * TN / NT)
#define RW 128   // row kernels: threads per row
#define CH 32    // column sums: row chunks summed in parallel

// c = alpha * (a b) (+ c if accumulate), for a batch of matrices: group z
// works on matrix z, found at offset (z / bdiv) * s1 + (z % bdiv) * s2 (so
// a (window, head) pair can address its block of Q, K, V). Each matrix is
// read through row and column steps, so transposes need no copies.
__kernel __attribute__((reqd_work_group_size(GX, GY, 1)))
void gemm(const int n, const int inner, const int m,
          __global const float* a, const long a_off, const long a_rs, const long a_cs,
          const long a_s1, const long a_s2,
          __global const float* b, const long b_off, const long b_rs, const long b_cs,
          const long b_s1, const long b_s2,
          __global float* c, const long c_off, const long c_rs,
          const long c_s1, const long c_s2,
          const int bdiv, const float alpha, const int accumulate) {
    const int z = get_group_id(2);
    const long zo = z / bdiv, zi = z % bdiv;
    a += a_off + zo * a_s1 + zi * a_s2;
    b += b_off + zo * b_s1 + zi * b_s2;
    c += c_off + zo * c_s1 + zi * c_s2;
    // From here on 32-bit index math: 64-bit multiplies are slow on GPUs
    // (this alone made training 12% faster), and one matrix never has 2^31
    // elements (the host checks).
    const int ars = a_rs, acs = a_cs, brs = b_rs, bcs = b_cs, crs = c_rs;

    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * GX + tx;
    const int col0 = get_group_id(0) * TN, row0 = get_group_id(1) * TM;

    __local float As[TK][TM + 1];  // As[k][row]; +1 avoids bank conflicts
    __local float Bs[TK][TN];      // Bs[k][col]

    float acc[WM][WN];
    for (int i = 0; i < WM; i++)
        for (int j = 0; j < WN; j++) acc[i][j] = 0.0f;

    // Element e of a slice: for a, row r and k index kk; for b, k index kb
    // and column cc. Neighbouring threads take neighbouring addresses,
    // whichever way the matrix is stored, so the reads combine.
    #define A_ELEM(e, r, kk) if (acs == 1) { r = (e) / TK; kk = (e) % TK; } else { r = (e) % TM; kk = (e) / TM; }
    #define B_ELEM(e, kb, cc) if (bcs == 1) { kb = (e) / TN; cc = (e) % TN; } else { kb = (e) % TK; cc = (e) / TK; }

    // Registers hold the next slice of a and b while the current one is
    // multiplied, so the slow memory reads overlap the math. Outside the
    // matrix they hold 0, which adds nothing.
    float ra[LA], rb[LB];
    #define LOAD(k0) \
        for (int l = 0; l < LA; l++) { \
            int r, kk; A_ELEM(tid + l * NT, r, kk) \
            const int gr = row0 + r, gk = (k0) + kk; \
            ra[l] = (gr < n && gk < inner) ? a[gr * ars + gk * acs] : 0.0f; \
        } \
        for (int l = 0; l < LB; l++) { \
            int kb, cc; B_ELEM(tid + l * NT, kb, cc) \
            const int gkb = (k0) + kb, gc = col0 + cc; \
            rb[l] = (gkb < inner && gc < m) ? b[gkb * brs + gc * bcs] : 0.0f; \
        }

    LOAD(0)
    for (int k0 = 0; k0 < inner; k0 += TK) {
        for (int l = 0; l < LA; l++) { int r, kk; A_ELEM(tid + l * NT, r, kk) As[kk][r] = ra[l]; }
        for (int l = 0; l < LB; l++) { int kb, cc; B_ELEM(tid + l * NT, kb, cc) Bs[kb][cc] = rb[l]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k0 + TK < inner) { LOAD(k0 + TK) }

        #pragma unroll
        for (int kk = 0; kk < TK; kk++) {
            float av[WM], bv[WN];
            for (int i = 0; i < WM; i++) av[i] = As[kk][ty + i * GY];
            for (int j = 0; j < WN; j++) bv[j] = Bs[kk][tx + j * GX];
            for (int i = 0; i < WM; i++)
                for (int j = 0; j < WN; j++) acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < WM; i++) {
        const int r = row0 + ty + i * GY;
        for (int j = 0; j < WN; j++) {
            const int cl = col0 + tx + j * GX;
            if (r < n && cl < m) {
                __global float* out = c + r * crs + cl;
                *out = alpha * acc[i][j] + (accumulate ? *out : 0.0f);
            }
        }
    }
}

// Sum / max of one value per thread across the RW threads of a group.
float group_sum(__local float* t, float v) {
    const int lid = get_local_id(0);
    t[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = RW / 2; s > 0; s >>= 1) {
        if (lid < s) t[lid] += t[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = t[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

float group_max(__local float* t, float v) {
    const int lid = get_local_id(0);
    t[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = RW / 2; s > 0; s >>= 1) {
        if (lid < s) t[lid] = fmax(t[lid], t[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float r = t[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

// x = token_emb[ids] + pos_emb[row % T]
__kernel void embed(__global const float* tok, const long to, __global const float* pos, const long po,
                    __global const int* ids, __global float* x, const long xo,
                    const int rows, const int d, const int T) {
    const int j = get_global_id(0), i = get_global_id(1);
    if (j >= d || i >= rows) return;
    x[xo + (long)i * d + j] = tok[to + (long)ids[i] * d + j] + pos[po + (long)(i % T) * d + j];
}

// One group per row. Also saves each row's mean and 1/std for the backward pass.
__kernel __attribute__((reqd_work_group_size(RW, 1, 1)))
void layer_norm(__global const float* x, const long xo, __global float* y, const long yo,
                __global const float* g, const long go, __global const float* b, const long bo,
                __global float* mean, const long mo, __global float* rstd, const long ro,
                const int cols, const float eps) {
    __local float t[RW];
    const int i = get_group_id(0), lid = get_local_id(0);
    x += xo + (long)i * cols;
    y += yo + (long)i * cols;
    float s = 0.0f;
    for (int j = lid; j < cols; j += RW) s += x[j];
    const float mu = group_sum(t, s) / cols;
    float v = 0.0f;
    for (int j = lid; j < cols; j += RW) { const float d = x[j] - mu; v += d * d; }
    const float rs = 1.0f / sqrt(group_sum(t, v) / cols + eps);
    for (int j = lid; j < cols; j += RW) y[j] = (x[j] - mu) * rs * g[go + j] + b[bo + j];
    if (lid == 0) { mean[mo + i] = mu; rstd[ro + i] = rs; }
}

// dx (+)= layer-norm backward of dy, one group per row (see layer_norm_backward).
__kernel __attribute__((reqd_work_group_size(RW, 1, 1)))
void layer_norm_back(__global const float* x, const long xo,
                     __global const float* mean, const long mo, __global const float* rstd, const long ro,
                     __global const float* g, const long go,
                     __global const float* dy, const long dyo, __global float* dx, const long dxo,
                     const int cols, const int add) {
    __local float t[RW];
    const int i = get_group_id(0), lid = get_local_id(0);
    x += xo + (long)i * cols;
    dy += dyo + (long)i * cols;
    dx += dxo + (long)i * cols;
    const float mu = mean[mo + i], rs = rstd[ro + i];
    float s1 = 0.0f, s2 = 0.0f;
    for (int j = lid; j < cols; j += RW) {
        const float xh = (x[j] - mu) * rs, dxh = dy[j] * g[go + j];
        s1 += dxh;
        s2 += dxh * xh;
    }
    s1 = group_sum(t, s1);
    s2 = group_sum(t, s2);
    for (int j = lid; j < cols; j += RW) {
        const float xh = (x[j] - mu) * rs, dxh = dy[j] * g[go + j];
        const float v = rs / cols * (cols * dxh - s1 - xh * s2);
        dx[j] = add ? dx[j] + v : v;
    }
}

// Column sums in two passes, so no two threads add into one place:
// part[chunk][j] = sum over the chunk's rows of src(i, j) (times x-hat(i, j)
// if with_xhat, for layer-norm gamma), then col_finish adds the chunks.
__kernel void col_partial(__global const float* src, const long so,
                          __global const float* x, const long xo,
                          __global const float* mean, const long mo, __global const float* rstd, const long ro,
                          const int rows, const int cols, const int with_xhat, __global float* part) {
    const int j = get_global_id(0), ch = get_global_id(1);
    if (j >= cols) return;
    const int per = (rows + CH - 1) / CH;
    const int i1 = min(rows, (ch + 1) * per);
    float s = 0.0f;
    for (int i = ch * per; i < i1; i++) {
        float v = src[so + (long)i * cols + j];
        if (with_xhat) v *= (x[xo + (long)i * cols + j] - mean[mo + i]) * rstd[ro + i];
        s += v;
    }
    part[ch * cols + j] = s;
}

__kernel void col_finish(__global const float* part, const int cols, __global float* dst, const long dso) {
    const int j = get_global_id(0);
    if (j >= cols) return;
    float s = 0.0f;
    for (int ch = 0; ch < CH; ch++) s += part[ch * cols + j];
    dst[dso + j] = s;
}

// Each T x T block of scores becomes causal attention weights in place:
// row i keeps columns 0..i (softmaxed), the rest become 0.
__kernel __attribute__((reqd_work_group_size(RW, 1, 1)))
void causal_softmax(__global float* p, const long po, const int T) {
    __local float t[RW];
    const int r = get_group_id(0), lid = get_local_id(0);
    const int i = r % T;
    __global float* row = p + po + (long)r * T;
    float mx = -INFINITY;
    for (int j = lid; j <= i; j += RW) mx = fmax(mx, row[j]);
    mx = group_max(t, mx);
    float s = 0.0f;
    for (int j = lid; j <= i; j += RW) s += exp(row[j] - mx);
    s = group_sum(t, s);
    for (int j = lid; j < T; j += RW) row[j] = j <= i ? exp(row[j] - mx) / s : 0.0f;
}

// d = p * (d - sum(d * p)) per row, in place (softmax backward).
__kernel __attribute__((reqd_work_group_size(RW, 1, 1)))
void softmax_back(__global const float* p, const long po, __global float* d, const long dof, const int T) {
    __local float t[RW];
    const int r = get_group_id(0), lid = get_local_id(0);
    p += po + (long)r * T;
    d += dof + (long)r * T;
    float dot = 0.0f;
    for (int j = lid; j < T; j += RW) dot += d[j] * p[j];
    dot = group_sum(t, dot);
    for (int j = lid; j < T; j += RW) d[j] = p[j] * (d[j] - dot);
}

// Per row: loss = -log softmax(logits)[target], then the logits are
// replaced by the loss gradient (softmax - one_hot) * inv_n.
__kernel __attribute__((reqd_work_group_size(RW, 1, 1)))
void cross_entropy(__global float* l, const long lo, __global const int* targets,
                   const int V, const float inv_n, __global float* loss) {
    __local float t[RW];
    const int r = get_group_id(0), lid = get_local_id(0);
    __global float* row = l + lo + (long)r * V;
    const int target = targets[r];
    float mx = -INFINITY;
    for (int j = lid; j < V; j += RW) mx = fmax(mx, row[j]);
    mx = group_max(t, mx);
    float s = 0.0f;
    for (int j = lid; j < V; j += RW) s += exp(row[j] - mx);
    s = group_sum(t, s);
    const float target_logit = row[target];
    barrier(CLK_GLOBAL_MEM_FENCE);  // everyone has read it before it's overwritten
    if (lid == 0) loss[r] = log(s) + mx - target_logit;
    for (int j = lid; j < V; j += RW) {
        row[j] = (exp(row[j] - mx) / s - (j == target ? 1.0f : 0.0f)) * inv_n;
    }
}

#define GELU_K 0.7978845608028654f  // sqrt(2 / pi)
#define GELU_C 0.044715f

__kernel void gelu(__global const float* x, const long xo, __global float* y, const long yo, const int n) {
    const int e = get_global_id(0);
    if (e >= n) return;
    const float v = x[xo + e];
    y[yo + e] = 0.5f * v * (1.0f + tanh(GELU_K * (v + GELU_C * v * v * v)));
}

// d *= gelu'(x), in place.
__kernel void gelu_back(__global const float* x, const long xo, __global float* d, const long dof, const int n) {
    const int e = get_global_id(0);
    if (e >= n) return;
    const float v = x[xo + e];
    const float t = tanh(GELU_K * (v + GELU_C * v * v * v));
    const float du = GELU_K * (1.0f + 3.0f * GELU_C * v * v);
    d[dof + e] *= 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du;
}

__kernel void add_bias(__global float* x, const long xo, __global const float* b, const long bo,
                       const int rows, const int cols) {
    const int j = get_global_id(0), i = get_global_id(1);
    if (j >= cols || i >= rows) return;
    x[xo + (long)i * cols + j] += b[bo + j];
}

__kernel void copy(__global float* dst, const long dso, __global const float* src, const long so, const int n) {
    const int e = get_global_id(0);
    if (e < n) dst[dso + e] = src[so + e];
}

// Token embedding gradient: row v adds dx over the positions with id v,
// listed (in order) at pos[off[v] .. off[v + 1]).
__kernel void embed_back(__global const float* dx, const long dxo,
                         __global const int* off, __global const int* pos,
                         __global float* dt, const long dto, const int d, const int V) {
    const int j = get_global_id(0), v = get_global_id(1);
    if (j >= d || v >= V) return;
    float s = 0.0f;
    for (int q = off[v]; q < off[v + 1]; q++) s += dx[dxo + (long)pos[q] * d + j];
    dt[dto + (long)v * d + j] = s;
}

// Position embedding gradient: position p adds dx over every window; rows
// past the window length weren't used, so they get 0.
__kernel void pos_back(__global const float* dx, const long dxo, __global float* dp, const long dpo,
                       const int d, const int T, const int windows, const int max_T) {
    const int j = get_global_id(0), p = get_global_id(1);
    if (j >= d || p >= max_T) return;
    float s = 0.0f;
    if (p < T) {
        for (int w = 0; w < windows; w++) s += dx[dxo + ((long)w * T + p) * d + j];
    }
    dp[dpo + (long)p * d + j] = s;
}

// part[thread] = sum of squares of its share of g (the host adds the parts).
__kernel void sum_squares(__global const float* g, const long n, __global float* part) {
    const int id = get_global_id(0), all = get_global_size(0);
    float s = 0.0f;
    for (long e = id; e < n; e += all) s += g[e] * g[e];
    part[id] = s;
}

// Adam on every weight at once, same formula as Adam::step, with the
// gradient first multiplied by scale (the norm clipping factor).
__kernel void adam(__global float* p, __global const float* g, __global float* m, __global float* v,
                   const long n, const float scale, const float b1, const float b2,
                   const float step_size, const float inv_correct2, const float eps) {
    const long e = get_global_id(0);
    if (e >= n) return;
    const float gi = g[e] * scale;
    m[e] = b1 * m[e] + (1 - b1) * gi;
    v[e] = b2 * v[e] + (1 - b2) * gi * gi;
    p[e] -= step_size * m[e] / (sqrt(v[e] * inv_correct2) + eps);
}
)CLC";

namespace {

const int RW = 128, CH = 32, NORM_PARTS = 16384;

// Must match the kernel's GX, GY, TM, TN.
const int GEMM_GX = 16, GEMM_GY = 16, GEMM_TM = 128, GEMM_TN = 64;

void check(cl_int err, const char* what) {
    if (err != CL_SUCCESS) {
        throw std::runtime_error(std::string("GPU: ") + what + " failed (OpenCL error " +
                                 std::to_string(err) + ").");
    }
}

std::size_t round_up(std::size_t x, std::size_t to) {
    return (x + to - 1) / to * to;
}

// An array on the GPU: a buffer and where in it the array starts (in floats).
struct View {
    cl_mem mem = nullptr;
    cl_long off = 0;
    View at(std::size_t floats) const { return {mem, off + static_cast<cl_long>(floats)}; }
};

// A matrix as gemm reads it: element (i, k) is at off + i * rs + k * cs,
// plus the batch offsets (z / bdiv) * s1 + (z % bdiv) * s2.
struct Operand {
    View v;
    cl_long rs, cs, s1 = 0, s2 = 0;
};

// Stored rows x cols, read as is or transposed.
Operand normal(View v, std::size_t cols) { return {v, static_cast<cl_long>(cols), 1}; }
Operand transposed(View v, std::size_t cols) { return {v, 1, static_cast<cl_long>(cols)}; }

}  // namespace

struct GpuTrainer::Impl {
    GPTConfig cfg;
    std::size_t max_windows;
    std::size_t steps;  // Adam steps taken
    double beta1, beta2, eps;

    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    std::string name;
    std::vector<cl_mem> owned;  // released in the destructor
    cl_kernel k_gemm, k_embed, k_ln, k_ln_back, k_col_partial, k_col_finish, k_softmax,
        k_softmax_back, k_ce, k_gelu, k_gelu_back, k_bias, k_copy, k_embed_back, k_pos_back,
        k_sumsq, k_adam;
    std::vector<cl_kernel> kernels;

#ifdef NUCLEUS_PROFILE
    // make profile: every launch's GPU time, by kernel (gemm by shape), added
    // to the PROF_SCOPE table as "gpu ...".
    std::vector<std::pair<std::string, cl_event>> timed;
    cl_event* event_for(std::string label) {
        timed.push_back({std::move(label), nullptr});
        return &timed.back().second;  // filled in by the enqueue right away
    }
    void collect() {
        clFinish(queue);
        std::lock_guard<std::mutex> lock(prof_mutex());
        for (auto& [label, e] : timed) {
            cl_ulong t0 = 0, t1 = 0;
            clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr);
            clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr);
            ProfStat& st = prof_stats()["gpu " + label];
            st.ms += (t1 - t0) * 1e-6;
            st.calls++;
            clReleaseEvent(e);
        }
        timed.clear();
    }
#else
    void collect() {}
#endif

    // All weights in one buffer, in parameters() order; gradients and Adam's
    // m and v in the same layout.
    std::vector<std::size_t> offsets;
    std::size_t total = 0;
    cl_mem params, grads, adam_m, adam_v;

    // Activations of one layer, kept for the backward pass.
    struct Layer {
        View x, a, mean1, rstd1, Q, K, V, P, joined, h, c, mean2, rstd2, f1, g;
    };
    std::vector<Layer> layers;
    View x_last, xf, meanf, rstdf, logits, row_loss;
    // Backward temporaries.
    View dx, dh, dff, dQ, dK, dV, dJ, dXa, dP, part, norm_part;
    cl_mem ids_buf, targets_buf, csr_off, csr_pos;

    cl_mem alloc(std::size_t floats) {
        cl_int err;
        cl_mem m = clCreateBuffer(context, CL_MEM_READ_WRITE, std::max<std::size_t>(floats, 1) * 4,
                                  nullptr, &err);
        check(err, "allocating GPU memory");
        owned.push_back(m);
        return m;
    }
    View view(std::size_t floats) { return {alloc(floats), 0}; }

    // Parameter k (in parameters() order) of the weights or gradients.
    View param(std::size_t k) const { return {params, static_cast<cl_long>(offsets[k])}; }
    View grad(std::size_t k) const { return {grads, static_cast<cl_long>(offsets[k])}; }
    // Index of item i of block l: ln1_gamma, ln1_beta, Wq, Wk, Wv, Wo,
    // ln2_gamma, ln2_beta, W1, b1, W2, b2 (as parameters() lists them).
    static std::size_t block_item(std::size_t l, std::size_t i) { return 2 + 12 * l + i; }
    std::size_t lnf_gamma() const { return 2 + 12 * cfg.num_layers; }
    std::size_t w_out() const { return lnf_gamma() + 2; }

    // ---- launching kernels ----
    struct Args {
        cl_kernel k;
        cl_uint i = 0;
        template <typename T> void raw(const T& x) { check(clSetKernelArg(k, i++, sizeof(T), &x), "setting a kernel argument"); }
        void add(const View& v) { raw(v.mem); raw(v.off); }
        void add(cl_mem m) { raw(m); }
        void add(cl_int x) { raw(x); }
        void add(cl_long x) { raw(x); }
        void add(cl_float x) { raw(x); }
    };
    template <typename... A>
    void run(cl_kernel k, std::size_t g0, std::size_t g1, std::size_t l0, std::size_t l1, A... args) {
        Args a{k};
        (a.add(args), ...);
        const std::size_t global[2] = {round_up(g0, l0), round_up(g1, l1)};
        const std::size_t local[2] = {l0, l1};
        cl_event* ev = nullptr;
#ifdef NUCLEUS_PROFILE
        char kname[64] = {};
        clGetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, sizeof kname - 1, kname, nullptr);
        ev = event_for(kname);
#endif
        check(clEnqueueNDRangeKernel(queue, k, 2, nullptr, global, local, 0, nullptr, ev),
              "running a kernel");
    }

    void gemm(std::size_t n, std::size_t inner, std::size_t m, const Operand& A, const Operand& B,
              const Operand& C, std::size_t batches = 1, std::size_t bdiv = 1,
              float alpha = 1.0f, bool accumulate = false) {
        Args a{k_gemm};
        a.add(cl_int(n)); a.add(cl_int(inner)); a.add(cl_int(m));
        a.add(A.v); a.add(A.rs); a.add(A.cs); a.add(A.s1); a.add(A.s2);
        a.add(B.v); a.add(B.rs); a.add(B.cs); a.add(B.s1); a.add(B.s2);
        a.add(C.v); a.add(C.rs); a.add(C.s1); a.add(C.s2);
        a.add(cl_int(bdiv)); a.add(cl_float(alpha)); a.add(cl_int(accumulate ? 1 : 0));
        const std::size_t global[3] = {(m + GEMM_TN - 1) / GEMM_TN * GEMM_GX,
                                       (n + GEMM_TM - 1) / GEMM_TM * GEMM_GY, batches};
        const std::size_t local[3] = {GEMM_GX, GEMM_GY, 1};
        cl_event* ev = nullptr;
#ifdef NUCLEUS_PROFILE
        // e.g. "gemm 2048x384x1536 A^T": n x inner x m, which operand is
        // read transposed, and how many matrices in the batch.
        std::string label = "gemm " + std::to_string(n) + "x" + std::to_string(inner) + "x" +
                            std::to_string(m) + (A.cs != 1 ? " A^T" : "") + (B.cs != 1 ? " B^T" : "");
        if (batches > 1) label += " (x" + std::to_string(batches) + ")";
        ev = event_for(label);
#endif
        check(clEnqueueNDRangeKernel(queue, k_gemm, 3, nullptr, global, local, 0, nullptr, ev),
              "running gemm");
    }
    // C (+)= A B, all stored normally: A n x inner, B inner x m.
    void mm(View C, View A, View B, std::size_t n, std::size_t inner, std::size_t m, bool acc = false) {
        gemm(n, inner, m, normal(A, inner), normal(B, m), normal(C, m), 1, 1, 1.0f, acc);
    }
    // C = A^T B: A stored inner x n, B stored inner x m.
    void mm_at(View C, View A, View B, std::size_t n, std::size_t inner, std::size_t m) {
        gemm(n, inner, m, transposed(A, n), normal(B, m), normal(C, m));
    }
    // C (+)= A B^T: A stored n x inner, B stored m x inner.
    void mm_bt(View C, View A, View B, std::size_t n, std::size_t inner, std::size_t m, bool acc = false) {
        gemm(n, inner, m, normal(A, inner), transposed(B, inner), normal(C, m), 1, 1, 1.0f, acc);
    }

    void layer_norm(View x, View y, std::size_t gk, View mean, View rstd, std::size_t rows) {
        run(k_ln, rows * RW, 1, RW, 1, x, y, param(gk), param(gk + 1), mean, rstd,
            cl_int(cfg.d_model), cl_float(1e-5f));
    }
    // dx (+)= backward of layer_norm(x) given dy; gradients of gamma, beta
    // (parameters gk, gk + 1) are written.
    void layer_norm_back(View x, View mean, View rstd, std::size_t gk, View dy, View dx,
                         std::size_t rows, bool add) {
        const cl_int d = cl_int(cfg.d_model);
        run(k_ln_back, rows * RW, 1, RW, 1, x, mean, rstd, param(gk), dy, dx, d, cl_int(add));
        col_sum(dy, rows, cfg.d_model, grad(gk), x, mean, rstd, true);
        col_sum(dy, rows, cfg.d_model, grad(gk + 1), x, mean, rstd, false);
    }
    void col_sum(View src, std::size_t rows, std::size_t cols, View dst,
                 View x, View mean, View rstd, bool with_xhat) {
        run(k_col_partial, cols, CH, 64, 1, src, x, mean, rstd, cl_int(rows), cl_int(cols),
            cl_int(with_xhat), part.mem);
        run(k_col_finish, cols, 1, 64, 1, part.mem, cl_int(cols), dst);
    }
    void bias_grad(View dy, std::size_t rows, std::size_t cols, View dst) {
        col_sum(dy, rows, cols, dst, dy, dy, dy, false);  // x, mean, rstd unused
    }
    void copy(View dst, View src, std::size_t n) {
        run(k_copy, n, 1, 256, 1, dst, src, cl_int(n));
    }
    void add_bias(View x, std::size_t bk, std::size_t rows, std::size_t cols) {
        run(k_bias, cols, rows, 64, 4, x, param(bk), cl_int(rows), cl_int(cols));
    }

    // ---- the model ----
    void upload_ids(const std::vector<std::size_t>& ids, const std::vector<std::size_t>& targets,
                    std::size_t windows, bool for_backward);
    double forward(std::size_t windows);
    void backward(std::size_t windows);
};

void GpuTrainer::Impl::upload_ids(const std::vector<std::size_t>& ids,
                                  const std::vector<std::size_t>& targets,
                                  std::size_t windows, bool for_backward) {
    const std::size_t T = cfg.max_seq_len, rows = windows * T;
    if (windows == 0 || windows > max_windows || ids.size() != rows || targets.size() != rows) {
        throw std::invalid_argument(
            "GpuTrainer: need 1.." + std::to_string(max_windows) + " windows of " +
            std::to_string(T) + " ids and targets, got " + std::to_string(ids.size()) +
            " ids and " + std::to_string(targets.size()) + " targets for " +
            std::to_string(windows) + " windows.");
    }
    std::vector<cl_int> id32(rows), t32(rows);
    for (std::size_t i = 0; i < rows; i++) {
        if (ids[i] >= cfg.vocab_size || targets[i] >= cfg.vocab_size) {
            throw std::out_of_range("GpuTrainer: a token id is outside the vocabulary.");
        }
        id32[i] = cl_int(ids[i]);
        t32[i] = cl_int(targets[i]);
    }
    check(clEnqueueWriteBuffer(queue, ids_buf, CL_TRUE, 0, rows * 4, id32.data(), 0, nullptr, nullptr), "sending ids");
    check(clEnqueueWriteBuffer(queue, targets_buf, CL_TRUE, 0, rows * 4, t32.data(), 0, nullptr, nullptr), "sending targets");
    if (!for_backward) return;

    // For the embedding gradient: each id's positions, in order (a counting sort).
    std::vector<cl_int> off(cfg.vocab_size + 1, 0), pos(rows);
    for (std::size_t i = 0; i < rows; i++) off[ids[i] + 1]++;
    for (std::size_t v = 0; v < cfg.vocab_size; v++) off[v + 1] += off[v];
    std::vector<cl_int> fill(off.begin(), off.end() - 1);
    for (std::size_t i = 0; i < rows; i++) pos[fill[ids[i]]++] = cl_int(i);
    check(clEnqueueWriteBuffer(queue, csr_off, CL_TRUE, 0, off.size() * 4, off.data(), 0, nullptr, nullptr), "sending ids");
    check(clEnqueueWriteBuffer(queue, csr_pos, CL_TRUE, 0, rows * 4, pos.data(), 0, nullptr, nullptr), "sending ids");
}

double GpuTrainer::Impl::forward(std::size_t windows) {
    const std::size_t T = cfg.max_seq_len, d = cfg.d_model, H = cfg.num_heads;
    const std::size_t hd = d / H, R = windows * T, Z = windows * H, V = cfg.vocab_size;
    const float s = 1.0f / std::sqrt(static_cast<float>(hd));

    run(k_embed, d, R, 64, 4, param(0), param(1), ids_buf, layers[0].x,
        cl_int(R), cl_int(d), cl_int(T));

    for (std::size_t l = 0; l < cfg.num_layers; l++) {
        Layer& L = layers[l];
        const View out = l + 1 < cfg.num_layers ? layers[l + 1].x : x_last;

        layer_norm(L.x, L.a, block_item(l, 0), L.mean1, L.rstd1, R);
        mm(L.Q, L.a, param(block_item(l, 2)), R, d, d);
        mm(L.K, L.a, param(block_item(l, 3)), R, d, d);
        mm(L.V, L.a, param(block_item(l, 4)), R, d, d);

        // Every (window w, head h) at once: z = w * H + h. Its block of Q is
        // T rows from w * T, dh columns from h * dh; its P is z-th T x T.
        const Operand Qz{L.Q, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand Kz_t{L.K, 1, cl_long(d), cl_long(T * d), cl_long(hd)};
        const Operand Vz{L.V, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand Pz{L.P, cl_long(T), 1, cl_long(H * T * T), cl_long(T * T)};
        const Operand Jz{L.joined, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        gemm(T, hd, T, Qz, Kz_t, Pz, Z, H, s);           // scores = s Q K^T
        run(k_softmax, Z * T * RW, 1, RW, 1, L.P, cl_int(T));
        gemm(T, T, hd, Pz, Vz, Jz, Z, H);                // joined = P V

        copy(L.h, L.x, R * d);                           // h = x + joined Wo
        mm(L.h, L.joined, param(block_item(l, 5)), R, d, d, true);

        layer_norm(L.h, L.c, block_item(l, 6), L.mean2, L.rstd2, R);
        mm(L.f1, L.c, param(block_item(l, 8)), R, d, 4 * d);
        add_bias(L.f1, block_item(l, 9), R, 4 * d);
        run(k_gelu, R * 4 * d, 1, 256, 1, L.f1, L.g, cl_int(R * 4 * d));
        copy(out, L.h, R * d);                           // out = h + g W2 + b2
        mm(out, L.g, param(block_item(l, 10)), R, 4 * d, d, true);
        add_bias(out, block_item(l, 11), R, d);
    }

    layer_norm(x_last, xf, lnf_gamma(), meanf, rstdf, R);
    mm(logits, xf, param(w_out()), R, d, V);
    run(k_ce, R * RW, 1, RW, 1, logits, targets_buf, cl_int(V), cl_float(1.0f / R), row_loss.mem);

    std::vector<float> losses(R);
    check(clEnqueueReadBuffer(queue, row_loss.mem, CL_TRUE, 0, R * 4, losses.data(), 0, nullptr, nullptr),
          "reading the loss");
    double total = 0.0;
    for (float x : losses) total += x;
    collect();
    return total / static_cast<double>(R);
}

// Gradients of the loss forward() just computed (its logits now hold dlogits).
void GpuTrainer::Impl::backward(std::size_t windows) {
    const std::size_t T = cfg.max_seq_len, d = cfg.d_model, H = cfg.num_heads;
    const std::size_t hd = d / H, R = windows * T, Z = windows * H, V = cfg.vocab_size;
    const float s = 1.0f / std::sqrt(static_cast<float>(hd));

    // logits = xf W_out
    mm_at(grad(w_out()), xf, logits, d, R, V);
    mm_bt(dXa, logits, param(w_out()), R, V, d);     // dXa as scratch for dxf
    layer_norm_back(x_last, meanf, rstdf, lnf_gamma(), dXa, dx, R, false);

    for (std::size_t l = cfg.num_layers; l-- > 0;) {
        Layer& L = layers[l];
        // dx holds the gradient of this block's output; it becomes the
        // gradient of its input.

        // out = h + g W2 + b2
        mm_at(grad(block_item(l, 10)), L.g, dx, 4 * d, R, d);
        bias_grad(dx, R, d, grad(block_item(l, 11)));
        mm_bt(dff, dx, param(block_item(l, 10)), R, d, 4 * d);
        run(k_gelu_back, R * 4 * d, 1, 256, 1, L.f1, dff, cl_int(R * 4 * d));
        // f1 = c W1 + b1
        mm_at(grad(block_item(l, 8)), L.c, dff, d, R, 4 * d);
        bias_grad(dff, R, 4 * d, grad(block_item(l, 9)));
        mm_bt(dXa, dff, param(block_item(l, 8)), R, 4 * d, d);
        // c = ln2(h); the shortcut adds dx to dh
        copy(dh, dx, R * d);
        layer_norm_back(L.h, L.mean2, L.rstd2, block_item(l, 6), dXa, dh, R, true);

        // h = x + joined Wo
        mm_at(grad(block_item(l, 5)), L.joined, dh, d, R, d);
        mm_bt(dJ, dh, param(block_item(l, 5)), R, d, d);

        // Per (window, head), as in the forward pass.
        const Operand Qz{L.Q, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand Kz{L.K, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand Vz_t{L.V, 1, cl_long(d), cl_long(T * d), cl_long(hd)};
        const Operand Pz_t{L.P, 1, cl_long(T), cl_long(H * T * T), cl_long(T * T)};
        const Operand dPz{dP, cl_long(T), 1, cl_long(H * T * T), cl_long(T * T)};
        const Operand dPz_t{dP, 1, cl_long(T), cl_long(H * T * T), cl_long(T * T)};
        const Operand dJz{dJ, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand dQz{dQ, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand dKz{dK, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        const Operand dVz{dV, cl_long(d), 1, cl_long(T * d), cl_long(hd)};
        gemm(T, hd, T, dJz, Vz_t, dPz, Z, H);            // dP = dJ V^T
        gemm(T, T, hd, Pz_t, dJz, dVz, Z, H);            // dV = P^T dJ
        run(k_softmax_back, Z * T * RW, 1, RW, 1, L.P, dP, cl_int(T));  // dP -> dS
        gemm(T, T, hd, dPz, Kz, dQz, Z, H, s);           // dQ = s dS K
        gemm(T, T, hd, dPz_t, Qz, dKz, Z, H, s);         // dK = s dS^T Q

        // Q = a Wq etc.; a feeds all three, so its gradient is the sum.
        mm_bt(dXa, dQ, param(block_item(l, 2)), R, d, d);
        mm_bt(dXa, dK, param(block_item(l, 3)), R, d, d, true);
        mm_bt(dXa, dV, param(block_item(l, 4)), R, d, d, true);
        mm_at(grad(block_item(l, 2)), L.a, dQ, d, R, d);
        mm_at(grad(block_item(l, 3)), L.a, dK, d, R, d);
        mm_at(grad(block_item(l, 4)), L.a, dV, d, R, d);

        // a = ln1(x); the shortcut adds dh
        copy(dx, dh, R * d);
        layer_norm_back(L.x, L.mean1, L.rstd1, block_item(l, 0), dXa, dx, R, true);
    }

    // x = token_emb[ids] + pos_emb[row % T]
    run(k_embed_back, d, V, 64, 4, dx, csr_off, csr_pos, grad(0), cl_int(d), cl_int(V));
    run(k_pos_back, d, cfg.max_seq_len, 64, 4, dx, grad(1), cl_int(d), cl_int(T),
        cl_int(windows), cl_int(cfg.max_seq_len));
}

GpuTrainer::GpuTrainer(const GPT& model, const Adam& adam, std::size_t max_windows)
    : impl_(new Impl) {
    Impl& g = *impl_;
    g.cfg = model.config;
    g.max_windows = max_windows;
    g.steps = adam.steps();
    g.beta1 = adam.beta1();
    g.beta2 = adam.beta2();
    g.eps = adam.eps();
    if (max_windows == 0) throw std::invalid_argument("GpuTrainer: max_windows must be positive.");
    if (std::max(model.config.vocab_size, max_windows * model.config.max_seq_len * 4 * model.config.d_model) > 0x7fffffff) {
        throw std::invalid_argument("GpuTrainer: model or batch too big for the GPU kernels' int indexes.");
    }

    // ---- find a GPU and compile the kernels ----
    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        throw std::runtime_error("GPU: no OpenCL platform (is a GPU driver installed?).");
    }
    std::vector<cl_platform_id> platforms(num_platforms);
    clGetPlatformIDs(num_platforms, platforms.data(), nullptr);
    cl_device_id device = nullptr;
    for (cl_platform_id p : platforms) {
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &device, nullptr) == CL_SUCCESS) break;
        device = nullptr;
    }
    if (!device) throw std::runtime_error("GPU: no OpenCL GPU found.");
    char name[256] = {};
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name - 1, name, nullptr);
    g.name = name;

    cl_int err;
    g.context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    check(err, "creating a context");
#ifdef NUCLEUS_PROFILE
    g.queue = clCreateCommandQueue(g.context, device, CL_QUEUE_PROFILING_ENABLE, &err);
#else
    g.queue = clCreateCommandQueue(g.context, device, 0, &err);
#endif
    check(err, "creating a queue");
    g.program = clCreateProgramWithSource(g.context, 1, &KERNELS, nullptr, &err);
    check(err, "loading the kernels");
    if (clBuildProgram(g.program, 1, &device, "", nullptr, nullptr) != CL_SUCCESS) {
        std::size_t len = 0;
        clGetProgramBuildInfo(g.program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
        std::string log(len, '\0');
        clGetProgramBuildInfo(g.program, device, CL_PROGRAM_BUILD_LOG, len, log.data(), nullptr);
        throw std::runtime_error("GPU: the kernels didn't compile:\n" + log);
    }
    auto kernel = [&](const char* kname) {
        cl_kernel k = clCreateKernel(g.program, kname, &err);
        check(err, kname);
        g.kernels.push_back(k);
        return k;
    };
    g.k_gemm = kernel("gemm");
    g.k_embed = kernel("embed");
    g.k_ln = kernel("layer_norm");
    g.k_ln_back = kernel("layer_norm_back");
    g.k_col_partial = kernel("col_partial");
    g.k_col_finish = kernel("col_finish");
    g.k_softmax = kernel("causal_softmax");
    g.k_softmax_back = kernel("softmax_back");
    g.k_ce = kernel("cross_entropy");
    g.k_gelu = kernel("gelu");
    g.k_gelu_back = kernel("gelu_back");
    g.k_bias = kernel("add_bias");
    g.k_copy = kernel("copy");
    g.k_embed_back = kernel("embed_back");
    g.k_pos_back = kernel("pos_back");
    g.k_sumsq = kernel("sum_squares");
    g.k_adam = kernel("adam");

    // ---- weights and Adam state ----
    for (const Matrix* p : parameters(model)) {
        g.offsets.push_back(g.total);
        g.total += p->rows() * p->cols();
    }
    g.params = g.alloc(g.total);
    g.grads = g.alloc(g.total);
    g.adam_m = g.alloc(g.total);
    g.adam_v = g.alloc(g.total);
    auto send = [&](cl_mem dst, const GPT& src) {
        std::vector<const Matrix*> ps = parameters(src);
        for (std::size_t k = 0; k < ps.size(); k++) {
            check(clEnqueueWriteBuffer(g.queue, dst, CL_TRUE, g.offsets[k] * 4,
                                       ps[k]->rows() * ps[k]->cols() * 4, ps[k]->data(),
                                       0, nullptr, nullptr), "sending weights");
        }
    };
    send(g.params, model);
    send(g.adam_m, adam.first_moments());
    send(g.adam_v, adam.second_moments());

    // ---- activations for the biggest batch ----
    const std::size_t T = g.cfg.max_seq_len, d = g.cfg.d_model, H = g.cfg.num_heads;
    const std::size_t R = max_windows * T, Z = max_windows * H;
    for (std::size_t l = 0; l < g.cfg.num_layers; l++) {
        Impl::Layer L;
        L.x = g.view(R * d);
        L.a = g.view(R * d);
        L.mean1 = g.view(R);
        L.rstd1 = g.view(R);
        L.Q = g.view(R * d);
        L.K = g.view(R * d);
        L.V = g.view(R * d);
        L.P = g.view(Z * T * T);
        L.joined = g.view(R * d);
        L.h = g.view(R * d);
        L.c = g.view(R * d);
        L.mean2 = g.view(R);
        L.rstd2 = g.view(R);
        L.f1 = g.view(R * 4 * d);
        L.g = g.view(R * 4 * d);
        g.layers.push_back(L);
    }
    g.x_last = g.view(R * d);
    g.xf = g.view(R * d);
    g.meanf = g.view(R);
    g.rstdf = g.view(R);
    g.logits = g.view(R * g.cfg.vocab_size);
    g.row_loss = g.view(R);
    g.dx = g.view(R * d);
    g.dh = g.view(R * d);
    g.dff = g.view(R * 4 * d);
    g.dQ = g.view(R * d);
    g.dK = g.view(R * d);
    g.dV = g.view(R * d);
    g.dJ = g.view(R * d);
    g.dXa = g.view(R * d);
    g.dP = g.view(Z * T * T);
    g.part = g.view(CH * std::max(4 * d, g.cfg.vocab_size));
    g.norm_part = g.view(NORM_PARTS);
    g.ids_buf = g.alloc(R);
    g.targets_buf = g.alloc(R);
    g.csr_off = g.alloc(g.cfg.vocab_size + 1);
    g.csr_pos = g.alloc(R);
}

GpuTrainer::~GpuTrainer() {
    Impl& g = *impl_;
    if (g.queue) clFinish(g.queue);
    for (cl_kernel k : g.kernels) clReleaseKernel(k);
    for (cl_mem m : g.owned) clReleaseMemObject(m);
    if (g.program) clReleaseProgram(g.program);
    if (g.queue) clReleaseCommandQueue(g.queue);
    if (g.context) clReleaseContext(g.context);
}

GpuTrainer::StepResult GpuTrainer::step(const std::vector<std::size_t>& ids,
                                        const std::vector<std::size_t>& targets,
                                        std::size_t num_windows, double lr, double max_norm) {
    if (lr <= 0 || max_norm <= 0) {
        throw std::invalid_argument("GpuTrainer::step: lr and max_norm must be positive.");
    }
    Impl& g = *impl_;
    g.upload_ids(ids, targets, num_windows, true);
    const double loss = g.forward(num_windows);
    g.backward(num_windows);

    // Gradient norm: partial sums on the GPU, the last few thousand on the CPU.
    g.run(g.k_sumsq, NORM_PARTS, 1, 256, 1, g.grads, cl_long(g.total), g.norm_part.mem);
    std::vector<float> parts(NORM_PARTS);
    check(clEnqueueReadBuffer(g.queue, g.norm_part.mem, CL_TRUE, 0, NORM_PARTS * 4, parts.data(),
                              0, nullptr, nullptr), "reading the gradient norm");
    double sum_sq = 0.0;
    for (float p : parts) sum_sq += p;
    const double norm = std::sqrt(sum_sq);
    const double scale = norm > max_norm ? max_norm / norm : 1.0;

    // Adam, as in Adam::step.
    g.steps++;
    const double t = static_cast<double>(g.steps);
    const double correct1 = 1.0 - std::pow(g.beta1, t);
    const double correct2 = 1.0 - std::pow(g.beta2, t);
    g.run(g.k_adam, g.total, 1, 256, 1, g.params, g.grads, g.adam_m, g.adam_v, cl_long(g.total),
          cl_float(scale), cl_float(g.beta1), cl_float(g.beta2), cl_float(lr / correct1),
          cl_float(1.0 / correct2), cl_float(g.eps));
    g.collect();
    return {loss, norm};
}

double GpuTrainer::loss(const std::vector<std::size_t>& ids,
                        const std::vector<std::size_t>& targets, std::size_t num_windows) {
    Impl& g = *impl_;
    const std::size_t T = g.cfg.max_seq_len;
    if (num_windows == 0 || ids.size() != num_windows * T || targets.size() != ids.size()) {
        throw std::invalid_argument("GpuTrainer::loss: ids and targets must be num_windows windows long.");
    }
    // In chunks that fit the activations; each chunk's mean weighs by its size.
    double total = 0.0;
    for (std::size_t w0 = 0; w0 < num_windows; w0 += g.max_windows) {
        const std::size_t w = std::min(g.max_windows, num_windows - w0);
        g.upload_ids(std::vector<std::size_t>(ids.begin() + w0 * T, ids.begin() + (w0 + w) * T),
                     std::vector<std::size_t>(targets.begin() + w0 * T, targets.begin() + (w0 + w) * T),
                     w, false);
        total += g.forward(w) * static_cast<double>(w);
    }
    return total / static_cast<double>(num_windows);
}

void GpuTrainer::download(GPT& model, Adam& adam) const {
    const Impl& g = *impl_;
    auto fetch = [&](cl_mem src, GPT& dst) {
        std::vector<Matrix*> ps = parameters(dst);
        if (ps.size() != g.offsets.size()) {
            throw std::invalid_argument("GpuTrainer::download: model has a different config.");
        }
        for (std::size_t k = 0; k < ps.size(); k++) {
            const std::size_t next = k + 1 < ps.size() ? g.offsets[k + 1] : g.total;
            if (ps[k]->rows() * ps[k]->cols() != next - g.offsets[k]) {
                throw std::invalid_argument("GpuTrainer::download: model has a different config.");
            }
            check(clEnqueueReadBuffer(g.queue, src, CL_TRUE, g.offsets[k] * 4,
                                      (next - g.offsets[k]) * 4, ps[k]->data(), 0, nullptr, nullptr),
                  "reading weights");
        }
    };
    fetch(g.params, model);
    fetch(g.adam_m, adam.first_moments());
    fetch(g.adam_v, adam.second_moments());
    adam.set_steps(g.steps);
}

std::string GpuTrainer::device_name() const {
    return impl_->name;
}
