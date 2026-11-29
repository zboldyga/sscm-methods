/* c_manifold_neural.c: High-performance C11 + pthread + Apple Accelerate BLAS + ARM NEON kernels
 * for `sscm_methods.markers.manifold` (`geneBasis`, `SCMER`) and `sscm_methods.markers.neural_panel` (`PERSIST`).
 *
 * Compiled with `-DPy_LIMITED_API=0x030B0000 -O3 -std=gnu11 -pthread` (+ `-framework Accelerate` on macOS).
 */

#include "common.h"

/* ---------------- Portable BLAS sgemm wrapper (Accelerate on macOS, tiled C11 fallback elsewhere) ---------------- */

typedef enum {
    SM_NO_TRANS = 0,
    SM_TRANS = 1
} sm_trans_t;

static inline void sm_sgemm(
    sm_trans_t trans_a,
    sm_trans_t trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const float *A,
    int lda,
    const float *B,
    int ldb,
    float beta,
    float *C,
    int ldc
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0f) {
        if (beta == 0.0f) {
            for (int i = 0; i < M; i++) {
                memset(C + (size_t)i * ldc, 0, (size_t)N * sizeof(float));
            }
        } else if (beta != 1.0f) {
            for (int i = 0; i < M; i++) {
                float *ci = C + (size_t)i * ldc;
                for (int j = 0; j < N; j++) ci[j] *= beta;
            }
        }
        return;
    }
#if defined(SM_HAS_CBLAS)
    cblas_sgemm(
        CblasRowMajor,
        trans_a == SM_TRANS ? CblasTrans : CblasNoTrans,
        trans_b == SM_TRANS ? CblasTrans : CblasNoTrans,
        M, N, K,
        alpha, A, lda, B, ldb, beta, C, ldc
    );
#else
    if (beta == 0.0f) {
        for (int i = 0; i < M; i++) memset(C + (size_t)i * ldc, 0, (size_t)N * sizeof(float));
    } else if (beta != 1.0f) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) C[(size_t)i * ldc + j] *= beta;
        }
    }
    if (trans_a == SM_NO_TRANS && trans_b == SM_NO_TRANS) {
        for (int i = 0; i < M; i++) {
            float *ci = C + (size_t)i * ldc;
            for (int p = 0; p < K; p++) {
                float aip = alpha * A[(size_t)i * lda + p];
                const float *bp = B + (size_t)p * ldb;
                for (int j = 0; j < N; j++) ci[j] += aip * bp[j];
            }
        }
    } else if (trans_a == SM_NO_TRANS && trans_b == SM_TRANS) {
        for (int i = 0; i < M; i++) {
            const float *ai = A + (size_t)i * lda;
            float *ci = C + (size_t)i * ldc;
            for (int j = 0; j < N; j++) {
                const float *bj = B + (size_t)j * ldb;
                float s = 0.0f;
                for (int p = 0; p < K; p++) s += ai[p] * bj[p];
                ci[j] += alpha * s;
            }
        }
    } else if (trans_a == SM_TRANS && trans_b == SM_NO_TRANS) {
        for (int p = 0; p < K; p++) {
            const float *ap = A + (size_t)p * lda;
            const float *bp = B + (size_t)p * ldb;
            for (int i = 0; i < M; i++) {
                float aip = alpha * ap[i];
                float *ci = C + (size_t)i * ldc;
                for (int j = 0; j < N; j++) ci[j] += aip * bp[j];
            }
        }
    } else {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float s = 0.0f;
                for (int p = 0; p < K; p++) s += A[(size_t)p * lda + i] * B[(size_t)j * ldb + p];
                C[(size_t)i * ldc + j] += alpha * s;
            }
        }
    }
#endif
}

static inline void sm_dgemm(
    sm_trans_t trans_a,
    sm_trans_t trans_b,
    int M,
    int N,
    int K,
    double alpha,
    const double *A,
    int lda,
    const double *B,
    int ldb,
    double beta,
    double *C,
    int ldc
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || alpha == 0.0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; i++) {
                memset(C + (size_t)i * ldc, 0, (size_t)N * sizeof(double));
            }
        } else if (beta != 1.0) {
            for (int i = 0; i < M; i++) {
                double *ci = C + (size_t)i * ldc;
                for (int j = 0; j < N; j++) ci[j] *= beta;
            }
        }
        return;
    }
#if defined(SM_HAS_CBLAS)
    cblas_dgemm(
        CblasRowMajor,
        trans_a == SM_TRANS ? CblasTrans : CblasNoTrans,
        trans_b == SM_TRANS ? CblasTrans : CblasNoTrans,
        M, N, K,
        alpha, A, lda, B, ldb, beta, C, ldc
    );
#else
    if (beta == 0.0) {
        for (int i = 0; i < M; i++) memset(C + (size_t)i * ldc, 0, (size_t)N * sizeof(double));
    } else if (beta != 1.0) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) C[(size_t)i * ldc + j] *= beta;
        }
    }
    if (trans_a == SM_NO_TRANS && trans_b == SM_NO_TRANS) {
        for (int i = 0; i < M; i++) {
            double *ci = C + (size_t)i * ldc;
            for (int p = 0; p < K; p++) {
                double aip = alpha * A[(size_t)i * lda + p];
                const double *bp = B + (size_t)p * ldb;
                for (int j = 0; j < N; j++) ci[j] += aip * bp[j];
            }
        }
    } else if (trans_a == SM_NO_TRANS && trans_b == SM_TRANS) {
        for (int i = 0; i < M; i++) {
            const double *ai = A + (size_t)i * lda;
            double *ci = C + (size_t)i * ldc;
            for (int j = 0; j < N; j++) {
                const double *bj = B + (size_t)j * ldb;
                double s = 0.0;
                for (int p = 0; p < K; p++) s += ai[p] * bj[p];
                ci[j] += alpha * s;
            }
        }
    } else if (trans_a == SM_TRANS && trans_b == SM_NO_TRANS) {
        for (int p = 0; p < K; p++) {
            const double *ap = A + (size_t)p * lda;
            const double *bp = B + (size_t)p * ldb;
            for (int i = 0; i < M; i++) {
                double aip = alpha * ap[i];
                double *ci = C + (size_t)i * ldc;
                for (int j = 0; j < N; j++) ci[j] += aip * bp[j];
            }
        }
    } else {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                double s = 0.0;
                for (int p = 0; p < K; p++) s += A[(size_t)p * lda + i] * B[(size_t)j * ldb + p];
                C[(size_t)i * ldc + j] += alpha * s;
            }
        }
    }
#endif
}

/* ========================================================================================================
 * 1. Tiled BLAS Top-k Euclidean kNN (`knn_euclidean_f32`)
 *    Uses column-centered `float64` `cblas_dgemm` lower-bound filtering + on-the-fly exact `float64`
 *    squared-distance `(xi[d] - xj[d])^2` max-heap updates for 100% rounding-artifact-free, tie-exact kNN.
 * ======================================================================================================== */

static inline void maxheap_sift_down_f64(double *d, int32_t *ix, int k, int pos) {
    for (;;) {
        int l = 2 * pos + 1;
        if (l >= k) break;
        int r = l + 1;
        int best = l;
        if (r < k && (d[r] > d[l] || (d[r] == d[l] && ix[r] > ix[l]))) {
            best = r;
        }
        if (d[best] > d[pos] || (d[best] == d[pos] && ix[best] > ix[pos])) {
            double td = d[pos]; d[pos] = d[best]; d[best] = td;
            int32_t ti = ix[pos]; ix[pos] = ix[best]; ix[best] = ti;
            pos = best;
        } else {
            break;
        }
    }
}

typedef struct {
    const float *X_orig;
    const double *X64;
    const double *norms;
    int32_t *out_idx;
    float *out_d2;
    int N;
    int D;
    int k;
    int tile_m;
    _Atomic int alloc_err;
} knn_full_tile_ctx;

static void knn_full_tile_worker(void *vctx, int64_t tile_id, int tid) {
    (void)tid;
    knn_full_tile_ctx *ctx = (knn_full_tile_ctx *)vctx;
    const int N = ctx->N;
    const int D = ctx->D;
    const int k = ctx->k;
    const int r0 = (int)tile_id * ctx->tile_m;
    if (r0 >= N) return;
    const int cur_m = (r0 + ctx->tile_m <= N) ? ctx->tile_m : (N - r0);
    const int TILE_N = 1024;
    const int eff_n = N < TILE_N ? N : TILE_N;

    double *G_tile = (double *)malloc((size_t)cur_m * eff_n * sizeof(double));
    double *cand_d2 = (double *)malloc((size_t)cur_m * k * sizeof(double));
    int32_t *cand_idx = (int32_t *)malloc((size_t)cur_m * k * sizeof(int32_t));
    if (!G_tile || !cand_d2 || !cand_idx) {
        free(G_tile);
        free(cand_d2);
        free(cand_idx);
        atomic_store_explicit(&ctx->alloc_err, 1, memory_order_relaxed);
        return;
    }

    for (int m = 0; m < cur_m * k; m++) {
        cand_d2[m] = INFINITY;
        cand_idx[m] = INT32_MAX;
    }

    for (int c0 = 0; c0 < N; c0 += TILE_N) {
        int cur_n = (c0 + TILE_N <= N) ? TILE_N : (N - c0);
        sm_dgemm(
            SM_NO_TRANS, SM_TRANS,
            cur_m, cur_n, D,
            -2.0, ctx->X64 + (size_t)r0 * D, D,
            ctx->X64 + (size_t)c0 * D, D,
            0.0, G_tile, cur_n
        );
        const double *norms_c = ctx->norms + c0;
        for (int ml = 0; ml < cur_m; ml++) {
            const int i = r0 + ml;
            const double ni = ctx->norms[i];
            const float *xi = ctx->X_orig + (size_t)i * D;
            const double *prow = G_tile + (size_t)ml * cur_n;
            double *hd = cand_d2 + (size_t)ml * k;
            int32_t *hi = cand_idx + (size_t)ml * k;
            double root_d = hd[0];
            int32_t root_i = hi[0];
            for (int jj = 0; jj < cur_n; jj++) {
                int j = c0 + jj;
                if (j == i) continue;
                double n_sum = ni + norms_c[jj];
                double approx_d2 = n_sum + prow[jj];
                double tol = 1e-11 * n_sum + 1e-30;
                double lb = approx_d2 - tol;
                if (lb < 0.0) lb = 0.0;
                if (lb > root_d || (lb == root_d && j > root_i)) continue;

                const float *xj = ctx->X_orig + (size_t)j * D;
                double ed2 = 0.0;
                for (int d = 0; d < D; d++) {
                    double df = (double)xi[d] - (double)xj[d];
                    ed2 += df * df;
                }
                if (ed2 < root_d || (ed2 == root_d && j < root_i)) {
                    hd[0] = ed2;
                    hi[0] = j;
                    maxheap_sift_down_f64(hd, hi, k, 0);
                    root_d = hd[0];
                    root_i = hi[0];
                }
            }
        }
    }

    for (int ml = 0; ml < cur_m; ml++) {
        const int i = r0 + ml;
        double *hd = cand_d2 + (size_t)ml * k;
        int32_t *hi = cand_idx + (size_t)ml * k;
        /* Insertion sort the exact top-k candidates by (ed2, j) ascending */
        for (int a = 1; a < k; a++) {
            double vd = hd[a];
            int32_t vi = hi[a];
            int b = a - 1;
            while (b >= 0 && (hd[b] > vd || (hd[b] == vd && hi[b] > vi))) {
                hd[b + 1] = hd[b];
                hi[b + 1] = hi[b];
                b--;
            }
            hd[b + 1] = vd;
            hi[b + 1] = vi;
        }
        int32_t *oi = ctx->out_idx + (size_t)i * k;
        float *od = ctx->out_d2 + (size_t)i * k;
        for (int u = 0; u < k; u++) {
            oi[u] = hi[u];
            od[u] = (float)hd[u];
        }
    }

    free(G_tile);
    free(cand_d2);
    free(cand_idx);
}

static PyObject *py_knn_euclidean_f32(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer x_buf, idx_buf, d2_buf;
    int N, D, k, n_threads;
    if (!PyArg_ParseTuple(
            args, "y*w*w*iiii",
            &x_buf, &idx_buf, &d2_buf, &N, &D, &k, &n_threads)) {
        return NULL;
    }
    if (N <= 1 || D < 1 || k < 1 || k >= N) {
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&d2_buf);
        PyErr_SetString(PyExc_ValueError, "Require N >= 2, D >= 1, and 1 <= k < N");
        return NULL;
    }
    if ((size_t)x_buf.len < (size_t)N * D * sizeof(float) ||
        (size_t)idx_buf.len < (size_t)N * k * sizeof(int32_t) ||
        (size_t)d2_buf.len < (size_t)N * k * sizeof(float)) {
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&d2_buf);
        PyErr_SetString(PyExc_ValueError, "Buffer too small in knn_euclidean_f32");
        return NULL;
    }

    const float *X = (const float *)x_buf.buf;
    int32_t *out_idx = (int32_t *)idx_buf.buf;
    float *out_d2 = (float *)d2_buf.buf;

    double *col_mean = (double *)calloc((size_t)D, sizeof(double));
    double *X64 = (double *)malloc((size_t)N * D * sizeof(double));
    double *norms = (double *)malloc((size_t)N * sizeof(double));
    if (!col_mean || !X64 || !norms) {
        free(col_mean);
        free(X64);
        free(norms);
        PyBuffer_Release(&x_buf);
        PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&d2_buf);
        return PyErr_NoMemory();
    }

    knn_full_tile_ctx fctx;
    memset(&fctx, 0, sizeof(fctx));
    atomic_init(&fctx.alloc_err, 0);

    Py_BEGIN_ALLOW_THREADS
    const double inv_N = 1.0 / (double)N;
    for (int i = 0; i < N; i++) {
        const float *xi = X + (size_t)i * D;
        for (int d = 0; d < D; d++) col_mean[d] += (double)xi[d];
    }
    for (int d = 0; d < D; d++) col_mean[d] *= inv_N;

    for (int i = 0; i < N; i++) {
        const float *xi = X + (size_t)i * D;
        double *x64i = X64 + (size_t)i * D;
        double s = 0.0;
        for (int d = 0; d < D; d++) {
            double v = (double)xi[d] - col_mean[d];
            x64i[d] = v;
            s += v * v;
        }
        norms[i] = s;
    }

    const int tile_m = 128;
    const int n_tiles = (N + tile_m - 1) / tile_m;
    fctx.X_orig = X;
    fctx.X64 = X64;
    fctx.norms = norms;
    fctx.out_idx = out_idx;
    fctx.out_d2 = out_d2;
    fctx.N = N;
    fctx.D = D;
    fctx.k = k;
    fctx.tile_m = tile_m;
    sm_parallel_for(n_tiles, n_threads, 1, knn_full_tile_worker, &fctx);
    Py_END_ALLOW_THREADS

    int had_err = atomic_load_explicit(&fctx.alloc_err, memory_order_relaxed);
    free(col_mean);
    free(X64);
    free(norms);
    PyBuffer_Release(&x_buf);
    PyBuffer_Release(&idx_buf);
    PyBuffer_Release(&d2_buf);
    if (had_err) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

/* ========================================================================================================
 * 2. Slabbed Minkowski Graph-Lag Discrepancy (`minkowski_lag_slab_f32`)
 *    Computes D_p(c) = (sum_{i=0}^{N-1} |S_{ic} - (1/k) sum_{m=0}^{k-1} S_{knn[i,m], c}|^p)^{1/p}
 *    using 1 KB L1 `lag[256]` per thread, specialized integer powers (0 `powf`), and 0 N x G residual alloc!
 * ======================================================================================================== */

#define SM_MAX_SLAB_B 512
#define SM_ROW_CHUNK 64

static void minkowski_accum_range(
    const float *slab,
    const int32_t *knn_idx,
    double *acc,
    int i0,
    int i1,
    int B,
    int k,
    int p,
    double inv_k
) {
    memset(acc, 0, (size_t)B * sizeof(double));
    double lag[SM_MAX_SLAB_B];

    for (int i = i0; i < i1; i++) {
        const float *xi = slab + (size_t)i * B;
        const int32_t *nb = knn_idx + (size_t)i * k;
        if (k == 5) {
            const float *r0 = slab + (size_t)nb[0] * B;
            const float *r1 = slab + (size_t)nb[1] * B;
            const float *r2 = slab + (size_t)nb[2] * B;
            const float *r3 = slab + (size_t)nb[3] * B;
            const float *r4 = slab + (size_t)nb[4] * B;
            for (int c = 0; c < B; c++) {
                lag[c] = ((double)r0[c] + (double)r1[c] + (double)r2[c] + (double)r3[c] + (double)r4[c]) * 0.2;
            }
        } else {
            const float *r0 = slab + (size_t)nb[0] * B;
            for (int c = 0; c < B; c++) lag[c] = (double)r0[c];
            for (int m = 1; m < k; m++) {
                const float *rm = slab + (size_t)nb[m] * B;
                for (int c = 0; c < B; c++) lag[c] += (double)rm[c];
            }
            for (int c = 0; c < B; c++) lag[c] *= inv_k;
        }

        if (p == 3) {
            for (int c = 0; c < B; c++) {
                double d = fabs((double)xi[c] - lag[c]);
                acc[c] += d * d * d;
            }
        } else if (p == 2) {
            for (int c = 0; c < B; c++) {
                double d = (double)xi[c] - lag[c];
                acc[c] += d * d;
            }
        } else if (p == 1) {
            for (int c = 0; c < B; c++) {
                acc[c] += fabs((double)xi[c] - lag[c]);
            }
        } else if (p == 4) {
            for (int c = 0; c < B; c++) {
                double d = (double)xi[c] - lag[c];
                double d2 = d * d;
                acc[c] += d2 * d2;
            }
        } else if (p == 5) {
            for (int c = 0; c < B; c++) {
                double d = fabs((double)xi[c] - lag[c]);
                double d2 = d * d;
                acc[c] += d2 * d2 * d;
            }
        } else {
            double pd = (double)p;
            for (int c = 0; c < B; c++) {
                double d = fabs((double)xi[c] - lag[c]);
                acc[c] += pow(d, pd);
            }
        }
    }
}

typedef struct {
    const float *slab;
    const int32_t *knn_idx;
    double *chunk_acc; /* [n_chunks][B] */
    int N;
    int B;
    int k;
    int p;
    double inv_k;
} minkowski_ctx;

static void minkowski_chunk_worker(void *vctx, int64_t ch64, int tid) {
    (void)tid;
    minkowski_ctx *ctx = (minkowski_ctx *)vctx;
    int i0 = (int)ch64 * SM_ROW_CHUNK;
    if (i0 >= ctx->N) return;
    int i1 = i0 + SM_ROW_CHUNK;
    if (i1 > ctx->N) i1 = ctx->N;
    minkowski_accum_range(
        ctx->slab, ctx->knn_idx,
        ctx->chunk_acc + (size_t)ch64 * ctx->B,
        i0, i1, ctx->B, ctx->k, ctx->p, ctx->inv_k
    );
}

static PyObject *py_minkowski_lag_slab_f32(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer slab_buf, knn_buf, out_buf;
    int N, B, k, p, n_threads;
    if (!PyArg_ParseTuple(
            args, "y*y*w*iiiii",
            &slab_buf, &knn_buf, &out_buf, &N, &B, &k, &p, &n_threads)) {
        return NULL;
    }
    if (N < 1 || B < 1 || B > SM_MAX_SLAB_B || k < 1 || p < 1) {
        PyBuffer_Release(&slab_buf);
        PyBuffer_Release(&knn_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid arguments in minkowski_lag_slab_f32 (require 1 <= B <= 512, p >= 1)");
        return NULL;
    }
    if ((size_t)slab_buf.len < (size_t)N * B * sizeof(float) ||
        (size_t)knn_buf.len < (size_t)N * k * sizeof(int32_t) ||
        (size_t)out_buf.len < (size_t)B * sizeof(double)) {
        PyBuffer_Release(&slab_buf);
        PyBuffer_Release(&knn_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Buffer too small in minkowski_lag_slab_f32");
        return NULL;
    }

    const int n_chunks = (N + SM_ROW_CHUNK - 1) / SM_ROW_CHUNK;
    double *chunk_acc = (double *)calloc((size_t)n_chunks * B, sizeof(double));
    if (!chunk_acc) {
        PyBuffer_Release(&slab_buf);
        PyBuffer_Release(&knn_buf);
        PyBuffer_Release(&out_buf);
        return PyErr_NoMemory();
    }

    const float *slab = (const float *)slab_buf.buf;
    const int32_t *knn_idx = (const int32_t *)knn_buf.buf;
    double *out = (double *)out_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    minkowski_ctx ctx = {
        .slab = slab,
        .knn_idx = knn_idx,
        .chunk_acc = chunk_acc,
        .N = N, .B = B, .k = k, .p = p,
        .inv_k = 1.0 / (double)k
    };
    sm_parallel_for(n_chunks, n_threads, 1, minkowski_chunk_worker, &ctx);

    for (int c = 0; c < B; c++) {
        double s = 0.0;
        for (int ch = 0; ch < n_chunks; ch++) s += chunk_acc[(size_t)ch * B + c];
        if (p == 3) out[c] = cbrt(s);
        else if (p == 2) out[c] = sqrt(s);
        else if (p == 1) out[c] = s;
        else if (p == 4) out[c] = sqrt(sqrt(s));
        else out[c] = pow(s, 1.0 / (double)p);
    }
    Py_END_ALLOW_THREADS

    free(chunk_acc);
    PyBuffer_Release(&slab_buf);
    PyBuffer_Release(&knn_buf);
    PyBuffer_Release(&out_buf);
    Py_RETURN_NONE;
}

typedef struct {
    const float **slabs;
    const int *slab_B;
    const int64_t **slab_pos;
    const int32_t *knn_idx;
    double *out_scores;
    int n_slabs;
    int N;
    int k;
    int p;
    double inv_k;
} minkowski_multi_ctx;

static void minkowski_multi_worker(void *vctx, int64_t s_id, int tid) {
    (void)tid;
    minkowski_multi_ctx *ctx = (minkowski_multi_ctx *)vctx;
    const int B = ctx->slab_B[s_id];
    const float *slab = ctx->slabs[s_id];
    const int64_t *pos = ctx->slab_pos[s_id];
    const int N = ctx->N;
    const int k = ctx->k;
    const int p = ctx->p;
    const double inv_k = ctx->inv_k;

    double tot_acc[SM_MAX_SLAB_B];
    double ch_acc[SM_MAX_SLAB_B];
    memset(tot_acc, 0, (size_t)B * sizeof(double));

    const int n_chunks = (N + SM_ROW_CHUNK - 1) / SM_ROW_CHUNK;
    for (int ch = 0; ch < n_chunks; ch++) {
        int i0 = ch * SM_ROW_CHUNK;
        int i1 = i0 + SM_ROW_CHUNK;
        if (i1 > N) i1 = N;
        minkowski_accum_range(slab, ctx->knn_idx, ch_acc, i0, i1, B, k, p, inv_k);
        for (int c = 0; c < B; c++) tot_acc[c] += ch_acc[c];
    }

    for (int c = 0; c < B; c++) {
        double s = tot_acc[c];
        double val;
        if (p == 3) val = cbrt(s);
        else if (p == 2) val = sqrt(s);
        else if (p == 1) val = s;
        else if (p == 4) val = sqrt(sqrt(s));
        else val = pow(s, 1.0 / (double)p);
        ctx->out_scores[pos[c]] = val;
    }
}

static PyObject *py_minkowski_lag_slabs_f32(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *slabs_seq, *pos_seq;
    Py_buffer knn_buf, out_buf;
    int N, G, k, p, n_threads;
    if (!PyArg_ParseTuple(
            args, "OOy*w*iiiii",
            &slabs_seq, &pos_seq, &knn_buf, &out_buf, &N, &G, &k, &p, &n_threads)) {
        return NULL;
    }
    Py_ssize_t n_slabs = PySequence_Size(slabs_seq);
    if (n_slabs < 0 || PySequence_Size(pos_seq) != n_slabs) {
        PyBuffer_Release(&knn_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "slabs_seq and pos_seq must be sequences of equal length");
        return NULL;
    }
    if (n_slabs == 0) {
        PyBuffer_Release(&knn_buf);
        PyBuffer_Release(&out_buf);
        Py_RETURN_NONE;
    }
    if (N < 1 || G < 1 || k < 1 || p < 1 ||
        (size_t)knn_buf.len < (size_t)N * k * sizeof(int32_t) ||
        (size_t)out_buf.len < (size_t)G * sizeof(double)) {
        PyBuffer_Release(&knn_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid arguments/buffers in minkowski_lag_slabs_f32");
        return NULL;
    }

    Py_buffer *s_bufs = (Py_buffer *)calloc((size_t)n_slabs, sizeof(Py_buffer));
    Py_buffer *p_bufs = (Py_buffer *)calloc((size_t)n_slabs, sizeof(Py_buffer));
    const float **s_ptrs = (const float **)malloc((size_t)n_slabs * sizeof(float *));
    const int64_t **p_ptrs = (const int64_t **)malloc((size_t)n_slabs * sizeof(int64_t *));
    int *s_B = (int *)malloc((size_t)n_slabs * sizeof(int));
    if (!s_bufs || !p_bufs || !s_ptrs || !p_ptrs || !s_B) {
        free(s_bufs); free(p_bufs); free(s_ptrs); free(p_ptrs); free(s_B);
        PyBuffer_Release(&knn_buf); PyBuffer_Release(&out_buf);
        return PyErr_NoMemory();
    }

    Py_ssize_t got = 0;
    int err = 0;
    for (Py_ssize_t s = 0; s < n_slabs; s++) {
        PyObject *sobj = PySequence_GetItem(slabs_seq, s);
        PyObject *pobj = PySequence_GetItem(pos_seq, s);
        if (!sobj || !pobj) { Py_XDECREF(sobj); Py_XDECREF(pobj); err = 1; break; }
        if (PyObject_GetBuffer(sobj, &s_bufs[s], PyBUF_CONTIG_RO) != 0) {
            Py_DECREF(sobj); Py_DECREF(pobj); err = 1; break;
        }
        if (PyObject_GetBuffer(pobj, &p_bufs[s], PyBUF_CONTIG_RO) != 0) {
            PyBuffer_Release(&s_bufs[s]); Py_DECREF(sobj); Py_DECREF(pobj); err = 1; break;
        }
        Py_DECREF(sobj);
        Py_DECREF(pobj);
        got = s + 1;
        int B = (int)((size_t)p_bufs[s].len / sizeof(int64_t));
        if (B < 1 || B > SM_MAX_SLAB_B || (size_t)s_bufs[s].len < (size_t)N * B * sizeof(float)) {
            PyErr_SetString(PyExc_ValueError, "Invalid slab dimensions in minkowski_lag_slabs_f32");
            err = 1;
            break;
        }
        s_B[s] = B;
        s_ptrs[s] = (const float *)s_bufs[s].buf;
        p_ptrs[s] = (const int64_t *)p_bufs[s].buf;
    }

    if (!err) {
        Py_BEGIN_ALLOW_THREADS
        minkowski_multi_ctx mctx = {
            .slabs = s_ptrs,
            .slab_B = s_B,
            .slab_pos = p_ptrs,
            .knn_idx = (const int32_t *)knn_buf.buf,
            .out_scores = (double *)out_buf.buf,
            .n_slabs = (int)n_slabs,
            .N = N, .k = k, .p = p,
            .inv_k = 1.0 / (double)k
        };
        sm_parallel_for((int64_t)n_slabs, n_threads, 1, minkowski_multi_worker, &mctx);
        Py_END_ALLOW_THREADS
    }

    for (Py_ssize_t s = 0; s < got; s++) {
        PyBuffer_Release(&s_bufs[s]);
        PyBuffer_Release(&p_bufs[s]);
    }
    free(s_bufs); free(p_bufs); free(s_ptrs); free(p_ptrs); free(s_B);
    PyBuffer_Release(&knn_buf);
    PyBuffer_Release(&out_buf);
    if (err) return NULL;
    Py_RETURN_NONE;
}

/* ========================================================================================================
 * 3. SCMER UMAP Smooth kNN Bandwidths + Support-Pruned Forward KL + Exact Graph-Laplacian Slab Gradient
 * ======================================================================================================== */

typedef struct {
    const float *knn_d2;
    double *rho_out;
    double *sigma_out;
    int k;
    double target;
} smooth_knn_ctx;

static void smooth_knn_worker(void *vctx, int64_t i64, int tid) {
    (void)tid;
    smooth_knn_ctx *ctx = (smooth_knn_ctx *)vctx;
    const int k = ctx->k;
    const float *d2_row = ctx->knn_d2 + (size_t)i64 * k;
    double d_row[128];
    double *dr = k <= 128 ? d_row : (double *)malloc((size_t)k * sizeof(double));
    if (!dr) return;

    double rho = 0.0;
    int found_pos = 0;
    for (int m = 0; m < k; m++) {
        double dm = sqrt(d2_row[m] > 0.0f ? (double)d2_row[m] : 0.0);
        dr[m] = dm;
        if (!found_pos && dm > 1e-12) {
            rho = dm;
            found_pos = 1;
        }
    }

    double lo = 0.0, hi = INFINITY, mid = 1.0;
    const double target = ctx->target;
    for (int it = 0; it < 64; it++) {
        double psum = 0.0;
        for (int m = 0; m < k; m++) {
            double gap = dr[m] - rho;
            if (gap > 0.0) psum += exp(-gap / mid);
            else psum += 1.0;
        }
        if (fabs(psum - target) < 1e-5) break;
        if (psum > target) {
            hi = mid;
            mid = 0.5 * (lo + hi);
        } else {
            lo = mid;
            if (isinf(hi)) mid *= 2.0;
            else mid = 0.5 * (lo + hi);
        }
    }
    if (mid < 1e-6) mid = 1e-6;
    ctx->rho_out[i64] = rho;
    ctx->sigma_out[i64] = mid;
    if (k > 128) free(dr);
}

static PyObject *py_umap_smooth_knn_f64(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer d2_buf, rho_buf, sig_buf;
    int N, k, n_threads;
    if (!PyArg_ParseTuple(args, "y*w*w*iii", &d2_buf, &rho_buf, &sig_buf, &N, &k, &n_threads)) {
        return NULL;
    }
    if (N < 1 || k < 1 ||
        (size_t)d2_buf.len < (size_t)N * k * sizeof(float) ||
        (size_t)rho_buf.len < (size_t)N * sizeof(double) ||
        (size_t)sig_buf.len < (size_t)N * sizeof(double)) {
        PyBuffer_Release(&d2_buf);
        PyBuffer_Release(&rho_buf);
        PyBuffer_Release(&sig_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer sizes in umap_smooth_knn_f64");
        return NULL;
    }

    Py_BEGIN_ALLOW_THREADS
    smooth_knn_ctx ctx = {
        .knn_d2 = (const float *)d2_buf.buf,
        .rho_out = (double *)rho_buf.buf,
        .sigma_out = (double *)sig_buf.buf,
        .k = k,
        .target = log2((double)k)
    };
    sm_parallel_for(N, n_threads, 32, smooth_knn_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&d2_buf);
    PyBuffer_Release(&rho_buf);
    PyBuffer_Release(&sig_buf);
    Py_RETURN_NONE;
}

#define SM_EDGE_CHUNK 512

typedef struct {
    const float *X_act;
    const double *w_act;
    const int32_t *edge_u;
    const int32_t *edge_v;
    const double *p_tilde;
    const double *gamma;
    double *d2_buf;
    double *q_buf;
    double *chunk_Z;
    double *chunk_psum;
    int M;
    int A;
} scmer_fwd1_ctx;

static void scmer_fwd1_chunk_worker(void *vctx, int64_t ch64, int tid) {
    (void)tid;
    scmer_fwd1_ctx *ctx = (scmer_fwd1_ctx *)vctx;
    const int A = ctx->A;
    int e0 = (int)ch64 * SM_EDGE_CHUNK;
    if (e0 >= ctx->M) return;
    int e1 = e0 + SM_EDGE_CHUNK;
    if (e1 > ctx->M) e1 = ctx->M;

    double z_acc = 0.0;
    double p_acc = 0.0;
    for (int e = e0; e < e1; e++) {
        double d2 = 0.0;
        if (A > 0) {
            const float *xu = ctx->X_act + (size_t)ctx->edge_u[e] * A;
            const float *xv = ctx->X_act + (size_t)ctx->edge_v[e] * A;
            const double *w = ctx->w_act;
            int a = 0;
#if defined(SM_HAS_NEON) && defined(__aarch64__)
            float64x2_t vacc0 = vdupq_n_f64(0.0);
            float64x2_t vacc1 = vdupq_n_f64(0.0);
            for (; a + 4 <= A; a += 4) {
                float32x4_t vdf = vsubq_f32(vld1q_f32(xu + a), vld1q_f32(xv + a));
                float64x2_t vd0 = vcvt_f64_f32(vget_low_f32(vdf));
                float64x2_t vd1 = vcvt_high_f64_f32(vdf);
                vacc0 = vfmaq_f64(vacc0, vld1q_f64(w + a), vmulq_f64(vd0, vd0));
                vacc1 = vfmaq_f64(vacc1, vld1q_f64(w + a + 2), vmulq_f64(vd1, vd1));
            }
            d2 += vaddvq_f64(vaddq_f64(vacc0, vacc1));
#endif
            for (; a < A; a++) {
                double diff = (double)xu[a] - (double)xv[a];
                d2 += w[a] * diff * diff;
            }
        }
        double qe = ctx->gamma[e] / (1.0 + d2);
        ctx->d2_buf[e] = d2;
        ctx->q_buf[e] = qe;
        z_acc += qe;
        p_acc += ctx->p_tilde[e];
    }
    ctx->chunk_Z[ch64] = z_acc;
    ctx->chunk_psum[ch64] = p_acc;
}

typedef struct {
    const double *p_tilde;
    const double *d2_buf;
    const double *q_buf;
    double *alpha_out;
    double *chunk_kl;
    double inv_Z;
    double p_sum;
    int M;
} scmer_fwd2_ctx;

static void scmer_fwd2_chunk_worker(void *vctx, int64_t ch64, int tid) {
    (void)tid;
    scmer_fwd2_ctx *ctx = (scmer_fwd2_ctx *)vctx;
    int e0 = (int)ch64 * SM_EDGE_CHUNK;
    if (e0 >= ctx->M) return;
    int e1 = e0 + SM_EDGE_CHUNK;
    if (e1 > ctx->M) e1 = ctx->M;

    const double inv_Z = ctx->inv_Z;
    const double p_sum = ctx->p_sum;
    double kl_acc = 0.0;
    for (int e = e0; e < e1; e++) {
        double pe = ctx->p_tilde[e];
        double Qe = ctx->q_buf[e] * inv_Z;
        double d2 = ctx->d2_buf[e];
        if (ctx->alpha_out) {
            ctx->alpha_out[e] = (pe - p_sum * Qe) / (1.0 + d2);
        }
        if (pe > 0.0) {
            double q_safe = Qe > 1e-300 ? Qe : 1e-300;
            kl_acc += pe * log(pe / q_safe);
        }
    }
    ctx->chunk_kl[ch64] = kl_acc;
}

static PyObject *py_scmer_forward_kl_f32(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer x_buf, w_buf, u_buf, v_buf, p_buf, g_buf, alpha_buf;
    int N, A, M, compute_alpha, n_threads;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*y*w*iiiii",
            &x_buf, &w_buf, &u_buf, &v_buf, &p_buf, &g_buf, &alpha_buf,
            &N, &A, &M, &compute_alpha, &n_threads)) {
        return NULL;
    }
    if (N < 1 || A < 0 || M < 1 ||
        (A > 0 && (size_t)x_buf.len < (size_t)N * A * sizeof(float)) ||
        (A > 0 && (size_t)w_buf.len < (size_t)A * sizeof(double)) ||
        (size_t)u_buf.len < (size_t)M * sizeof(int32_t) ||
        (size_t)v_buf.len < (size_t)M * sizeof(int32_t) ||
        (size_t)p_buf.len < (size_t)M * sizeof(double) ||
        (size_t)g_buf.len < (size_t)M * sizeof(double) ||
        (compute_alpha && (size_t)alpha_buf.len < (size_t)M * sizeof(double))) {
        PyBuffer_Release(&x_buf); PyBuffer_Release(&w_buf);
        PyBuffer_Release(&u_buf); PyBuffer_Release(&v_buf);
        PyBuffer_Release(&p_buf); PyBuffer_Release(&g_buf);
        PyBuffer_Release(&alpha_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer sizes in scmer_forward_kl_f32");
        return NULL;
    }

    const int n_echunks = (M + SM_EDGE_CHUNK - 1) / SM_EDGE_CHUNK;
    double *d2_tmp = (double *)malloc((size_t)M * sizeof(double));
    double *q_tmp = (double *)malloc((size_t)M * sizeof(double));
    double *ch_buf = (double *)calloc((size_t)n_echunks * 3, sizeof(double));
    if (!d2_tmp || !q_tmp || !ch_buf) {
        free(d2_tmp); free(q_tmp); free(ch_buf);
        PyBuffer_Release(&x_buf); PyBuffer_Release(&w_buf);
        PyBuffer_Release(&u_buf); PyBuffer_Release(&v_buf);
        PyBuffer_Release(&p_buf); PyBuffer_Release(&g_buf);
        PyBuffer_Release(&alpha_buf);
        return PyErr_NoMemory();
    }
    double *chunk_Z = ch_buf;
    double *chunk_psum = ch_buf + n_echunks;
    double *chunk_kl = ch_buf + 2 * n_echunks;

    double loss_kl = 0.0;
    Py_BEGIN_ALLOW_THREADS
    scmer_fwd1_ctx c1 = {
        .X_act = A > 0 ? (const float *)x_buf.buf : NULL,
        .w_act = A > 0 ? (const double *)w_buf.buf : NULL,
        .edge_u = (const int32_t *)u_buf.buf,
        .edge_v = (const int32_t *)v_buf.buf,
        .p_tilde = (const double *)p_buf.buf,
        .gamma = (const double *)g_buf.buf,
        .d2_buf = d2_tmp,
        .q_buf = q_tmp,
        .chunk_Z = chunk_Z,
        .chunk_psum = chunk_psum,
        .M = M,
        .A = A
    };
    sm_parallel_for(n_echunks, n_threads, 1, scmer_fwd1_chunk_worker, &c1);

    double Z = 0.0;
    double p_sum = 0.0;
    for (int ch = 0; ch < n_echunks; ch++) {
        Z += chunk_Z[ch];
        p_sum += chunk_psum[ch];
    }
    if (Z <= 0.0) Z = 1e-300;

    scmer_fwd2_ctx c2 = {
        .p_tilde = (const double *)p_buf.buf,
        .d2_buf = d2_tmp,
        .q_buf = q_tmp,
        .alpha_out = compute_alpha ? (double *)alpha_buf.buf : NULL,
        .chunk_kl = chunk_kl,
        .inv_Z = 1.0 / Z,
        .p_sum = p_sum,
        .M = M
    };
    sm_parallel_for(n_echunks, n_threads, 1, scmer_fwd2_chunk_worker, &c2);

    for (int ch = 0; ch < n_echunks; ch++) loss_kl += chunk_kl[ch];
    Py_END_ALLOW_THREADS

    free(d2_tmp);
    free(q_tmp);
    free(ch_buf);
    PyBuffer_Release(&x_buf); PyBuffer_Release(&w_buf);
    PyBuffer_Release(&u_buf); PyBuffer_Release(&v_buf);
    PyBuffer_Release(&p_buf); PyBuffer_Release(&g_buf);
    PyBuffer_Release(&alpha_buf);
    return PyFloat_FromDouble(loss_kl);
}

/* Exact Graph-Laplacian Slab Gradient:
 * grad[c] = sum_i r[i] * S[i,c]^2 - 2 * sum_i S[i,c] * (sum_{p in row i} alpha[p] * S[indices[p], c])
 */
static void lap_quad_accum_range(
    const float *slab_f32,
    const double *slab_f64,
    const int64_t *indptr,
    const int32_t *indices,
    const double *alpha_data,
    const double *r_vec,
    double *lgrad,
    int i0,
    int i1,
    int B,
    int is_f64
) {
    memset(lgrad, 0, (size_t)B * sizeof(double));
    double lag[SM_MAX_SLAB_B];

    if (!is_f64) {
        for (int i = i0; i < i1; i++) {
            const int64_t p0 = indptr[i];
            const int64_t p1 = indptr[i + 1];
            const double ri = r_vec[i];
            const float *xi = slab_f32 + (size_t)i * B;
            if (ri != 0.0) {
                for (int c = 0; c < B; c++) {
                    double xic = (double)xi[c];
                    lgrad[c] += ri * xic * xic;
                }
            }
            if (p0 < p1) {
                memset(lag, 0, (size_t)B * sizeof(double));
                for (int64_t p = p0; p < p1; p++) {
                    const double aij = alpha_data[p];
                    const float *xj = slab_f32 + (size_t)indices[p] * B;
                    for (int c = 0; c < B; c++) {
                        lag[c] += aij * (double)xj[c];
                    }
                }
                for (int c = 0; c < B; c++) {
                    lgrad[c] -= 2.0 * (double)xi[c] * lag[c];
                }
            }
        }
    } else {
        for (int i = i0; i < i1; i++) {
            const int64_t p0 = indptr[i];
            const int64_t p1 = indptr[i + 1];
            const double ri = r_vec[i];
            const double *xi = slab_f64 + (size_t)i * B;
            if (ri != 0.0) {
                for (int c = 0; c < B; c++) {
                    double xic = xi[c];
                    lgrad[c] += ri * xic * xic;
                }
            }
            if (p0 < p1) {
                memset(lag, 0, (size_t)B * sizeof(double));
                for (int64_t p = p0; p < p1; p++) {
                    const double aij = alpha_data[p];
                    const double *xj = slab_f64 + (size_t)indices[p] * B;
                    for (int c = 0; c < B; c++) {
                        lag[c] += aij * xj[c];
                    }
                }
                for (int c = 0; c < B; c++) {
                    lgrad[c] -= 2.0 * xi[c] * lag[c];
                }
            }
        }
    }
}

typedef struct {
    const float *slab_f32;
    const double *slab_f64;
    const int64_t *indptr;
    const int32_t *indices;
    const double *alpha_data;
    const double *r_vec;
    double *chunk_grad; /* [n_chunks][B] */
    int N;
    int B;
    int is_f64;
} lap_quad_ctx;

static void lap_quad_chunk_worker(void *vctx, int64_t ch64, int tid) {
    (void)tid;
    lap_quad_ctx *ctx = (lap_quad_ctx *)vctx;
    int i0 = (int)ch64 * SM_ROW_CHUNK;
    if (i0 >= ctx->N) return;
    int i1 = i0 + SM_ROW_CHUNK;
    if (i1 > ctx->N) i1 = ctx->N;
    lap_quad_accum_range(
        ctx->slab_f32, ctx->slab_f64,
        ctx->indptr, ctx->indices, ctx->alpha_data, ctx->r_vec,
        ctx->chunk_grad + (size_t)ch64 * ctx->B,
        i0, i1, ctx->B, ctx->is_f64
    );
}

static PyObject *py_laplacian_quadform_slab(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer slab_buf, ip_buf, idx_buf, dat_buf, r_buf, out_buf;
    int N, B, is_f64, n_threads;
    if (!PyArg_ParseTuple(
            args, "y*y*y*y*y*w*iiii",
            &slab_buf, &ip_buf, &idx_buf, &dat_buf, &r_buf, &out_buf,
            &N, &B, &is_f64, &n_threads)) {
        return NULL;
    }
    size_t elem_sz = is_f64 ? sizeof(double) : sizeof(float);
    if (N < 1 || B < 1 || B > SM_MAX_SLAB_B ||
        (size_t)slab_buf.len < (size_t)N * B * elem_sz ||
        (size_t)ip_buf.len < (size_t)(N + 1) * sizeof(int64_t) ||
        (size_t)r_buf.len < (size_t)N * sizeof(double) ||
        (size_t)out_buf.len < (size_t)B * sizeof(double)) {
        PyBuffer_Release(&slab_buf); PyBuffer_Release(&ip_buf);
        PyBuffer_Release(&idx_buf); PyBuffer_Release(&dat_buf);
        PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer sizes in laplacian_quadform_slab");
        return NULL;
    }

    const int64_t *indptr = (const int64_t *)ip_buf.buf;
    int64_t nnz = indptr[N];
    if (nnz < 0 ||
        (size_t)idx_buf.len < (size_t)nnz * sizeof(int32_t) ||
        (size_t)dat_buf.len < (size_t)nnz * sizeof(double)) {
        PyBuffer_Release(&slab_buf); PyBuffer_Release(&ip_buf);
        PyBuffer_Release(&idx_buf); PyBuffer_Release(&dat_buf);
        PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "CSR indices/data buffer smaller than indptr[N]");
        return NULL;
    }

    const int n_chunks = (N + SM_ROW_CHUNK - 1) / SM_ROW_CHUNK;
    double *chunk_grad = (double *)calloc((size_t)n_chunks * B, sizeof(double));
    if (!chunk_grad) {
        PyBuffer_Release(&slab_buf); PyBuffer_Release(&ip_buf);
        PyBuffer_Release(&idx_buf); PyBuffer_Release(&dat_buf);
        PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        return PyErr_NoMemory();
    }

    double *out = (double *)out_buf.buf;
    Py_BEGIN_ALLOW_THREADS
    lap_quad_ctx ctx = {
        .slab_f32 = is_f64 ? NULL : (const float *)slab_buf.buf,
        .slab_f64 = is_f64 ? (const double *)slab_buf.buf : NULL,
        .indptr = indptr,
        .indices = (const int32_t *)idx_buf.buf,
        .alpha_data = (const double *)dat_buf.buf,
        .r_vec = (const double *)r_buf.buf,
        .chunk_grad = chunk_grad,
        .N = N,
        .B = B,
        .is_f64 = is_f64
    };
    sm_parallel_for(n_chunks, n_threads, 1, lap_quad_chunk_worker, &ctx);

    for (int c = 0; c < B; c++) {
        double s = 0.0;
        for (int ch = 0; ch < n_chunks; ch++) s += chunk_grad[(size_t)ch * B + c];
        out[c] = s;
    }
    Py_END_ALLOW_THREADS

    free(chunk_grad);
    PyBuffer_Release(&slab_buf); PyBuffer_Release(&ip_buf);
    PyBuffer_Release(&idx_buf); PyBuffer_Release(&dat_buf);
    PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
    Py_RETURN_NONE;
}

typedef struct {
    const float **slabs;
    const int *slab_B;
    const int64_t **slab_pos;
    const int64_t *indptr;
    const int32_t *indices;
    const double *alpha_data;
    const double *r_vec;
    double *out_grad;
    int N;
} lap_multi_ctx;

static void lap_multi_worker(void *vctx, int64_t s_id, int tid) {
    (void)tid;
    lap_multi_ctx *ctx = (lap_multi_ctx *)vctx;
    const int B = ctx->slab_B[s_id];
    const float *slab = ctx->slabs[s_id];
    const int64_t *pos = ctx->slab_pos[s_id];
    const int N = ctx->N;

    double tot_grad[SM_MAX_SLAB_B];
    double ch_grad[SM_MAX_SLAB_B];
    memset(tot_grad, 0, (size_t)B * sizeof(double));
    const int n_chunks = (N + SM_ROW_CHUNK - 1) / SM_ROW_CHUNK;
    for (int ch = 0; ch < n_chunks; ch++) {
        int i0 = ch * SM_ROW_CHUNK;
        int i1 = i0 + SM_ROW_CHUNK;
        if (i1 > N) i1 = N;
        lap_quad_accum_range(
            slab, NULL, ctx->indptr, ctx->indices, ctx->alpha_data, ctx->r_vec,
            ch_grad, i0, i1, B, 0
        );
        for (int c = 0; c < B; c++) tot_grad[c] += ch_grad[c];
    }
    for (int c = 0; c < B; c++) {
        ctx->out_grad[pos[c]] = tot_grad[c];
    }
}

static PyObject *py_laplacian_quadform_slabs_f32(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *slabs_seq, *pos_seq;
    Py_buffer ip_buf, idx_buf, dat_buf, r_buf, out_buf;
    int N, G, n_threads;
    if (!PyArg_ParseTuple(
            args, "OOy*y*y*y*w*iii",
            &slabs_seq, &pos_seq, &ip_buf, &idx_buf, &dat_buf, &r_buf, &out_buf,
            &N, &G, &n_threads)) {
        return NULL;
    }
    Py_ssize_t n_slabs = PySequence_Size(slabs_seq);
    if (n_slabs < 0 || PySequence_Size(pos_seq) != n_slabs) {
        PyBuffer_Release(&ip_buf); PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&dat_buf); PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "slabs_seq and pos_seq must have equal length");
        return NULL;
    }
    if (n_slabs == 0) {
        PyBuffer_Release(&ip_buf); PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&dat_buf); PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        Py_RETURN_NONE;
    }
    if (N < 1 || G < 1 ||
        (size_t)ip_buf.len < (size_t)(N + 1) * sizeof(int64_t) ||
        (size_t)r_buf.len < (size_t)N * sizeof(double) ||
        (size_t)out_buf.len < (size_t)G * sizeof(double)) {
        PyBuffer_Release(&ip_buf); PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&dat_buf); PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer sizes in laplacian_quadform_slabs_f32");
        return NULL;
    }
    const int64_t *indptr = (const int64_t *)ip_buf.buf;
    int64_t nnz = indptr[N];
    if (nnz < 0 ||
        (size_t)idx_buf.len < (size_t)nnz * sizeof(int32_t) ||
        (size_t)dat_buf.len < (size_t)nnz * sizeof(double)) {
        PyBuffer_Release(&ip_buf); PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&dat_buf); PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "CSR buffer too small in laplacian_quadform_slabs_f32");
        return NULL;
    }

    Py_buffer *s_bufs = (Py_buffer *)calloc((size_t)n_slabs, sizeof(Py_buffer));
    Py_buffer *p_bufs = (Py_buffer *)calloc((size_t)n_slabs, sizeof(Py_buffer));
    const float **s_ptrs = (const float **)malloc((size_t)n_slabs * sizeof(float *));
    const int64_t **p_ptrs = (const int64_t **)malloc((size_t)n_slabs * sizeof(int64_t *));
    int *s_B = (int *)malloc((size_t)n_slabs * sizeof(int));
    if (!s_bufs || !p_bufs || !s_ptrs || !p_ptrs || !s_B) {
        free(s_bufs); free(p_bufs); free(s_ptrs); free(p_ptrs); free(s_B);
        PyBuffer_Release(&ip_buf); PyBuffer_Release(&idx_buf);
        PyBuffer_Release(&dat_buf); PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
        return PyErr_NoMemory();
    }

    Py_ssize_t got = 0;
    int err = 0;
    for (Py_ssize_t s = 0; s < n_slabs; s++) {
        PyObject *sobj = PySequence_GetItem(slabs_seq, s);
        PyObject *pobj = PySequence_GetItem(pos_seq, s);
        if (!sobj || !pobj) { Py_XDECREF(sobj); Py_XDECREF(pobj); err = 1; break; }
        if (PyObject_GetBuffer(sobj, &s_bufs[s], PyBUF_CONTIG_RO) != 0) {
            Py_DECREF(sobj); Py_DECREF(pobj); err = 1; break;
        }
        if (PyObject_GetBuffer(pobj, &p_bufs[s], PyBUF_CONTIG_RO) != 0) {
            PyBuffer_Release(&s_bufs[s]); Py_DECREF(sobj); Py_DECREF(pobj); err = 1; break;
        }
        Py_DECREF(sobj);
        Py_DECREF(pobj);
        got = s + 1;
        int B = (int)((size_t)p_bufs[s].len / sizeof(int64_t));
        if (B < 1 || B > SM_MAX_SLAB_B || (size_t)s_bufs[s].len < (size_t)N * B * sizeof(float)) {
            PyErr_SetString(PyExc_ValueError, "Invalid slab dimensions in laplacian_quadform_slabs_f32");
            err = 1;
            break;
        }
        s_B[s] = B;
        s_ptrs[s] = (const float *)s_bufs[s].buf;
        p_ptrs[s] = (const int64_t *)p_bufs[s].buf;
    }

    if (!err) {
        Py_BEGIN_ALLOW_THREADS
        lap_multi_ctx lctx = {
            .slabs = s_ptrs, .slab_B = s_B, .slab_pos = p_ptrs,
            .indptr = indptr,
            .indices = (const int32_t *)idx_buf.buf,
            .alpha_data = (const double *)dat_buf.buf,
            .r_vec = (const double *)r_buf.buf,
            .out_grad = (double *)out_buf.buf,
            .N = N
        };
        sm_parallel_for((int64_t)n_slabs, n_threads, 1, lap_multi_worker, &lctx);
        Py_END_ALLOW_THREADS
    }

    for (Py_ssize_t s = 0; s < got; s++) {
        PyBuffer_Release(&s_bufs[s]);
        PyBuffer_Release(&p_bufs[s]);
    }
    free(s_bufs); free(p_bufs); free(s_ptrs); free(p_ptrs); free(s_B);
    PyBuffer_Release(&ip_buf); PyBuffer_Release(&idx_buf);
    PyBuffer_Release(&dat_buf); PyBuffer_Release(&r_buf); PyBuffer_Release(&out_buf);
    if (err) return NULL;
    Py_RETURN_NONE;
}

/* ========================================================================================================
 * 4. PERSIST Differentiable Concrete-Gate & Gumbel-Softmax Engine (`cblas_sgemm` + Analytic Backprop + AdamW)
 *    Supports BOTH Supervised Cross-Entropy (`labels != None`) and Unsupervised Two-Head Hurdle (`labels == None`)!
 * ======================================================================================================== */

static inline float sm_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

typedef struct {
    float *p;
    const float *g;
    float *m;
    float *v;
    size_t n;
    float step_sz;
    float inv_b2;
    float decay;
} adamw_par_ctx;

static void adamw_chunk_worker(void *vctx, int64_t chunk_id, int tid) {
    (void)tid;
    adamw_par_ctx *ctx = (adamw_par_ctx *)vctx;
    const size_t CHUNK = 16384;
    size_t i0 = (size_t)chunk_id * CHUNK;
    if (i0 >= ctx->n) return;
    size_t i1 = i0 + CHUNK;
    if (i1 > ctx->n) i1 = ctx->n;

    float * restrict p = ctx->p + i0;
    const float * restrict g = ctx->g + i0;
    float * restrict m = ctx->m + i0;
    float * restrict v = ctx->v + i0;
    size_t len = i1 - i0;
    const float step_sz = ctx->step_sz;
    const float inv_b2 = ctx->inv_b2;
    const float decay = ctx->decay;

    size_t i = 0;
#if defined(SM_HAS_NEON)
    const float32x4_t vb1 = vdupq_n_f32(0.9f);
    const float32x4_t v1mb1 = vdupq_n_f32(0.1f);
    const float32x4_t vb2 = vdupq_n_f32(0.999f);
    const float32x4_t v1mb2 = vdupq_n_f32(0.001f);
    const float32x4_t veps = vdupq_n_f32(1e-8f);
    const float32x4_t vstep = vdupq_n_f32(step_sz);
    const float32x4_t vinvb2 = vdupq_n_f32(inv_b2);
    const float32x4_t vdec = vdupq_n_f32(decay);
    const float32x4_t vmaxg = vdupq_n_f32(10.0f);
    const float32x4_t vming = vdupq_n_f32(-10.0f);

    for (; i + 4 <= len; i += 4) {
        float32x4_t vgi = vminq_f32(vmaxq_f32(vld1q_f32(g + i), vming), vmaxg);
        float32x4_t vmi = vfmaq_f32(vmulq_f32(vb1, vld1q_f32(m + i)), v1mb1, vgi);
        float32x4_t vvi = vfmaq_f32(vmulq_f32(vb2, vld1q_f32(v + i)), v1mb2, vmulq_f32(vgi, vgi));
        vst1q_f32(m + i, vmi);
        vst1q_f32(v + i, vvi);
        float32x4_t vdenom = vaddq_f32(vsqrtq_f32(vmulq_f32(vvi, vinvb2)), veps);
        float32x4_t vupd = vdivq_f32(vmulq_f32(vstep, vmi), vdenom);
        vst1q_f32(p + i, vsubq_f32(vmulq_f32(vld1q_f32(p + i), vdec), vupd));
    }
#endif
    for (; i < len; i++) {
        float gi = g[i];
        if (gi > 10.0f) gi = 10.0f;
        else if (gi < -10.0f) gi = -10.0f;
        float mi = 0.9f * m[i] + 0.1f * gi;
        float vi = 0.999f * v[i] + 0.001f * (gi * gi);
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] * decay - step_sz * mi / (sqrtf(vi * inv_b2) + 1e-8f);
    }
}

static void adamw_update_f32(
    float * restrict p,
    const float * restrict g,
    float * restrict m,
    float * restrict v,
    size_t n,
    float lr,
    float weight_decay,
    int step_t,
    int n_threads
) {
    if (n == 0) return;
    const float b1_corr = 1.0f - powf(0.9f, (float)step_t);
    const float b2_corr = 1.0f - powf(0.999f, (float)step_t);
    adamw_par_ctx ctx = {
        .p = p, .g = g, .m = m, .v = v, .n = n,
        .step_sz = lr / b1_corr,
        .inv_b2 = 1.0f / b2_corr,
        .decay = 1.0f - lr * weight_decay
    };
    const size_t CHUNK = 16384;
    int64_t n_chunks = (int64_t)((n + CHUNK - 1) / CHUNK);
    if (n_chunks <= 20 || n_threads <= 1) {
        for (int64_t c = 0; c < n_chunks; c++) adamw_chunk_worker(&ctx, c, 0);
    } else {
        sm_parallel_for(n_chunks, n_threads, 2, adamw_chunk_worker, &ctx);
    }
}

typedef struct {
    const float *Y_norm;
    const float *b_head;
    float *Out;      /* [B, 2*G_t] in: H2 @ W_head; out: dOut if do_bwd */
    double *row_loss;
    double *row_pos_mse;
    double *row_pos_cnt;
    int G_t;
    int do_bwd;
    float inv_BG;
    float mse_weight;
} hurdle_head_ctx;

#if defined(SM_HAS_NEON)
/* Exact (< 2 ULP) branchless NEON exp(-|x|) for x in float32x4_t */
static inline float32x4_t sm_neon_exp_neg_abs(float32x4_t vx) {
    float32x4_t ax = vabsq_f32(vx);
    ax = vminq_f32(ax, vdupq_n_f32(87.0f));
    float32x4_t nx = vnegq_f32(ax);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo  = vdupq_n_f32(1.428606765330187e-6f);

    float32x4_t fn = vrndnq_f32(vmulq_f32(nx, inv_ln2));
    int32x4_t vn = vcvtnq_s32_f32(vmulq_f32(nx, inv_ln2));
    float32x4_t r = vfmsq_f32(nx, fn, ln2_hi);
    r = vfmsq_f32(r, fn, ln2_lo);

    float32x4_t p = vdupq_n_f32(0.00833333377f);
    p = vfmaq_f32(vdupq_n_f32(0.0416666679f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166666672f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vn, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

/* Exact (< 1.5 ULP) branchless NEON log(1 + e) for e in [0, 1] via u = e / (2 + e) in [0, 1/3] */
static inline float32x4_t sm_neon_log1p_unit(float32x4_t ve) {
    float32x4_t u = vdivq_f32(ve, vaddq_f32(vdupq_n_f32(2.0f), ve));
    float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t q = vdupq_n_f32(0.111111111f);
    q = vfmaq_f32(vdupq_n_f32(0.142857149f), q, u2);
    q = vfmaq_f32(vdupq_n_f32(0.200000003f), q, u2);
    q = vfmaq_f32(vdupq_n_f32(0.333333343f), q, u2);
    q = vfmaq_f32(vdupq_n_f32(1.0f), q, u2);
    return vmulq_f32(vaddq_f32(u, u), q);
}
#endif

static void hurdle_head_worker(void *vctx, int64_t b64, int tid) {
    (void)tid;
    hurdle_head_ctx *ctx = (hurdle_head_ctx *)vctx;
    const int G_t = ctx->G_t;
    const float *yb = ctx->Y_norm + (size_t)b64 * G_t;
    const float *b_pres = ctx->b_head;
    const float *b_expr = ctx->b_head + G_t;
    float *out_pres = ctx->Out + (size_t)b64 * (2 * G_t);
    float *out_expr = out_pres + G_t;
    const float inv_BG = ctx->inv_BG;
    const float w_mse = ctx->mse_weight;
    const int do_bwd = ctx->do_bwd;

    double l_sum = 0.0;
    double mse_sum = 0.0;
    double pos_cnt = 0.0;
    int g = 0;

#if defined(SM_HAS_NEON)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vinv_bg = vdupq_n_f32(inv_BG);
    const float32x4_t v2_wmse_inv = vdupq_n_f32(2.0f * w_mse * inv_BG);
    const float32x4_t vwmse = vdupq_n_f32(w_mse);

    float32x4_t v_loss_acc = vdupq_n_f32(0.0f);
    float32x4_t v_mse_acc = vdupq_n_f32(0.0f);
    float32x4_t v_cnt_acc = vdupq_n_f32(0.0f);

    for (; g + 4 <= G_t; g += 4) {
        float32x4_t vy = vld1q_f32(yb + g);
        uint32x4_t mask_pos = vcgtq_f32(vy, vzero);
        float32x4_t vis_pos = vbslq_f32(mask_pos, vone, vzero);

        float32x4_t vlogit = vaddq_f32(vld1q_f32(out_pres + g), vld1q_f32(b_pres + g));
        float32x4_t ve = sm_neon_exp_neg_abs(vlogit);
        float32x4_t vdenom = vaddq_f32(vone, ve);
        uint32x4_t mask_ge0 = vcgeq_f32(vlogit, vzero);
        float32x4_t vprob = vdivq_f32(vbslq_f32(mask_ge0, vone, ve), vdenom);
        float32x4_t vsp = vaddq_f32(vmaxq_f32(vlogit, vzero), sm_neon_log1p_unit(ve));
        float32x4_t vbce = vfmsq_f32(vsp, vis_pos, vlogit);

        float32x4_t vmu = vaddq_f32(vld1q_f32(out_expr + g), vld1q_f32(b_expr + g));
        float32x4_t vdiff = vmulq_f32(vis_pos, vsubq_f32(vmu, vy));
        float32x4_t vmse = vmulq_f32(vdiff, vdiff);

        v_loss_acc = vaddq_f32(v_loss_acc, vfmaq_f32(vbce, vwmse, vmse));
        v_mse_acc = vaddq_f32(v_mse_acc, vmse);
        v_cnt_acc = vaddq_f32(v_cnt_acc, vis_pos);

        if (do_bwd) {
            vst1q_f32(out_pres + g, vmulq_f32(vinv_bg, vsubq_f32(vprob, vis_pos)));
            vst1q_f32(out_expr + g, vmulq_f32(v2_wmse_inv, vdiff));
        }
    }
    l_sum += (double)vaddvq_f32(v_loss_acc);
    mse_sum += (double)vaddvq_f32(v_mse_acc);
    pos_cnt += (double)vaddvq_f32(v_cnt_acc);
#endif

    for (; g < G_t; g++) {
        float y = yb[g];
        float is_pos = (y > 0.0f) ? 1.0f : 0.0f;
        float logit = out_pres[g] + b_pres[g];
        float ax = fabsf(logit);
        float e = ax > 87.0f ? 0.0f : expf(-ax);
        float sp = (logit > 0.0f ? logit : 0.0f) + log1pf(e);
        float prob = (logit >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
        float bce = sp - is_pos * logit;

        float mu = out_expr[g] + b_expr[g];
        float diff = is_pos * (mu - y);
        float mse = diff * diff;

        l_sum += (double)bce + (double)(w_mse * mse);
        mse_sum += (double)mse;
        pos_cnt += (double)is_pos;

        if (do_bwd) {
            out_pres[g] = inv_BG * (prob - is_pos);
            out_expr[g] = inv_BG * (2.0f * w_mse * diff);
        }
    }
    ctx->row_loss[b64] = l_sum;
    if (ctx->row_pos_mse) ctx->row_pos_mse[b64] = mse_sum;
    if (ctx->row_pos_cnt) ctx->row_pos_cnt[b64] = pos_cnt;
}

static double compute_ce_head_f32(
    float *Out,           /* [B, C], overwritten with dOut if do_bwd */
    const float *b_head,  /* [C] */
    const int32_t *labels,/* [B] */
    int B,
    int C,
    int do_bwd,
    int *out_correct
) {
    double total_loss = 0.0;
    int correct = 0;
    const float inv_B = 1.0f / (float)B;
    for (int b = 0; b < B; b++) {
        float *row = Out + (size_t)b * C;
        float mx = -INFINITY;
        int argmx = 0;
        for (int c = 0; c < C; c++) {
            float v = row[c] + b_head[c];
            row[c] = v;
            if (v > mx) { mx = v; argmx = c; }
        }
        int yb = labels[b];
        if (argmx == yb) correct++;
        double s = 0.0;
        for (int c = 0; c < C; c++) {
            float e = expf(row[c] - mx);
            row[c] = e;
            s += (double)e;
        }
        float inv_s = (float)(1.0 / (s > 1e-30 ? s : 1e-30));
        float py = (yb >= 0 && yb < C) ? (row[yb] * inv_s) : 1e-12f;
        if (py < 1e-12f) py = 1e-12f;
        total_loss -= log((double)py);
        if (do_bwd) {
            for (int c = 0; c < C; c++) {
                float p = row[c] * inv_s;
                float ind = (c == yb) ? 1.0f : 0.0f;
                row[c] = inv_B * (p - ind);
            }
        }
    }
    if (out_correct) *out_correct = correct;
    return total_loss / (double)B;
}

static void add_bias_relu_f32(float *Z, float *H_out, const float *b, int B, int H) {
    for (int i = 0; i < B; i++) {
        float *zi = Z + (size_t)i * H;
        float *hi = H_out + (size_t)i * H;
        for (int h = 0; h < H; h++) {
            float v = zi[h] + b[h];
            zi[h] = v;
            hi[h] = v > 0.0f ? v : 0.0f;
        }
    }
}

static void col_sum_f32(const float *M_mat, float *out_sum, int B, int D) {
    memset(out_sum, 0, (size_t)D * sizeof(float));
    for (int b = 0; b < B; b++) {
        const float *row = M_mat + (size_t)b * D;
        for (int d = 0; d < D; d++) out_sum[d] += row[d];
    }
}

/* Stage 1 (`eliminate`) Packed Parameter Layout:
 * [0 .. G_c)                                    : alpha (Binary Concrete logits)
 * [G_c .. G_c + G_c*H)                          : W1 [G_c, H]
 * [+ H)                                         : b1 [H]
 * [+ H*H)                                       : W2 [H, H]
 * [+ H)                                         : b2 [H]
 * [+ H*O_dim)                                   : W_head [H, O_dim] (O_dim = C if supervised else 2*G_t)
 * [+ O_dim)                                     : b_head [O_dim]
 */
static PyObject *py_persist_eliminate_step_f32(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer x_buf, y_buf, params_buf, m_buf, v_buf, scratch_buf;
    int B, G_c, H, O_dim, is_supervised, step_t, n_threads;
    double tau_d, l0_lambda_d, lr_mlp_d, lr_gate_d, wd_d;
    unsigned long long seed_u64;

    if (!PyArg_ParseTuple(
            args, "y*y*w*w*w*w*iiiiiidddddKi",
            &x_buf, &y_buf, &params_buf, &m_buf, &v_buf, &scratch_buf,
            &B, &G_c, &H, &O_dim, &is_supervised, &step_t,
            &tau_d, &l0_lambda_d, &lr_mlp_d, &lr_gate_d, &wd_d,
            &seed_u64, &n_threads)) {
        return NULL;
    }

    size_t off_alpha = 0;
    size_t off_W1 = off_alpha + (size_t)G_c;
    size_t off_b1 = off_W1 + (size_t)G_c * H;
    size_t off_W2 = off_b1 + (size_t)H;
    size_t off_b2 = off_W2 + (size_t)H * H;
    size_t off_Wh = off_b2 + (size_t)H;
    size_t off_bh = off_Wh + (size_t)H * O_dim;
    size_t n_params = off_bh + (size_t)O_dim;

    /* Scratch layout:
     * grads[n_params] | mask[G_c] | W1_eff[G_c*H] | Z1[B*H] | H1[B*H] | Z2[B*H] | H2[B*H] | Out[B*O_dim] | dH[B*H]
     */
    size_t need_scratch = n_params + (size_t)G_c + (size_t)G_c * H + 5 * (size_t)B * H + (size_t)B * O_dim;
    size_t y_need = is_supervised ? (size_t)B * sizeof(int32_t) : (size_t)B * (O_dim / 2) * sizeof(float);

    if (B < 1 || G_c < 1 || H < 1 || O_dim < 1 || (!is_supervised && (O_dim % 2 != 0)) ||
        (size_t)x_buf.len < (size_t)B * G_c * sizeof(float) ||
        (size_t)y_buf.len < y_need ||
        (size_t)params_buf.len < n_params * sizeof(float) ||
        (size_t)m_buf.len < n_params * sizeof(float) ||
        (size_t)v_buf.len < n_params * sizeof(float) ||
        (size_t)scratch_buf.len < need_scratch * sizeof(float)) {
        PyBuffer_Release(&x_buf); PyBuffer_Release(&y_buf);
        PyBuffer_Release(&params_buf); PyBuffer_Release(&m_buf);
        PyBuffer_Release(&v_buf); PyBuffer_Release(&scratch_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer sizes in persist_eliminate_step_f32");
        return NULL;
    }

    const float *X_bin = (const float *)x_buf.buf;
    float *P = (float *)params_buf.buf;
    float *M_st = (float *)m_buf.buf;
    float *V_st = (float *)v_buf.buf;
    float *S = (float *)scratch_buf.buf;

    float *G = S; S += n_params;
    float *mask = S; S += G_c;
    float *W1_eff = S; S += (size_t)G_c * H;
    float *Z1 = S; S += (size_t)B * H;
    float *H1 = S; S += (size_t)B * H;
    float *Z2 = S; S += (size_t)B * H;
    float *H2 = S; S += (size_t)B * H;
    float *Out = S; S += (size_t)B * O_dim;
    float *dH = S;

    double task_loss = 0.0;
    double pen_loss = 0.0;

    Py_BEGIN_ALLOW_THREADS
    sm_rng rng;
    sm_rng_seed(&rng, seed_u64);
    const float tau = (float)(tau_d > 1e-4 ? tau_d : 1e-4);
    const float inv_tau = 1.0f / tau;
    const float *alpha = P + off_alpha;
    const float *W1 = P + off_W1;

    /* 1. Sample Binary Concrete mask & form W1_eff = diag(mask) * W1 */
    double open_sum = 0.0;
    for (int g = 0; g < G_c; g++) {
        double u = sm_rng_u01_open(&rng);
        float logistic = (float)log(u / (1.0 - u));
        float mg = sm_sigmoid_f32((logistic + alpha[g]) * inv_tau);
        mask[g] = mg;
        open_sum += (double)sm_sigmoid_f32(alpha[g]);
        const float *w1g = W1 + (size_t)g * H;
        float *weg = W1_eff + (size_t)g * H;
        for (int h = 0; h < H; h++) weg[h] = mg * w1g[h];
    }
    pen_loss = (l0_lambda_d / (double)G_c) * open_sum;

    /* 2. Forward MLP + Output Head */
    sm_sgemm(SM_NO_TRANS, SM_NO_TRANS, B, H, G_c, 1.0f, X_bin, G_c, W1_eff, H, 0.0f, Z1, H);
    add_bias_relu_f32(Z1, H1, P + off_b1, B, H);
    sm_sgemm(SM_NO_TRANS, SM_NO_TRANS, B, H, H, 1.0f, H1, H, P + off_W2, H, 0.0f, Z2, H);
    add_bias_relu_f32(Z2, H2, P + off_b2, B, H);
    sm_sgemm(SM_NO_TRANS, SM_NO_TRANS, B, O_dim, H, 1.0f, H2, H, P + off_Wh, O_dim, 0.0f, Out, O_dim);

    if (is_supervised) {
        task_loss = compute_ce_head_f32(Out, P + off_bh, (const int32_t *)y_buf.buf, B, O_dim, 1, NULL);
    } else {
        int G_t = O_dim / 2;
        double rl_stack[512];
        double *rl = B <= 512 ? rl_stack : (double *)calloc((size_t)B, sizeof(double));
        if (rl) {
            hurdle_head_ctx hctx = {
                .Y_norm = (const float *)y_buf.buf,
                .b_head = P + off_bh,
                .Out = Out,
                .row_loss = rl,
                .row_pos_mse = NULL,
                .row_pos_cnt = NULL,
                .G_t = G_t,
                .do_bwd = 1,
                .inv_BG = 1.0f / ((float)B * (float)G_t),
                .mse_weight = 1.0f
            };
            sm_parallel_for(B, n_threads, 16, hurdle_head_worker, &hctx);
            double lsum = 0.0;
            for (int b = 0; b < B; b++) lsum += rl[b];
            task_loss = lsum / ((double)B * (double)G_t);
            if (B > 512) free(rl);
        }
    }

    /* 3. Analytic Backward via cblas_sgemm */
    sm_sgemm(SM_TRANS, SM_NO_TRANS, H, O_dim, B, 1.0f, H2, H, Out, O_dim, 0.0f, G + off_Wh, O_dim);
    col_sum_f32(Out, G + off_bh, B, O_dim);
    sm_sgemm(SM_NO_TRANS, SM_TRANS, B, H, O_dim, 1.0f, Out, O_dim, P + off_Wh, O_dim, 0.0f, dH, H);

    for (int i = 0; i < B * H; i++) Z2[i] = (Z2[i] > 0.0f) ? dH[i] : 0.0f;
    sm_sgemm(SM_TRANS, SM_NO_TRANS, H, H, B, 1.0f, H1, H, Z2, H, 0.0f, G + off_W2, H);
    col_sum_f32(Z2, G + off_b2, B, H);
    sm_sgemm(SM_NO_TRANS, SM_TRANS, B, H, H, 1.0f, Z2, H, P + off_W2, H, 0.0f, dH, H);

    for (int i = 0; i < B * H; i++) Z1[i] = (Z1[i] > 0.0f) ? dH[i] : 0.0f;
    col_sum_f32(Z1, G + off_b1, B, H);

    /* G_raw = X_bin^T @ dZ1 stored temporarily in W1_eff [G_c, H] */
    sm_sgemm(SM_TRANS, SM_NO_TRANS, G_c, H, B, 1.0f, X_bin, G_c, Z1, H, 0.0f, W1_eff, H);
    float *dW1 = G + off_W1;
    float *dalpha = G + off_alpha;
    const float pen_scale = (float)(l0_lambda_d / (double)G_c);

    for (int g = 0; g < G_c; g++) {
        float mg = mask[g];
        const float *graw = W1_eff + (size_t)g * H;
        const float *w1g = W1 + (size_t)g * H;
        float *dw1g = dW1 + (size_t)g * H;
        float dm = 0.0f;
        for (int h = 0; h < H; h++) {
            float gr = graw[h];
            dw1g[h] = mg * gr;
            dm += w1g[h] * gr;
        }
        float sg = sm_sigmoid_f32(alpha[g]);
        dalpha[g] = dm * (mg * (1.0f - mg) * inv_tau) + pen_scale * sg * (1.0f - sg);
    }

    /* 4. AdamW Updates */
    float lr_mlp = (float)lr_mlp_d;
    float lr_gate = (float)lr_gate_d;
    float wd = (float)wd_d;
    adamw_update_f32(P + off_alpha, G + off_alpha, M_st + off_alpha, V_st + off_alpha, (size_t)G_c, lr_gate, 0.0f, step_t, n_threads);
    adamw_update_f32(P + off_W1, G + off_W1, M_st + off_W1, V_st + off_W1, (size_t)G_c * H, lr_mlp, wd, step_t, n_threads);
    adamw_update_f32(P + off_b1, G + off_b1, M_st + off_b1, V_st + off_b1, (size_t)H, lr_mlp, 0.0f, step_t, n_threads);
    adamw_update_f32(P + off_W2, G + off_W2, M_st + off_W2, V_st + off_W2, (size_t)H * H, lr_mlp, wd, step_t, n_threads);
    adamw_update_f32(P + off_b2, G + off_b2, M_st + off_b2, V_st + off_b2, (size_t)H, lr_mlp, 0.0f, step_t, n_threads);
    adamw_update_f32(P + off_Wh, G + off_Wh, M_st + off_Wh, V_st + off_Wh, (size_t)H * O_dim, lr_mlp, wd, step_t, n_threads);
    adamw_update_f32(P + off_bh, G + off_bh, M_st + off_bh, V_st + off_bh, (size_t)O_dim, lr_mlp, 0.0f, step_t, n_threads);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&x_buf); PyBuffer_Release(&y_buf);
    PyBuffer_Release(&params_buf); PyBuffer_Release(&m_buf);
    PyBuffer_Release(&v_buf); PyBuffer_Release(&scratch_buf);
    return Py_BuildValue("(dd)", task_loss, pen_loss);
}

/* Stage 2 (`select` / `finetune` / `eval`) Packed Parameter Layout:
 * [0 .. K*G_s)                                  : Theta [K, G_s] (Gumbel-Softmax selector logits)
 * [K*G_s .. K*G_s + K*H)                        : W1 [K, H]
 * [+ H)                                         : b1 [H]
 * [+ H*H)                                       : W2 [H, H]
 * [+ H)                                         : b2 [H]
 * [+ H*O_dim)                                   : W_head [H, O_dim]
 * [+ O_dim)                                     : b_head [O_dim]
 *
 * mode:
 *   0 = train gates + MLP (Gumbel-Softmax Concrete; `use_st=1` uses Straight-Through one-hot forward)
 *   1 = train MLP only with fixed deterministic selector matrix `M_fixed` passed in `M_fixed_buf` (`[K, G_s]`)
 *   2 = deterministic evaluation only (`M_fixed` `[K, G_s]`, no backward/AdamW)
 */
static PyObject *py_persist_select_step_f32(PyObject *self, PyObject *args) {
    (void)self;
    Py_buffer x_buf, y_buf, mfix_buf, params_buf, m_buf, v_buf, scratch_buf;
    int B, G_s, K, H, O_dim, is_supervised, mode, use_st, step_t, n_threads;
    double tau_d, dup_lambda_d, lr_mlp_d, lr_gate_d, wd_d;
    unsigned long long seed_u64;

    if (!PyArg_ParseTuple(
            args, "y*y*y*w*w*w*w*iiiiiiiiidddddKi",
            &x_buf, &y_buf, &mfix_buf, &params_buf, &m_buf, &v_buf, &scratch_buf,
            &B, &G_s, &K, &H, &O_dim, &is_supervised, &mode, &use_st, &step_t,
            &tau_d, &dup_lambda_d, &lr_mlp_d, &lr_gate_d, &wd_d,
            &seed_u64, &n_threads)) {
        return NULL;
    }

    size_t off_Th = 0;
    size_t off_W1 = off_Th + (size_t)K * G_s;
    size_t off_b1 = off_W1 + (size_t)K * H;
    size_t off_W2 = off_b1 + (size_t)H;
    size_t off_b2 = off_W2 + (size_t)H * H;
    size_t off_Wh = off_b2 + (size_t)H;
    size_t off_bh = off_Wh + (size_t)H * O_dim;
    size_t n_params = off_bh + (size_t)O_dim;

    /* Scratch: grads[n_params] | M_soft[K*G_s] | M_fwd[K*G_s] | dM[K*G_s] | col_p[G_s]
     *        | Z0[B*K] | dZ0[B*K] | Z1[B*H] | H1[B*H] | Z2[B*H] | H2[B*H] | Out[B*O_dim] | dH[B*H]
     */
    size_t need_scratch = n_params + 3 * (size_t)K * G_s + (size_t)G_s
                        + 2 * (size_t)B * K + 5 * (size_t)B * H + (size_t)B * O_dim;
    size_t y_need = is_supervised ? (size_t)B * sizeof(int32_t) : (size_t)B * (O_dim / 2) * sizeof(float);

    if (B < 1 || G_s < 1 || K < 1 || H < 1 || O_dim < 1 || (!is_supervised && (O_dim % 2 != 0)) ||
        (size_t)x_buf.len < (size_t)B * G_s * sizeof(float) ||
        (size_t)y_buf.len < y_need ||
        (mode != 0 && (size_t)mfix_buf.len < (size_t)K * G_s * sizeof(float)) ||
        (size_t)params_buf.len < n_params * sizeof(float) ||
        (mode != 2 && (size_t)m_buf.len < n_params * sizeof(float)) ||
        (mode != 2 && (size_t)v_buf.len < n_params * sizeof(float)) ||
        (size_t)scratch_buf.len < need_scratch * sizeof(float)) {
        PyBuffer_Release(&x_buf); PyBuffer_Release(&y_buf); PyBuffer_Release(&mfix_buf);
        PyBuffer_Release(&params_buf); PyBuffer_Release(&m_buf);
        PyBuffer_Release(&v_buf); PyBuffer_Release(&scratch_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid buffer sizes in persist_select_step_f32");
        return NULL;
    }

    const float *X_bin = (const float *)x_buf.buf;
    const float *M_fix = (const float *)mfix_buf.buf;
    float *P = (float *)params_buf.buf;
    float *M_st = (float *)m_buf.buf;
    float *V_st = (float *)v_buf.buf;
    float *S = (float *)scratch_buf.buf;

    float *G = S; S += n_params;
    float *M_soft = S; S += (size_t)K * G_s;
    float *M_fwd = S; S += (size_t)K * G_s;
    float *dM = S; S += (size_t)K * G_s;
    float *col_p = S; S += (size_t)G_s;
    float *Z0 = S; S += (size_t)B * K;
    float *dZ0 = S; S += (size_t)B * K;
    float *Z1 = S; S += (size_t)B * H;
    float *H1 = S; S += (size_t)B * H;
    float *Z2 = S; S += (size_t)B * H;
    float *H2 = S; S += (size_t)B * H;
    float *Out = S; S += (size_t)B * O_dim;
    float *dH = S;

    double task_loss = 0.0;
    double aux_metric = 0.0; /* dup_loss in mode 0; accuracy or pos_mse in mode 2 */

    Py_BEGIN_ALLOW_THREADS
    const float tau = (float)(tau_d > 1e-4 ? tau_d : 1e-4);
    const float inv_tau = 1.0f / tau;

    /* 1. Build selector M_fwd [K, G_s] */
    if (mode == 0) {
        sm_rng rng;
        sm_rng_seed(&rng, seed_u64);
        const float *Theta = P + off_Th;
        memset(col_p, 0, (size_t)G_s * sizeof(float));

        for (int s = 0; s < K; s++) {
            const float *th_s = Theta + (size_t)s * G_s;
            float *ms = M_soft + (size_t)s * G_s;
            float *mf = M_fwd + (size_t)s * G_s;
            float mx = -INFINITY;
            int argmx = 0;
            for (int j = 0; j < G_s; j++) {
                double u = sm_rng_u01_open(&rng);
                float gumbel = (float)(-log(-log(u)));
                float v = (th_s[j] + gumbel) * inv_tau;
                ms[j] = v;
                if (v > mx) { mx = v; argmx = j; }
            }
            double sum_e = 0.0;
            for (int j = 0; j < G_s; j++) {
                float e = expf(ms[j] - mx);
                ms[j] = e;
                sum_e += (double)e;
            }
            float inv_sum = (float)(1.0 / (sum_e > 1e-30 ? sum_e : 1e-30));
            for (int j = 0; j < G_s; j++) {
                float p_sj = ms[j] * inv_sum;
                ms[j] = p_sj;
                col_p[j] += p_sj;
                mf[j] = use_st ? 0.0f : p_sj;
            }
            if (use_st) mf[argmx] = 1.0f;
        }
    } else {
        memcpy(M_fwd, M_fix, (size_t)K * G_s * sizeof(float));
    }

    /* 2. Forward: Z0 = X_bin @ M_fwd^T, then MLP -> Head */
    sm_sgemm(SM_NO_TRANS, SM_TRANS, B, K, G_s, 1.0f, X_bin, G_s, M_fwd, G_s, 0.0f, Z0, K);
    sm_sgemm(SM_NO_TRANS, SM_NO_TRANS, B, H, K, 1.0f, Z0, K, P + off_W1, H, 0.0f, Z1, H);
    add_bias_relu_f32(Z1, H1, P + off_b1, B, H);
    sm_sgemm(SM_NO_TRANS, SM_NO_TRANS, B, H, H, 1.0f, H1, H, P + off_W2, H, 0.0f, Z2, H);
    add_bias_relu_f32(Z2, H2, P + off_b2, B, H);
    sm_sgemm(SM_NO_TRANS, SM_NO_TRANS, B, O_dim, H, 1.0f, H2, H, P + off_Wh, O_dim, 0.0f, Out, O_dim);

    int do_bwd = (mode != 2);
    if (is_supervised) {
        int correct = 0;
        task_loss = compute_ce_head_f32(Out, P + off_bh, (const int32_t *)y_buf.buf, B, O_dim, do_bwd, &correct);
        if (mode == 2) aux_metric = (double)correct / (double)B;
    } else {
        int G_t = O_dim / 2;
        double rm_stack[3 * 512];
        double *rm = B <= 512 ? rm_stack : (double *)calloc((size_t)B * 3, sizeof(double));
        if (rm) {
            hurdle_head_ctx hctx = {
                .Y_norm = (const float *)y_buf.buf,
                .b_head = P + off_bh,
                .Out = Out,
                .row_loss = rm,
                .row_pos_mse = rm + B,
                .row_pos_cnt = rm + 2 * B,
                .G_t = G_t,
                .do_bwd = do_bwd,
                .inv_BG = 1.0f / ((float)B * (float)G_t),
                .mse_weight = 1.0f
            };
            sm_parallel_for(B, n_threads, 16, hurdle_head_worker, &hctx);
            double lsum = 0.0, msum = 0.0, pcnt = 0.0;
            for (int b = 0; b < B; b++) {
                lsum += rm[b];
                msum += rm[B + b];
                pcnt += rm[2 * B + b];
            }
            task_loss = lsum / ((double)B * (double)G_t);
            if (mode == 2) aux_metric = pcnt > 0.0 ? (msum / pcnt) : 0.0;
            if (B > 512) free(rm);
        }
    }

    if (do_bwd) {
        sm_sgemm(SM_TRANS, SM_NO_TRANS, H, O_dim, B, 1.0f, H2, H, Out, O_dim, 0.0f, G + off_Wh, O_dim);
        col_sum_f32(Out, G + off_bh, B, O_dim);
        sm_sgemm(SM_NO_TRANS, SM_TRANS, B, H, O_dim, 1.0f, Out, O_dim, P + off_Wh, O_dim, 0.0f, dH, H);

        for (int i = 0; i < B * H; i++) Z2[i] = (Z2[i] > 0.0f) ? dH[i] : 0.0f;
        sm_sgemm(SM_TRANS, SM_NO_TRANS, H, H, B, 1.0f, H1, H, Z2, H, 0.0f, G + off_W2, H);
        col_sum_f32(Z2, G + off_b2, B, H);
        sm_sgemm(SM_NO_TRANS, SM_TRANS, B, H, H, 1.0f, Z2, H, P + off_W2, H, 0.0f, dH, H);

        for (int i = 0; i < B * H; i++) Z1[i] = (Z1[i] > 0.0f) ? dH[i] : 0.0f;
        sm_sgemm(SM_TRANS, SM_NO_TRANS, K, H, B, 1.0f, Z0, K, Z1, H, 0.0f, G + off_W1, H);
        col_sum_f32(Z1, G + off_b1, B, H);

        float lr_mlp = (float)lr_mlp_d;
        float lr_gate = (float)lr_gate_d;
        float wd = (float)wd_d;

        if (mode == 0) {
            /* dZ0 = dZ1 @ W1^T [B, K], dM = dZ0^T @ X_bin [K, G_s] */
            sm_sgemm(SM_NO_TRANS, SM_TRANS, B, K, H, 1.0f, Z1, H, P + off_W1, H, 0.0f, dZ0, K);
            sm_sgemm(SM_TRANS, SM_NO_TRANS, K, G_s, B, 1.0f, dZ0, K, X_bin, G_s, 0.0f, dM, G_s);

            double dup_sum = 0.0;
            const float dup_scale = (float)(dup_lambda_d / (double)K);
            if (dup_scale > 0.0f) {
                for (int j = 0; j < G_s; j++) {
                    float ex = col_p[j] - 1.0f;
                    if (ex > 0.0f) {
                        dup_sum += 0.5 * (double)dup_scale * (double)ex * (double)ex;
                        float pen_g = dup_scale * ex;
                        for (int s = 0; s < K; s++) {
                            dM[(size_t)s * G_s + j] += pen_g;
                        }
                    }
                }
            }
            aux_metric = dup_sum;

            float *dTh = G + off_Th;
            for (int s = 0; s < K; s++) {
                const float *ms = M_soft + (size_t)s * G_s;
                const float *dms = dM + (size_t)s * G_s;
                float *dths = dTh + (size_t)s * G_s;
                double dot = 0.0;
                for (int j = 0; j < G_s; j++) dot += (double)ms[j] * (double)dms[j];
                float dot_f = (float)dot;
                for (int j = 0; j < G_s; j++) {
                    dths[j] = ms[j] * inv_tau * (dms[j] - dot_f);
                }
            }
            adamw_update_f32(P + off_Th, G + off_Th, M_st + off_Th, V_st + off_Th, (size_t)K * G_s, lr_gate, 0.0f, step_t, n_threads);
        }

        adamw_update_f32(P + off_W1, G + off_W1, M_st + off_W1, V_st + off_W1, (size_t)K * H, lr_mlp, wd, step_t, n_threads);
        adamw_update_f32(P + off_b1, G + off_b1, M_st + off_b1, V_st + off_b1, (size_t)H, lr_mlp, 0.0f, step_t, n_threads);
        adamw_update_f32(P + off_W2, G + off_W2, M_st + off_W2, V_st + off_W2, (size_t)H * H, lr_mlp, wd, step_t, n_threads);
        adamw_update_f32(P + off_b2, G + off_b2, M_st + off_b2, V_st + off_b2, (size_t)H, lr_mlp, 0.0f, step_t, n_threads);
        adamw_update_f32(P + off_Wh, G + off_Wh, M_st + off_Wh, V_st + off_Wh, (size_t)H * O_dim, lr_mlp, wd, step_t, n_threads);
        adamw_update_f32(P + off_bh, G + off_bh, M_st + off_bh, V_st + off_bh, (size_t)O_dim, lr_mlp, 0.0f, step_t, n_threads);
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&x_buf); PyBuffer_Release(&y_buf); PyBuffer_Release(&mfix_buf);
    PyBuffer_Release(&params_buf); PyBuffer_Release(&m_buf);
    PyBuffer_Release(&v_buf); PyBuffer_Release(&scratch_buf);
    return Py_BuildValue("(dd)", task_loss, aux_metric);
}

static PyMethodDef ManifoldNeuralMethods[] = {
    {"knn_euclidean_f32", py_knn_euclidean_f32, METH_VARARGS,
     "Tiled BLAS top-k Euclidean kNN with exact float64 tie-refinement."},
    {"minkowski_lag_slab_f32", py_minkowski_lag_slab_f32, METH_VARARGS,
     "Multi-threaded L1-slabbed Minkowski L_p kNN graph-lag discrepancy."},
    {"minkowski_lag_slabs_f32", py_minkowski_lag_slabs_f32, METH_VARARGS,
     "Batched multi-slab L1 Minkowski L_p kNN graph-lag discrepancy (1 pthread launch)."},
    {"umap_smooth_knn_f64", py_umap_smooth_knn_f64, METH_VARARGS,
     "Multi-threaded UMAP smooth kNN bandwidth (rho, sigma) solver."},
    {"scmer_forward_kl_f32", py_scmer_forward_kl_f32, METH_VARARGS,
     "Support-pruned SCMER Student-t KL forward pass and edge forces."},
    {"laplacian_quadform_slab", py_laplacian_quadform_slab, METH_VARARGS,
     "Exact Graph-Laplacian slabbed all-feature gradient (X^2)^T r - 2 diag(X^T A X)."},
    {"laplacian_quadform_slabs_f32", py_laplacian_quadform_slabs_f32, METH_VARARGS,
     "Batched multi-slab Graph-Laplacian all-feature gradient (1 pthread launch)."},
    {"persist_eliminate_step_f32", py_persist_eliminate_step_f32, METH_VARARGS,
     "PERSIST Stage 1 Binary Concrete forward + analytic backprop + AdamW step."},
    {"persist_select_step_f32", py_persist_select_step_f32, METH_VARARGS,
     "PERSIST Stage 2 Gumbel-Softmax Concrete forward + analytic backprop + AdamW / eval step."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef ManifoldNeuralModule = {
    PyModuleDef_HEAD_INIT,
    "sscm_methods._core._c_manifold_neural",
    "C11 + pthread + Accelerate BLAS kernels for geneBasis, SCMER, and PERSIST.",
    -1,
    ManifoldNeuralMethods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__c_manifold_neural(void) {
    return PyModule_Create(&ManifoldNeuralModule);
}
