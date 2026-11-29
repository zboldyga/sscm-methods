/* c_glm_gam.c: Multi-threaded C11 + Accelerate BLAS kernels for `sscm_methods.de`:
 *   - Multi-donor NB-GLMMs: `nebula_ln`, `nebula_hl` (NB-Gamma h-likelihood), `nb_glmm_laplace` (glmmTMB Laplace)
 *   - Two-part Hurdle (`MAST`): batched Cauchy `bayesglm` IRLS, Laplace binomial GLMM, batched OLS & Woodbury REML
 *   - Trajectory NB-GAMs: slabbed zero/nonzero-split NB-PIRLS (`tradeSeq`) + `<64` count-histogram digamma LUT
 *     + multi-panel NB-GAM quadratic forms & Gamma null MLE (`PseudotimeDE`)
 *
 * Compiled via `build_ext.py` with `Py_LIMITED_API=0x030B0000`, `-O3 -std=gnu11 -pthread`.
 */

#include "common.h"

/* ---------------- Portable Vector Math & Small Dense Linear Algebra Helpers ---------------- */

static inline void sm_vec_exp(double *dst, const double *src, int n) {
#if defined(__APPLE__)
    vvexp(dst, src, &n);
#else
    for (int i = 0; i < n; i++) dst[i] = exp(src[i]);
#endif
}

static inline void sm_vec_log1p(double *dst, const double *src, int n) {
#if defined(__APPLE__)
    vvlog1p(dst, src, &n);
#else
    for (int i = 0; i < n; i++) dst[i] = log1p(src[i]);
#endif
}

static inline double sm_clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* In-place Cholesky factorization L (lower triangular) of symmetric p x p row-major matrix A.
 * Returns 0 on success, -1 if non-positive-definite.
 */
static inline int sm_chol_f64(double *A, int p) {
    for (int i = 0; i < p; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A[i * p + j];
            for (int k = 0; k < j; k++) {
                sum -= A[i * p + k] * A[j * p + k];
            }
            if (i == j) {
                if (!(sum > 1e-15)) return -1;
                A[i * p + i] = sqrt(sum);
            } else {
                A[i * p + j] = sum / A[j * p + j];
            }
        }
        for (int j = i + 1; j < p; j++) {
            A[i * p + j] = 0.0;
        }
    }
    return 0;
}

/* Solve (L L^T) x = b in-place into x given Cholesky factor L in A[p*p]. */
static inline void sm_chol_solve_f64(const double *L, int p, const double *b, double *x) {
    for (int i = 0; i < p; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * p + k] * x[k];
        x[i] = s / L[i * p + i];
    }
    for (int i = p - 1; i >= 0; i--) {
        double s = x[i];
        for (int k = i + 1; k < p; k++) s -= L[k * p + i] * x[k];
        x[i] = s / L[i * p + i];
    }
}

/* Compute full inverse Inv[p*p] from Cholesky factor L[p*p]. */
static inline void sm_chol_inv_f64(const double *L, int p, double *Inv, double *work_col) {
    for (int c = 0; c < p; c++) {
        for (int i = 0; i < p; i++) work_col[i] = (i == c) ? 1.0 : 0.0;
        sm_chol_solve_f64(L, p, work_col, work_col);
        for (int i = 0; i < p; i++) Inv[i * p + c] = work_col[i];
    }
}

/* Log determinant ln|A| = 2 * sum_i ln(L_ii) from Cholesky factor L[p*p]. */
static inline double sm_chol_logdet_f64(const double *L, int p) {
    double ld = 0.0;
    for (int i = 0; i < p; i++) ld += log(L[i * p + i]);
    return 2.0 * ld;
}

/* Factor symmetric H[p*p] with escalating diagonal ridge fallback if needed; copies H -> L. */
static inline int sm_factor_spd_with_ridge(const double *H, int p, double base_ridge, double *L) {
    double r = base_ridge;
    for (int attempt = 0; attempt < 8; attempt++) {
        memcpy(L, H, (size_t)(p * p) * sizeof(double));
        if (r > 0.0) {
            for (int i = 0; i < p; i++) L[i * p + i] += r;
        }
        if (sm_chol_f64(L, p) == 0) return 0;
        r = (r <= 0.0) ? 1e-10 : (r * 100.0);
    }
    return -1;
}

/* Unpack upper-triangular vech vector v[p*(p+1)/2] into symmetric M[p*p]. */
static inline void sm_unpack_vech(const double *v, int p, double *M) {
    int idx = 0;
    for (int i = 0; i < p; i++) {
        M[i * p + i] = v[idx++];
        for (int j = i + 1; j < p; j++) {
            double val = v[idx++];
            M[i * p + j] = val;
            M[j * p + i] = val;
        }
    }
}

/* Buffer validation helper for Py_LIMITED_API >= 0x030B0000 */
static int sm_get_c_buf(PyObject *obj, Py_buffer *view, int writable, Py_ssize_t itemsize) {
    int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : PyBUF_SIMPLE);
    if (PyObject_GetBuffer(obj, view, flags) < 0) return -1;
    if (view->itemsize != itemsize) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_ValueError, "Unexpected buffer itemsize in _c_glm_gam");
        return -1;
    }
    return 0;
}

/* =========================================================================================
 * 1. Batched Poisson GLM Warm-Start (0 re-reads of X; touches only Z, U_vech, s_off, S_raw)
 * ========================================================================================= */

typedef struct {
    const double *Z;       /* [N, p] */
    const double *U_vech;  /* [N, kv] */
    const double *s_off;   /* [N] */
    const double *S_raw;   /* [G, p] */
    double *beta_out;      /* [G, p] */
    int64_t N;
    int64_t G;
    int p;
    int kv;
    int max_iter;
    double ridge;
} poisson_ws_ctx;

#define SM_SLAB_B 64

static void poisson_ws_slab_worker(void *vctx, int64_t slab_idx, int tid) {
    (void)tid;
    const poisson_ws_ctx *ctx = (const poisson_ws_ctx *)vctx;
    const int64_t N = ctx->N;
    const int p = ctx->p;
    const int kv = ctx->kv;
    const int64_t g0 = slab_idx * SM_SLAB_B;
    int B = (int)((g0 + SM_SLAB_B <= ctx->G) ? SM_SLAB_B : (ctx->G - g0));
    if (B <= 0) return;

    double *beta = (double *)calloc((size_t)(p * B), sizeof(double));
    double *eta = (double *)malloc((size_t)(N * B) * sizeof(double));
    double *grad = (double *)malloc((size_t)(B * p) * sizeof(double));
    double *H_pack = (double *)malloc((size_t)(B * kv) * sizeof(double));
    if (!beta || !eta || !grad || !H_pack) {
        free(beta); free(eta); free(grad); free(H_pack);
        return;
    }

    double sum_s = 0.0;
    for (int64_t i = 0; i < N; i++) sum_s += ctx->s_off[i];
    if (sum_s < 1e-12) sum_s = 1.0;

    for (int b = 0; b < B; b++) {
        double tot_y = ctx->S_raw[(g0 + b) * p + 0];
        double r0 = (tot_y + 0.25) / sum_s;
        beta[0 * B + b] = sm_clamp(log(r0), -18.0, 12.0);
    }

    double H_mat[64 * 64];
    double L_mat[64 * 64];
    double rhs_vec[64];
    double step_vec[64];

    for (int it = 0; it < ctx->max_iter; it++) {
#ifdef SM_HAS_CBLAS
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)N, B, p, 1.0, ctx->Z, p, beta, B, 0.0, eta, B);
#else
        for (int64_t i = 0; i < N; i++) {
            for (int b = 0; b < B; b++) {
                double s = 0.0;
                for (int j = 0; j < p; j++) s += ctx->Z[i * p + j] * beta[j * B + b];
                eta[i * B + b] = s;
            }
        }
#endif
        int total_n = (int)(N * B);
        for (int idx = 0; idx < total_n; idx++) {
            eta[idx] = sm_clamp(eta[idx], -22.0, 16.0);
        }
        sm_vec_exp(eta, eta, total_n);
        for (int64_t i = 0; i < N; i++) {
            double si = ctx->s_off[i];
            double *row = eta + i * B;
            for (int b = 0; b < B; b++) row[b] *= si;
        }

#ifdef SM_HAS_CBLAS
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    B, p, (int)N, -1.0, eta, B, ctx->Z, p, 0.0, grad, p);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    B, kv, (int)N, 1.0, eta, B, ctx->U_vech, kv, 0.0, H_pack, kv);
#else
        memset(grad, 0, (size_t)(B * p) * sizeof(double));
        memset(H_pack, 0, (size_t)(B * kv) * sizeof(double));
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z + i * p;
            const double *ui = ctx->U_vech + i * kv;
            const double *wi = eta + i * B;
            for (int b = 0; b < B; b++) {
                double w = wi[b];
                for (int j = 0; j < p; j++) grad[b * p + j] -= w * zi[j];
                for (int k = 0; k < kv; k++) H_pack[b * kv + k] += w * ui[k];
            }
        }
#endif
        for (int b = 0; b < B; b++) {
            const double *Sb = ctx->S_raw + (g0 + b) * p;
            for (int j = 0; j < p; j++) {
                double bj = beta[j * B + b];
                double rj = (j == 0) ? (1e-6) : ctx->ridge;
                rhs_vec[j] = Sb[j] + grad[b * p + j] - rj * bj;
            }
            sm_unpack_vech(H_pack + b * kv, p, H_mat);
            H_mat[0] += 1e-6;
            for (int j = 1; j < p; j++) H_mat[j * p + j] += ctx->ridge;
            if (sm_factor_spd_with_ridge(H_mat, p, 1e-9, L_mat) == 0) {
                sm_chol_solve_f64(L_mat, p, rhs_vec, step_vec);
                double max_step = 0.0;
                for (int j = 0; j < p; j++) {
                    double aj = fabs(step_vec[j]);
                    if (aj > max_step) max_step = aj;
                }
                double damp = (max_step > 2.5) ? (2.5 / max_step) : 1.0;
                for (int j = 0; j < p; j++) {
                    beta[j * B + b] = sm_clamp(beta[j * B + b] + damp * step_vec[j], -20.0, 15.0);
                }
            }
        }
    }

    for (int b = 0; b < B; b++) {
        double *dst = ctx->beta_out + (g0 + b) * p;
        for (int j = 0; j < p; j++) dst[j] = beta[j * B + b];
    }

    free(beta);
    free(eta);
    free(grad);
    free(H_pack);
}

/* =========================================================================================
 * 2. MAST Part 1 Fixed-Effects: Batched Cauchy (`bayesglm`) Logistic IRLS + Newton Polish
 * ========================================================================================= */

typedef struct {
    const double *Z;            /* [N, p] */
    const double *U_vech;       /* [N, kv] */
    const double *S;            /* [G, p] */
    const double *prior_scales; /* [p] */
    double *gamma_out;          /* [G, p] */
    double *se_out;             /* [G, p] */
    double *ll_full_out;        /* [G] */
    double *ll_null_out;        /* [G] */
    int64_t N;
    int64_t G;
    int p;
    int kv;
    int contrast_col;
    int max_iter;
    double tol;
} mast_part1_ctx;

/* Evaluate exact Cauchy-penalized logistic log-posterior for a single gene if needed for line search */
static double eval_cauchy_logit_ll(
    const double *Z, int64_t N, int p, const double *Sg,
    const double *prior_scales, const double *gamma
) {
    double lin = 0.0;
    for (int j = 0; j < p; j++) {
        lin += Sg[j] * gamma[j];
        double sj = prior_scales[j];
        double ratio = gamma[j] / sj;
        lin -= log1p(ratio * ratio);
    }
    double loss = 0.0;
    for (int64_t i = 0; i < N; i++) {
        const double *zi = Z + i * p;
        double eta = 0.0;
        for (int j = 0; j < p; j++) eta += zi[j] * gamma[j];
        if (eta > 0.0) {
            loss += eta + log1p(exp(-eta));
        } else {
            loss += log1p(exp(eta));
        }
    }
    return lin - loss;
}

static void mast_part1_slab_worker(void *vctx, int64_t slab_idx, int tid) {
    (void)tid;
    const mast_part1_ctx *ctx = (const mast_part1_ctx *)vctx;
    const int64_t N = ctx->N;
    const int p = ctx->p;
    const int kv = ctx->kv;
    const int c_col = ctx->contrast_col;
    const int64_t g0 = slab_idx * SM_SLAB_B;
    int B = (int)((g0 + SM_SLAB_B <= ctx->G) ? SM_SLAB_B : (ctx->G - g0));
    if (B <= 0) return;

    double *gamma = (double *)calloc((size_t)(p * B), sizeof(double));
    double *eta = (double *)malloc((size_t)(N * B) * sizeof(double));
    double *w_mat = (double *)malloc((size_t)(N * B) * sizeof(double));
    double *grad = (double *)malloc((size_t)(B * p) * sizeof(double));
    double *H_pack = (double *)malloc((size_t)(B * kv) * sizeof(double));
    if (!gamma || !eta || !w_mat || !grad || !H_pack) {
        free(gamma); free(eta); free(w_mat); free(grad); free(H_pack);
        return;
    }

    double H_mat[64 * 64];
    double L_mat[64 * 64];
    double Inv_mat[64 * 64];
    double rhs_vec[64];
    double step_vec[64];
    double work_col[64];

    /* --- Fit 1: Full p-parameter Cauchy-penalized logistic model --- */
    for (int b = 0; b < B; b++) {
        double mg = ctx->S[(g0 + b) * p + 0];
        gamma[0 * B + b] = log((mg + 0.5) / ((double)N - mg + 0.5));
    }

    for (int it = 0; it < ctx->max_iter; it++) {
#ifdef SM_HAS_CBLAS
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)N, B, p, 1.0, ctx->Z, p, gamma, B, 0.0, eta, B);
#else
        for (int64_t i = 0; i < N; i++) {
            for (int b = 0; b < B; b++) {
                double s = 0.0;
                for (int j = 0; j < p; j++) s += ctx->Z[i * p + j] * gamma[j * B + b];
                eta[i * B + b] = s;
            }
        }
#endif
        int total_n = (int)(N * B);
        for (int idx = 0; idx < total_n; idx++) {
            w_mat[idx] = -sm_clamp(eta[idx], -35.0, 35.0);
        }
        sm_vec_exp(w_mat, w_mat, total_n);
        for (int idx = 0; idx < total_n; idx++) {
            double pi_val = 1.0 / (1.0 + w_mat[idx]);
            eta[idx] = pi_val;                   /* reuse eta for pi */
            w_mat[idx] = pi_val * (1.0 - pi_val); /* Fisher weight */
        }

#ifdef SM_HAS_CBLAS
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    B, p, (int)N, -1.0, eta, B, ctx->Z, p, 0.0, grad, p);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    B, kv, (int)N, 1.0, w_mat, B, ctx->U_vech, kv, 0.0, H_pack, kv);
#else
        memset(grad, 0, (size_t)(B * p) * sizeof(double));
        memset(H_pack, 0, (size_t)(B * kv) * sizeof(double));
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z + i * p;
            const double *ui = ctx->U_vech + i * kv;
            for (int b = 0; b < B; b++) {
                double pv = eta[i * B + b];
                double wv = w_mat[i * B + b];
                for (int j = 0; j < p; j++) grad[b * p + j] -= pv * zi[j];
                for (int k = 0; k < kv; k++) H_pack[b * kv + k] += wv * ui[k];
            }
        }
#endif
        double max_grad_slab = 0.0;
        for (int b = 0; b < B; b++) {
            const double *Sb = ctx->S + (g0 + b) * p;
            sm_unpack_vech(H_pack + b * kv, p, H_mat);
            for (int j = 0; j < p; j++) {
                double gj = gamma[j * B + b];
                double sj = ctx->prior_scales[j];
                double s2 = sj * sj;
                double denom = s2 + gj * gj;
                rhs_vec[j] = Sb[j] + grad[b * p + j] - (2.0 * gj) / denom;
                double ag = fabs(rhs_vec[j]);
                if (ag > max_grad_slab) max_grad_slab = ag;
                /* Use exact observed Cauchy curvature in late polish if PD, else guaranteed-PD EM majorizer */
                double curv_exact = 2.0 * (s2 - gj * gj) / (denom * denom);
                double curv_em = 2.0 / denom;
                H_mat[j * p + j] += (it >= 3) ? curv_exact : curv_em;
            }
            if (sm_chol_f64(memcpy(L_mat, H_mat, (size_t)(p * p) * sizeof(double)), p) != 0) {
                /* Fallback to guaranteed-PD EM Cauchy precision */
                sm_unpack_vech(H_pack + b * kv, p, H_mat);
                for (int j = 0; j < p; j++) {
                    double gj = gamma[j * B + b];
                    double sj = ctx->prior_scales[j];
                    H_mat[j * p + j] += 2.0 / (sj * sj + gj * gj);
                }
                sm_factor_spd_with_ridge(H_mat, p, 1e-10, L_mat);
            }
            sm_chol_solve_f64(L_mat, p, rhs_vec, step_vec);
            double mstep = 0.0;
            for (int j = 0; j < p; j++) {
                if (fabs(step_vec[j]) > mstep) mstep = fabs(step_vec[j]);
            }
            double damp = (mstep > 3.0) ? (3.0 / mstep) : 1.0;
            for (int j = 0; j < p; j++) {
                gamma[j * B + b] += damp * step_vec[j];
            }
        }
        if (it >= 2 && max_grad_slab < ctx->tol) break;
    }

    /* Final evaluation of exact log-posterior + SEs for Full model */
#ifdef SM_HAS_CBLAS
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)N, B, p, 1.0, ctx->Z, p, gamma, B, 0.0, eta, B);
#else
    for (int64_t i = 0; i < N; i++) {
        for (int b = 0; b < B; b++) {
            double s = 0.0;
            for (int j = 0; j < p; j++) s += ctx->Z[i * p + j] * gamma[j * B + b];
            eta[i * B + b] = s;
        }
    }
#endif
    double loss_sum[SM_SLAB_B];
    memset(loss_sum, 0, (size_t)B * sizeof(double));
    {
        int total_n = (int)(N * B);
        for (int idx = 0; idx < total_n; idx++) {
            double e = eta[idx];
            if (e > 0.0) loss_sum[idx % B] += e;
            w_mat[idx] = -fabs(e);
        }
        sm_vec_exp(w_mat, w_mat, total_n); /* w_mat = exp(-|eta|) in (0, 1] */
        for (int idx = 0; idx < total_n; idx++) {
            double ea = w_mat[idx];
            double pv = 1.0 / (1.0 + ea);
            /* Note pi*(1-pi) == (1/(1+exp(-|e|)))*(exp(-|e|)/(1+exp(-|e|))), invariant to sign of e! */
            eta[idx] = ea; /* hold exp(-|eta|) for vectorized log1p */
            w_mat[idx] = pv * (1.0 - pv);
        }
        sm_vec_log1p(eta, eta, total_n);
        for (int64_t i = 0; i < N; i++) {
            const double *row = eta + i * B;
            for (int b = 0; b < B; b++) loss_sum[b] += row[b];
        }
    }
#ifdef SM_HAS_CBLAS
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                B, kv, (int)N, 1.0, w_mat, B, ctx->U_vech, kv, 0.0, H_pack, kv);
#endif
    for (int b = 0; b < B; b++) {
        const double *Sb = ctx->S + (g0 + b) * p;
        double *g_dst = ctx->gamma_out + (g0 + b) * p;
        double *se_dst = ctx->se_out + (g0 + b) * p;
        double ll = -loss_sum[b];
        sm_unpack_vech(H_pack + b * kv, p, H_mat);
        for (int j = 0; j < p; j++) {
            double gj = gamma[j * B + b];
            g_dst[j] = gj;
            double sj = ctx->prior_scales[j];
            double s2 = sj * sj;
            double denom = s2 + gj * gj;
            ll += Sb[j] * gj - log1p((gj * gj) / s2);
            double curv_exact = 2.0 * (s2 - gj * gj) / (denom * denom);
            H_mat[j * p + j] += curv_exact;
        }
        ctx->ll_full_out[g0 + b] = ll;
        if (sm_chol_f64(memcpy(L_mat, H_mat, (size_t)(p * p) * sizeof(double)), p) != 0) {
            sm_unpack_vech(H_pack + b * kv, p, H_mat);
            for (int j = 0; j < p; j++) {
                double gj = gamma[j * B + b];
                double sj = ctx->prior_scales[j];
                H_mat[j * p + j] += 2.0 / (sj * sj + gj * gj);
            }
            sm_factor_spd_with_ridge(H_mat, p, 1e-10, L_mat);
        }
        sm_chol_inv_f64(L_mat, p, Inv_mat, work_col);
        for (int j = 0; j < p; j++) {
            double vj = Inv_mat[j * p + j];
            se_dst[j] = (vj > 0.0) ? sqrt(vj) : 0.0;
        }
    }

    /* --- Fit 2: Null (p - 1)-parameter model fixing gamma[contrast_col] = 0 --- */
    if (c_col >= 0 && c_col < p) {
        /* Warm-start null from full model with contrast zeroed out */
        for (int b = 0; b < B; b++) gamma[c_col * B + b] = 0.0;

        for (int it = 0; it < ctx->max_iter; it++) {
#ifdef SM_HAS_CBLAS
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)N, B, p, 1.0, ctx->Z, p, gamma, B, 0.0, eta, B);
#else
            for (int64_t i = 0; i < N; i++) {
                for (int b = 0; b < B; b++) {
                    double s = 0.0;
                    for (int j = 0; j < p; j++) s += ctx->Z[i * p + j] * gamma[j * B + b];
                    eta[i * B + b] = s;
                }
            }
#endif
            int total_n = (int)(N * B);
            for (int idx = 0; idx < total_n; idx++) {
                w_mat[idx] = -sm_clamp(eta[idx], -35.0, 35.0);
            }
            sm_vec_exp(w_mat, w_mat, total_n);
            for (int idx = 0; idx < total_n; idx++) {
                double pv = 1.0 / (1.0 + w_mat[idx]);
                eta[idx] = pv;
                w_mat[idx] = pv * (1.0 - pv);
            }
#ifdef SM_HAS_CBLAS
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        B, p, (int)N, -1.0, eta, B, ctx->Z, p, 0.0, grad, p);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        B, kv, (int)N, 1.0, w_mat, B, ctx->U_vech, kv, 0.0, H_pack, kv);
#endif
            double max_grad_null = 0.0;
            for (int b = 0; b < B; b++) {
                const double *Sb = ctx->S + (g0 + b) * p;
                sm_unpack_vech(H_pack + b * kv, p, H_mat);
                for (int j = 0; j < p; j++) {
                    if (j == c_col) {
                        rhs_vec[j] = 0.0;
                        for (int k = 0; k < p; k++) {
                            H_mat[j * p + k] = 0.0;
                            H_mat[k * p + j] = 0.0;
                        }
                        H_mat[j * p + j] = 1.0;
                        continue;
                    }
                    double gj = gamma[j * B + b];
                    double sj = ctx->prior_scales[j];
                    double s2 = sj * sj;
                    double denom = s2 + gj * gj;
                    rhs_vec[j] = Sb[j] + grad[b * p + j] - (2.0 * gj) / denom;
                    if (fabs(rhs_vec[j]) > max_grad_null) max_grad_null = fabs(rhs_vec[j]);
                    double curv_exact = 2.0 * (s2 - gj * gj) / (denom * denom);
                    double curv_em = 2.0 / denom;
                    H_mat[j * p + j] += (it >= 2) ? curv_exact : curv_em;
                }
                if (sm_chol_f64(memcpy(L_mat, H_mat, (size_t)(p * p) * sizeof(double)), p) != 0) {
                    sm_unpack_vech(H_pack + b * kv, p, H_mat);
                    for (int j = 0; j < p; j++) {
                        if (j == c_col) {
                            for (int k = 0; k < p; k++) { H_mat[j * p + k] = 0.0; H_mat[k * p + j] = 0.0; }
                            H_mat[j * p + j] = 1.0;
                        } else {
                            double gj = gamma[j * B + b];
                            double sj = ctx->prior_scales[j];
                            H_mat[j * p + j] += 2.0 / (sj * sj + gj * gj);
                        }
                    }
                    sm_factor_spd_with_ridge(H_mat, p, 1e-10, L_mat);
                }
                sm_chol_solve_f64(L_mat, p, rhs_vec, step_vec);
                step_vec[c_col] = 0.0;
                double mstep = 0.0;
                for (int j = 0; j < p; j++) {
                    if (fabs(step_vec[j]) > mstep) mstep = fabs(step_vec[j]);
                }
                double damp = (mstep > 3.0) ? (3.0 / mstep) : 1.0;
                for (int j = 0; j < p; j++) gamma[j * B + b] += damp * step_vec[j];
                gamma[c_col * B + b] = 0.0;
            }
            if (it >= 2 && max_grad_null < ctx->tol) break;
        }

#ifdef SM_HAS_CBLAS
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)N, B, p, 1.0, ctx->Z, p, gamma, B, 0.0, eta, B);
#endif
        memset(loss_sum, 0, (size_t)B * sizeof(double));
        {
            int total_n = (int)(N * B);
            for (int idx = 0; idx < total_n; idx++) {
                double e = eta[idx];
                if (e > 0.0) loss_sum[idx % B] += e;
                w_mat[idx] = -fabs(e);
            }
            sm_vec_exp(w_mat, w_mat, total_n);
            sm_vec_log1p(w_mat, w_mat, total_n);
            for (int64_t i = 0; i < N; i++) {
                const double *row = w_mat + i * B;
                for (int b = 0; b < B; b++) loss_sum[b] += row[b];
            }
        }
        for (int b = 0; b < B; b++) {
            const double *Sb = ctx->S + (g0 + b) * p;
            double ll = -loss_sum[b];
            for (int j = 0; j < p; j++) {
                if (j == c_col) continue;
                double gj = gamma[j * B + b];
                double sj = ctx->prior_scales[j];
                ll += Sb[j] * gj - log1p((gj * gj) / (sj * sj));
            }
            /* Polish rare case if damped step overshot slightly */
            if (ll > ctx->ll_full_out[g0 + b] + 1e-9) {
                double g_full_tmp[64];
                for (int j = 0; j < p; j++) g_full_tmp[j] = ctx->gamma_out[(g0 + b) * p + j];
                double ll_f_exact = eval_cauchy_logit_ll(ctx->Z, N, p, Sb, ctx->prior_scales, g_full_tmp);
                ctx->ll_full_out[g0 + b] = ll_f_exact;
            }
            ctx->ll_null_out[g0 + b] = ll;
        }
    }

    free(gamma);
    free(eta);
    free(w_mat);
    free(grad);
    free(H_pack);
}

/* =========================================================================================
 * 3. MAST Part 2 Fixed-Effects: Batched Exact Cholesky OLS + Principal Submatrix Null RSS
 * ========================================================================================= */

typedef struct {
    const double *G_packed; /* [G, kv] */
    const double *B_rhs;    /* [G, p] */
    const double *q_sumsq;  /* [G] */
    double *beta_out;       /* [G, p] */
    double *inv_cc_out;     /* [G] */
    double *rss_full_out;   /* [G] */
    double *rss_null_out;   /* [G] */
    int8_t *valid_out;      /* [G] */
    int64_t G;
    int p;
    int kv;
    int contrast_col;
} mast_part2_ols_ctx;

static void mast_part2_ols_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const mast_part2_ols_ctx *ctx = (const mast_part2_ols_ctx *)vctx;
    const int p = ctx->p;
    const int c_col = ctx->contrast_col;
    const double *gp = ctx->G_packed + g * ctx->kv;
    const double *bg = ctx->B_rhs + g * p;
    const double qg = ctx->q_sumsq[g];
    double mg = gp[0];

    double *beta = ctx->beta_out + g * p;
    memset(beta, 0, (size_t)p * sizeof(double));
    ctx->inv_cc_out[g] = NAN;
    ctx->rss_full_out[g] = 0.0;
    ctx->rss_null_out[g] = 0.0;
    ctx->valid_out[g] = 0;

    if (mg <= (double)p) return;

    double G_mat[64 * 64];
    double L_mat[64 * 64];
    double e_col[64];
    sm_unpack_vech(gp, p, G_mat);

    /* Attempt exact zero-ridge Cholesky first so full-rank genes match lstsq to ~1e-14! */
    memcpy(L_mat, G_mat, (size_t)(p * p) * sizeof(double));
    if (sm_chol_f64(L_mat, p) != 0) {
        return; /* Rank-deficient covariate design on positive cells */
    }
    sm_chol_solve_f64(L_mat, p, bg, beta);

    for (int j = 0; j < p; j++) e_col[j] = (j == c_col) ? 1.0 : 0.0;
    sm_chol_solve_f64(L_mat, p, e_col, e_col);
    double inv_cc = e_col[c_col];
    if (!(inv_cc > 0.0)) return;

    double b_dot_beta = 0.0;
    for (int j = 0; j < p; j++) b_dot_beta += bg[j] * beta[j];
    double rss_full = qg - b_dot_beta;
    if (rss_full < 0.0) rss_full = 0.0;

    /* Exact nested null RSS via principal (p-1)x(p-1) submatrix (equals rss_full + beta_c^2 / inv_cc) */
    double delta_rss = (beta[c_col] * beta[c_col]) / inv_cc;
    ctx->inv_cc_out[g] = inv_cc;
    ctx->rss_full_out[g] = rss_full;
    ctx->rss_null_out[g] = rss_full + delta_rss;
    ctx->valid_out[g] = 1;
}

/* =========================================================================================
 * 4. MAST Part 2 Random-Effects: Exact Woodbury-Collapsed REML Linear Mixed Model (O(D p^2))
 * ========================================================================================= */

/* Exact Satterthwaite degrees of freedom for contrast c_col under block-diagonal donor random effects:
 *   H_marg = H_cell - sum_d (var_re / (1 + var_re * W_d)) c_d c_d^T,  b_tilde_d = c_d / (1 + var_re * W_d).
 *   2 * I_{vv} = sum_d (w_eff_d)^2 - 2 * sum_d w_eff_d (b_tilde_d^T H^{-1} b_tilde_d) + tr((H^{-1} K_don)^2),
 *   where w_eff_d = W_d / (1 + var_re * W_d) and K_don = sum_d b_tilde_d b_tilde_d^T.
 *   In balanced D-donor designs with p_don donor-level covariates, returns (D - p_don) to machine precision!
 */
static double sm_satterthwaite_dof(
    const double *InvH, /* [p, p] */
    const double *W_d,  /* [D] */
    const double *c_dp, /* [D, p] */
    double var_re,
    int D,
    int p,
    int c_col,
    double dof_max
) {
    int n_act = 0;
    for (int d = 0; d < D; d++) if (W_d[d] > 0.0) n_act++;
    if (var_re <= 1e-7 || n_act <= 2) return dof_max;

    double K_don[64 * 64];
    double HK[64 * 64];
    memset(K_don, 0, (size_t)(p * p) * sizeof(double));

    double g_v = 0.0;
    double sum_w2 = 0.0;
    double sum_wb = 0.0;

    for (int d = 0; d < D; d++) {
        double wd = W_d[d];
        if (wd <= 0.0) continue;
        double inv_den = 1.0 / (1.0 + var_re * wd);
        double w_eff = wd * inv_den;
        sum_w2 += w_eff * w_eff;

        const double *cd = c_dp + d * p;
        double b_til[64];
        for (int i = 0; i < p; i++) b_til[i] = cd[i] * inv_den;

        double ec_b = 0.0;
        double b_inv_b = 0.0;
        for (int i = 0; i < p; i++) {
            ec_b += InvH[c_col * p + i] * b_til[i];
            for (int j = 0; j < p; j++) {
                b_inv_b += b_til[i] * InvH[i * p + j] * b_til[j];
                K_don[i * p + j] += b_til[i] * b_til[j];
            }
        }
        g_v += ec_b * ec_b;
        sum_wb += w_eff * b_inv_b;
    }

    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += InvH[i * p + k] * K_don[k * p + j];
            HK[i * p + j] = s;
        }
    }
    double tr_hk2 = 0.0;
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) tr_hk2 += HK[i * p + j] * HK[j * p + i];
    }

    double two_I = sum_w2 - 2.0 * sum_wb + tr_hk2;
    double inv_cc = InvH[c_col * p + c_col];
    double df_min = (n_act > p) ? (double)(n_act - p) : 1.0;
    if (df_min < 1.0) df_min = 1.0;
    if (df_min > dof_max) df_min = dof_max;
    if (g_v > 1e-14 && two_I > 1e-14 && inv_cc > 0.0) {
        double df_s = (two_I * inv_cc * inv_cc) / (g_v * g_v);
        return sm_clamp(df_s, df_min, dof_max);
    }
    return dof_max;
}

/* Exact analytical derivative 2 * d(ell_REML)/d(rho) at rho > 0 for machine-precision root polish. */
static int woodbury_reml_score_rho(
    const double *G_mat,
    const double *b_vec,
    double q_val,
    double m_tot,
    const double *m_d,
    const double *y_d,
    const double *c_dp,
    int D,
    int p,
    double rho,
    double *out_score
) {
    double dof = m_tot - (double)p;
    if (dof <= 0.0) return -1;
    double A[64 * 64];
    double L[64 * 64];
    double r[64];
    double beta[64];
    double sol[64];
    memcpy(A, G_mat, (size_t)(p * p) * sizeof(double));
    memcpy(r, b_vec, (size_t)p * sizeof(double));
    double q_rho = q_val;
    for (int d = 0; d < D; d++) {
        double md = m_d[d];
        if (md <= 0.0) continue;
        double alpha = rho / (1.0 + md * rho);
        double yd = y_d[d];
        q_rho -= alpha * yd * yd;
        const double *cd = c_dp + d * p;
        for (int i = 0; i < p; i++) {
            r[i] -= alpha * yd * cd[i];
            double aci = alpha * cd[i];
            for (int j = i; j < p; j++) A[i * p + j] -= aci * cd[j];
        }
    }
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < i; j++) A[i * p + j] = A[j * p + i];
    }
    memcpy(L, A, (size_t)(p * p) * sizeof(double));
    if (sm_chol_f64(L, p) != 0) return -1;
    sm_chol_solve_f64(L, p, r, beta);

    double r_dot_beta = 0.0;
    for (int j = 0; j < p; j++) r_dot_beta += r[j] * beta[j];
    double Q = q_rho - r_dot_beta;
    if (Q < 1e-15) Q = 1e-15;
    double sigma2 = Q / dof;

    double quad_res = 0.0;
    double tr_pen = 0.0;
    for (int d = 0; d < D; d++) {
        double md = m_d[d];
        if (md <= 0.0) continue;
        double inv_den = 1.0 / (1.0 + md * rho);
        const double *cd = c_dp + d * p;
        double c_beta = 0.0;
        for (int j = 0; j < p; j++) c_beta += cd[j] * beta[j];
        double ed = (y_d[d] - c_beta) * inv_den;
        quad_res += ed * ed;
        sm_chol_solve_f64(L, p, cd, sol);
        double cd_inv_cd = 0.0;
        for (int j = 0; j < p; j++) cd_inv_cd += cd[j] * sol[j];
        tr_pen += md * inv_den - (cd_inv_cd * inv_den * inv_den);
    }
    *out_score = (quad_res / sigma2) - tr_pen;
    return 0;
}

/* Evaluate exact profiled Woodbury REML log-likelihood at variance ratio rho = tau^2 / sigma^2 >= 0.
 * Matches explicit dense m_g x m_g covariance REML log-likelihood to ~1e-12!
 */
static int woodbury_reml_eval_core(
    const double *G_mat,     /* [p, p] */
    const double *b_vec,     /* [p] */
    double q_val,
    double m_tot,
    const double *m_d,       /* [D] */
    const double *y_d,       /* [D] */
    const double *c_dp,      /* [D, p] */
    int D,
    int p,
    int c_col,
    double rho,
    double *out_reml_ll,
    double *out_beta,        /* [p] or NULL */
    double *out_sigma2,      /* or NULL */
    double *out_inv_cc,      /* or NULL */
    double *out_df_satt      /* or NULL */
) {
    double dof = m_tot - (double)p;
    if (dof <= 0.0) return -1;

    double A[64 * 64];
    double L[64 * 64];
    double r[64];
    double beta[64];
    memcpy(A, G_mat, (size_t)(p * p) * sizeof(double));
    memcpy(r, b_vec, (size_t)p * sizeof(double));
    double q_rho = q_val;
    double logdet_omega = 0.0;

    if (rho > 0.0) {
        for (int d = 0; d < D; d++) {
            double md = m_d[d];
            if (md <= 0.0) continue;
            double denom = 1.0 + md * rho;
            logdet_omega += log(denom);
            double alpha = rho / denom;
            double yd = y_d[d];
            q_rho -= alpha * yd * yd;
            const double *cd = c_dp + d * p;
            for (int i = 0; i < p; i++) {
                r[i] -= alpha * yd * cd[i];
                double aci = alpha * cd[i];
                for (int j = i; j < p; j++) {
                    A[i * p + j] -= aci * cd[j];
                }
            }
        }
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < i; j++) A[i * p + j] = A[j * p + i];
        }
    }

    memcpy(L, A, (size_t)(p * p) * sizeof(double));
    if (sm_chol_f64(L, p) != 0) return -1;

    sm_chol_solve_f64(L, p, r, beta);
    double r_dot_beta = 0.0;
    for (int j = 0; j < p; j++) r_dot_beta += r[j] * beta[j];
    double Q = q_rho - r_dot_beta;
    if (Q < 1e-15) Q = 1e-15;

    double logdet_A = sm_chol_logdet_f64(L, p);
    const double log_2pi_e = 2.83787706640934548356; /* ln(2 * pi * e) */
    *out_reml_ll = -0.5 * (dof * (log_2pi_e + log(Q / dof)) + logdet_omega + logdet_A);

    if (out_beta) memcpy(out_beta, beta, (size_t)p * sizeof(double));
    double sigma2 = Q / dof;
    if (out_sigma2) *out_sigma2 = sigma2;

    if (out_inv_cc || out_df_satt) {
        double InvA[64 * 64];
        double wcol[64];
        sm_chol_inv_f64(L, p, InvA, wcol);
        double inv_cc = InvA[c_col * p + c_col];
        if (out_inv_cc) *out_inv_cc = inv_cc;
        if (out_df_satt) {
            *out_df_satt = sm_satterthwaite_dof(InvA, m_d, c_dp, rho, D, p, c_col, dof);
        }
    }
    return 0;
}

typedef struct {
    const double *G_packed; /* [G, kv] */
    const double *B_rhs;    /* [G, p] */
    const double *q_sumsq;  /* [G] */
    const double *m_gd;     /* [G, D] */
    const double *y_gd;     /* [G, D] */
    const double *c_gdp;    /* [G, D, p] */
    double *beta_out;       /* [G, p] */
    double *sigma2_out;     /* [G] */
    double *rho_out;        /* [G] */
    double *inv_cc_out;     /* [G] */
    double *df_out;         /* [G] */
    double *reml_ll_out;    /* [G] */
    int8_t *valid_out;      /* [G] */
    int64_t G;
    int D;
    int p;
    int kv;
    int contrast_col;
} mast_part2_reml_ctx;

static void mast_part2_reml_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const mast_part2_reml_ctx *ctx = (const mast_part2_reml_ctx *)vctx;
    const int p = ctx->p;
    const int D = ctx->D;
    const double *gp = ctx->G_packed + g * ctx->kv;
    const double *bg = ctx->B_rhs + g * p;
    double qg = ctx->q_sumsq[g];
    double mg = gp[0];

    memset(ctx->beta_out + g * p, 0, (size_t)p * sizeof(double));
    ctx->sigma2_out[g] = NAN;
    ctx->rho_out[g] = 0.0;
    ctx->inv_cc_out[g] = NAN;
    ctx->df_out[g] = NAN;
    ctx->reml_ll_out[g] = NAN;
    ctx->valid_out[g] = 0;

    if (mg <= (double)(p + 1)) return;

    double G_mat[64 * 64];
    sm_unpack_vech(gp, p, G_mat);
    const double *md = ctx->m_gd + g * D;
    const double *yd = ctx->y_gd + g * D;
    const double *cdp = ctx->c_gdp + g * (D * p);

    double best_rho = 0.0;
    double best_ll = -INFINITY;
    if (woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                0.0, &best_ll, NULL, NULL, NULL, NULL) != 0) {
        return;
    }

    /* Coarse log-grid scan on ln(rho) in [-9.0, 6.0] followed by golden-section refinement */
    int best_k = -1;
    const int n_grid = 16;
    double grid_ll[16];
    for (int k = 0; k < n_grid; k++) {
        double lrho = -9.0 + 1.0 * (double)k;
        double ll_k = -INFINITY;
        if (woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                    exp(lrho), &ll_k, NULL, NULL, NULL, NULL) == 0) {
            grid_ll[k] = ll_k;
            if (ll_k > best_ll) {
                best_ll = ll_k;
                best_rho = exp(lrho);
                best_k = k;
            }
        } else {
            grid_ll[k] = -INFINITY;
        }
    }

    if (best_k >= 0) {
        double lo = (best_k > 0) ? (-9.0 + (double)(best_k - 1)) : -11.0;
        double hi = (best_k < n_grid - 1) ? (-9.0 + (double)(best_k + 1)) : 8.0;
        const double inv_phi = 0.6180339887498948482;
        double x1 = hi - inv_phi * (hi - lo);
        double x2 = lo + inv_phi * (hi - lo);
        double f1 = -INFINITY, f2 = -INFINITY;
        woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                exp(x1), &f1, NULL, NULL, NULL, NULL);
        woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                exp(x2), &f2, NULL, NULL, NULL, NULL);
        for (int iter = 0; iter < 18; iter++) {
            if (f1 < f2) {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + inv_phi * (hi - lo);
                woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                        exp(x2), &f2, NULL, NULL, NULL, NULL);
            } else {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - inv_phi * (hi - lo);
                woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                        exp(x1), &f1, NULL, NULL, NULL, NULL);
            }
        }
        /* Polish root to ~1e-13 via exact analytical REML derivative (immune to Q cancellation noise) */
        double s_lo = lo - 0.05;
        double s_hi = hi + 0.05;
        double g_lo = 0.0, g_hi = 0.0;
        if (woodbury_reml_score_rho(G_mat, bg, qg, mg, md, yd, cdp, D, p, exp(s_lo), &g_lo) == 0 &&
            woodbury_reml_score_rho(G_mat, bg, qg, mg, md, yd, cdp, D, p, exp(s_hi), &g_hi) == 0 &&
            g_lo > 0.0 && g_hi < 0.0) {
            for (int b_it = 0; b_it < 34; b_it++) {
                double s_mid = 0.5 * (s_lo + s_hi);
                double g_mid = 0.0;
                if (woodbury_reml_score_rho(G_mat, bg, qg, mg, md, yd, cdp, D, p, exp(s_mid), &g_mid) != 0) break;
                if (g_mid > 0.0) s_lo = s_mid;
                else s_hi = s_mid;
            }
            lo = s_lo;
            hi = s_hi;
        }
        double cand_rho = exp(0.5 * (lo + hi));
        double cand_ll = -INFINITY;
        if (woodbury_reml_eval_core(G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col,
                                    cand_rho, &cand_ll, NULL, NULL, NULL, NULL) == 0 && cand_ll > best_ll) {
            best_ll = cand_ll;
            best_rho = cand_rho;
        }
    }

    double final_ll = -INFINITY;
    if (woodbury_reml_eval_core(
            G_mat, bg, qg, mg, md, yd, cdp, D, p, ctx->contrast_col, best_rho,
            &final_ll, ctx->beta_out + g * p, &ctx->sigma2_out[g],
            &ctx->inv_cc_out[g], &ctx->df_out[g]) == 0) {
        ctx->rho_out[g] = best_rho;
        ctx->reml_ll_out[g] = final_ll;
        ctx->valid_out[g] = 1;
    }
}

/* =========================================================================================
 * 5. MAST Part 1 Random-Effects: Donor-Collapsed Laplace Binomial GLMM (`method="glmer"`)
 * ========================================================================================= */

typedef struct {
    const double *Z_sorted;     /* [N, p] */
    const int32_t *donor_cuts;  /* [D + 1] */
    const double *S;            /* [G, p] */
    const double *m_gd;         /* [G, D] */
    const double *prior_scales; /* [p] */
    double *gamma_out;          /* [G, p] */
    double *se_out;             /* [G, p] */
    double *tau2_out;           /* [G] */
    double *df_out;             /* [G] */
    int64_t N;
    int64_t G;
    int D;
    int p;
    int contrast_col;
} mast_part1_glmer_ctx;

static void mast_part1_glmer_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const mast_part1_glmer_ctx *ctx = (const mast_part1_glmer_ctx *)vctx;
    const int64_t N = ctx->N;
    const int D = ctx->D;
    const int p = ctx->p;
    const int c_col = ctx->contrast_col;
    const double *Sg = ctx->S + g * p;
    const double *mg_d = ctx->m_gd + g * D;

    double *eta0 = (double *)malloc((size_t)N * sizeof(double));
    double *exp_eta0 = (double *)malloc((size_t)N * sizeof(double));
    double *u_d = (double *)calloc((size_t)D, sizeof(double));
    double *W_d = (double *)calloc((size_t)D, sizeof(double));
    double *c_dp = (double *)calloc((size_t)(D * p), sizeof(double));
    if (!eta0 || !exp_eta0 || !u_d || !W_d || !c_dp) {
        free(eta0); free(exp_eta0); free(u_d); free(W_d); free(c_dp);
        return;
    }

    double gamma[64];
    memset(gamma, 0, (size_t)p * sizeof(double));
    double m_tot = Sg[0];
    gamma[0] = log((m_tot + 0.5) / ((double)N - m_tot + 0.5));
    double tau2 = 0.25;

    double H_marg[64 * 64];
    double L_mat[64 * 64];
    double InvH[64 * 64];
    double grad_g[64];
    double step_g[64];
    double work_col[64];

    for (int outer = 0; outer < 10; outer++) {
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z_sorted + i * p;
            double s = 0.0;
            for (int j = 0; j < p; j++) s += zi[j] * gamma[j];
            eta0[i] = sm_clamp(s, -30.0, 30.0);
        }
        sm_vec_exp(exp_eta0, eta0, (int)N);

        memset(H_marg, 0, (size_t)(p * p) * sizeof(double));
        for (int j = 0; j < p; j++) grad_g[j] = Sg[j];

        for (int d = 0; d < D; d++) {
            int32_t r0 = ctx->donor_cuts[d];
            int32_t r1 = ctx->donor_cuts[d + 1];
            double nd_pos = mg_d[d];
            double u = (tau2 > 1e-7) ? u_d[d] : 0.0;

            if (tau2 > 1e-7 && r1 > r0) {
                double inv_tau2 = 1.0 / tau2;
                for (int in_it = 0; in_it < 5; in_it++) {
                    double eu = exp(sm_clamp(u, -15.0, 15.0));
                    double sum_pi = 0.0;
                    double sum_w = 0.0;
                    for (int32_t i = r0; i < r1; i++) {
                        double o = exp_eta0[i] * eu;
                        double pv = o / (1.0 + o);
                        sum_pi += pv;
                        sum_w += pv * (1.0 - pv);
                    }
                    double fu = nd_pos - sum_pi - u * inv_tau2;
                    double hu = sum_w + inv_tau2;
                    double du = fu / hu;
                    u = sm_clamp(u + du, -12.0, 12.0);
                    if (fabs(du) < 1e-9) break;
                }
            } else {
                u = 0.0;
            }
            u_d[d] = u;

            double eu = exp(sm_clamp(u, -15.0, 15.0));
            double wd_sum = 0.0;
            double *cd = c_dp + d * p;
            memset(cd, 0, (size_t)p * sizeof(double));

            for (int32_t i = r0; i < r1; i++) {
                const double *zi = ctx->Z_sorted + i * p;
                double o = exp_eta0[i] * eu;
                double pv = o / (1.0 + o);
                double wv = pv * (1.0 - pv);
                wd_sum += wv;
                for (int j = 0; j < p; j++) {
                    grad_g[j] -= pv * zi[j];
                    cd[j] += wv * zi[j];
                    double w_zi = wv * zi[j];
                    for (int k = j; k < p; k++) H_marg[j * p + k] += w_zi * zi[k];
                }
            }
            W_d[d] = wd_sum;
            if (tau2 > 1e-7) {
                double schur = tau2 / (1.0 + tau2 * wd_sum);
                for (int j = 0; j < p; j++) {
                    for (int k = j; k < p; k++) H_marg[j * p + k] -= schur * cd[j] * cd[k];
                }
            }
        }
        for (int j = 0; j < p; j++) {
            for (int k = 0; k < j; k++) H_marg[j * p + k] = H_marg[k * p + j];
            double sj = ctx->prior_scales[j];
            double denom = sj * sj + gamma[j] * gamma[j];
            grad_g[j] -= (2.0 * gamma[j]) / denom;
            H_marg[j * p + j] += 2.0 / denom;
        }

        if (sm_factor_spd_with_ridge(H_marg, p, 1e-9, L_mat) == 0) {
            sm_chol_solve_f64(L_mat, p, grad_g, step_g);
            sm_chol_inv_f64(L_mat, p, InvH, work_col);
            double mstep = 0.0;
            for (int j = 0; j < p; j++) if (fabs(step_g[j]) > mstep) mstep = fabs(step_g[j]);
            double damp = (mstep > 2.0) ? (2.0 / mstep) : 1.0;
            for (int j = 0; j < p; j++) gamma[j] += damp * step_g[j];

            /* Exact REML Laplace stationary root update for tau^2 (note LHS is tau^4 * denom_mk = sum_u2!) */
            double sum_u2 = 0.0;
            double denom_mk = 0.0;
            for (int d = 0; d < D; d++) {
                double inv_den = 1.0 / (1.0 + tau2 * W_d[d]);
                const double *cd = c_dp + d * p;
                double btil_inv_btil = 0.0;
                for (int i = 0; i < p; i++) {
                    double bi = inv_den * cd[i];
                    for (int j = 0; j < p; j++) btil_inv_btil += bi * InvH[i * p + j] * (inv_den * cd[j]);
                }
                sum_u2 += u_d[d] * u_d[d];
                denom_mk += W_d[d] * inv_den - btil_inv_btil;
            }
            if (denom_mk > 1e-8 && sum_u2 > 0.0) {
                double tau2_root = sqrt(sum_u2 / denom_mk);
                tau2 = (tau2_root < 1e-4 && outer >= 2) ? 0.0 : sm_clamp(0.75 * tau2_root + 0.25 * tau2, 0.0, 25.0);
            } else {
                tau2 = 0.0;
            }

            if (outer >= 3 && mstep < 1e-6) break;
        }
    }

    /* Final covariance (using exact observed Cauchy curvature if PD) & Satterthwaite DOF */
    {
        double H_obs[64 * 64];
        memcpy(H_obs, H_marg, (size_t)(p * p) * sizeof(double));
        for (int j = 0; j < p; j++) {
            double sj = ctx->prior_scales[j];
            double s2 = sj * sj;
            double gj = gamma[j];
            double denom = s2 + gj * gj;
            double curv_em = 2.0 / denom;
            double curv_exact = 2.0 * (s2 - gj * gj) / (denom * denom);
            H_obs[j * p + j] += (curv_exact - curv_em);
        }
        if (sm_chol_f64(memcpy(L_mat, H_obs, (size_t)(p * p) * sizeof(double)), p) != 0) {
            sm_factor_spd_with_ridge(H_marg, p, 1e-9, L_mat);
        }
    }
    sm_chol_inv_f64(L_mat, p, InvH, work_col);
    for (int j = 0; j < p; j++) {
        ctx->gamma_out[g * p + j] = gamma[j];
        double vj = InvH[j * p + j];
        ctx->se_out[g * p + j] = (vj > 0.0) ? sqrt(vj) : 0.0;
    }
    ctx->tau2_out[g] = tau2;
    ctx->df_out[g] = sm_satterthwaite_dof(InvH, W_d, c_dp, tau2, D, p, c_col, (double)(N - p));

    free(eta0);
    free(exp_eta0);
    free(u_d);
    free(W_d);
    free(c_dp);
}

/* =========================================================================================
 * 6. Shared `< 64` Count Histogram Digamma/Trigamma Recurrence & NB Dispersion Helpers
 * ========================================================================================= */

/* Build per-gene count histogram hist[1..63] and partition donor pointers nz_cuts[0..D]
 * from sorted CSC column slice (rows_nz[0..nnz_g), vals_nz[0..nnz_g)).
 */
static inline void sm_build_gene_hist_and_donor_cuts(
    const int32_t *rows_nz,
    const int32_t *vals_nz,
    int32_t nnz_g,
    const int32_t *donor_cuts,
    int D,
    int32_t hist64[64],
    int32_t *nz_d_cuts
) {
    memset(hist64, 0, 64 * sizeof(int32_t));
    for (int32_t k = 0; k < nnz_g; k++) {
        int32_t v = vals_nz[k];
        if (v > 0 && v < 64) hist64[v]++;
    }
    if (donor_cuts && nz_d_cuts && D > 0) {
        int32_t pos = 0;
        nz_d_cuts[0] = 0;
        for (int d = 0; d < D; d++) {
            int32_t hi_row = donor_cuts[d + 1];
            while (pos < nnz_g && rows_nz[pos] < hi_row) pos++;
            nz_d_cuts[d + 1] = pos;
        }
    }
}

/* 1-step damped Newton update on ln(phi) (phi = 1/alpha) using `<64` count histogram recurrence LUT
 * (`0` digamma/trigamma calls for all counts < 64!).
 */
static double sm_update_nb_phi_lut64(
    double phi_cur,
    const int32_t hist64[64],
    const int32_t *rows_nz,
    const int32_t *vals_nz,
    int32_t nnz_g,
    const double *mu_tilde, /* [N] */
    int64_t N
) {
    double phi = sm_clamp(phi_cur, 0.02, 500.0);
    double *tmp_l1p = (double *)malloc((size_t)N * sizeof(double));
    if (!tmp_l1p) return phi;
    for (int step = 0; step < 12; step++) {
        /* Accumulate sum_{y>0} [psi(y+phi)-psi(phi)] and [psi_1(y+phi)-psi_1(phi)] in 63 FMA ops! */
        double d1_psi = 0.0;
        double d2_psi = 0.0;
        double acc_p = 0.0;
        double acc_p1 = 0.0;
        for (int v = 1; v < 64; v++) {
            double inv_r = 1.0 / (phi + (double)(v - 1));
            acc_p += inv_r;
            acc_p1 -= inv_r * inv_r;
            int32_t hv = hist64[v];
            if (hv > 0) {
                d1_psi += (double)hv * acc_p;
                d2_psi += (double)hv * acc_p1;
            }
        }
        /* Exact <1e-15 continuous fallback for counts >= 64 anchored at phi + 63.0 (> 63 so Bernoulli error < 1e-16) */
        double nz_lin1 = 0.0;
        double nz_lin2 = 0.0;
        double psi_base63 = 0.0;
        double tri_base63 = 0.0;
        int have_base63 = 0;
        for (int32_t k = 0; k < nnz_g; k++) {
            int32_t v = vals_nz[k];
            if (v >= 64) {
                if (!have_base63) {
                    psi_base63 = sm_digamma(phi + 63.0);
                    tri_base63 = sm_trigamma(phi + 63.0);
                    have_base63 = 1;
                }
                d1_psi += acc_p + (sm_digamma((double)v + phi) - psi_base63);
                d2_psi += acc_p1 + (sm_trigamma((double)v + phi) - tri_base63);
            }
            double m = mu_tilde[rows_nz[k]];
            double inv_pm = 1.0 / (phi + m);
            nz_lin1 -= (double)v * inv_pm;
            nz_lin2 += (double)v * inv_pm * inv_pm;
        }

        double dense1 = 0.0;
        double dense2 = 0.0;
        double alpha = 1.0 / phi;
        double inv_phi = alpha;
        for (int64_t i = 0; i < N; i++) tmp_l1p[i] = alpha * mu_tilde[i];
        sm_vec_log1p(tmp_l1p, tmp_l1p, (int)N);
        for (int64_t i = 0; i < N; i++) {
            double m = mu_tilde[i];
            double ratio = m / (phi + m);
            dense1 += -tmp_l1p[i] + ratio;
            dense2 += (ratio * ratio) * inv_phi;
        }

        double g_phi = d1_psi + nz_lin1 + dense1;
        double h_phi = d2_psi + nz_lin2 + dense2; /* d^2 ell / d phi^2 */
        /* Transform to u = ln(phi): g_u = phi * g_phi, h_u = phi^2 * h_phi + phi * g_phi */
        double g_u = phi * g_phi;
        double neg_h_u = -(phi * phi * h_phi + phi * g_phi);
        if (!(neg_h_u > 1e-6)) neg_h_u = fabs(g_u) + 1.0;
        double du = sm_clamp(g_u / neg_h_u, -0.8, 0.8);
        phi = sm_clamp(phi * exp(du), 0.02, 500.0);
        if (fabs(du) < 1e-11) break;
    }
    free(tmp_l1p);
    return phi;
}

/* =========================================================================================
 * 7. Multi-Donor NB-GLMM Slab Solvers:
 *    mode 0 = `nebula_ln` (Exact REML Marginal Moment/GLS Donor-Block NBMM)
 *    mode 1 = `nebula_hl` (Exact Lee & Nelder NB-Gamma Hierarchical Likelihood)
 *    mode 2 = `nb_glmm_laplace` (Exact `glmmTMB` / `glmer.nb` Laplace Log-Normal NB-GLMM)
 * ========================================================================================= */

typedef struct {
    const double *Z_sorted;     /* [N, p] */
    const double *s_sorted;     /* [N] */
    const int32_t *donor_cuts;  /* [D + 1] */
    const int64_t *indptr;      /* [G_s + 1] */
    const int32_t *indices;     /* [nnz_s] */
    const int32_t *data;        /* [nnz_s] */
    const double *beta_init;    /* [G_s, p] */
    double *beta_out;           /* [G_s, p] */
    double *se_out;             /* [G_s, p] */
    double *var_re_out;         /* [G_s] (sigma^2 or tau^2) */
    double *alpha_out;          /* [G_s] (cell NB dispersion 1/phi) */
    double *df_out;             /* [G_s] (Satterthwaite DOF) */
    int64_t N;
    int64_t G_s;
    int D;
    int p;
    int contrast_col;
    int mode;                   /* 0 = LN, 1 = HL, 2 = Laplace */
} nb_glmm_slab_ctx;

static void nb_glmm_slab_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const nb_glmm_slab_ctx *ctx = (const nb_glmm_slab_ctx *)vctx;
    const int64_t N = ctx->N;
    const int D = ctx->D;
    const int p = ctx->p;
    const int c_col = ctx->contrast_col;

    int64_t p0 = ctx->indptr[g];
    int64_t p1 = ctx->indptr[g + 1];
    int32_t nnz_g = (int32_t)(p1 - p0);
    const int32_t *rows_nz = ctx->indices + p0;
    const int32_t *vals_nz = ctx->data + p0;

    double *beta_dst = ctx->beta_out + g * p;
    double *se_dst = ctx->se_out + g * p;

    if (nnz_g < 2) {
        memset(beta_dst, 0, (size_t)p * sizeof(double));
        for (int j = 0; j < p; j++) se_dst[j] = NAN;
        ctx->var_re_out[g] = 0.0;
        ctx->alpha_out[g] = 0.0;
        ctx->df_out[g] = (double)(N - p);
        return;
    }

    int32_t hist64[64];
    int32_t *nz_cuts = (int32_t *)malloc((size_t)(D + 1) * sizeof(int32_t));
    double *mu0 = (double *)malloc((size_t)N * sizeof(double));
    double *mu_tilde = (double *)malloc((size_t)N * sizeof(double));
    double *W_c = (double *)malloc((size_t)D * sizeof(double));
    double *W_d = (double *)malloc((size_t)D * sizeof(double));
    double *u_d = (double *)calloc((size_t)D, sizeof(double));
    double *c_dp = (double *)malloc((size_t)(D * p) * sizeof(double));
    double *c_cp = (double *)malloc((size_t)(D * p) * sizeof(double));
    if (!nz_cuts || !mu0 || !mu_tilde || !W_c || !W_d || !u_d || !c_dp || !c_cp) {
        free(nz_cuts); free(mu0); free(mu_tilde); free(W_c); free(W_d); free(u_d); free(c_dp); free(c_cp);
        return;
    }

    sm_build_gene_hist_and_donor_cuts(rows_nz, vals_nz, nnz_g, ctx->donor_cuts, D, hist64, nz_cuts);

    double beta[64];
    memcpy(beta, ctx->beta_init + g * p, (size_t)p * sizeof(double));

    /* Step A: Fast NEBULA-LN stage (unbiased marginal GLS score + conditional NB log-BLUP REML variance) */
    double alpha = 0.25;
    double sigma2_ln = 0.25;
    double H_marg[64 * 64];
    double H_cond[64 * 64];
    double L_mat[64 * 64];
    double InvH[64 * 64];
    double InvHc[64 * 64];
    double grad_b[64];
    double step_b[64];
    double wcol[64];

    int n_ln_iters = (ctx->mode == 0) ? 8 : 3;
    for (int it = 0; it < n_ln_iters; it++) {
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z_sorted + i * p;
            double s = 0.0;
            for (int j = 0; j < p; j++) s += zi[j] * beta[j];
            mu0[i] = sm_clamp(s, -22.0, 16.0);
        }
        sm_vec_exp(mu0, mu0, (int)N);
        for (int64_t i = 0; i < N; i++) mu0[i] *= ctx->s_sorted[i];

        double omega_cur = exp(sigma2_ln) - 1.0;
        double alpha_tilde = alpha * (1.0 + omega_cur);
        memset(H_marg, 0, (size_t)(p * p) * sizeof(double));
        memset(H_cond, 0, (size_t)(p * p) * sizeof(double));
        memset(grad_b, 0, (size_t)p * sizeof(double));

        for (int d = 0; d < D; d++) {
            int32_t r0 = ctx->donor_cuts[d], r1 = ctx->donor_cuts[d + 1];
            int32_t k0 = nz_cuts[d], k1 = nz_cuts[d + 1];
            double *cd_gls = c_dp + d * p;
            double *cd_c = c_cp + d * p;
            memset(cd_gls, 0, (size_t)p * sizeof(double));
            memset(cd_c, 0, (size_t)p * sizeof(double));

            if (r1 <= r0) {
                W_d[d] = 0.0;
                W_c[d] = 0.0;
                u_d[d] = 0.0;
                continue;
            }

            /* 1) Closed-form conditional NB BLUP & marginal GLS sufficient statistics (0 inner Newton iterations!) */
            double y_c = 0.0, m_c = 0.0;
            double yd_gls = 0.0, wd_gls = 0.0;
            for (int32_t i = r0; i < r1; i++) {
                double m0 = mu0[i];
                double wc = m0 / (1.0 + alpha * m0);
                double wg = m0 / (1.0 + alpha_tilde * m0);
                m_c += wc;
                wd_gls += wg;
                const double *zi = ctx->Z_sorted + i * p;
                for (int j = 0; j < p; j++) {
                    cd_c[j] += wc * zi[j];
                    cd_gls[j] += wg * zi[j];
                    double wc_zi = wc * zi[j];
                    double wg_zi = wg * zi[j];
                    for (int k = j; k < p; k++) {
                        H_cond[j * p + k] += wc_zi * zi[k];
                        H_marg[j * p + k] += wg_zi * zi[k];
                    }
                }
            }
            for (int32_t k = k0; k < k1; k++) {
                int32_t row = rows_nz[k];
                double yv = (double)vals_nz[k];
                double m0 = mu0[row];
                y_c += yv / (1.0 + alpha * m0);
                double qg = yv / (1.0 + alpha_tilde * m0);
                yd_gls += qg;
                const double *zi = ctx->Z_sorted + (int64_t)row * p;
                for (int j = 0; j < p; j++) grad_b[j] += qg * zi[j];
            }

            double w_blup = (omega_cur > 1e-6)
                ? sm_clamp((1.0 + omega_cur * y_c) / (1.0 + omega_cur * m_c), 0.02, 50.0)
                : 1.0;
            u_d[d] = log(w_blup);
            for (int32_t i = r0; i < r1; i++) mu_tilde[i] = mu0[i] * w_blup;

            double w_gls = (omega_cur > 1e-6)
                ? ((1.0 + omega_cur * yd_gls) / (1.0 + omega_cur * wd_gls))
                : 1.0;
            for (int j = 0; j < p; j++) grad_b[j] -= w_gls * cd_gls[j];

            W_d[d] = wd_gls;
            W_c[d] = m_c;
            if (omega_cur > 1e-6) {
                double schur_g = omega_cur / (1.0 + omega_cur * wd_gls);
                for (int j = 0; j < p; j++) {
                    for (int k = j; k < p; k++) H_marg[j * p + k] -= schur_g * cd_gls[j] * cd_gls[k];
                }
            }
            if (sigma2_ln > 1e-6) {
                double schur_c = sigma2_ln / (1.0 + sigma2_ln * m_c);
                for (int j = 0; j < p; j++) {
                    for (int k = j; k < p; k++) H_cond[j * p + k] -= schur_c * cd_c[j] * cd_c[k];
                }
            }
        }

        for (int j = 0; j < p; j++) {
            for (int k = 0; k < j; k++) {
                H_marg[j * p + k] = H_marg[k * p + j];
                H_cond[j * p + k] = H_cond[k * p + j];
            }
            H_marg[j * p + j] += 1e-6;
            H_cond[j * p + j] += 1e-6;
            grad_b[j] -= 1e-6 * beta[j];
        }

        if (it == 0 || it == 2 || it == 5) {
            double phi_new = sm_update_nb_phi_lut64(1.0 / alpha, hist64, rows_nz, vals_nz, nnz_g, mu_tilde, N);
            alpha = 1.0 / phi_new;
        }

        if (sm_factor_spd_with_ridge(H_marg, p, 1e-8, L_mat) == 0) {
            sm_chol_solve_f64(L_mat, p, grad_b, step_b);
            sm_chol_inv_f64(L_mat, p, InvH, wcol);
            double mstep = 0.0;
            for (int j = 0; j < p; j++) if (fabs(step_b[j]) > mstep) mstep = fabs(step_b[j]);
            double damp = (mstep > 1.5) ? (1.5 / mstep) : 1.0;
            for (int j = 0; j < p; j++) beta[j] = sm_clamp(beta[j] + damp * step_b[j], -20.0, 15.0);

            double prev_s2 = sigma2_ln;
            if (sigma2_ln > 1e-6 && sm_factor_spd_with_ridge(H_cond, p, 1e-8, L_mat) == 0) {
                sm_chol_inv_f64(L_mat, p, InvHc, wcol);
                double sum_u2 = 0.0;
                double denom_mk = 0.0;
                for (int d = 0; d < D; d++) {
                    if (W_c[d] <= 0.0) continue;
                    double inv_den = 1.0 / (1.0 + sigma2_ln * W_c[d]);
                    const double *cd = c_cp + d * p;
                    double btil_inv_btil = 0.0;
                    for (int i = 0; i < p; i++) {
                        double bi = inv_den * cd[i];
                        for (int j = 0; j < p; j++) btil_inv_btil += bi * InvHc[i * p + j] * (inv_den * cd[j]);
                    }
                    sum_u2 += u_d[d] * u_d[d];
                    denom_mk += W_c[d] * inv_den - btil_inv_btil;
                }
                if (denom_mk > 1e-8 && sum_u2 > 0.0) {
                    double s2_root = sqrt(sum_u2 / denom_mk);
                    sigma2_ln = (s2_root < 1e-4 && it >= 2) ? 0.0 : sm_clamp(0.75 * s2_root + 0.25 * sigma2_ln, 0.0, 16.0);
                } else {
                    sigma2_ln = 0.0;
                }
            }
            if (ctx->mode == 0 && it >= 4 && mstep < 1e-5 && fabs(sigma2_ln - prev_s2) < 1e-5) break;
        }
    }

    if (ctx->mode == 0) {
        /* Finalize NEBULA-LN output using marginal GLS covariance & Satterthwaite DOF */
        double omega_fin = exp(sigma2_ln) - 1.0;
        sm_factor_spd_with_ridge(H_marg, p, 1e-8, L_mat);
        sm_chol_inv_f64(L_mat, p, InvH, wcol);
        for (int j = 0; j < p; j++) {
            beta_dst[j] = beta[j];
            double vj = InvH[j * p + j];
            se_dst[j] = (vj > 0.0) ? sqrt(vj) : NAN;
        }
        ctx->var_re_out[g] = sigma2_ln;
        ctx->alpha_out[g] = alpha;
        ctx->df_out[g] = sm_satterthwaite_dof(InvH, W_d, c_dp, omega_fin, D, p, c_col, (double)(N - p));
        free(nz_cuts); free(mu0); free(mu_tilde); free(W_c); free(W_d); free(u_d); free(c_dp); free(c_cp);
        return;
    }

    /* Step B: Exact `nebula_hl` (mode==1, NB-Gamma h-likelihood) or `nb_glmm_laplace` (mode==2, glmmTMB Laplace) */
    double tau2 = (sigma2_ln > 1e-5) ? sigma2_ln : 0.05;
    double dh_z[64];

    for (int outer = 0; outer < 14; outer++) {
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z_sorted + i * p;
            double s = 0.0;
            for (int j = 0; j < p; j++) s += zi[j] * beta[j];
            mu0[i] = sm_clamp(s, -22.0, 16.0);
        }
        sm_vec_exp(mu0, mu0, (int)N);
        for (int64_t i = 0; i < N; i++) mu0[i] *= ctx->s_sorted[i];

        memset(H_marg, 0, (size_t)(p * p) * sizeof(double));
        memset(grad_b, 0, (size_t)p * sizeof(double));

        double zeta = (ctx->mode == 1 && tau2 > 1e-6) ? (1.0 / tau2) : 1e6;

        for (int d = 0; d < D; d++) {
            int32_t r0 = ctx->donor_cuts[d], r1 = ctx->donor_cuts[d + 1];
            int32_t k0 = nz_cuts[d], k1 = nz_cuts[d + 1];
            double *cd = c_dp + d * p;
            memset(cd, 0, (size_t)p * sizeof(double));

            if (r1 <= r0) {
                W_d[d] = 0.0;
                u_d[d] = 0.0;
                continue;
            }

            double u = (tau2 > 1e-6) ? u_d[d] : 0.0;

            /* 1D Inner Newton for donor random effect u_d (ZERO cell exp calls inside inner loop!) */
            if (tau2 > 1e-6) {
                for (int in_it = 0; in_it < 7; in_it++) {
                    double eu = exp(sm_clamp(u, -10.0, 10.0));
                    double ae = alpha * eu;
                    double f_u = 0.0;
                    double h_u = 0.0;
                    for (int32_t i = r0; i < r1; i++) {
                        double m0 = mu0[i];
                        double mt = m0 * eu;
                        double inv_d = 1.0 / (1.0 + ae * m0);
                        f_u -= mt * inv_d;
                        h_u += mt * inv_d * inv_d;
                    }
                    for (int32_t k = k0; k < k1; k++) {
                        double yv = (double)vals_nz[k];
                        double m0 = mu0[rows_nz[k]];
                        double inv_d = 1.0 / (1.0 + ae * m0);
                        f_u += yv * inv_d;
                        h_u += (ae * m0 * yv) * (inv_d * inv_d);
                    }
                    if (ctx->mode == 1) {
                        /* NB-Gamma h-likelihood prior: zeta * (u - exp(u)), zeta = 1 / tau2 */
                        f_u += zeta * (1.0 - eu);
                        h_u += zeta * eu;
                    } else {
                        /* Log-Normal Laplace prior: -u^2 / (2 * tau^2) */
                        f_u -= u / tau2;
                        h_u += 1.0 / tau2;
                    }
                    if (!(h_u > 1e-10)) break;
                    double du = sm_clamp(f_u / h_u, -2.5, 2.5);
                    u = sm_clamp(u + du, -8.0, 8.0);
                    if (fabs(du) < 1e-9) break;
                }
            } else {
                u = 0.0;
            }
            u_d[d] = u;

            double eu = exp(sm_clamp(u, -10.0, 10.0));
            double ae = alpha * eu;
            double wd_obs = 0.0;
            double dh_sum = 0.0;
            if (ctx->mode == 2 && tau2 > 1e-6) {
                memset(dh_z, 0, (size_t)p * sizeof(double));
            }

            /* Zero/nonzero split for exact observed Hessian W_obs_d + implicit Laplace log-det gradient */
            for (int32_t i = r0; i < r1; i++) {
                double m0 = mu0[i];
                double mt = m0 * eu;
                mu_tilde[i] = mt;
                double inv_d = 1.0 / (1.0 + ae * m0);
                double w_exp = mt * inv_d;
                double w_o0 = w_exp * inv_d;
                wd_obs += w_o0;
                const double *zi = ctx->Z_sorted + i * p;
                for (int j = 0; j < p; j++) {
                    grad_b[j] -= w_exp * zi[j];
                    cd[j] += w_o0 * zi[j];
                    double wzi = w_o0 * zi[j];
                    for (int k = j; k < p; k++) H_marg[j * p + k] += wzi * zi[k];
                }
                if (ctx->mode == 2 && tau2 > 1e-6) {
                    double dh0 = w_o0 * (1.0 - ae * m0) * inv_d;
                    dh_sum += dh0;
                    for (int j = 0; j < p; j++) dh_z[j] += dh0 * zi[j];
                }
            }
            for (int32_t k = k0; k < k1; k++) {
                int32_t row = rows_nz[k];
                double yv = (double)vals_nz[k];
                double m0 = mu0[row];
                double inv_d = 1.0 / (1.0 + ae * m0);
                double qy = yv * inv_d;
                double dw_obs = (ae * m0 * yv) * (inv_d * inv_d);
                wd_obs += dw_obs;
                const double *zi = ctx->Z_sorted + (int64_t)row * p;
                for (int j = 0; j < p; j++) {
                    grad_b[j] += qy * zi[j];
                    cd[j] += dw_obs * zi[j];
                    double dw_zi = dw_obs * zi[j];
                    for (int c = j; c < p; c++) H_marg[j * p + c] += dw_zi * zi[c];
                }
                if (ctx->mode == 2 && tau2 > 1e-6) {
                    double ddh = dw_obs * (1.0 - ae * m0) * inv_d;
                    dh_sum += ddh;
                    for (int j = 0; j < p; j++) dh_z[j] += ddh * zi[j];
                }
            }

            W_d[d] = wd_obs;
            if (tau2 > 1e-6) {
                double denom_d = (ctx->mode == 1) ? (wd_obs + zeta * eu) : (wd_obs + 1.0 / tau2);
                double schur = (denom_d > 1e-12) ? (1.0 / denom_d) : 0.0;
                for (int j = 0; j < p; j++) {
                    for (int k = j; k < p; k++) H_marg[j * p + k] -= schur * cd[j] * cd[k];
                }
                if (ctx->mode == 2 && schur > 0.0) {
                    for (int j = 0; j < p; j++) {
                        double du_dbj = -cd[j] * schur;
                        grad_b[j] += -0.5 * (dh_z[j] + dh_sum * du_dbj) * schur;
                    }
                }
            }
        }

        for (int j = 0; j < p; j++) {
            for (int k = 0; k < j; k++) H_marg[j * p + k] = H_marg[k * p + j];
            H_marg[j * p + j] += 1e-6;
            grad_b[j] -= 1e-6 * beta[j];
        }

        double mstep = 0.0;
        double prev_tau2 = tau2;
        if (sm_factor_spd_with_ridge(H_marg, p, 1e-8, L_mat) == 0) {
            sm_chol_solve_f64(L_mat, p, grad_b, step_b);
            sm_chol_inv_f64(L_mat, p, InvH, wcol);
            for (int j = 0; j < p; j++) if (fabs(step_b[j]) > mstep) mstep = fabs(step_b[j]);
            double damp = (mstep > 1.5) ? (1.5 / mstep) : 1.0;
            for (int j = 0; j < p; j++) beta[j] = sm_clamp(beta[j] + damp * step_b[j], -20.0, 15.0);

            /* Outer profile update for cell-level NB dispersion phi = 1/alpha via `<64` count histogram LUT */
            if (outer == 0 || outer == 2 || outer == 5 || outer == 9) {
                double phi_new = sm_update_nb_phi_lut64(1.0 / alpha, hist64, rows_nz, vals_nz, nnz_g, mu_tilde, N);
                alpha = 1.0 / phi_new;
            }

            /* Exact REML Laplace / NB-Gamma h-likelihood stationary root update for tau^2 */
            if (tau2 > 1e-6) {
                double sum_num = 0.0;
                double denom_mk = 0.0;
                for (int d = 0; d < D; d++) {
                    if (ctx->donor_cuts[d + 1] <= ctx->donor_cuts[d]) continue;
                    double eu_d = exp(sm_clamp(u_d[d], -8.0, 8.0));
                    double prior_scale_d;
                    if (ctx->mode == 1) {
                        sum_num += 2.0 * (eu_d - 1.0 - u_d[d]);
                        prior_scale_d = tau2 / eu_d;
                    } else {
                        sum_num += u_d[d] * u_d[d];
                        prior_scale_d = tau2;
                    }
                    double inv_den = 1.0 / (1.0 + prior_scale_d * W_d[d]);
                    const double *cd = c_dp + d * p;
                    double btil_inv_btil = 0.0;
                    for (int i = 0; i < p; i++) {
                        double bi = inv_den * cd[i];
                        for (int j = 0; j < p; j++) btil_inv_btil += bi * InvH[i * p + j] * (inv_den * cd[j]);
                    }
                    denom_mk += W_d[d] * inv_den - btil_inv_btil;
                }
                if (denom_mk > 1e-8 && sum_num > 0.0) {
                    double tau2_root = sqrt(sum_num / denom_mk);
                    tau2 = (tau2_root < 1e-4 && outer >= 2) ? 0.0 : sm_clamp(0.80 * tau2_root + 0.20 * tau2, 0.0, 16.0);
                } else {
                    tau2 = 0.0;
                }
            }
        }
        if (outer >= 4 && mstep < 1e-6 && fabs(tau2 - prev_tau2) < 1e-5) break;
    }

    sm_factor_spd_with_ridge(H_marg, p, 1e-8, L_mat);
    sm_chol_inv_f64(L_mat, p, InvH, wcol);
    for (int j = 0; j < p; j++) {
        beta_dst[j] = beta[j];
        double vj = InvH[j * p + j];
        se_dst[j] = (vj > 0.0) ? sqrt(vj) : NAN;
    }
    ctx->var_re_out[g] = tau2;
    ctx->alpha_out[g] = alpha;
    ctx->df_out[g] = sm_satterthwaite_dof(InvH, W_d, c_dp, tau2, D, p, c_col, (double)(N - p));

    free(nz_cuts);
    free(mu0);
    free(mu_tilde);
    free(W_c);
    free(W_d);
    free(u_d);
    free(c_dp);
    free(c_cp);
}

/* =========================================================================================
 * 8. `tradeSeq` Slabbed Penalized NB-GAM (`tradeseq_nb_gam_slab`)
 *    Supports BOTH exact cell-level PIRLS and 2D `(pseudotime, log_lib)` grid quadrature!
 * ========================================================================================= */

typedef struct {
    const double *B_cell;    /* [N, p] exact cell-level spline design */
    const double *s_cell;    /* [N] exact cell size factors */
    const double *B_dense;   /* [M_d, p] (= B_cell if exact, or quadrature nodes B_quad) */
    const double *s_dense;   /* [M_d] (= s_cell if exact, or quadrature node size factors) */
    const double *w_quad;    /* [M_d] (= 1.0 if exact, or cell counts per quadrature node) */
    const double *S_pen;     /* [p, p] scaled smoothness penalty matrix (lambda * S_0 + ridge * I) */
    const int64_t *indptr;   /* [G_s + 1] */
    const int32_t *indices;  /* [nnz_s] */
    const int32_t *data;     /* [nnz_s] */
    const double *beta_init; /* [G_s, p] */
    double *beta_out;        /* [G_s, p] */
    double *cov_freq_out;    /* [G_s, p, p] H^{-1} F H^{-1} */
    double *cov_bayes_out;   /* [G_s, p, p] H^{-1} */
    double *alpha_out;       /* [G_s] */
    int64_t N;
    int64_t M_d;
    int64_t G_s;
    int p;
    int is_quad;
} tradeseq_gam_ctx;

static void tradeseq_gam_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const tradeseq_gam_ctx *ctx = (const tradeseq_gam_ctx *)vctx;
    const int64_t N = ctx->N;
    const int64_t M_d = ctx->M_d;
    const int p = ctx->p;

    int64_t p0 = ctx->indptr[g];
    int64_t p1 = ctx->indptr[g + 1];
    int32_t nnz_g = (int32_t)(p1 - p0);
    const int32_t *rows_nz = ctx->indices + p0;
    const int32_t *vals_nz = ctx->data + p0;

    double *beta_dst = ctx->beta_out + g * p;
    double *cf_dst = ctx->cov_freq_out + g * (p * p);
    double *cb_dst = ctx->cov_bayes_out + g * (p * p);

    if (nnz_g < 2 || p > 64) {
        memset(beta_dst, 0, (size_t)p * sizeof(double));
        memset(cf_dst, 0, (size_t)(p * p) * sizeof(double));
        memset(cb_dst, 0, (size_t)(p * p) * sizeof(double));
        ctx->alpha_out[g] = 0.0;
        return;
    }

    int32_t hist64[64];
    sm_build_gene_hist_and_donor_cuts(rows_nz, vals_nz, nnz_g, NULL, 0, hist64, NULL);

    double *mu_d = (double *)malloc((size_t)M_d * sizeof(double));
    double *mu_cell = ctx->is_quad ? (double *)malloc((size_t)N * sizeof(double)) : mu_d;
    if (!mu_d || !mu_cell) {
        free(mu_d);
        if (ctx->is_quad) free(mu_cell);
        return;
    }

    double beta[64];
    memcpy(beta, ctx->beta_init + g * p, (size_t)p * sizeof(double));
    double alpha = 0.30;

    double F_mat[64 * 64];
    double H_mat[64 * 64];
    double L_mat[64 * 64];
    double InvH[64 * 64];
    double Tmp[64 * 64];
    double grad[64];
    double step[64];
    double wcol[64];

    for (int it = 0; it < 7; it++) {
        /* Dense (or quadrature-compressed) mean evaluation */
        for (int64_t m = 0; m < M_d; m++) {
            const double *bm = ctx->B_dense + m * p;
            double s = 0.0;
            for (int j = 0; j < p; j++) s += bm[j] * beta[j];
            mu_d[m] = sm_clamp(s, -22.0, 16.0);
        }
        sm_vec_exp(mu_d, mu_d, (int)M_d);
        for (int64_t m = 0; m < M_d; m++) mu_d[m] *= ctx->s_dense[m];

        /* Update NB dispersion alpha on outer steps 0, 2, 4 via `<64` count-histogram LUT */
        if (it == 0 || it == 2 || it == 4) {
            if (ctx->is_quad) {
                for (int64_t i = 0; i < N; i++) {
                    const double *bi = ctx->B_cell + i * p;
                    double s = 0.0;
                    for (int j = 0; j < p; j++) s += bi[j] * beta[j];
                    mu_cell[i] = sm_clamp(s, -22.0, 16.0);
                }
                sm_vec_exp(mu_cell, mu_cell, (int)N);
                for (int64_t i = 0; i < N; i++) mu_cell[i] *= ctx->s_cell[i];
            }
            double phi_new = sm_update_nb_phi_lut64(1.0 / alpha, hist64, rows_nz, vals_nz, nnz_g, mu_cell, N);
            alpha = 1.0 / phi_new;
        }

        memset(F_mat, 0, (size_t)(p * p) * sizeof(double));
        memset(grad, 0, (size_t)p * sizeof(double));

        /* Dense Fisher Gram + negative dense score */
        for (int64_t m = 0; m < M_d; m++) {
            double md_val = mu_d[m];
            double w = ctx->w_quad[m] * (md_val / (1.0 + alpha * md_val));
            const double *bm = ctx->B_dense + m * p;
            for (int j = 0; j < p; j++) {
                grad[j] -= w * bm[j];
                double wbj = w * bm[j];
                for (int k = j; k < p; k++) F_mat[j * p + k] += wbj * bm[k];
            }
        }
        for (int j = 0; j < p; j++) {
            for (int k = 0; k < j; k++) F_mat[j * p + k] = F_mat[k * p + j];
        }

        /* Exact cell-level sparse nonzero score: sum_{y_{ig} > 0} (y_{ig} / (1 + alpha * mu_{ig})) b_i */
        for (int32_t k = 0; k < nnz_g; k++) {
            int32_t row = rows_nz[k];
            const double *bi = ctx->B_cell + (int64_t)row * p;
            double mu_r;
            if (ctx->is_quad) {
                double eta_r = 0.0;
                for (int j = 0; j < p; j++) eta_r += bi[j] * beta[j];
                mu_r = ctx->s_cell[row] * exp(sm_clamp(eta_r, -22.0, 16.0));
            } else {
                mu_r = mu_d[row];
            }
            double qy = (double)vals_nz[k] / (1.0 + alpha * mu_r);
            for (int j = 0; j < p; j++) grad[j] += qy * bi[j];
        }

        /* Subtract smoothness penalty gradient S_pen * beta and form H = F + S_pen */
        for (int j = 0; j < p; j++) {
            double pen_g = 0.0;
            for (int k = 0; k < p; k++) {
                double sp_jk = ctx->S_pen[j * p + k];
                pen_g += sp_jk * beta[k];
                H_mat[j * p + k] = F_mat[j * p + k] + sp_jk;
            }
            grad[j] -= pen_g;
        }

        if (sm_factor_spd_with_ridge(H_mat, p, 1e-8, L_mat) == 0) {
            sm_chol_solve_f64(L_mat, p, grad, step);
            double mstep = 0.0;
            for (int j = 0; j < p; j++) if (fabs(step[j]) > mstep) mstep = fabs(step[j]);
            double damp = (mstep > 2.0) ? (2.0 / mstep) : 1.0;
            for (int j = 0; j < p; j++) beta[j] = sm_clamp(beta[j] + damp * step[j], -20.0, 15.0);
            if (it >= 3 && mstep < 1e-6) break;
        }
    }

    /* Final covariance matrices: cov_bayes = H^{-1}, cov_freq = H^{-1} F H^{-1} */
    sm_factor_spd_with_ridge(H_mat, p, 1e-8, L_mat);
    sm_chol_inv_f64(L_mat, p, InvH, wcol);
    memcpy(beta_dst, beta, (size_t)p * sizeof(double));
    memcpy(cb_dst, InvH, (size_t)(p * p) * sizeof(double));

    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += InvH[i * p + k] * F_mat[k * p + j];
            Tmp[i * p + j] = s;
        }
    }
    for (int i = 0; i < p; i++) {
        for (int j = i; j < p; j++) {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += Tmp[i * p + k] * InvH[k * p + j];
            cf_dst[i * p + j] = s;
            cf_dst[j * p + i] = s;
        }
    }
    ctx->alpha_out[g] = alpha;

    free(mu_d);
    if (ctx->is_quad) free(mu_cell);
}

/* =========================================================================================
 * 9. `PseudotimeDE`: Null NB Dispersion + Multi-Panel NB-GAM Quadratic Forms + Gamma MLE
 * ========================================================================================= */

typedef struct {
    const double *s_cell;   /* [N] */
    const double *r_null;   /* [G_s] */
    const int64_t *indptr;  /* [G_s + 1] */
    const int32_t *indices; /* [nnz_s] */
    const int32_t *data;    /* [nnz_s] */
    double *alpha_out;      /* [G_s] */
    int64_t N;
    int64_t G_s;
} null_disp_ctx;

static void null_disp_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const null_disp_ctx *ctx = (const null_disp_ctx *)vctx;
    int64_t p0 = ctx->indptr[g], p1 = ctx->indptr[g + 1];
    int32_t nnz_g = (int32_t)(p1 - p0);
    if (nnz_g < 2 || ctx->r_null[g] <= 1e-12) {
        ctx->alpha_out[g] = 0.1;
        return;
    }
    int32_t hist64[64];
    sm_build_gene_hist_and_donor_cuts(ctx->indices + p0, ctx->data + p0, nnz_g, NULL, 0, hist64, NULL);
    double *mu_null = (double *)malloc((size_t)ctx->N * sizeof(double));
    if (!mu_null) { ctx->alpha_out[g] = 0.25; return; }
    double rg = ctx->r_null[g];
    for (int64_t i = 0; i < ctx->N; i++) mu_null[i] = ctx->s_cell[i] * rg;
    double phi = sm_update_nb_phi_lut64(4.0, hist64, ctx->indices + p0, ctx->data + p0, nnz_g, mu_null, ctx->N);
    ctx->alpha_out[g] = 1.0 / phi;
    free(mu_null);
}

typedef struct {
    const double *U_all;      /* [G, (B + 1) * k] */
    const double *M1_all;     /* [B + 1, k, k] */
    const double *M2_all;     /* [B + 1, k, k] */
    const double *S_pen;      /* [k, k] */
    const double *lam_vec;    /* [B + 1] */
    const double *r_null;     /* [G] */
    const double *alpha_null; /* [G] */
    double *stat_obs_out;     /* [G] */
    double *gamma_shape_out;  /* [G] */
    double *gamma_scale_out;  /* [G] */
    double *emp_pval_out;     /* [G] */
    int64_t G;
    int B;
    int k;
} ptde_quad_ctx;

static void ptde_quad_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const ptde_quad_ctx *ctx = (const ptde_quad_ctx *)vctx;
    const int B = ctx->B;
    const int k = ctx->k;
    double rg = ctx->r_null[g];
    double ag = ctx->alpha_null[g];

    if (!(rg > 1e-12) || k <= 0 || k > 64) {
        ctx->stat_obs_out[g] = 0.0;
        ctx->gamma_shape_out[g] = 1.0;
        ctx->gamma_scale_out[g] = 1.0;
        ctx->emp_pval_out[g] = 1.0;
        return;
    }

    double *t_null = (double *)malloc((size_t)B * sizeof(double));
    if (!t_null) return;

    double Sig[64 * 64];
    double L[64 * 64];
    double sol[64];
    double rg2_a = ag * rg * rg;
    const double *ug_base = ctx->U_all + g * ((int64_t)(B + 1) * k);

    double t_obs = 0.0;
    for (int b = 0; b <= B; b++) {
        const double *m1 = ctx->M1_all + (int64_t)b * (k * k);
        const double *m2 = ctx->M2_all + (int64_t)b * (k * k);
        double lam = ctx->lam_vec[b];
        for (int i = 0; i < k * k; i++) {
            Sig[i] = rg * m1[i] + rg2_a * m2[i] + lam * ctx->S_pen[i];
        }
        double qval = 0.0;
        if (sm_factor_spd_with_ridge(Sig, k, 1e-10, L) == 0) {
            const double *ub = ug_base + (int64_t)b * k;
            sm_chol_solve_f64(L, k, ub, sol);
            for (int j = 0; j < k; j++) qval += ub[j] * sol[j];
            if (qval < 1e-15) qval = 1e-15;
        }
        if (b == 0) t_obs = qval;
        else t_null[b - 1] = qval;
    }

    /* Fit Gamma(shape=a, scale=theta) to {t_null[0..B-1]} via Moments + Exact Profile MLE Newton */
    double mean_t = 0.0;
    double mean_log_t = 0.0;
    int ge_cnt = 0;
    for (int b = 0; b < B; b++) {
        double tv = t_null[b];
        if (tv >= t_obs) ge_cnt++;
        mean_t += tv;
        mean_log_t += log(tv > 1e-15 ? tv : 1e-15);
    }
    mean_t /= (double)B;
    mean_log_t /= (double)B;

    double var_t = 0.0;
    for (int b = 0; b < B; b++) {
        double d = t_null[b] - mean_t;
        var_t += d * d;
    }
    var_t /= (double)(B > 1 ? B - 1 : 1);

    double s_stat = log(mean_t > 1e-15 ? mean_t : 1e-15) - mean_log_t;
    double a_hat;
    if (s_stat > 1e-8) {
        /* Choi & Wette initializer + 5 exact profile-MLE Newton steps */
        a_hat = (3.0 - s_stat + sqrt((s_stat - 3.0) * (s_stat - 3.0) + 24.0 * s_stat)) / (12.0 * s_stat);
        for (int it = 0; it < 5; it++) {
            double g_a = log(a_hat) - sm_digamma(a_hat) - s_stat;
            double gp_a = (1.0 / a_hat) - sm_trigamma(a_hat);
            if (fabs(gp_a) < 1e-12) break;
            double step_a = g_a / gp_a;
            a_hat = sm_clamp(a_hat - step_a, 0.05, 500.0);
            if (fabs(step_a) < 1e-7 * a_hat) break;
        }
    } else if (var_t > 1e-15 && mean_t > 1e-15) {
        a_hat = sm_clamp((mean_t * mean_t) / var_t, 0.1, 500.0);
    } else {
        a_hat = (double)k * 0.5;
    }
    double scale_hat = (mean_t > 1e-15) ? (mean_t / a_hat) : 1.0;

    ctx->stat_obs_out[g] = t_obs;
    ctx->gamma_shape_out[g] = a_hat;
    ctx->gamma_scale_out[g] = scale_hat;
    ctx->emp_pval_out[g] = ((double)ge_cnt + 1.0) / ((double)B + 1.0);

    free(t_null);
}

/* =========================================================================================
 * Python C-API Wrappers (`Py_LIMITED_API=0x030B0000`)
 * ========================================================================================= */

static PyObject *py_poisson_glm_warmstart_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Z, *o_U, *o_s, *o_S, *o_beta;
    double ridge = 1e-4;
    int max_iter = 7, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOO|dii", &o_Z, &o_U, &o_s, &o_S, &o_beta, &ridge, &max_iter, &n_threads)) {
        return NULL;
    }
    Py_buffer bZ = {0}, bU = {0}, bs = {0}, bS = {0}, bB = {0};
    if (sm_get_c_buf(o_Z, &bZ, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_U, &bU, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_s, &bs, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_S, &bS, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_beta, &bB, 1, 8) < 0) goto fail;

    int64_t N = (int64_t)bZ.shape[0];
    int p = (int)bZ.shape[1];
    if (p < 1 || p > 64) {
        PyErr_SetString(PyExc_ValueError, "Design matrix dimension p must be in [1, 64]");
        goto fail;
    }
    int kv = p * (p + 1) / 2;
    int64_t G = (int64_t)bS.shape[0];

    poisson_ws_ctx ctx = {
        .Z = (const double *)bZ.buf,
        .U_vech = (const double *)bU.buf,
        .s_off = (const double *)bs.buf,
        .S_raw = (const double *)bS.buf,
        .beta_out = (double *)bB.buf,
        .N = N, .G = G, .p = p, .kv = kv, .max_iter = max_iter, .ridge = ridge
    };
    int64_t n_slabs = (G + SM_SLAB_B - 1) / SM_SLAB_B;
    Py_BEGIN_ALLOW_THREADS
#if defined(__APPLE__)
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
    sm_parallel_for(n_slabs, n_threads, 1, poisson_ws_slab_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bZ); PyBuffer_Release(&bU); PyBuffer_Release(&bs);
    PyBuffer_Release(&bS); PyBuffer_Release(&bB);
    Py_RETURN_NONE;

fail:
    if (bZ.buf) PyBuffer_Release(&bZ);
    if (bU.buf) PyBuffer_Release(&bU);
    if (bs.buf) PyBuffer_Release(&bs);
    if (bS.buf) PyBuffer_Release(&bS);
    if (bB.buf) PyBuffer_Release(&bB);
    return NULL;
}

static PyObject *py_mast_part1_bayesglm_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Z, *o_U, *o_S, *o_ps, *o_gamma, *o_se, *o_llf, *o_lln;
    int contrast_col = 1, max_iter = 16, n_threads = 8;
    double tol = 1e-11;
    if (!PyArg_ParseTuple(args, "OOOOOOOOi|idi",
                          &o_Z, &o_U, &o_S, &o_ps, &o_gamma, &o_se, &o_llf, &o_lln,
                          &contrast_col, &max_iter, &tol, &n_threads)) {
        return NULL;
    }
    Py_buffer bZ = {0}, bU = {0}, bS = {0}, bps = {0}, bg = {0}, bse = {0}, bllf = {0}, blln = {0};
    if (sm_get_c_buf(o_Z, &bZ, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_U, &bU, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_S, &bS, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ps, &bps, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_gamma, &bg, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_se, &bse, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_llf, &bllf, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_lln, &blln, 1, 8) < 0) goto fail;

    int64_t N = (int64_t)bZ.shape[0];
    int p = (int)bZ.shape[1];
    if (p < 1 || p > 64) {
        PyErr_SetString(PyExc_ValueError, "Design matrix dimension p must be in [1, 64]");
        goto fail;
    }
    int kv = p * (p + 1) / 2;
    int64_t G = (int64_t)bS.shape[0];

    mast_part1_ctx ctx = {
        .Z = (const double *)bZ.buf,
        .U_vech = (const double *)bU.buf,
        .S = (const double *)bS.buf,
        .prior_scales = (const double *)bps.buf,
        .gamma_out = (double *)bg.buf,
        .se_out = (double *)bse.buf,
        .ll_full_out = (double *)bllf.buf,
        .ll_null_out = (double *)blln.buf,
        .N = N, .G = G, .p = p, .kv = kv,
        .contrast_col = contrast_col, .max_iter = max_iter, .tol = tol
    };
    int64_t n_slabs = (G + SM_SLAB_B - 1) / SM_SLAB_B;
    Py_BEGIN_ALLOW_THREADS
#if defined(__APPLE__)
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
    sm_parallel_for(n_slabs, n_threads, 1, mast_part1_slab_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bZ); PyBuffer_Release(&bU); PyBuffer_Release(&bS); PyBuffer_Release(&bps);
    PyBuffer_Release(&bg); PyBuffer_Release(&bse); PyBuffer_Release(&bllf); PyBuffer_Release(&blln);
    Py_RETURN_NONE;

fail:
    if (bZ.buf) PyBuffer_Release(&bZ);
    if (bU.buf) PyBuffer_Release(&bU);
    if (bS.buf) PyBuffer_Release(&bS);
    if (bps.buf) PyBuffer_Release(&bps);
    if (bg.buf) PyBuffer_Release(&bg);
    if (bse.buf) PyBuffer_Release(&bse);
    if (bllf.buf) PyBuffer_Release(&bllf);
    if (blln.buf) PyBuffer_Release(&blln);
    return NULL;
}

static PyObject *py_mast_part2_ols_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Gp, *o_Br, *o_q, *o_beta, *o_inv, *o_rf, *o_rn, *o_val;
    int p, contrast_col, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOOOOii|i",
                          &o_Gp, &o_Br, &o_q, &o_beta, &o_inv, &o_rf, &o_rn, &o_val,
                          &p, &contrast_col, &n_threads)) {
        return NULL;
    }
    Py_buffer bGp = {0}, bBr = {0}, bq = {0}, bb = {0}, bi = {0}, brf = {0}, brn = {0}, bv = {0};
    if (sm_get_c_buf(o_Gp, &bGp, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_Br, &bBr, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_q, &bq, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_beta, &bb, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_inv, &bi, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_rf, &brf, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_rn, &brn, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_val, &bv, 1, 1) < 0) goto fail;

    int64_t G = (int64_t)bGp.shape[0];
    if (p < 1 || p > 64 || contrast_col < 0 || contrast_col >= p) {
        PyErr_SetString(PyExc_ValueError, "Invalid p or contrast_col in mast_part2_ols_batch");
        goto fail;
    }
    int kv = p * (p + 1) / 2;
    mast_part2_ols_ctx ctx = {
        .G_packed = (const double *)bGp.buf,
        .B_rhs = (const double *)bBr.buf,
        .q_sumsq = (const double *)bq.buf,
        .beta_out = (double *)bb.buf,
        .inv_cc_out = (double *)bi.buf,
        .rss_full_out = (double *)brf.buf,
        .rss_null_out = (double *)brn.buf,
        .valid_out = (int8_t *)bv.buf,
        .G = G, .p = p, .kv = kv, .contrast_col = contrast_col
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G, n_threads, 32, mast_part2_ols_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bGp); PyBuffer_Release(&bBr); PyBuffer_Release(&bq); PyBuffer_Release(&bb);
    PyBuffer_Release(&bi); PyBuffer_Release(&brf); PyBuffer_Release(&brn); PyBuffer_Release(&bv);
    Py_RETURN_NONE;

fail:
    if (bGp.buf) PyBuffer_Release(&bGp);
    if (bBr.buf) PyBuffer_Release(&bBr);
    if (bq.buf) PyBuffer_Release(&bq);
    if (bb.buf) PyBuffer_Release(&bb);
    if (bi.buf) PyBuffer_Release(&bi);
    if (brf.buf) PyBuffer_Release(&brf);
    if (brn.buf) PyBuffer_Release(&brn);
    if (bv.buf) PyBuffer_Release(&bv);
    return NULL;
}

static PyObject *py_mast_part2_woodbury_reml_eval(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Gmat, *o_b, *o_md, *o_yd, *o_cdp;
    double q_val, m_tot, rho;
    int c_col = 1;
    if (!PyArg_ParseTuple(args, "OOddOOOd|i", &o_Gmat, &o_b, &q_val, &m_tot, &o_md, &o_yd, &o_cdp, &rho, &c_col)) {
        return NULL;
    }
    Py_buffer bG = {0}, bb = {0}, bmd = {0}, byd = {0}, bcdp = {0};
    if (sm_get_c_buf(o_Gmat, &bG, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_b, &bb, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_md, &bmd, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_yd, &byd, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_cdp, &bcdp, 0, 8) < 0) goto fail;

    int p = (int)bG.shape[0];
    if (p < 1 || p > 64 || c_col < 0 || c_col >= p) {
        PyErr_SetString(PyExc_ValueError, "Invalid p or contrast_col in mast_part2_woodbury_reml_eval");
        goto fail;
    }
    int D = (int)(bmd.len / 8);
    double reml_ll = NAN, sigma2 = NAN, inv_cc = NAN, df_satt = NAN;
    double beta[64] = {0};
    int rc = woodbury_reml_eval_core(
        (const double *)bG.buf, (const double *)bb.buf, q_val, m_tot,
        (const double *)bmd.buf, (const double *)byd.buf, (const double *)bcdp.buf,
        D, p, c_col, rho, &reml_ll, beta, &sigma2, &inv_cc, &df_satt
    );
    PyBuffer_Release(&bG); PyBuffer_Release(&bb); PyBuffer_Release(&bmd);
    PyBuffer_Release(&byd); PyBuffer_Release(&bcdp);
    if (rc != 0) {
        PyErr_SetString(PyExc_ValueError, "Singular Woodbury REML evaluation");
        return NULL;
    }
    return Py_BuildValue("(dddd)", reml_ll, sigma2, inv_cc, df_satt);

fail:
    if (bG.buf) PyBuffer_Release(&bG);
    if (bb.buf) PyBuffer_Release(&bb);
    if (bmd.buf) PyBuffer_Release(&bmd);
    if (byd.buf) PyBuffer_Release(&byd);
    if (bcdp.buf) PyBuffer_Release(&bcdp);
    return NULL;
}

static PyObject *py_mast_part2_woodbury_reml_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Gp, *o_Br, *o_q, *o_mgd, *o_ygd, *o_cgdp;
    PyObject *o_beta, *o_sig2, *o_rho, *o_inv, *o_df, *o_ll, *o_val;
    int D, p, contrast_col, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOiii|i",
                          &o_Gp, &o_Br, &o_q, &o_mgd, &o_ygd, &o_cgdp,
                          &o_beta, &o_sig2, &o_rho, &o_inv, &o_df, &o_ll, &o_val,
                          &D, &p, &contrast_col, &n_threads)) {
        return NULL;
    }
    Py_buffer bGp={0}, bBr={0}, bq={0}, bmg={0}, byg={0}, bcg={0};
    Py_buffer bb={0}, bs2={0}, brh={0}, bi={0}, bdf={0}, bll={0}, bv={0};
    if (sm_get_c_buf(o_Gp, &bGp, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_Br, &bBr, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_q, &bq, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_mgd, &bmg, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ygd, &byg, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_cgdp, &bcg, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_beta, &bb, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_sig2, &bs2, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_rho, &brh, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_inv, &bi, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_df, &bdf, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ll, &bll, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_val, &bv, 1, 1) < 0) goto fail;

    int64_t G = (int64_t)bGp.shape[0];
    if (p < 1 || p > 64 || contrast_col < 0 || contrast_col >= p) {
        PyErr_SetString(PyExc_ValueError, "Invalid p or contrast_col in mast_part2_woodbury_reml_batch");
        goto fail;
    }
    int kv = p * (p + 1) / 2;
    mast_part2_reml_ctx ctx = {
        .G_packed = (const double *)bGp.buf,
        .B_rhs = (const double *)bBr.buf,
        .q_sumsq = (const double *)bq.buf,
        .m_gd = (const double *)bmg.buf,
        .y_gd = (const double *)byg.buf,
        .c_gdp = (const double *)bcg.buf,
        .beta_out = (double *)bb.buf,
        .sigma2_out = (double *)bs2.buf,
        .rho_out = (double *)brh.buf,
        .inv_cc_out = (double *)bi.buf,
        .df_out = (double *)bdf.buf,
        .reml_ll_out = (double *)bll.buf,
        .valid_out = (int8_t *)bv.buf,
        .G = G, .D = D, .p = p, .kv = kv, .contrast_col = contrast_col
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G, n_threads, 8, mast_part2_reml_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bGp); PyBuffer_Release(&bBr); PyBuffer_Release(&bq);
    PyBuffer_Release(&bmg); PyBuffer_Release(&byg); PyBuffer_Release(&bcg);
    PyBuffer_Release(&bb); PyBuffer_Release(&bs2); PyBuffer_Release(&brh);
    PyBuffer_Release(&bi); PyBuffer_Release(&bdf); PyBuffer_Release(&bll); PyBuffer_Release(&bv);
    Py_RETURN_NONE;

fail:
    if (bGp.buf) PyBuffer_Release(&bGp);
    if (bBr.buf) PyBuffer_Release(&bBr);
    if (bq.buf) PyBuffer_Release(&bq);
    if (bmg.buf) PyBuffer_Release(&bmg);
    if (byg.buf) PyBuffer_Release(&byg);
    if (bcg.buf) PyBuffer_Release(&bcg);
    if (bb.buf) PyBuffer_Release(&bb);
    if (bs2.buf) PyBuffer_Release(&bs2);
    if (brh.buf) PyBuffer_Release(&brh);
    if (bi.buf) PyBuffer_Release(&bi);
    if (bdf.buf) PyBuffer_Release(&bdf);
    if (bll.buf) PyBuffer_Release(&bll);
    if (bv.buf) PyBuffer_Release(&bv);
    return NULL;
}

static PyObject *py_mast_part1_glmer_batch(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Zs, *o_dc, *o_S, *o_mgd, *o_ps, *o_gamma, *o_se, *o_tau2, *o_df;
    int D, p, contrast_col, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOiii|i",
                          &o_Zs, &o_dc, &o_S, &o_mgd, &o_ps,
                          &o_gamma, &o_se, &o_tau2, &o_df,
                          &D, &p, &contrast_col, &n_threads)) {
        return NULL;
    }
    Py_buffer bZs={0}, bdc={0}, bS={0}, bmg={0}, bps={0}, bg={0}, bse={0}, bt2={0}, bdf={0};
    if (sm_get_c_buf(o_Zs, &bZs, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_dc, &bdc, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_S, &bS, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_mgd, &bmg, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ps, &bps, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_gamma, &bg, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_se, &bse, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_tau2, &bt2, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_df, &bdf, 1, 8) < 0) goto fail;

    int64_t N = (int64_t)bZs.shape[0];
    int64_t G = (int64_t)bS.shape[0];
    if (p < 1 || p > 64 || contrast_col < 0 || contrast_col >= p) {
        PyErr_SetString(PyExc_ValueError, "Invalid p or contrast_col in mast_part1_glmer_batch");
        goto fail;
    }
    mast_part1_glmer_ctx ctx = {
        .Z_sorted = (const double *)bZs.buf,
        .donor_cuts = (const int32_t *)bdc.buf,
        .S = (const double *)bS.buf,
        .m_gd = (const double *)bmg.buf,
        .prior_scales = (const double *)bps.buf,
        .gamma_out = (double *)bg.buf,
        .se_out = (double *)bse.buf,
        .tau2_out = (double *)bt2.buf,
        .df_out = (double *)bdf.buf,
        .N = N, .G = G, .D = D, .p = p, .contrast_col = contrast_col
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G, n_threads, 4, mast_part1_glmer_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bZs); PyBuffer_Release(&bdc); PyBuffer_Release(&bS);
    PyBuffer_Release(&bmg); PyBuffer_Release(&bps); PyBuffer_Release(&bg);
    PyBuffer_Release(&bse); PyBuffer_Release(&bt2); PyBuffer_Release(&bdf);
    Py_RETURN_NONE;

fail:
    if (bZs.buf) PyBuffer_Release(&bZs);
    if (bdc.buf) PyBuffer_Release(&bdc);
    if (bS.buf) PyBuffer_Release(&bS);
    if (bmg.buf) PyBuffer_Release(&bmg);
    if (bps.buf) PyBuffer_Release(&bps);
    if (bg.buf) PyBuffer_Release(&bg);
    if (bse.buf) PyBuffer_Release(&bse);
    if (bt2.buf) PyBuffer_Release(&bt2);
    if (bdf.buf) PyBuffer_Release(&bdf);
    return NULL;
}

static PyObject *py_nb_glmm_slab(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Zs, *o_ss, *o_dc, *o_ip, *o_idx, *o_dat, *o_bi;
    PyObject *o_bo, *o_seo, *o_vro, *o_ao, *o_dfo;
    int D, p, contrast_col, mode, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOiiii|i",
                          &o_Zs, &o_ss, &o_dc, &o_ip, &o_idx, &o_dat, &o_bi,
                          &o_bo, &o_seo, &o_vro, &o_ao, &o_dfo,
                          &D, &p, &contrast_col, &mode, &n_threads)) {
        return NULL;
    }
    Py_buffer bZs={0}, bss={0}, bdc={0}, bip={0}, bidx={0}, bdat={0}, bbi={0};
    Py_buffer bbo={0}, bseo={0}, bvro={0}, bao={0}, bdfo={0};
    if (sm_get_c_buf(o_Zs, &bZs, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ss, &bss, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_dc, &bdc, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_ip, &bip, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_idx, &bidx, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_dat, &bdat, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_bi, &bbi, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_bo, &bbo, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_seo, &bseo, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_vro, &bvro, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ao, &bao, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_dfo, &bdfo, 1, 8) < 0) goto fail;

    int64_t N = (int64_t)bZs.shape[0];
    int64_t G_s = (int64_t)(bip.len / 8) - 1;
    if (p < 1 || p > 64 || contrast_col < 0 || contrast_col >= p) {
        PyErr_SetString(PyExc_ValueError, "Invalid p or contrast_col in nb_glmm_slab");
        goto fail;
    }
    nb_glmm_slab_ctx ctx = {
        .Z_sorted = (const double *)bZs.buf,
        .s_sorted = (const double *)bss.buf,
        .donor_cuts = (const int32_t *)bdc.buf,
        .indptr = (const int64_t *)bip.buf,
        .indices = (const int32_t *)bidx.buf,
        .data = (const int32_t *)bdat.buf,
        .beta_init = (const double *)bbi.buf,
        .beta_out = (double *)bbo.buf,
        .se_out = (double *)bseo.buf,
        .var_re_out = (double *)bvro.buf,
        .alpha_out = (double *)bao.buf,
        .df_out = (double *)bdfo.buf,
        .N = N, .G_s = G_s, .D = D, .p = p, .contrast_col = contrast_col, .mode = mode
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G_s, n_threads, 4, nb_glmm_slab_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bZs); PyBuffer_Release(&bss); PyBuffer_Release(&bdc);
    PyBuffer_Release(&bip); PyBuffer_Release(&bidx); PyBuffer_Release(&bdat); PyBuffer_Release(&bbi);
    PyBuffer_Release(&bbo); PyBuffer_Release(&bseo); PyBuffer_Release(&bvro);
    PyBuffer_Release(&bao); PyBuffer_Release(&bdfo);
    Py_RETURN_NONE;

fail:
    if (bZs.buf) PyBuffer_Release(&bZs);
    if (bss.buf) PyBuffer_Release(&bss);
    if (bdc.buf) PyBuffer_Release(&bdc);
    if (bip.buf) PyBuffer_Release(&bip);
    if (bidx.buf) PyBuffer_Release(&bidx);
    if (bdat.buf) PyBuffer_Release(&bdat);
    if (bbi.buf) PyBuffer_Release(&bbi);
    if (bbo.buf) PyBuffer_Release(&bbo);
    if (bseo.buf) PyBuffer_Release(&bseo);
    if (bvro.buf) PyBuffer_Release(&bvro);
    if (bao.buf) PyBuffer_Release(&bao);
    if (bdfo.buf) PyBuffer_Release(&bdfo);
    return NULL;
}

static PyObject *py_tradeseq_nb_gam_slab(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_Bc, *o_sc, *o_Bd, *o_sd, *o_wq, *o_Sp, *o_ip, *o_idx, *o_dat, *o_bi;
    PyObject *o_bo, *o_cf, *o_cb, *o_ao;
    int is_quad = 0, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOO|ii",
                          &o_Bc, &o_sc, &o_Bd, &o_sd, &o_wq, &o_Sp, &o_ip, &o_idx, &o_dat, &o_bi,
                          &o_bo, &o_cf, &o_cb, &o_ao, &is_quad, &n_threads)) {
        return NULL;
    }
    Py_buffer bBc={0}, bsc={0}, bBd={0}, bsd={0}, bwq={0}, bSp={0};
    Py_buffer bip={0}, bidx={0}, bdat={0}, bbi={0}, bbo={0}, bcf={0}, bcb={0}, bao={0};
    if (sm_get_c_buf(o_Bc, &bBc, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_sc, &bsc, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_Bd, &bBd, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_sd, &bsd, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_wq, &bwq, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_Sp, &bSp, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ip, &bip, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_idx, &bidx, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_dat, &bdat, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_bi, &bbi, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_bo, &bbo, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_cf, &bcf, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_cb, &bcb, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ao, &bao, 1, 8) < 0) goto fail;

    int64_t N = (int64_t)bBc.shape[0];
    int p = (int)bBc.shape[1];
    if (p < 1 || p > 64) {
        PyErr_SetString(PyExc_ValueError, "Spline basis dimension p must be in [1, 64]");
        goto fail;
    }
    int64_t M_d = (int64_t)bBd.shape[0];
    int64_t G_s = (int64_t)(bip.len / 8) - 1;

    tradeseq_gam_ctx ctx = {
        .B_cell = (const double *)bBc.buf,
        .s_cell = (const double *)bsc.buf,
        .B_dense = (const double *)bBd.buf,
        .s_dense = (const double *)bsd.buf,
        .w_quad = (const double *)bwq.buf,
        .S_pen = (const double *)bSp.buf,
        .indptr = (const int64_t *)bip.buf,
        .indices = (const int32_t *)bidx.buf,
        .data = (const int32_t *)bdat.buf,
        .beta_init = (const double *)bbi.buf,
        .beta_out = (double *)bbo.buf,
        .cov_freq_out = (double *)bcf.buf,
        .cov_bayes_out = (double *)bcb.buf,
        .alpha_out = (double *)bao.buf,
        .N = N, .M_d = M_d, .G_s = G_s, .p = p, .is_quad = is_quad
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G_s, n_threads, 4, tradeseq_gam_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bBc); PyBuffer_Release(&bsc); PyBuffer_Release(&bBd);
    PyBuffer_Release(&bsd); PyBuffer_Release(&bwq); PyBuffer_Release(&bSp);
    PyBuffer_Release(&bip); PyBuffer_Release(&bidx); PyBuffer_Release(&bdat); PyBuffer_Release(&bbi);
    PyBuffer_Release(&bbo); PyBuffer_Release(&bcf); PyBuffer_Release(&bcb); PyBuffer_Release(&bao);
    Py_RETURN_NONE;

fail:
    if (bBc.buf) PyBuffer_Release(&bBc);
    if (bsc.buf) PyBuffer_Release(&bsc);
    if (bBd.buf) PyBuffer_Release(&bBd);
    if (bsd.buf) PyBuffer_Release(&bsd);
    if (bwq.buf) PyBuffer_Release(&bwq);
    if (bSp.buf) PyBuffer_Release(&bSp);
    if (bip.buf) PyBuffer_Release(&bip);
    if (bidx.buf) PyBuffer_Release(&bidx);
    if (bdat.buf) PyBuffer_Release(&bdat);
    if (bbi.buf) PyBuffer_Release(&bbi);
    if (bbo.buf) PyBuffer_Release(&bbo);
    if (bcf.buf) PyBuffer_Release(&bcf);
    if (bcb.buf) PyBuffer_Release(&bcb);
    if (bao.buf) PyBuffer_Release(&bao);
    return NULL;
}

static PyObject *py_null_nb_dispersion_slab(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_sc, *o_rn, *o_ip, *o_idx, *o_dat, *o_ao;
    int n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOO|i", &o_sc, &o_rn, &o_ip, &o_idx, &o_dat, &o_ao, &n_threads)) {
        return NULL;
    }
    Py_buffer bsc={0}, brn={0}, bip={0}, bidx={0}, bdat={0}, bao={0};
    if (sm_get_c_buf(o_sc, &bsc, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_rn, &brn, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ip, &bip, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_idx, &bidx, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_dat, &bdat, 0, 4) < 0) goto fail;
    if (sm_get_c_buf(o_ao, &bao, 1, 8) < 0) goto fail;

    int64_t N = (int64_t)(bsc.len / 8);
    int64_t G_s = (int64_t)(bip.len / 8) - 1;
    null_disp_ctx ctx = {
        .s_cell = (const double *)bsc.buf,
        .r_null = (const double *)brn.buf,
        .indptr = (const int64_t *)bip.buf,
        .indices = (const int32_t *)bidx.buf,
        .data = (const int32_t *)bdat.buf,
        .alpha_out = (double *)bao.buf,
        .N = N, .G_s = G_s
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G_s, n_threads, 8, null_disp_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bsc); PyBuffer_Release(&brn); PyBuffer_Release(&bip);
    PyBuffer_Release(&bidx); PyBuffer_Release(&bdat); PyBuffer_Release(&bao);
    Py_RETURN_NONE;

fail:
    if (bsc.buf) PyBuffer_Release(&bsc);
    if (brn.buf) PyBuffer_Release(&brn);
    if (bip.buf) PyBuffer_Release(&bip);
    if (bidx.buf) PyBuffer_Release(&bidx);
    if (bdat.buf) PyBuffer_Release(&bdat);
    if (bao.buf) PyBuffer_Release(&bao);
    return NULL;
}

static PyObject *py_pseudotime_de_quadform_gamma(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *o_U, *o_M1, *o_M2, *o_Sp, *o_lam, *o_rn, *o_an;
    PyObject *o_so, *o_gsh, *o_gsc, *o_ep;
    int B, k, n_threads = 8;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOii|i",
                          &o_U, &o_M1, &o_M2, &o_Sp, &o_lam, &o_rn, &o_an,
                          &o_so, &o_gsh, &o_gsc, &o_ep, &B, &k, &n_threads)) {
        return NULL;
    }
    Py_buffer bU={0}, bM1={0}, bM2={0}, bSp={0}, blam={0}, brn={0}, ban={0};
    Py_buffer bso={0}, bgsh={0}, bgsc={0}, bep={0};
    if (sm_get_c_buf(o_U, &bU, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_M1, &bM1, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_M2, &bM2, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_Sp, &bSp, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_lam, &blam, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_rn, &brn, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_an, &ban, 0, 8) < 0) goto fail;
    if (sm_get_c_buf(o_so, &bso, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_gsh, &bgsh, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_gsc, &bgsc, 1, 8) < 0) goto fail;
    if (sm_get_c_buf(o_ep, &bep, 1, 8) < 0) goto fail;

    int64_t G = (int64_t)bU.shape[0];
    if (k < 1 || k > 64 || B < 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid k or B in pseudotime_de_quadform_gamma");
        goto fail;
    }
    ptde_quad_ctx ctx = {
        .U_all = (const double *)bU.buf,
        .M1_all = (const double *)bM1.buf,
        .M2_all = (const double *)bM2.buf,
        .S_pen = (const double *)bSp.buf,
        .lam_vec = (const double *)blam.buf,
        .r_null = (const double *)brn.buf,
        .alpha_null = (const double *)ban.buf,
        .stat_obs_out = (double *)bso.buf,
        .gamma_shape_out = (double *)bgsh.buf,
        .gamma_scale_out = (double *)bgsc.buf,
        .emp_pval_out = (double *)bep.buf,
        .G = G, .B = B, .k = k
    };
    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for(G, n_threads, 16, ptde_quad_worker, &ctx);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bU); PyBuffer_Release(&bM1); PyBuffer_Release(&bM2);
    PyBuffer_Release(&bSp); PyBuffer_Release(&blam); PyBuffer_Release(&brn); PyBuffer_Release(&ban);
    PyBuffer_Release(&bso); PyBuffer_Release(&bgsh); PyBuffer_Release(&bgsc); PyBuffer_Release(&bep);
    Py_RETURN_NONE;

fail:
    if (bU.buf) PyBuffer_Release(&bU);
    if (bM1.buf) PyBuffer_Release(&bM1);
    if (bM2.buf) PyBuffer_Release(&bM2);
    if (bSp.buf) PyBuffer_Release(&bSp);
    if (blam.buf) PyBuffer_Release(&blam);
    if (brn.buf) PyBuffer_Release(&brn);
    if (ban.buf) PyBuffer_Release(&ban);
    if (bso.buf) PyBuffer_Release(&bso);
    if (bgsh.buf) PyBuffer_Release(&bgsh);
    if (bgsc.buf) PyBuffer_Release(&bgsc);
    if (bep.buf) PyBuffer_Release(&bep);
    return NULL;
}

static PyMethodDef glm_gam_methods[] = {
    {"poisson_glm_warmstart_batch", py_poisson_glm_warmstart_batch, METH_VARARGS,
     "Batched 1-pass Poisson GLM warm-start over Z and U_vech."},
    {"mast_part1_bayesglm_batch", py_mast_part1_bayesglm_batch, METH_VARARGS,
     "Batched Cauchy-penalized (`bayesglm`) logistic IRLS for MAST Part 1 (full + null)."},
    {"mast_part2_ols_batch", py_mast_part2_ols_batch, METH_VARARGS,
     "Batched exact Cholesky OLS + principal submatrix null RSS for MAST Part 2."},
    {"mast_part2_woodbury_reml_eval", py_mast_part2_woodbury_reml_eval, METH_VARARGS,
     "Evaluate exact Woodbury-collapsed REML log-likelihood at arbitrary rho >= 0."},
    {"mast_part2_woodbury_reml_batch", py_mast_part2_woodbury_reml_batch, METH_VARARGS,
     "Batched Woodbury-collapsed REML LMM optimizer for MAST Part 2 random effects."},
    {"mast_part1_glmer_batch", py_mast_part1_glmer_batch, METH_VARARGS,
     "Batched donor-collapsed Laplace binomial GLMM for MAST Part 1 random effects."},
    {"nb_glmm_slab", py_nb_glmm_slab, METH_VARARGS,
     "Slabbed multi-donor NB-GLMM solver (mode 0=NEBULA-LN, 1=NEBULA-HL, 2=Laplace)."},
    {"tradeseq_nb_gam_slab", py_tradeseq_nb_gam_slab, METH_VARARGS,
     "Slabbed zero/nonzero-split penalized NB-GAM solver (`tradeSeq`) with <64 LUT."},
    {"null_nb_dispersion_slab", py_null_nb_dispersion_slab, METH_VARARGS,
     "Slabbed null NB dispersion estimator with <64 count-histogram LUT."},
    {"pseudotime_de_quadform_gamma", py_pseudotime_de_quadform_gamma, METH_VARARGS,
     "Batched NB-GAM score quadratic forms + per-gene Gamma MLE for PseudotimeDE."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef glm_gam_module = {
    PyModuleDef_HEAD_INIT,
    "_c_glm_gam",
    "C11 + Accelerate BLAS kernels for GLM, NB-GLMM, Hurdle, and Trajectory GAM DE.",
    -1,
    glm_gam_methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__c_glm_gam(void) {
    return PyModule_Create(&glm_gam_module);
}
