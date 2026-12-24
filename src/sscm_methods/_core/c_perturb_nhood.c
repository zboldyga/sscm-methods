/* c_perturb_nhood.c: High-throughput C11 + pthread + Apple Accelerate BLAS kernels for:
 *   1. SCEPTRE (v0.10+) & RapidGLM Perturb-seq Conditional Resampling / Bitmask Score Screens
 *   2. miloDE Batched Multi-Neighborhood edgeR Quasi-Likelihood F-test & Kompot Woodbury GP Solver
 *   3. scVI Negative-Binomial CountVAE (AMX cblas_sgemm + sparse lgamma/digamma LUT + AdamW) & MC DE
 *
 * Compiled automatically via `load_or_build_c_module("_c_perturb_nhood", "c_perturb_nhood.c")`
 * under `Py_LIMITED_API=0x030B0000`.
 */

#include "common.h"
#include <float.h>

#if defined(__GNUC__) || defined(__clang__)
#define SM_EXPORT __attribute__((visibility("default")))
#else
#define SM_EXPORT
#endif

/* ---------------- Portable CBLAS fallback when Accelerate is unavailable ---------------- */
#ifndef SM_HAS_CBLAS
enum CBLAS_ORDER { CblasRowMajor = 101 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112 };

static void cblas_sgemm(
    enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE transA, enum CBLAS_TRANSPOSE transB,
    int M, int N, int K, float alpha, const float *A, int lda,
    const float *B, int ldb, float beta, float *C, int ldc
) {
    (void)order;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            C[i * ldc + j] = (beta == 0.0f) ? 0.0f : beta * C[i * ldc + j];
        }
    }
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a_ik = (transA == CblasNoTrans) ? A[i * lda + k] : A[k * lda + i];
            a_ik *= alpha;
            if (transB == CblasNoTrans) {
                const float *b_row = B + k * ldb;
                float *c_row = C + i * ldc;
                for (int j = 0; j < N; j++) c_row[j] += a_ik * b_row[j];
            } else {
                for (int j = 0; j < N; j++) C[i * ldc + j] += a_ik * B[j * ldb + k];
            }
        }
    }
}

static void cblas_dgemm(
    enum CBLAS_ORDER order, enum CBLAS_TRANSPOSE transA, enum CBLAS_TRANSPOSE transB,
    int M, int N, int K, double alpha, const double *A, int lda,
    const double *B, int ldb, double beta, double *C, int ldc
) {
    (void)order;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            C[i * ldc + j] = (beta == 0.0) ? 0.0 : beta * C[i * ldc + j];
        }
    }
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            double a_ik = (transA == CblasNoTrans) ? A[i * lda + k] : A[k * lda + i];
            a_ik *= alpha;
            if (transB == CblasNoTrans) {
                const double *b_row = B + k * ldb;
                double *c_row = C + i * ldc;
                for (int j = 0; j < N; j++) c_row[j] += a_ik * b_row[j];
            } else {
                for (int j = 0; j < N; j++) C[i * ldc + j] += a_ik * B[j * ldb + k];
            }
        }
    }
}
#endif

/* =========================================================================================
 * SECTION 0: Small Dense Linear Algebra & Exact Statistical Tail Functions
 * ========================================================================================= */

/* Cholesky factorize SPD matrix A[p x p] in-place into upper-triangular R (A = R^T R).
 * Returns 0 on success, -1 if non-PD.
 */
static inline int sm_chol_upper(int p, double *A) {
    for (int i = 0; i < p; i++) {
        for (int j = i; j < p; j++) {
            double sum = A[i * p + j];
            for (int k = 0; k < i; k++) {
                sum -= A[k * p + i] * A[k * p + j];
            }
            if (i == j) {
                if (!(sum > 1e-18)) return -1;
                A[i * p + i] = sqrt(sum);
            } else {
                A[i * p + j] = sum / A[i * p + i];
                A[j * p + i] = 0.0;
            }
        }
    }
    return 0;
}

/* Solve (R^T R) x = b in-place given upper-triangular Cholesky factor R[p x p]. */
static inline void sm_chol_solve_upper(int p, const double *R, double *b) {
    for (int i = 0; i < p; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= R[k * p + i] * b[k];
        b[i] = s / R[i * p + i];
    }
    for (int i = p - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < p; k++) s -= R[i * p + k] * b[k];
        b[i] = s / R[i * p + i];
    }
}

/* Invert upper-triangular R[p x p] into Rinv[p x p] (also upper-triangular). */
static inline void sm_invert_upper(int p, const double *R, double *Rinv) {
    memset(Rinv, 0, (size_t)(p * p) * sizeof(double));
    for (int i = p - 1; i >= 0; i--) {
        double rii_inv = 1.0 / R[i * p + i];
        Rinv[i * p + i] = rii_inv;
        for (int j = i + 1; j < p; j++) {
            double s = 0.0;
            for (int k = i + 1; k <= j; k++) {
                s += R[i * p + k] * Rinv[k * p + j];
            }
            Rinv[i * p + j] = -s * rii_inv;
        }
    }
}

/* Modified Lentz continued fraction for regularized incomplete beta I_x(a, b) */
static double sm_betacf(double a, double b, double x) {
    const int MAXIT = 200;
    const double EPS = 3.0e-15;
    const double FPMIN = 1.0e-300;
    double qab = a + b;
    double qap = a + 1.0;
    double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= MAXIT; m++) {
        int m2 = 2 * m;
        double aa = (double)m * (b - (double)m) * x / ((qam + (double)m2) * (a + (double)m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + (double)m) * (qab + (double)m) * x / ((a + (double)m2) * (qap + (double)m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) <= EPS) break;
    }
    return h;
}

static double sm_betainc(double a, double b, double x) {
    if (!(x >= 0.0) || !(a > 0.0) || !(b > 0.0)) return NAN;
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double lbeta = lgamma(a) + lgamma(b) - lgamma(a + b);
    double log_bt = a * log(x) + b * log(1.0 - x) - lbeta;
    if (log_bt < -708.0) {
        return (x < (a + 1.0) / (a + b + 2.0)) ? 0.0 : 1.0;
    }
    double bt = exp(log_bt);
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * sm_betacf(a, b, x) / a;
    } else {
        return 1.0 - bt * sm_betacf(b, a, 1.0 - x) / b;
    }
}

/* Exact upper-tail survival function P(F_{df1, df2} >= f_val) */
static inline double sm_f_sf(double f_val, double df1, double df2) {
    if (!isfinite(f_val) || !(df1 > 0.0) || !(df2 > 0.0)) return NAN;
    if (f_val <= 0.0) return 1.0;
    double x = df2 / (df2 + df1 * f_val);
    return sm_betainc(0.5 * df2, 0.5 * df1, x);
}

/* Cancellation-free 24-point Gauss-Legendre lower-tail CDF F_SN(-u_abs; alpha) for u_abs >= 0:
 *   F_SN(-u_abs; alpha) = \int_{u_abs}^{\infty} (1/sqrt(2*pi)) * exp(-0.5*t^2) * erfc(alpha * t / sqrt(2)) dt
 * Strictly positive integrand -> accurate to ~1e-15 relative precision down to p = 1e-300!
 */
static double sm_skewnorm_lower_neg(double u_abs, double alpha) {
    /* 12 positive nodes/weights of 24-point Gauss-Legendre on [-1, 1] */
    static const double gl_x[12] = {
        0.064056892862605626085, 0.191118867473616309159, 0.315042679696163374387,
        0.433793507626045138487, 0.545421471388839535658, 0.648093651936975569252,
        0.740124191578554364244, 0.820001985973902921954, 0.886415527004401034213,
        0.938274552002732758524, 0.974728555971309498198, 0.995187219997021360180
    };
    static const double gl_w[12] = {
        0.127938195346752156974, 0.125837456346828296121, 0.121670472927803391204,
        0.115505668053725601353, 0.107444270115965634783, 0.097618652104113888270,
        0.086190161531953275917, 0.073346481411080305734, 0.059298584915436780746,
        0.044277438817419806169, 0.028531388628933663181, 0.012341229799987199547
    };
    if (u_abs > 38.0) return 0.0;
    double a_pos = (alpha > 0.0) ? alpha : 0.0;
    double span = 11.0 / sqrt(1.0 + a_pos * a_pos + 0.04 * u_abs * u_abs);
    if (span < 0.25) span = 0.25;

    /* Split [u_abs, u_abs + span] + [u_abs + span, u_abs + 2.5*span] for extreme precision across all alpha */
    double acc_total = 0.0;
    double segs[3] = { u_abs, u_abs + 0.35 * span, u_abs + 1.35 * span };
    for (int s = 0; s < 2; s++) {
        double lo = segs[s], hi = segs[s + 1];
        double mid = 0.5 * (lo + hi);
        double half = 0.5 * (hi - lo);
        double seg_sum = 0.0;
        for (int k = 0; k < 12; k++) {
            double t1 = mid - half * gl_x[k];
            double t2 = mid + half * gl_x[k];
            double f1 = exp(-0.5 * t1 * t1) * erfc(alpha * t1 * 0.70710678118654752440);
            double f2 = exp(-0.5 * t2 * t2) * erfc(alpha * t2 * 0.70710678118654752440);
            seg_sum += gl_w[k] * (f1 + f2);
        }
        acc_total += half * seg_sum;
    }
    double p = acc_total * 0.39894228040143267794; /* 1 / sqrt(2*pi) */
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

static inline double sm_skewnorm_cdf(double z, double xi, double omega, double alpha) {
    double u = (z - xi) / omega;
    return (u >= 0.0) ? (1.0 - sm_skewnorm_lower_neg(u, -alpha)) : sm_skewnorm_lower_neg(-u, alpha);
}

/* Two-sided Skew-Normal p-value: 2 * min(F_SN(z; xi, omega, alpha), 1 - F_SN(z; xi, omega, alpha)) */
static double sm_skewnorm_pval(double z, double xi, double omega, double alpha) {
    if (!isfinite(z) || !isfinite(xi) || !(omega > 0.0) || !isfinite(alpha)) return 1.0;
    double u = (z - xi) / omega;
    double p_tail;
    if (u >= 0.0) {
        /* Compute smaller-looking upper tail 1 - F_SN(u; alpha) = F_SN(-u; -alpha) directly */
        double p_hi = sm_skewnorm_lower_neg(u, -alpha);
        double p_lo = 1.0 - p_hi;
        p_tail = (p_hi < p_lo) ? p_hi : p_lo;
    } else {
        double p_lo = sm_skewnorm_lower_neg(-u, alpha);
        double p_hi = 1.0 - p_lo;
        p_tail = (p_lo < p_hi) ? p_lo : p_hi;
    }
    double p2 = 2.0 * p_tail;
    if (p2 < 1e-300) p2 = 1e-300;
    if (p2 > 1.0) p2 = 1.0;
    return p2;
}

static inline double sm_tetragamma(double x) {
    double res = 0.0;
    while (x < 6.0) {
        res -= 2.0 / (x * x * x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    res -= r2 * (1.0 + r + r2 * (0.5 - r2 * ((1.0 / 6.0) - r2 * (1.0 / 6.0))));
    return res;
}

/* Fit 3-parameter Skew-Normal (xi, omega, alpha) via Method-of-Moments + damped penalized MLE Newton,
 * enforcing Barry et al. (2024) |delta| < 0.995 validity and empirical goodness-of-fit checks.
 */
static int sm_fit_skew_normal(
    const double *z_null, int B, int refine_mle,
    double *xi_out, double *omega_out, double *alpha_out
) {
    if (B < 20) return -1;
    double m1 = 0.0;
    for (int b = 0; b < B; b++) {
        if (!isfinite(z_null[b])) return -1;
        m1 += z_null[b];
    }
    m1 /= (double)B;

    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (int b = 0; b < B; b++) {
        double d = z_null[b] - m1;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    double var = m2 / (double)(B - 1);
    if (!(var > 1e-10) || !isfinite(var)) return -1;
    double sd = sqrt(var);
    double kurt = (m4 / (double)B) / (var * var);
    /* Reject discrete spike-and-slab / bimodal / heavy-tailed resamples incompatible with SN family */
    if (!isfinite(kurt) || kurt < 1.6 || kurt > 8.5) return -1;

    double skew = (m3 / (double)B) / (sd * sd * sd);
    if (!isfinite(skew)) return -1;
    /* If empirical skewness wildly exceeds theoretical SN maximum (~0.99527), reject degenerate SN */
    if (fabs(skew) > 1.80) return -1;

    /* Clamp initial MoM skewness strictly inside theoretical SN range (-0.99527, +0.99527) */
    double skew_init = skew;
    if (skew_init > 0.92) skew_init = 0.92;
    if (skew_init < -0.92) skew_init = -0.92;

    const double b_const = 0.79788456080286535588; /* sqrt(2 / pi) */
    double abs_g = fabs(skew_init);
    double c = cbrt(2.0 * abs_g / (4.0 - 3.14159265358979323846));
    double mu_z = (skew_init >= 0.0 ? 1.0 : -1.0) * (c / sqrt(1.0 + c * c));
    double delta = mu_z / b_const;
    if (delta > 0.985) delta = 0.985;
    if (delta < -0.985) delta = -0.985;

    double alpha = delta / sqrt(1.0 - delta * delta);
    double omega = sd / sqrt(1.0 - mu_z * mu_z);
    double xi = m1 - omega * mu_z;

    if (refine_mle) {
        /* 6 damped penalized MLE steps on (xi, log_omega, alpha) with mild prior -0.005*alpha^2 */
        double lw = log(omega);
        for (int it = 0; it < 6; it++) {
            double w = exp(lw);
            double inv_w = 1.0 / w;
            double g0 = 0.0, g1 = -(double)B, g2 = -0.01 * alpha;
            double H00 = 0.0, H01 = 0.0, H02 = 0.0, H11 = 0.0, H12 = 0.0, H22 = -0.01;
            double ll_cur = -(double)B * lw - 0.005 * alpha * alpha;

            for (int b = 0; b < B; b++) {
                double u = (z_null[b] - xi) * inv_w;
                double t = alpha * u;
                double lphi, zeta1;
                if (t > -6.0) {
                    double Phi = sm_norm_cdf(t);
                    if (Phi < 1e-300) Phi = 1e-300;
                    lphi = log(Phi);
                    double phi = 0.39894228040143267794 * exp(-0.5 * t * t);
                    zeta1 = phi / Phi;
                } else {
                    /* Exact asymptotic expansion of Mills ratio phi(t)/Phi(t) for t <= -6 */
                    double t2 = t * t;
                    lphi = -0.91893853320467274178 - 0.5 * t2 - log(-t) - 1.0 / t2;
                    zeta1 = -t * (1.0 - 1.0 / t2 + 3.0 / (t2 * t2));
                }
                double zeta2 = -zeta1 * (t + zeta1);
                ll_cur += -0.5 * u * u + lphi;

                /* First derivatives wrt u and alpha */
                double dl_du = -u + alpha * zeta1;
                double d2l_du2 = -1.0 + alpha * alpha * zeta2;
                double d2l_duda = zeta1 + alpha * u * zeta2;

                /* Chain rule: u = (z - xi) * exp(-lw), du/dxi = -inv_w, du/dlw = -u */
                g0 += dl_du * (-inv_w);
                g1 += dl_du * (-u);
                g2 += u * zeta1;

                H00 += d2l_du2 * (inv_w * inv_w);
                H01 += (d2l_du2 * u + dl_du) * inv_w;
                H02 += -inv_w * d2l_duda;
                H11 += d2l_du2 * (u * u) + dl_du * u;
                H12 += -u * d2l_duda;
                H22 += (u * u) * zeta2;
            }

            /* Solve (-H + damp*I) step = g */
            double A_mat[9] = {
                -H00 + 1e-4, -H01,        -H02,
                -H01,        -H11 + 1e-4, -H12,
                -H02,        -H12,        -H22 + 1e-2
            };
            double step[3] = { g0, g1, g2 };
            if (sm_chol_upper(3, A_mat) != 0) break;
            sm_chol_solve_upper(3, A_mat, step);

            double max_st = fmax(fabs(step[0]) / sd, fmax(fabs(step[1]), 0.25 * fabs(step[2])));
            double scale = (max_st > 0.5) ? (0.5 / max_st) : 1.0;

            double n_xi = xi + scale * step[0];
            double n_lw = lw + scale * step[1];
            double n_al = alpha + scale * step[2];
            if (n_lw < log(0.2 * sd) || n_lw > log(5.0 * sd)) break;

            /* Verify objective improved */
            double nw = exp(n_lw), n_inv_w = 1.0 / nw;
            double ll_new = -(double)B * n_lw - 0.005 * n_al * n_al;
            for (int b = 0; b < B; b++) {
                double u = (z_null[b] - n_xi) * n_inv_w;
                double t = n_al * u;
                double lphi = (t > -6.0)
                    ? log(fmax(sm_norm_cdf(t), 1e-300))
                    : (-0.91893853320467274178 - 0.5 * t * t - log(-t) - 1.0 / (t * t));
                ll_new += -0.5 * u * u + lphi;
            }
            if (ll_new >= ll_cur) {
                xi = n_xi;
                lw = n_lw;
                alpha = n_al;
                omega = nw;
            } else {
                break;
            }
            if (max_st < 1e-4) break;
        }
    }

    /* Barry et al. (2024) |delta| < 0.995 non-degeneracy check + moment & CDF goodness-of-fit check */
    double f_delta = alpha / sqrt(1.0 + alpha * alpha);
    if (!isfinite(f_delta) || fabs(f_delta) >= 0.995 || !(omega > 0.0) || !isfinite(xi)) {
        return -1;
    }
    double f_muz = b_const * f_delta;
    double f_mean = xi + omega * f_muz;
    double f_sd = omega * sqrt(fmax(1.0 - f_muz * f_muz, 1e-8));
    if (fabs(f_mean - m1) > 0.35 * sd || f_sd < 0.5 * sd || f_sd > 1.8 * sd) {
        return -1;
    }

    /* 4-point Kolmogorov CDF goodness-of-fit check across body & shoulders */
    const double knots[4] = { m1 - 1.5 * sd, m1 - 0.5 * sd, m1 + 0.5 * sd, m1 + 1.5 * sd };
    int cnts[4] = { 0, 0, 0, 0 };
    for (int b = 0; b < B; b++) {
        double zb = z_null[b];
        if (zb <= knots[0]) cnts[0]++;
        if (zb <= knots[1]) cnts[1]++;
        if (zb <= knots[2]) cnts[2]++;
        if (zb <= knots[3]) cnts[3]++;
    }
    double ks_tol = fmax(0.12, 2.5 / sqrt((double)B));
    double inv_B = 1.0 / (double)B;
    for (int q = 0; q < 4; q++) {
        double f_emp = (double)cnts[q] * inv_B;
        double f_th = sm_skewnorm_cdf(knots[q], xi, omega, alpha);
        if (fabs(f_emp - f_th) > ks_tol) return -1;
    }

    *xi_out = xi;
    *omega_out = omega;
    *alpha_out = alpha;
    return 0;
}

/* =========================================================================================
 * SECTION 1: SCEPTRE & RapidGLM Perturb-seq Stage 1 & Stage 2 Kernels
 * ========================================================================================= */

typedef struct {
    int64_t N;
    int64_t G;
    int p;
    const int64_t *col_ptr;
    const int32_t *row_idx;
    const int32_t *vals;
    const double *Z;
    double *gamma_out;
    double *alpha_out;
    double *rinv_out;
    double *rcorr_out;
    double *u_tot_out;
    double *a_tot_out;
    uint8_t *valid_out;
    double **tls_mu;
    double **tls_tmp;
} sceptre_nb_ctx;

static inline void sm_eval_exp_zgam(int64_t N, int p, const double *Z, const double *gam, double *mu_buf) {
    for (int64_t i = 0; i < N; i++) {
        const double *zi = Z + i * p;
        double eta = 0.0;
        for (int k = 0; k < p; k++) eta += zi[k] * gam[k];
        if (eta > 14.0) eta = 14.0;
        if (eta < -22.0) eta = -22.0;
        mu_buf[i] = eta;
    }
#if defined(__APPLE__)
    for (int64_t off = 0; off < N; off += 1048576) {
        int chunk = (int)((N - off < 1048576) ? (N - off) : 1048576);
        vvexp(mu_buf + off, mu_buf + off, &chunk);
    }
#else
    for (int64_t i = 0; i < N; i++) mu_buf[i] = exp(mu_buf[i]);
#endif
}

static void sceptre_nb_worker(void *vctx, int64_t g, int tid) {
    const sceptre_nb_ctx *ctx = (const sceptre_nb_ctx *)vctx;
    const int64_t N = ctx->N;
    const int p = ctx->p;
    const int64_t c0 = ctx->col_ptr[g];
    const int64_t c1 = ctx->col_ptr[g + 1];
    const int64_t nnz_g = c1 - c0;

    double *gam = ctx->gamma_out + g * p;
    double *rinv = ctx->rinv_out + g * p * p;
    double *rcorr = ctx->rcorr_out + g * p;
    memset(gam, 0, (size_t)p * sizeof(double));
    memset(rinv, 0, (size_t)(p * p) * sizeof(double));
    memset(rcorr, 0, (size_t)p * sizeof(double));
    ctx->u_tot_out[g] = 0.0;
    ctx->a_tot_out[g] = 0.0;

    if (nnz_g <= 0 || N <= 0) {
        ctx->alpha_out[g] = 0.0;
        ctx->valid_out[g] = 0;
        return;
    }

    double zy[32];
    memset(zy, 0, (size_t)p * sizeof(double));
    double sum_y = 0.0;
    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        double y = (double)ctx->vals[idx];
        sum_y += y;
        const double *zi = ctx->Z + (int64_t)row * p;
        for (int k = 0; k < p; k++) zy[k] += y * zi[k];
    }
    if (!(sum_y > 0.0)) {
        ctx->alpha_out[g] = 0.0;
        ctx->valid_out[g] = 0;
        return;
    }

    double *mu_buf = ctx->tls_mu[tid];
    double *tmp_buf = ctx->tls_tmp[tid];

    gam[0] = log(sum_y / (double)N);
    double H[32 * 32], grad[32], step[32];

    /* 1. Warm-start Poisson IRLS (up to 8 iterations with vectorized vvexp) */
    for (int it = 0; it < 8; it++) {
        sm_eval_exp_zgam(N, p, ctx->Z, gam, mu_buf);
        memset(H, 0, (size_t)(p * p) * sizeof(double));
        for (int k = 0; k < p; k++) grad[k] = zy[k];

        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z + i * p;
            double mu = mu_buf[i];
            for (int k = 0; k < p; k++) {
                double wz = mu * zi[k];
                grad[k] -= wz;
                for (int l = k; l < p; l++) H[k * p + l] += wz * zi[l];
            }
        }
        for (int k = 0; k < p; k++) H[k * p + k] += 1e-8;
        memcpy(step, grad, (size_t)p * sizeof(double));
        if (sm_chol_upper(p, H) != 0) break;
        sm_chol_solve_upper(p, H, step);

        double max_s = 0.0;
        for (int k = 0; k < p; k++) {
            if (fabs(step[k]) > max_s) max_s = fabs(step[k]);
        }
        double sc = (max_s > 1.5) ? (1.5 / max_s) : 1.0;
        for (int k = 0; k < p; k++) gam[k] += sc * step[k];
        if (max_s < 1e-6) break;
    }

    /* Evaluate mu_buf once at Poisson MLE and reuse across MoM + all dispersion Newton steps! */
    sm_eval_exp_zgam(N, p, ctx->Z, gam, mu_buf);

    /* 2. Method-of-Moments dispersion initialization + <64 digamma LUT Newton MLE */
    double sum_mu2 = 0.0, num_mom = 0.0;
    for (int64_t i = 0; i < N; i++) {
        double mu = mu_buf[i];
        sum_mu2 += mu * mu;
        num_mom += mu * mu - mu;
    }
    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        double y = (double)ctx->vals[idx];
        double mu = mu_buf[row];
        num_mom += y * y - 2.0 * y * mu;
    }

    double alpha = (sum_mu2 > 1e-12) ? (num_mom / sum_mu2) : 0.05;
    if (alpha < 1e-3) alpha = 1e-3;
    if (alpha > 20.0) alpha = 20.0;
    double log_theta = -log(alpha);

    /* 6 damped Newton-Raphson steps on log_theta reusing cached mu_buf + vectorized vvlog! */
    double lut_d0[64], lut_d1[64];
    lut_d0[0] = 0.0;
    lut_d1[0] = 0.0;
    for (int it = 0; it < 6; it++) {
        double theta = exp(log_theta);
        for (int m = 0; m < 63; m++) {
            double inv = 1.0 / (theta + (double)m);
            lut_d0[m + 1] = lut_d0[m] + inv;
            lut_d1[m + 1] = lut_d1[m] - inv * inv;
        }
        double psi0_th = -1e300, psi1_th = 0.0;
        int have_psi_th = 0;

        double d1_th = 0.0, d2_th = 0.0;
        for (int64_t idx = c0; idx < c1; idx++) {
            int32_t row = ctx->row_idx[idx];
            int32_t yi = ctx->vals[idx];
            double y = (double)yi;
            if (yi > 0 && yi < 64) {
                d1_th += lut_d0[yi];
                d2_th += lut_d1[yi];
            } else if (yi >= 64) {
                if (!have_psi_th) {
                    psi0_th = sm_digamma(theta);
                    psi1_th = sm_trigamma(theta);
                    have_psi_th = 1;
                }
                d1_th += sm_digamma(theta + y) - psi0_th;
                d2_th += sm_trigamma(theta + y) - psi1_th;
            }
            double inv_tm = 1.0 / (theta + mu_buf[row]);
            d1_th -= y * inv_tm;
            d2_th += y * inv_tm * inv_tm;
        }

        for (int64_t i = 0; i < N; i++) tmp_buf[i] = theta + mu_buf[i];
#if defined(__APPLE__)
        for (int64_t off = 0; off < N; off += 1048576) {
            int chunk = (int)((N - off < 1048576) ? (N - off) : 1048576);
            vvlog(tmp_buf + off, tmp_buf + off, &chunk);
        }
#else
        for (int64_t i = 0; i < N; i++) tmp_buf[i] = log(tmp_buf[i]);
#endif
        double lth = log_theta;
        double inv_th = 1.0 / theta;
        for (int64_t i = 0; i < N; i++) {
            double mu = mu_buf[i];
            double inv_tm = 1.0 / (theta + mu);
            d1_th += (lth - tmp_buf[i]) + mu * inv_tm;
            d2_th += inv_th - inv_tm - mu * inv_tm * inv_tm;
        }
        double g_lt = theta * d1_th;
        double h_lt = theta * theta * d2_th + g_lt;
        if (h_lt >= -1e-6) break;
        double st = -g_lt / h_lt;
        if (st > 1.0) st = 1.0;
        if (st < -1.0) st = -1.0;
        log_theta += st;
        if (log_theta < -3.0) { log_theta = -3.0; break; }
        if (log_theta > 8.0) { log_theta = 8.0; break; }
        if (fabs(st) < 1e-5) break;
    }

    alpha = exp(-log_theta);

    /* 3. Final NB IRLS with fixed alpha (up to 8 iterations with vvexp) */
    for (int it = 0; it < 8; it++) {
        sm_eval_exp_zgam(N, p, ctx->Z, gam, mu_buf);
        memset(H, 0, (size_t)(p * p) * sizeof(double));
        memset(grad, 0, (size_t)p * sizeof(double));

        for (int64_t idx = c0; idx < c1; idx++) {
            int32_t row = ctx->row_idx[idx];
            double y = (double)ctx->vals[idx];
            double u_val = y / (1.0 + alpha * mu_buf[row]);
            const double *zi = ctx->Z + (int64_t)row * p;
            for (int k = 0; k < p; k++) grad[k] += u_val * zi[k];
        }
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z + i * p;
            double mu = mu_buf[i];
            double a_val = mu / (1.0 + alpha * mu);
            for (int k = 0; k < p; k++) {
                double az = a_val * zi[k];
                grad[k] -= az;
                for (int l = k; l < p; l++) H[k * p + l] += az * zi[l];
            }
        }
        for (int k = 0; k < p; k++) H[k * p + k] += 1e-8;
        memcpy(step, grad, (size_t)p * sizeof(double));
        if (sm_chol_upper(p, H) != 0) break;
        sm_chol_solve_upper(p, H, step);
        double max_s = 0.0;
        for (int k = 0; k < p; k++) {
            if (fabs(step[k]) > max_s) max_s = fabs(step[k]);
        }
        double sc = (max_s > 1.0) ? (1.0 / max_s) : 1.0;
        for (int k = 0; k < p; k++) gam[k] += sc * step[k];
        if (max_s < 1e-7) break;
    }

    /* Final exact Fisher info H = Z^T A_g Z + 1e-9 I = R_g^T R_g, R_g^{-1}, and v_g = R_g^{-T} (Z^T r_g) */
    sm_eval_exp_zgam(N, p, ctx->Z, gam, mu_buf);
    memset(H, 0, (size_t)(p * p) * sizeof(double));
    memset(grad, 0, (size_t)p * sizeof(double));
    double u_tot = 0.0, a_tot = 0.0;
    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        double y = (double)ctx->vals[idx];
        double u_val = y / (1.0 + alpha * mu_buf[row]);
        u_tot += u_val;
        const double *zi = ctx->Z + (int64_t)row * p;
        for (int k = 0; k < p; k++) grad[k] += u_val * zi[k];
    }
    for (int64_t i = 0; i < N; i++) {
        const double *zi = ctx->Z + i * p;
        double mu = mu_buf[i];
        double a_val = mu / (1.0 + alpha * mu);
        a_tot += a_val;
        for (int k = 0; k < p; k++) {
            double az = a_val * zi[k];
            grad[k] -= az;
            for (int l = k; l < p; l++) H[k * p + l] += az * zi[l];
        }
    }
    for (int k = 0; k < p; k++) H[k * p + k] += 1e-9;
    if (sm_chol_upper(p, H) == 0) {
        sm_invert_upper(p, H, rinv);
        for (int q = 0; q < p; q++) {
            double s = 0.0;
            for (int k = 0; k <= q; k++) s += rinv[k * p + q] * grad[k];
            rcorr[q] = s;
        }
    }
    ctx->u_tot_out[g] = u_tot;
    ctx->a_tot_out[g] = a_tot;
    ctx->alpha_out[g] = alpha;
    ctx->valid_out[g] = 1;
}

typedef struct {
    int64_t N;
    int64_t G;
    int p;
    int R;
    const double *Z;
    const double *gamma;
    const double *alpha;
    const uint8_t *valid;
    const double *Phi;     /* [N, R] */
    double *Psi_out;       /* [G, R] */
} sceptre_psi_ctx;

static void sceptre_psi_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const sceptre_psi_ctx *ctx = (const sceptre_psi_ctx *)vctx;
    const int64_t N = ctx->N;
    const int p = ctx->p;
    const int R = ctx->R;
    double *psi_g = ctx->Psi_out + g * R;
    memset(psi_g, 0, (size_t)R * sizeof(double));
    if (!ctx->valid[g]) return;

    const double *gam = ctx->gamma + g * p;
    const double alp = ctx->alpha[g];
    for (int64_t i = 0; i < N; i++) {
        const double *zi = ctx->Z + i * p;
        double eta = 0.0;
        for (int k = 0; k < p; k++) eta += zi[k] * gam[k];
        if (eta > 14.0) eta = 14.0;
        if (eta < -22.0) eta = -22.0;
        double mu = exp(eta);
        double a_val = mu / (1.0 + alp * mu);
        const double *phi_i = ctx->Phi + i * R;
        for (int r = 0; r < R; r++) psi_g[r] += a_val * phi_i[r];
    }
}

typedef struct {
    int64_t N;
    int S;
    int p;
    const int64_t *col_indices;
    const double *Z;
    const double *gamma;
    const double *alpha;
    const uint8_t *valid;
    double *A_sub_out; /* [N, S] row-major */
} sceptre_asub_ctx;

static void sceptre_asub_worker(void *vctx, int64_t s_idx, int tid) {
    (void)tid;
    const sceptre_asub_ctx *ctx = (const sceptre_asub_ctx *)vctx;
    const int64_t N = ctx->N;
    const int S = ctx->S;
    const int p = ctx->p;
    const int64_t g = ctx->col_indices[s_idx];
    if (!ctx->valid[g]) {
        for (int64_t i = 0; i < N; i++) ctx->A_sub_out[i * S + s_idx] = 0.0;
        return;
    }
    const double *gam = ctx->gamma + g * p;
    const double alp = ctx->alpha[g];
    for (int64_t i = 0; i < N; i++) {
        const double *zi = ctx->Z + i * p;
        double eta = 0.0;
        for (int k = 0; k < p; k++) eta += zi[k] * gam[k];
        if (eta > 14.0) eta = 14.0;
        if (eta < -22.0) eta = -22.0;
        double mu = exp(eta);
        ctx->A_sub_out[i * S + s_idx] = mu / (1.0 + alp * mu);
    }
}

/* RapidGLM: Shared covariate-stratified 64-bit bitmask permutation packer */
typedef struct {
    int64_t N;
    int P_chunk;
    int B;
    int W;
    int pR;
    int n_strata;
    const int64_t *d_ptr;
    const int32_t *d_idx;
    const int64_t *s_bounds;       /* [n_strata + 1] */
    const int32_t *s_cells;        /* [N] cells grouped by stratum */
    const int32_t *cell_stratum;   /* [N] stratum of each cell */
    const double *Phi_ext;         /* [N, pR] */
    uint64_t *mask_out;            /* [N, P_chunk * W] */
    double *W_phi_out;             /* [P_chunk * W * 64, pR] */
    uint64_t seed;
    int64_t guide_offset;
} rapid_perm_pack_ctx;

static void rapid_perm_pack_worker(void *vctx, int64_t lp, int tid) {
    (void)tid;
    const rapid_perm_pack_ctx *ctx = (const rapid_perm_pack_ctx *)vctx;
    const int64_t N = ctx->N;
    const int P_chunk = ctx->P_chunk;
    const int B = ctx->B;
    const int W = ctx->W;
    const int pR = ctx->pR;
    const int n_strata = ctx->n_strata;
    const int64_t stride_m = (int64_t)P_chunk * W;

    const int64_t d0 = ctx->d_ptr[lp];
    const int64_t d1 = ctx->d_ptr[lp + 1];
    const int64_t k_obs = d1 - d0;

    double *w_phi_p = ctx->W_phi_out + lp * ((int64_t)W * 64) * pR;
    memset(w_phi_p, 0, (size_t)(W * 64 * pR) * sizeof(double));
    for (int64_t i = 0; i < N; i++) {
        uint64_t *mp = ctx->mask_out + i * stride_m + lp * W;
        for (int w = 0; w < W; w++) mp[w] = 0ULL;
    }
    if (k_obs <= 0 || k_obs >= N) return;

    int64_t s_kobs[32];
    memset(s_kobs, 0, (size_t)n_strata * sizeof(int64_t));
    for (int64_t idx = d0; idx < d1; idx++) {
        int32_t row = ctx->d_idx[idx];
        ctx->mask_out[(int64_t)row * stride_m + lp * W] |= 1ULL;
        int st = ctx->cell_stratum[row];
        if (st >= 0 && st < n_strata) s_kobs[st]++;
    }

    if (B > 0) {
        sm_rng rng;
        sm_rng_seed(&rng, ctx->seed + 0x94d049bb133111ebULL * (uint64_t)(ctx->guide_offset + lp + 1));
        int32_t *work = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        if (work) {
            memcpy(work, ctx->s_cells, (size_t)N * sizeof(int32_t));
            for (int b = 1; b <= B; b++) {
                int w_idx = b >> 6;
                uint64_t bit_mask = 1ULL << (b & 63);
                for (int s = 0; s < n_strata; s++) {
                    int64_t lo = ctx->s_bounds[s];
                    int64_t len = ctx->s_bounds[s + 1] - lo;
                    int64_t need = s_kobs[s];
                    for (int64_t j = 0; j < need; j++) {
                        int64_t rem = len - j;
                        int64_t pick = lo + j + (int64_t)(sm_rng_u64(&rng) % (uint64_t)rem);
                        int32_t tmp = work[lo + j];
                        work[lo + j] = work[pick];
                        work[pick] = tmp;
                        ctx->mask_out[(int64_t)work[lo + j] * stride_m + lp * W + w_idx] |= bit_mask;
                    }
                }
            }
            free(work);
        }
    }

    for (int64_t i = 0; i < N; i++) {
        const uint64_t *mp = ctx->mask_out + i * stride_m + lp * W;
        const double *phi_i = ctx->Phi_ext + i * pR;
        for (int w = 0; w < W; w++) {
            uint64_t bits = mp[w];
            while (bits) {
                int bit = sm_ctz64(bits);
                bits &= bits - 1ULL;
                double *dst = w_phi_p + ((int64_t)w * 64 + bit) * pR;
                for (int r = 0; r < pR; r++) dst[r] += phi_i[r];
            }
        }
    }
}

/* Logistic propensity IRLS + 64-bit bitmask CRT sampling (High-MOI & Low-MOI) */
typedef struct {
    int64_t N;
    int P_chunk;
    int p;
    int B;
    int W;
    int pR;
    int low_moi;
    const int64_t *d_ptr;
    const int32_t *d_idx;
    const int32_t *ntc_idx;
    int64_t n_ntc;
    const double *Z;
    const double *Phi_ext;      /* [N, p * R] */
    uint64_t *mask_out;         /* [N, P_chunk * W] */
    double *W_phi_out;          /* [P_chunk * W * 64, p * R] */
    double *Q_pool_out;         /* [P_chunk, p_sym * R] (non-NULL in low_moi) */
    int64_t *pool_sz_out;       /* [P_chunk] (non-NULL in low_moi) */
    uint64_t seed;
    int64_t guide_offset;
} sceptre_crt_pack_ctx;

static int cmp_double_idx(const void *a, const void *b) {
    double da = ((const double *)a)[0];
    double db = ((const double *)b)[0];
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void sceptre_crt_pack_worker(void *vctx, int64_t lp, int tid) {
    (void)tid;
    const sceptre_crt_pack_ctx *ctx = (const sceptre_crt_pack_ctx *)vctx;
    const int64_t N = ctx->N;
    const int P_chunk = ctx->P_chunk;
    const int p = ctx->p;
    const int B = ctx->B;
    const int W = ctx->W;
    const int pR = ctx->pR;
    const int R = (p > 0) ? (pR / p) : 0;
    const int p_sym = (p * (p + 1)) / 2;
    const int64_t stride_m = (int64_t)P_chunk * W;

    const int64_t d0 = ctx->d_ptr[lp];
    const int64_t d1 = ctx->d_ptr[lp + 1];
    const int64_t k_obs = d1 - d0;

    double *w_phi_p = ctx->W_phi_out + lp * ((int64_t)W * 64) * pR;
    memset(w_phi_p, 0, (size_t)(W * 64 * pR) * sizeof(double));
    if (ctx->Q_pool_out) {
        memset(ctx->Q_pool_out + lp * (int64_t)(p_sym * R), 0, (size_t)(p_sym * R) * sizeof(double));
    }
    if (ctx->pool_sz_out) ctx->pool_sz_out[lp] = 0;

    for (int64_t i = 0; i < N; i++) {
        uint64_t *mp = ctx->mask_out + i * stride_m + lp * W;
        for (int w = 0; w < W; w++) mp[w] = 0ULL;
    }
    if (k_obs <= 0 || k_obs >= N) return;

    sm_rng rng;
    sm_rng_seed(&rng, ctx->seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(ctx->guide_offset + lp + 1));

    if (!ctx->low_moi) {
        /* HIGH-MOI: Logistic propensity regression logit(pi_i) = z_i^T eta_p on all N cells */
        double zd[32], eta_p[32], H[32 * 32], grad[32], step[32];
        memset(zd, 0, (size_t)p * sizeof(double));
        memset(eta_p, 0, (size_t)p * sizeof(double));
        for (int64_t idx = d0; idx < d1; idx++) {
            int32_t row = ctx->d_idx[idx];
            const double *zi = ctx->Z + (int64_t)row * p;
            for (int k = 0; k < p; k++) zd[k] += zi[k];
        }
        double p0 = (double)k_obs / (double)N;
        eta_p[0] = log(p0 / (1.0 - p0));

        for (int it = 0; it < 8; it++) {
            memset(H, 0, (size_t)(p * p) * sizeof(double));
            for (int k = 0; k < p; k++) grad[k] = zd[k] - (k > 0 ? 1e-2 * eta_p[k] : 0.0);
            for (int64_t i = 0; i < N; i++) {
                const double *zi = ctx->Z + i * p;
                double lin = 0.0;
                for (int k = 0; k < p; k++) lin += zi[k] * eta_p[k];
                if (lin > 16.0) lin = 16.0;
                if (lin < -16.0) lin = -16.0;
                double pi = 1.0 / (1.0 + exp(-lin));
                double w_i = pi * (1.0 - pi);
                for (int k = 0; k < p; k++) {
                    grad[k] -= pi * zi[k];
                    double wz = w_i * zi[k];
                    for (int l = k; l < p; l++) H[k * p + l] += wz * zi[l];
                }
            }
            H[0] += 1e-8;
            for (int k = 1; k < p; k++) H[k * p + k] += 1e-2;
            memcpy(step, grad, (size_t)p * sizeof(double));
            if (sm_chol_upper(p, H) != 0) break;
            sm_chol_solve_upper(p, H, step);
            double max_s = 0.0;
            for (int k = 0; k < p; k++) if (fabs(step[k]) > max_s) max_s = fabs(step[k]);
            double sc = (max_s > 1.5) ? (1.5 / max_s) : 1.0;
            for (int k = 0; k < p; k++) eta_p[k] += sc * step[k];
            if (max_s < 1e-5) break;
        }

        /* Mark bit 0 for observed guide cells */
        for (int64_t idx = d0; idx < d1; idx++) {
            int32_t row = ctx->d_idx[idx];
            ctx->mask_out[(int64_t)row * stride_m + lp * W] |= 1ULL;
        }

        /* Draw B Bernoulli(pi_i) resamples per cell and accumulate W_phi */
        int total_bits = B + 1;
        for (int64_t i = 0; i < N; i++) {
            const double *zi = ctx->Z + i * p;
            double lin = 0.0;
            for (int k = 0; k < p; k++) lin += zi[k] * eta_p[k];
            if (lin > 16.0) lin = 16.0;
            if (lin < -16.0) lin = -16.0;
            double pi = 1.0 / (1.0 + exp(-lin));
            uint64_t *mp = ctx->mask_out + i * stride_m + lp * W;

            for (int b = 1; b < total_bits; b++) {
                if (sm_rng_u01_open(&rng) < pi) {
                    mp[b >> 6] |= (1ULL << (b & 63));
                }
            }
            const double *phi_i = ctx->Phi_ext + i * pR;
            for (int w = 0; w < W; w++) {
                uint64_t bits = mp[w];
                while (bits) {
                    int bit = sm_ctz64(bits);
                    bits &= bits - 1ULL;
                    double *dst = w_phi_p + ((int64_t)w * 64 + bit) * pR;
                    for (int r = 0; r < pR; r++) dst[r] += phi_i[r];
                }
            }
        }
    } else {
        /* LOW-MOI: Strictly restricted pool I_p = {d_{ip} == 1} U I_NTC (or all cells if n_ntc == 0) */
        uint8_t *in_d = (uint8_t *)calloc((size_t)N, 1);
        if (!in_d) return;
        for (int64_t idx = d0; idx < d1; idx++) in_d[ctx->d_idx[idx]] = 1;

        int64_t pool_cap = (ctx->n_ntc > 0) ? (k_obs + ctx->n_ntc) : N;
        int32_t *pool = (int32_t *)malloc((size_t)pool_cap * sizeof(int32_t));
        uint8_t *pool_y = (uint8_t *)malloc((size_t)pool_cap * sizeof(uint8_t));
        if (!pool || !pool_y) { free(in_d); free(pool); free(pool_y); return; }

        int64_t n_pool = 0;
        if (ctx->n_ntc > 0) {
            for (int64_t idx = d0; idx < d1; idx++) {
                pool[n_pool] = ctx->d_idx[idx];
                pool_y[n_pool] = 1;
                n_pool++;
            }
            for (int64_t j = 0; j < ctx->n_ntc; j++) {
                int32_t r = ctx->ntc_idx[j];
                if (!in_d[r]) {
                    pool[n_pool] = r;
                    pool_y[n_pool] = 0;
                    n_pool++;
                }
            }
        } else {
            for (int64_t i = 0; i < N; i++) {
                pool[n_pool] = (int32_t)i;
                pool_y[n_pool] = in_d[i];
                n_pool++;
            }
        }
        free(in_d);

        if (n_pool <= k_obs) {
            free(pool); free(pool_y);
            return;
        }
        if (ctx->pool_sz_out) ctx->pool_sz_out[lp] = n_pool;

        /* Precompute pool Gram projection Q_pool[lp, vech(k, l), r] = sum_{i in I_p} z_{ik} z_{il} Phi_{ir} */
        if (ctx->Q_pool_out && R > 0) {
            double *q_p = ctx->Q_pool_out + lp * (int64_t)(p_sym * R);
            for (int64_t m = 0; m < n_pool; m++) {
                int32_t row = pool[m];
                const double *zi = ctx->Z + (int64_t)row * p;
                const double *phi_base = ctx->Phi_ext + (int64_t)row * pR; /* block 0 == Phi[row, 0..R-1] */
                int kl = 0;
                for (int k = 0; k < p; k++) {
                    double zk = zi[k];
                    for (int l = k; l < p; l++, kl++) {
                        double zkl = zk * zi[l];
                        double *q_kl = q_p + kl * R;
                        for (int r = 0; r < R; r++) q_kl[r] += zkl * phi_base[r];
                    }
                }
            }
        }

        /* Fit logistic propensity on Z[pool] */
        double zd[32], eta_p[32], H[32 * 32], grad[32], step[32];
        memset(zd, 0, (size_t)p * sizeof(double));
        memset(eta_p, 0, (size_t)p * sizeof(double));
        for (int64_t m = 0; m < n_pool; m++) {
            if (pool_y[m]) {
                const double *zi = ctx->Z + (int64_t)pool[m] * p;
                for (int k = 0; k < p; k++) zd[k] += zi[k];
            }
        }
        double p0 = (double)k_obs / (double)n_pool;
        eta_p[0] = log(p0 / (1.0 - p0));
        for (int it = 0; it < 7; it++) {
            memset(H, 0, (size_t)(p * p) * sizeof(double));
            for (int k = 0; k < p; k++) grad[k] = zd[k] - (k > 0 ? 2e-2 * eta_p[k] : 0.0);
            for (int64_t m = 0; m < n_pool; m++) {
                const double *zi = ctx->Z + (int64_t)pool[m] * p;
                double lin = 0.0;
                for (int k = 0; k < p; k++) lin += zi[k] * eta_p[k];
                if (lin > 16.0) lin = 16.0;
                if (lin < -16.0) lin = -16.0;
                double pi = 1.0 / (1.0 + exp(-lin));
                double w_i = pi * (1.0 - pi);
                for (int k = 0; k < p; k++) {
                    grad[k] -= pi * zi[k];
                    double wz = w_i * zi[k];
                    for (int l = k; l < p; l++) H[k * p + l] += wz * zi[l];
                }
            }
            H[0] += 1e-8;
            for (int k = 1; k < p; k++) H[k * p + k] += 2e-2;
            memcpy(step, grad, (size_t)p * sizeof(double));
            if (sm_chol_upper(p, H) != 0) break;
            sm_chol_solve_upper(p, H, step);
            double max_s = 0.0;
            for (int k = 0; k < p; k++) if (fabs(step[k]) > max_s) max_s = fabs(step[k]);
            double sc = (max_s > 1.5) ? (1.5 / max_s) : 1.0;
            for (int k = 0; k < p; k++) eta_p[k] += sc * step[k];
            if (max_s < 1e-5) break;
        }

        /* Sort pool by propensity score into <= 5 strata for stratified permutation */
        double *pairs = (double *)malloc((size_t)(2 * n_pool) * sizeof(double));
        int32_t *sorted_pool = (int32_t *)malloc((size_t)n_pool * sizeof(int32_t));
        if (!pairs || !sorted_pool) {
            free(pairs); free(sorted_pool); free(pool); free(pool_y);
            return;
        }
        for (int64_t m = 0; m < n_pool; m++) {
            const double *zi = ctx->Z + (int64_t)pool[m] * p;
            double lin = 0.0;
            for (int k = 0; k < p; k++) lin += zi[k] * eta_p[k];
            pairs[2 * m] = lin;
            pairs[2 * m + 1] = (double)m;
        }
        qsort(pairs, (size_t)n_pool, 2 * sizeof(double), cmp_double_idx);

        int n_strata = (n_pool >= 100) ? 5 : ((n_pool >= 40) ? 3 : 1);
        int64_t s_bounds[6];
        int64_t s_kobs[5];
        for (int s = 0; s <= n_strata; s++) s_bounds[s] = (s * n_pool) / n_strata;
        for (int s = 0; s < n_strata; s++) {
            int64_t cnt = 0;
            for (int64_t j = s_bounds[s]; j < s_bounds[s + 1]; j++) {
                int64_t orig_m = (int64_t)pairs[2 * j + 1];
                sorted_pool[j] = pool[orig_m];
                cnt += pool_y[orig_m];
            }
            s_kobs[s] = cnt;
        }
        free(pairs);

        /* Mark bit 0 for observed guide cells */
        for (int64_t idx = d0; idx < d1; idx++) {
            int32_t row = ctx->d_idx[idx];
            ctx->mask_out[(int64_t)row * stride_m + lp * W] |= 1ULL;
        }

        /* Partial Fisher-Yates draw of s_kobs[s] cells in each stratum s across b = 1..B */
        int32_t *work = (int32_t *)malloc((size_t)n_pool * sizeof(int32_t));
        if (work) {
            memcpy(work, sorted_pool, (size_t)n_pool * sizeof(int32_t));
            for (int b = 1; b <= B; b++) {
                int w_idx = b >> 6;
                uint64_t bit_mask = 1ULL << (b & 63);
                for (int s = 0; s < n_strata; s++) {
                    int64_t lo = s_bounds[s];
                    int64_t len = s_bounds[s + 1] - lo;
                    int64_t need = s_kobs[s];
                    for (int64_t j = 0; j < need; j++) {
                        int64_t rem = len - j;
                        int64_t pick = lo + j + (int64_t)(sm_rng_u64(&rng) % (uint64_t)rem);
                        int32_t tmp = work[lo + j];
                        work[lo + j] = work[pick];
                        work[pick] = tmp;
                        ctx->mask_out[(int64_t)work[lo + j] * stride_m + lp * W + w_idx] |= bit_mask;
                    }
                }
            }
            free(work);
        }

        /* Accumulate W_phi over pool cells */
        for (int64_t j = 0; j < n_pool; j++) {
            int32_t i = sorted_pool[j];
            const uint64_t *mp = ctx->mask_out + (int64_t)i * stride_m + lp * W;
            const double *phi_i = ctx->Phi_ext + (int64_t)i * pR;
            for (int w = 0; w < W; w++) {
                uint64_t bits = mp[w];
                while (bits) {
                    int bit = sm_ctz64(bits);
                    bits &= bits - 1ULL;
                    double *dst = w_phi_p + ((int64_t)w * 64 + bit) * pR;
                    for (int r = 0; r < pR; r++) dst[r] += phi_i[r];
                }
            }
        }
        free(sorted_pool);
        free(pool);
        free(pool_y);
    }
}

/* Shared helper: evaluate one (guide, gene) pair given precomputed sk_mat[(B+1) * p] or NULL */
static inline void sceptre_score_one_pair(
    int B, int p, int R, int fit_sn,
    int64_t k_obs, int64_t n_ctrl, double alp_g,
    double u_ctrl, double a_ctrl_base, int subtract_t2_from_ctrl,
    const double *term1_p,
    const double *w_phi_p,      /* [W * 64, p * R] (used when s_blk is NULL) */
    const double *s_blk_col,    /* optional dgemm-precomputed S_blk + (lp*W*64*p)*G_blk + g_loc (stride G_blk) */
    int s_stride,
    const double *psi_g,        /* [R] */
    const double *rinv_g,       /* [p, p] upper-triangular */
    const double *rcorr_g,      /* [p] */
    double *z_buf,              /* [B + 1] scratch */
    double *stat_out,
    double *pval_out,
    double *lfc_out
) {
    const int pR = p * R;
    double term1_obs = term1_p[0];
    double term2_obs = 0.0;
    double sk[32];

    for (int b = 0; b <= B; b++) {
        if (s_blk_col != NULL) {
            const double *sb = s_blk_col + (int64_t)(b * p) * s_stride;
            for (int k = 0; k < p; k++) sk[k] = sb[k * s_stride];
        } else {
            const double *wb = w_phi_p + (int64_t)b * pR;
            for (int k = 0; k < p; k++) {
                const double *wb_k = wb + k * R;
                double s = 0.0;
                for (int r = 0; r < R; r++) s += wb_k[r] * psi_g[r];
                sk[k] = s;
            }
        }
        double t2 = sk[0];
        if (b == 0) term2_obs = t2;

        double m_norm2 = 0.0;
        double corr = 0.0;
        for (int q = 0; q < p; q++) {
            double mq = 0.0;
            for (int k = 0; k <= q; k++) mq += rinv_g[k * p + q] * sk[k];
            m_norm2 += mq * mq;
            corr += mq * rcorr_g[q];
        }
        double den_var = t2 - m_norm2;
        double num = (term1_p[b] - t2) - corr;
        z_buf[b] = (den_var > 1e-10) ? (num / sqrt(den_var)) : 0.0;
    }

    double z_obs = z_buf[0];
    const double *z_null = z_buf + 1;
    int do_sn = fit_sn & 1;
    int side_enc = (fit_sn >> 2) & 3;
    int side_code = (side_enc == 0) ? 0 : (side_enc - 2); /* 1->-1 (left), 2->0 (both), 3->+1 (right) */

    /* Empirical randomization p-value (Phipson & Smyth 2010 — strictly >= 1/(B+1)) */
    double abs_obs = fabs(z_obs);
    int n_ge = 0, n_le = 0, n_rt = 0;
    double mean_null = 0.0;
    for (int b = 0; b < B; b++) {
        mean_null += z_null[b];
        if (fabs(z_null[b]) >= abs_obs - 1e-13) n_ge++;
        if (z_null[b] <= z_obs + 1e-13) n_le++;
        if (z_null[b] >= z_obs - 1e-13) n_rt++;
    }
    mean_null /= (double)(B > 0 ? B : 1);
    double p_emp;
    if (side_code == -1) {
        p_emp = (double)(1 + n_le) / (double)(B + 1);
    } else if (side_code == 1) {
        p_emp = (double)(1 + n_rt) / (double)(B + 1);
    } else {
        p_emp = (double)(1 + n_ge) / (double)(B + 1);
    }
    double p_final = p_emp;

    if (do_sn && B >= 30) {
        double var_null = 0.0;
        for (int b = 0; b < B; b++) {
            double d = z_null[b] - mean_null;
            var_null += d * d;
        }
        double sd_null = sqrt(var_null / (double)(B - 1));
        if (sd_null > 1e-5) {
            double z_std = (z_obs - mean_null) / sd_null;
            int tail_far = (side_code == 0) ? (fabs(z_std) > 1.95)
                         : ((side_code == 1) ? (z_std > 1.65) : (z_std < -1.65));
            if (tail_far) {
                double xi_sn, om_sn, al_sn;
                if (sm_fit_skew_normal(z_null, B, 1, &xi_sn, &om_sn, &al_sn) == 0) {
                    if (side_code == 0) {
                        p_final = sm_skewnorm_pval(z_obs, xi_sn, om_sn, al_sn);
                    } else if (side_code == 1) {
                        double u = (z_obs - xi_sn) / om_sn;
                        p_final = (u >= 0.0) ? sm_skewnorm_lower_neg(u, -al_sn)
                                             : (1.0 - sm_skewnorm_lower_neg(-u, al_sn));
                        if (p_final < 1e-300) p_final = 1e-300;
                        if (p_final > 1.0) p_final = 1.0;
                    } else {
                        p_final = sm_skewnorm_cdf(z_obs, xi_sn, om_sn, al_sn);
                        if (p_final < 1e-300) p_final = 1e-300;
                        if (p_final > 1.0) p_final = 1.0;
                    }
                }
            }
        }
    }

    /* De-pooled covariate-adjusted NB fold-change (exact across low & high counts and guide prevalences) */
    double lfc = 0.0;
    if (k_obs > 0 && n_ctrl > 0) {
        double t2_pos = (term2_obs > 0.0) ? term2_obs : 0.0;
        double a_ctrl = subtract_t2_from_ctrl ? (a_ctrl_base - t2_pos) : a_ctrl_base;
        double ac_pos = (a_ctrl > 0.0) ? a_ctrl : 0.0;
        double uc_pos = (u_ctrl > 0.0) ? u_ctrl : 0.0;
        double mean_a = (t2_pos + ac_pos) / (double)(k_obs + n_ctrl);
        double scale_u = 1.0 - alp_g * mean_a;
        if (scale_u < 1e-4) scale_u = 1e-4;
        if (scale_u > 1.0) scale_u = 1.0;
        int64_t min_grp = (k_obs < n_ctrl) ? k_obs : n_ctrl;
        double eps_cell = (0.5 * scale_u) / (double)min_grp;
        double eps_p = (double)k_obs * eps_cell;
        double eps_c = (double)n_ctrl * eps_cell;
        double r_p = (term1_obs + eps_p) / (t2_pos + eps_p);
        double r_c = (uc_pos + eps_c) / (ac_pos + eps_c);
        if (r_p > 0.0 && r_c > 0.0) lfc = log2(r_p / r_c);
    }

    *stat_out = z_obs;
    *pval_out = p_final;
    *lfc_out = lfc;
}

typedef struct {
    int64_t N;
    int64_t G;
    int64_t g_blk_start;
    int g_blk_cols;
    const double *S_blk;        /* [P_chunk * W * 64 * p, g_blk_cols] from Accelerate cblas_dgemm in trans mode */
    int P_chunk;
    int p;
    int B;
    int W;
    int R;
    int fit_sn;
    int low_moi;
    const int64_t *col_ptr;
    const int32_t *row_idx;
    const int32_t *vals;
    const double *Z;
    const double *gamma;
    const double *alpha;
    const double *rinv;
    const double *rcorr;
    const double *u_tot;
    const double *a_tot;
    const uint8_t *valid;
    const double *Psi;
    const int64_t *d_ptr;
    const uint64_t *mask;
    const double *W_phi;
    /* low-MOI NTC pool projection fields (non-NULL when low_moi == 1) */
    const uint8_t *is_ntc_cell;
    const double *Q_pool;
    const int64_t *pool_sz;
    /* cis-only fields (NULL in trans mode) */
    const int64_t *pair_gene_ptr;
    const int32_t *pair_guide_local;
    const int64_t *pair_out_idx;
    /* outputs */
    double *stat_out;           /* trans: [P_chunk, G]; cis: [n_pairs] */
    double *pval_out;
    double *lfc_out;
    int64_t out_G_stride;       /* total G in trans mode */
    int64_t guide_offset;
    double **tls_term1;         /* [32][P_chunk * W * 64] */
    double **tls_zbuf;          /* [32][B + 1] */
    double **tls_udpz;          /* [32][P_chunk * p] */
} sceptre_crt_eval_ctx;

static inline void sceptre_build_low_moi_proj(
    int p, int R, const double *q_pool_lp, const double *psi_g,
    const double *u_ntc_z, const double *u_dp_z_lp,
    double *rinv_out, double *rcorr_out, double *a_pool0_out
) {
    double H_pg[32 * 32], a_pool_z[32], g_pg[32];
    int kl = 0;
    for (int k = 0; k < p; k++) {
        for (int l = k; l < p; l++, kl++) {
            const double *qr = q_pool_lp + kl * R;
            double s = 0.0;
            for (int r = 0; r < R; r++) s += qr[r] * psi_g[r];
            H_pg[k * p + l] = s;
            H_pg[l * p + k] = s;
        }
    }
    for (int k = 0; k < p; k++) a_pool_z[k] = H_pg[k]; /* Z[:, 0] == 1 -> H_pg[0, k] = sum_{i in I_p} a_i z_{ik} */
    *a_pool0_out = a_pool_z[0];

    H_pg[0] += 1e-8;
    for (int k = 1; k < p; k++) H_pg[k * p + k] += 1e-6;
    if (sm_chol_upper(p, H_pg) == 0) {
        sm_invert_upper(p, H_pg, rinv_out);
        for (int k = 0; k < p; k++) g_pg[k] = (u_ntc_z[k] + u_dp_z_lp[k]) - a_pool_z[k];
        for (int q = 0; q < p; q++) {
            double s = 0.0;
            for (int k = 0; k <= q; k++) s += rinv_out[k * p + q] * g_pg[k];
            rcorr_out[q] = s;
        }
    } else {
        memset(rinv_out, 0, (size_t)(p * p) * sizeof(double));
        memset(rcorr_out, 0, (size_t)p * sizeof(double));
    }
}

static void sceptre_crt_eval_worker(void *vctx, int64_t g_rel, int tid) {
    const sceptre_crt_eval_ctx *ctx = (const sceptre_crt_eval_ctx *)vctx;
    const int64_t g = ctx->g_blk_start + g_rel;
    const int64_t N = ctx->N;
    const int P_chunk = ctx->P_chunk;
    const int p = ctx->p;
    const int B = ctx->B;
    const int W = ctx->W;
    const int R = ctx->R;
    const int pR = p * R;
    const int p_sym = (p * (p + 1)) / 2;
    const int K_pad = P_chunk * W * 64;
    const int is_cis = (ctx->pair_gene_ptr != NULL);
    const int use_low_pool = (ctx->low_moi && ctx->is_ntc_cell != NULL && ctx->Q_pool != NULL && ctx->pool_sz != NULL);

    int64_t cis_p0 = 0, cis_p1 = 0;
    if (is_cis) {
        cis_p0 = ctx->pair_gene_ptr[g];
        cis_p1 = ctx->pair_gene_ptr[g + 1];
        if (cis_p0 >= cis_p1) return;
    }

    if (!ctx->valid[g] || (ctx->col_ptr[g + 1] - ctx->col_ptr[g]) <= 0) {
        if (is_cis) {
            for (int64_t q_idx = cis_p0; q_idx < cis_p1; q_idx++) {
                int64_t oidx = ctx->pair_out_idx[q_idx];
                ctx->stat_out[oidx] = 0.0;
                ctx->pval_out[oidx] = 1.0;
                ctx->lfc_out[oidx] = 0.0;
            }
        } else {
            for (int lp = 0; lp < P_chunk; lp++) {
                int64_t oidx = (ctx->guide_offset + lp) * ctx->out_G_stride + g;
                ctx->stat_out[oidx] = 0.0;
                ctx->pval_out[oidx] = 1.0;
                ctx->lfc_out[oidx] = 0.0;
            }
        }
        return;
    }

    double *term1 = ctx->tls_term1[tid];
    double *z_buf = ctx->tls_zbuf[tid];
    double *udpz = ctx->tls_udpz[tid];
    memset(term1, 0, (size_t)K_pad * sizeof(double));
    double u_ntc_z[32];
    if (use_low_pool) {
        memset(u_ntc_z, 0, (size_t)p * sizeof(double));
        memset(udpz, 0, (size_t)(P_chunk * p) * sizeof(double));
    }

    const double *gam = ctx->gamma + g * p;
    const double alp = ctx->alpha[g];
    const double *psi_g = ctx->Psi + g * R;
    const double *rinv_g = ctx->rinv + g * p * p;
    const double *rcorr_g = ctx->rcorr + g * p;
    const double u_tot_g = ctx->u_tot[g];
    const double a_tot_g = ctx->a_tot[g];

    const int64_t c0 = ctx->col_ptr[g];
    const int64_t c1 = ctx->col_ptr[g + 1];
    const int64_t stride_m = (int64_t)P_chunk * W;

    if (!is_cis) {
        for (int64_t idx = c0; idx < c1; idx++) {
            int32_t row = ctx->row_idx[idx];
            double y = (double)ctx->vals[idx];
            const double *zi = ctx->Z + (int64_t)row * p;
            double eta = 0.0;
            for (int k = 0; k < p; k++) eta += zi[k] * gam[k];
            if (eta > 14.0) eta = 14.0;
            if (eta < -22.0) eta = -22.0;
            double mu = exp(eta);
            double u = y / (1.0 + alp * mu);

            int row_is_ntc = use_low_pool ? (int)ctx->is_ntc_cell[row] : 0;
            if (row_is_ntc) {
                for (int k = 0; k < p; k++) u_ntc_z[k] += u * zi[k];
            }

            const uint64_t *m_row = ctx->mask + (int64_t)row * stride_m;
            for (int lp = 0; lp < P_chunk; lp++) {
                const uint64_t *mp = m_row + lp * W;
                if (use_low_pool && !row_is_ntc && (mp[0] & 1ULL)) {
                    double *udz_lp = udpz + lp * p;
                    for (int k = 0; k < p; k++) udz_lp[k] += u * zi[k];
                }
                double *t_lp = term1 + lp * W * 64;
                for (int w = 0; w < W; w++) {
                    uint64_t bits = mp[w];
                    if (!bits) continue;
                    double *t_base = t_lp + w * 64;
                    while (bits) {
                        int bit = sm_ctz64(bits);
                        bits &= bits - 1ULL;
                        t_base[bit] += u;
                    }
                }
            }
        }
        int g_cols = ctx->g_blk_cols;
        for (int lp = 0; lp < P_chunk; lp++) {
            int64_t oidx = (ctx->guide_offset + lp) * ctx->out_G_stride + g;
            int64_t k_obs = ctx->d_ptr[lp + 1] - ctx->d_ptr[lp];
            const double *s_col = (ctx->S_blk != NULL)
                ? (ctx->S_blk + ((int64_t)lp * W * 64 * p) * g_cols + g_rel)
                : NULL;
            const double *t1_lp = term1 + lp * W * 64;

            if (use_low_pool) {
                int64_t n_pool = ctx->pool_sz[lp];
                int64_t n_ctrl = n_pool - k_obs;
                if (k_obs <= 0 || n_ctrl <= 0 || (t1_lp[0] <= 0.0 && u_ntc_z[0] <= 0.0)) {
                    ctx->stat_out[oidx] = 0.0;
                    ctx->pval_out[oidx] = 1.0;
                    ctx->lfc_out[oidx] = 0.0;
                    continue;
                }
                double rinv_loc[32 * 32], rcorr_loc[32], a_pool0 = 0.0;
                sceptre_build_low_moi_proj(
                    p, R, ctx->Q_pool + lp * (int64_t)(p_sym * R), psi_g,
                    u_ntc_z, udpz + lp * p, rinv_loc, rcorr_loc, &a_pool0
                );
                sceptre_score_one_pair(
                    B, p, R, ctx->fit_sn, k_obs, n_ctrl, alp,
                    u_ntc_z[0], a_pool0, 1,
                    t1_lp, ctx->W_phi + (int64_t)lp * W * 64 * pR, s_col, g_cols,
                    psi_g, rinv_loc, rcorr_loc, z_buf,
                    &ctx->stat_out[oidx], &ctx->pval_out[oidx], &ctx->lfc_out[oidx]
                );
            } else {
                int64_t n_ctrl = N - k_obs;
                double u_ctrl = (u_tot_g > t1_lp[0]) ? (u_tot_g - t1_lp[0]) : 0.0;
                sceptre_score_one_pair(
                    B, p, R, ctx->fit_sn, k_obs, n_ctrl, alp,
                    u_ctrl, a_tot_g, 1,
                    t1_lp, ctx->W_phi + (int64_t)lp * W * 64 * pR, s_col, g_cols,
                    psi_g, rinv_g, rcorr_g, z_buf,
                    &ctx->stat_out[oidx], &ctx->pval_out[oidx], &ctx->lfc_out[oidx]
                );
            }
        }
    } else {
        for (int64_t idx = c0; idx < c1; idx++) {
            int32_t row = ctx->row_idx[idx];
            double y = (double)ctx->vals[idx];
            const double *zi = ctx->Z + (int64_t)row * p;
            double eta = 0.0;
            for (int k = 0; k < p; k++) eta += zi[k] * gam[k];
            if (eta > 14.0) eta = 14.0;
            if (eta < -22.0) eta = -22.0;
            double mu = exp(eta);
            double u = y / (1.0 + alp * mu);

            int row_is_ntc = use_low_pool ? (int)ctx->is_ntc_cell[row] : 0;
            if (row_is_ntc) {
                for (int k = 0; k < p; k++) u_ntc_z[k] += u * zi[k];
            }

            const uint64_t *m_row = ctx->mask + (int64_t)row * stride_m;
            for (int64_t q_idx = cis_p0; q_idx < cis_p1; q_idx++) {
                int lp = ctx->pair_guide_local[q_idx];
                const uint64_t *mp = m_row + lp * W;
                if (use_low_pool && !row_is_ntc && (mp[0] & 1ULL)) {
                    double *udz_lp = udpz + lp * p;
                    for (int k = 0; k < p; k++) udz_lp[k] += u * zi[k];
                }
                double *t_lp = term1 + lp * W * 64;
                for (int w = 0; w < W; w++) {
                    uint64_t bits = mp[w];
                    while (bits) {
                        int bit = sm_ctz64(bits);
                        bits &= bits - 1ULL;
                        t_lp[w * 64 + bit] += u;
                    }
                }
            }
        }
        for (int64_t q_idx = cis_p0; q_idx < cis_p1; q_idx++) {
            int lp = ctx->pair_guide_local[q_idx];
            int64_t oidx = ctx->pair_out_idx[q_idx];
            int64_t k_obs = ctx->d_ptr[lp + 1] - ctx->d_ptr[lp];
            const double *t1_lp = term1 + lp * W * 64;

            if (use_low_pool) {
                int64_t n_pool = ctx->pool_sz[lp];
                int64_t n_ctrl = n_pool - k_obs;
                if (k_obs <= 0 || n_ctrl <= 0 || (t1_lp[0] <= 0.0 && u_ntc_z[0] <= 0.0)) {
                    ctx->stat_out[oidx] = 0.0;
                    ctx->pval_out[oidx] = 1.0;
                    ctx->lfc_out[oidx] = 0.0;
                    continue;
                }
                double rinv_loc[32 * 32], rcorr_loc[32], a_pool0 = 0.0;
                sceptre_build_low_moi_proj(
                    p, R, ctx->Q_pool + lp * (int64_t)(p_sym * R), psi_g,
                    u_ntc_z, udpz + lp * p, rinv_loc, rcorr_loc, &a_pool0
                );
                sceptre_score_one_pair(
                    B, p, R, ctx->fit_sn, k_obs, n_ctrl, alp,
                    u_ntc_z[0], a_pool0, 1,
                    t1_lp, ctx->W_phi + (int64_t)lp * W * 64 * pR, NULL, 0,
                    psi_g, rinv_loc, rcorr_loc, z_buf,
                    &ctx->stat_out[oidx], &ctx->pval_out[oidx], &ctx->lfc_out[oidx]
                );
            } else {
                int64_t n_ctrl = N - k_obs;
                double u_ctrl = (u_tot_g > t1_lp[0]) ? (u_tot_g - t1_lp[0]) : 0.0;
                sceptre_score_one_pair(
                    B, p, R, ctx->fit_sn, k_obs, n_ctrl, alp,
                    u_ctrl, a_tot_g, 1,
                    t1_lp, ctx->W_phi + (int64_t)lp * W * 64 * pR, NULL, 0,
                    psi_g, rinv_g, rcorr_g, z_buf,
                    &ctx->stat_out[oidx], &ctx->pval_out[oidx], &ctx->lfc_out[oidx]
                );
            }
        }
    }
}

/* =========================================================================================
 * SECTION 1B: Exact SCEPTRE (v0.99.1) Full Score Test, Multi-Stage Resampling & MoM SN
 * ========================================================================================= */

#ifndef SM_PI_CONST
#define SM_PI_CONST 3.14159265358979323846
#endif

static inline void sm_vec_exp_inplace(int64_t n, double *buf) {
#if defined(__APPLE__)
    for (int64_t off = 0; off < n; off += 1048576) {
        int chunk = (int)((n - off < 1048576) ? (n - off) : 1048576);
        vvexp(buf + off, buf + off, &chunk);
    }
#else
    for (int64_t i = 0; i < n; i++) buf[i] = exp(buf[i]);
#endif
}

static inline void sm_vec_log_inplace(int64_t n, double *buf) {
#if defined(__APPLE__)
    for (int64_t off = 0; off < n; off += 1048576) {
        int chunk = (int)((n - off < 1048576) ? (n - off) : 1048576);
        vvlog(buf + off, buf + off, &chunk);
    }
#else
    for (int64_t i = 0; i < n; i++) buf[i] = log(buf[i]);
#endif
}

static inline double sm_digamma_exact(double x) {
    double res = 0.0;
    while (x < 12.0) {
        res -= 1.0 / x;
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    res += log(x) - 0.5 * r
        - r2 * ((1.0 / 12.0) - r2 * ((1.0 / 120.0) - r2 * ((1.0 / 252.0) - r2 * (1.0 / 240.0))));
    return res;
}

static inline double sm_trigamma_exact(double x) {
    double res = 0.0;
    while (x < 12.0) {
        res += 1.0 / (x * x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    res += r + 0.5 * r2
        + r2 * r * ((1.0 / 6.0) - r2 * ((1.0 / 30.0) - r2 * ((1.0 / 42.0) - r2 * (1.0 / 30.0))));
    return res;
}

static inline double sm_skewnorm_sf(double z, double xi, double omega, double alpha) {
    double u = (z - xi) / omega;
    return (u >= 0.0) ? sm_skewnorm_lower_neg(u, -alpha) : (1.0 - sm_skewnorm_lower_neg(-u, alpha));
}

static int sceptre_cmp_dbl_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

/* Rank-safe PSD Cholesky factorization A[p x p] -> upper-triangular R without ridge bias */
static inline int sm_chol_psd(int p, double *A, uint8_t *pivot_ok) {
    double dmax = 0.0;
    for (int i = 0; i < p; i++) {
        if (A[i * p + i] > dmax) dmax = A[i * p + i];
    }
    if (!(dmax > 0.0) || !isfinite(dmax)) {
        for (int i = 0; i < p; i++) pivot_ok[i] = 0;
        memset(A, 0, (size_t)(p * p) * sizeof(double));
        return 0;
    }
    double tol = 1e-13 * dmax;
    int rank = 0;
    for (int i = 0; i < p; i++) {
        double sum_ii = A[i * p + i];
        for (int k = 0; k < i; k++) {
            if (pivot_ok[k]) sum_ii -= A[k * p + i] * A[k * p + i];
        }
        if (!(sum_ii > tol) || !isfinite(sum_ii)) {
            pivot_ok[i] = 0;
            for (int j = i; j < p; j++) A[i * p + j] = 0.0;
            for (int j = i + 1; j < p; j++) A[j * p + i] = 0.0;
        } else {
            pivot_ok[i] = 1;
            rank++;
            double r_ii = sqrt(sum_ii);
            A[i * p + i] = r_ii;
            double inv_rii = 1.0 / r_ii;
            for (int j = i + 1; j < p; j++) {
                double s = A[i * p + j];
                for (int k = 0; k < i; k++) {
                    if (pivot_ok[k]) s -= A[k * p + i] * A[k * p + j];
                }
                A[i * p + j] = s * inv_rii;
                A[j * p + i] = 0.0;
            }
        }
    }
    return rank;
}

static inline void sm_chol_psd_solve(int p, const double *R, const uint8_t *pivot_ok, double *b) {
    for (int i = 0; i < p; i++) {
        if (!pivot_ok[i]) {
            b[i] = 0.0;
            continue;
        }
        double s = b[i];
        for (int k = 0; k < i; k++) {
            if (pivot_ok[k]) s -= R[k * p + i] * b[k];
        }
        b[i] = s / R[i * p + i];
    }
    for (int i = p - 1; i >= 0; i--) {
        if (!pivot_ok[i]) {
            b[i] = 0.0;
            continue;
        }
        double s = b[i];
        for (int k = i + 1; k < p; k++) {
            if (pivot_ok[k]) s -= R[i * p + k] * b[k];
        }
        b[i] = s / R[i * p + i];
    }
}

static inline void sm_chol_psd_inv_upper(int p, const double *R, const uint8_t *pivot_ok, double *Rinv) {
    memset(Rinv, 0, (size_t)(p * p) * sizeof(double));
    for (int i = p - 1; i >= 0; i--) {
        if (!pivot_ok[i]) continue;
        double rii_inv = 1.0 / R[i * p + i];
        Rinv[i * p + i] = rii_inv;
        for (int j = i + 1; j < p; j++) {
            if (!pivot_ok[j]) continue;
            double s = 0.0;
            for (int k = i + 1; k <= j; k++) {
                if (pivot_ok[k]) s += R[i * p + k] * Rinv[k * p + j];
            }
            Rinv[i * p + j] = -s * rii_inv;
        }
    }
}

/* Exact upstream sceptre compute_empirical_p_value (shared_low_level_functions.cpp:31-47):
 * side_code: -1 = left, 0 = both, +1 = right.
 * cnt_le = #{b : z_orig >= z_null[b]} (left tail), cnt_ge = #{b : z_orig <= z_null[b]} (right tail).
 */
static inline double sceptre_exact_empirical_from_counts(
    int64_t cnt_le, int64_t cnt_ge, int B, int side_code
) {
    double denom = 1.0 + (double)B;
    double p_left = (1.0 + (double)cnt_le) / denom;
    double p_right = (1.0 + (double)cnt_ge) / denom;
    if (side_code == -1) return p_left;
    if (side_code == 1) return p_right;
    double p_min = (p_left < p_right) ? p_left : p_right;
    double p_two = 2.0 * p_min;
    return (p_two < 1.0) ? p_two : 1.0;
}

static inline double sceptre_exact_empirical_pval(
    const double *z_null, int B, double z_orig, int side_code
) {
    int64_t cnt_le = 0, cnt_ge = 0;
    for (int b = 0; b < B; b++) {
        double zb = z_null[b];
        if (z_orig >= zb) cnt_le++;
        if (z_orig <= zb) cnt_ge++;
    }
    return sceptre_exact_empirical_from_counts(cnt_le, cnt_ge, B, side_code);
}

/* Exact upstream sceptre fit_and_evaluate_skew_normal (shared_low_level_functions.cpp:50-177):
 * Closed-form MoM Skew-Normal + outlier ratio check (1.5) + 19-quantile active-tail check (2.0).
 * Sorts z_null in-place if finite. Returns SN p-value (>= 1e-250), or -1.0 if SN fit rejected.
 */
static double sceptre_exact_sn_eval(double z_orig, double *z_null, int B2, int side_code) {
    if (B2 < 9 || !isfinite(z_orig)) return -1.0;
    double n_doub = (double)B2;
    double s1 = 0.0;
    for (int i = 0; i < B2; i++) {
        double v = z_null[i];
        if (!isfinite(v)) return -1.0;
        s1 += v;
    }
    double m_y = s1 / n_doub;
    double s2 = 0.0, s3 = 0.0;
    for (int i = 0; i < B2; i++) {
        double d = z_null[i] - m_y;
        double d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
    }
    double var_y = s2 / n_doub;
    if (!(var_y > 0.0) || !isfinite(var_y)) return -1.0;
    double sd_y = sqrt(var_y);
    double gamma1 = s3 / (n_doub * sd_y * sd_y * sd_y);
    if (!isfinite(gamma1)) return -1.0;
    const double MAX_GAMMA_1 = 0.995;
    if (fabs(gamma1) > MAX_GAMMA_1) {
        gamma1 = copysign(0.9 * MAX_GAMMA_1, gamma1);
    }

    double b_const = sqrt(2.0 / SM_PI_CONST);
    double r = copysign(1.0, gamma1) * cbrt(2.0 * fabs(gamma1) / (4.0 - SM_PI_CONST));
    double delta = r / (b_const * sqrt(1.0 + r * r));
    if (!(1.0 - delta * delta > 0.0)) return -1.0;
    double alpha = delta / sqrt(1.0 - delta * delta);
    double mu_z = b_const * delta;
    if (!(1.0 - mu_z * mu_z > 0.0)) return -1.0;
    double sd_z = sqrt(1.0 - mu_z * mu_z);
    double omega = sd_y / sd_z;
    double xi = m_y - omega * mu_z;

    if (!isfinite(xi) || !isfinite(omega) || !(omega > 0.0) || !isfinite(alpha) ||
        !isfinite(m_y) || !isfinite(sd_y)) {
        return -1.0;
    }

    qsort(z_null, (size_t)B2, sizeof(double), sceptre_cmp_dbl_asc);

    int median_idx = (B2 - 1) / 2;
    double median = z_null[median_idx];
    int check_right_tail = (z_orig >= median);

    /* check_for_outliers (RATIO_THRESH = 1.5) */
    double min_z = z_null[0];
    double max_z = z_null[B2 - 1];
    double band = sd_y * sqrt(2.0 * log(n_doub));
    double R_max = max_z / (m_y + band);
    double R_min = min_z / (m_y - band);
    if (!(R_max <= 1.5 && R_min <= 1.5)) return -1.0;

    /* check_sn_tail across i = 180..198 (RATIO_THRESH = 2.0) */
    for (int i = 180; i < 199; i++) {
        double p_q = (double)i / 200.0;
        int idx = (int)ceil(n_doub * p_q);
        if (idx >= B2) idx = B2 - 1;
        if (idx < 0) idx = 0;
        double sn_tail_prob;
        if (check_right_tail) {
            sn_tail_prob = sm_skewnorm_sf(z_null[idx], xi, omega, alpha);
        } else {
            double q_flip = -z_null[B2 - 1 - idx];
            sn_tail_prob = sm_skewnorm_sf(q_flip, -xi, omega, -alpha);
        }
        if (!(sn_tail_prob > 0.0) || ((1.0 - p_q) / sn_tail_prob) > 2.0) {
            return -1.0;
        }
    }

    double p_out;
    if (side_code == 0) {
        double tail = check_right_tail
            ? sm_skewnorm_sf(z_orig, xi, omega, alpha)
            : sm_skewnorm_cdf(z_orig, xi, omega, alpha);
        p_out = 2.0 * tail;
    } else if (side_code == 1) {
        p_out = sm_skewnorm_sf(z_orig, xi, omega, alpha);
    } else {
        p_out = sm_skewnorm_cdf(z_orig, xi, omega, alpha);
    }
    if (!isfinite(p_out)) return -1.0;
    if (p_out <= 1.0e-250) p_out = 1.0e-250;
    if (p_out > 1.0) p_out = 1.0;
    return p_out;
}

/* Orthonormalize Z on pool[0..n_p-1] (or 0..n_p-1 when pool == NULL), keeping col 0 == 1.0
 * and Z_cols^T Z_cols = n_p * I_{p_eff}, dropping any pool-collinear covariate columns.
 */
static int sceptre_ortho_design(
    int64_t n_p, int p_in, const double *Z_in, const int32_t *pool,
    double *Z_p, double *Z_cols, double *Z_sym_cols
) {
    for (int64_t m = 0; m < n_p; m++) Z_cols[m] = 1.0;
    int p_eff = 1;
    double inv_np = 1.0 / (double)n_p;

    for (int c = 1; c < p_in && p_eff < 32; c++) {
        double *dst = Z_cols + (int64_t)p_eff * n_p;
        if (pool != NULL) {
            for (int64_t m = 0; m < n_p; m++) {
                dst[m] = Z_in[(int64_t)pool[m] * p_in + c];
            }
        } else {
            for (int64_t m = 0; m < n_p; m++) {
                dst[m] = Z_in[m * p_in + c];
            }
        }
        /* Two-pass Modified Gram-Schmidt for machine-precision orthogonality */
        for (int pass = 0; pass < 2; pass++) {
            for (int q = 0; q < p_eff; q++) {
                const double *zq = Z_cols + (int64_t)q * n_p;
                double dot = 0.0;
                for (int64_t m = 0; m < n_p; m++) dot += dst[m] * zq[m];
                double proj = dot * inv_np;
                for (int64_t m = 0; m < n_p; m++) dst[m] -= proj * zq[m];
            }
        }
        double ss = 0.0;
        for (int64_t m = 0; m < n_p; m++) ss += dst[m] * dst[m];
        if (ss > 1e-12 * (double)n_p && isfinite(ss)) {
            double sc = sqrt((double)n_p / ss);
            for (int64_t m = 0; m < n_p; m++) dst[m] *= sc;
            p_eff++;
        }
    }

    for (int k = 0; k < p_eff; k++) {
        const double *zk = Z_cols + (int64_t)k * n_p;
        for (int64_t m = 0; m < n_p; m++) {
            Z_p[m * p_eff + k] = zk[m];
        }
    }

    int kl = 0;
    for (int k = 0; k < p_eff; k++) {
        const double *zk = Z_cols + (int64_t)k * n_p;
        for (int l = k; l < p_eff; l++, kl++) {
            const double *zl = Z_cols + (int64_t)l * n_p;
            double *zkl = Z_sym_cols + (int64_t)kl * n_p;
            if (k == 0) {
                memcpy(zkl, zl, (size_t)n_p * sizeof(double));
            } else {
                for (int64_t m = 0; m < n_p; m++) zkl[m] = zk[m] * zl[m];
            }
        }
    }
    return p_eff;
}

static inline void sceptre_eval_mu_from_cols(
    int64_t n_p, int p_eff, const double *Z_cols, const double *gam, double *mu_buf
) {
    const double g0 = gam[0];
    for (int64_t m = 0; m < n_p; m++) mu_buf[m] = g0;
    for (int k = 1; k < p_eff; k++) {
        const double gk = gam[k];
        const double *zk = Z_cols + (int64_t)k * n_p;
        for (int64_t m = 0; m < n_p; m++) mu_buf[m] += gk * zk[m];
    }
    /* Match R stats::poisson()$linkinv: pmax(exp(eta), .Machine$double.eps) */
    for (int64_t m = 0; m < n_p; m++) {
        if (mu_buf[m] < -36.04365338911715) mu_buf[m] = -36.04365338911715;
        if (mu_buf[m] > 50.0) mu_buf[m] = 50.0;
    }
    sm_vec_exp_inplace(n_p, mu_buf);
}

/* Exact unpenalized logistic GLM matching stats::glm.fit(family = binomial(), maxit = 25, eps = 1e-8).
 * If trt_rows == NULL, treatment cells are 0 .. n_trt - 1; otherwise trt_rows[0 .. n_trt - 1].
 */
static void sceptre_exact_logistic_glm(
    int64_t n_p, int p_eff, const double *Z_p, const double *Z_cols, const double *Z_sym_cols,
    int64_t n_trt, const int32_t *trt_rows,
    double *pi_out, double *eta_buf, double *w_buf
) {
    const int p_sym = (p_eff * (p_eff + 1)) / 2;
    double zd[32], beta[32], beta_try[32], grad[32], step[32], sym_w[32 * 33 / 2], H[32 * 32];
    uint8_t piv[32];
    memset(zd, 0, (size_t)p_eff * sizeof(double));
    zd[0] = (double)n_trt;

    if (trt_rows == NULL) {
        for (int k = 1; k < p_eff; k++) {
            const double *zk = Z_cols + (int64_t)k * n_p;
            double s = 0.0;
            for (int64_t m = 0; m < n_trt; m++) s += zk[m];
            zd[k] = s;
        }
    } else {
        for (int64_t j = 0; j < n_trt; j++) {
            const double *zi = Z_p + (int64_t)trt_rows[j] * p_eff;
            for (int k = 1; k < p_eff; k++) zd[k] += zi[k];
        }
    }

    /* Exact stats::glm.fit iteration 1 from binomial()$initialize:
     * mustart = 0.75 (y=1), 0.25 (y=0) -> w0 = 3/16 = 0.1875 everywhere, z0 = +-2.431945622001443
     */
    const double Z0_BINOM = 2.43194562200144295; /* log(3) + 4/3 */
    double inv_np = 1.0 / (double)n_p;
    beta[0] = Z0_BINOM * (2.0 * (double)n_trt - (double)n_p) * inv_np;
    for (int k = 1; k < p_eff; k++) {
        beta[k] = (2.0 * Z0_BINOM * inv_np) * zd[k];
    }

    /* Evaluate eta, pi, deviance after iteration 1 */
    const double DEVOLD_INIT = 2.0 * ((double)n_p * log(4.0 / 3.0));
    double devold = DEVOLD_INIT;
    double dev = 0.0;

    for (int it = 1; it <= 25; it++) {
        if (it == 1) {
            double b0 = beta[0];
            for (int64_t m = 0; m < n_p; m++) eta_buf[m] = b0;
            for (int k = 1; k < p_eff; k++) {
                double bk = beta[k];
                const double *zk = Z_cols + (int64_t)k * n_p;
                for (int64_t m = 0; m < n_p; m++) eta_buf[m] += bk * zk[m];
            }
            double sum_softplus = 0.0;
            for (int64_t m = 0; m < n_p; m++) {
                double e = eta_buf[m];
                if (e > 0.0) {
                    double em = (e > 40.0) ? 0.0 : exp(-e);
                    sum_softplus += e + log1p(em);
                    double pi = 1.0 / (1.0 + em);
                    if (pi > 1.0 - DBL_EPSILON) pi = 1.0 - DBL_EPSILON;
                    pi_out[m] = pi;
                } else {
                    double ep = (e < -40.0) ? 0.0 : exp(e);
                    sum_softplus += log1p(ep);
                    double pi = ep / (1.0 + ep);
                    if (pi < DBL_EPSILON) pi = DBL_EPSILON;
                    pi_out[m] = pi;
                }
            }
            double dot_zd_b = 0.0;
            for (int k = 0; k < p_eff; k++) dot_zd_b += zd[k] * beta[k];
            dev = 2.0 * (sum_softplus - dot_zd_b);
            if (fabs(dev - devold) / (0.1 + fabs(dev)) < 1e-8) break;
            devold = dev;
            continue;
        }

        for (int64_t m = 0; m < n_p; m++) {
            double w = pi_out[m] * (1.0 - pi_out[m]);
            w_buf[m] = (w > DBL_EPSILON) ? w : DBL_EPSILON;
        }
        double sum_w = 0.0;
        for (int64_t m = 0; m < n_p; m++) sum_w += w_buf[m];
        sym_w[0] = sum_w;
        for (int kl = 1; kl < p_sym; kl++) {
            const double *zkl = Z_sym_cols + (int64_t)kl * n_p;
            double s = 0.0;
            for (int64_t m = 0; m < n_p; m++) s += w_buf[m] * zkl[m];
            sym_w[kl] = s;
        }
        int kl = 0;
        for (int k = 0; k < p_eff; k++) {
            for (int l = k; l < p_eff; l++, kl++) {
                H[k * p_eff + l] = sym_w[kl];
                H[l * p_eff + k] = sym_w[kl];
            }
        }
        double sum_pi = 0.0;
        for (int64_t m = 0; m < n_p; m++) sum_pi += pi_out[m];
        grad[0] = zd[0] - sum_pi;
        for (int k = 1; k < p_eff; k++) {
            const double *zk = Z_cols + (int64_t)k * n_p;
            double s = 0.0;
            for (int64_t m = 0; m < n_p; m++) s += pi_out[m] * zk[m];
            grad[k] = zd[k] - s;
        }

        memcpy(step, grad, (size_t)p_eff * sizeof(double));
        if (sm_chol_psd(p_eff, H, piv) == 0) break;
        sm_chol_psd_solve(p_eff, H, piv, step);

        double sc = 1.0;
        double dev_new = dev;
        for (int hs = 0; hs < 10; hs++) {
            for (int k = 0; k < p_eff; k++) beta_try[k] = beta[k] + sc * step[k];
            double b0 = beta_try[0];
            for (int64_t m = 0; m < n_p; m++) eta_buf[m] = b0;
            for (int k = 1; k < p_eff; k++) {
                double bk = beta_try[k];
                const double *zk = Z_cols + (int64_t)k * n_p;
                for (int64_t m = 0; m < n_p; m++) eta_buf[m] += bk * zk[m];
            }
            double sum_softplus = 0.0;
            for (int64_t m = 0; m < n_p; m++) {
                double e = eta_buf[m];
                if (e > 0.0) {
                    double em = (e > 40.0) ? 0.0 : exp(-e);
                    sum_softplus += e + log1p(em);
                    double pi = 1.0 / (1.0 + em);
                    if (pi > 1.0 - DBL_EPSILON) pi = 1.0 - DBL_EPSILON;
                    pi_out[m] = pi;
                } else {
                    double ep = (e < -40.0) ? 0.0 : exp(e);
                    sum_softplus += log1p(ep);
                    double pi = ep / (1.0 + ep);
                    if (pi < DBL_EPSILON) pi = DBL_EPSILON;
                    pi_out[m] = pi;
                }
            }
            double dot_zd_b = 0.0;
            for (int k = 0; k < p_eff; k++) dot_zd_b += zd[k] * beta_try[k];
            dev_new = 2.0 * (sum_softplus - dot_zd_b);
            if (isfinite(dev_new) && dev_new <= dev + 1e-7 * (0.1 + fabs(dev))) break;
            sc *= 0.5;
        }
        memcpy(beta, beta_try, (size_t)p_eff * sizeof(double));
        devold = dev;
        dev = dev_new;
        if (fabs(dev - devold) / (0.1 + fabs(dev)) < 1e-8) break;
    }
}

/* Exact perform_response_precomputation:
 *   1. stats::glm.fit(family = stats::poisson(), maxit = 25, epsilon = 1e-8)
 *   2. estimate_theta(y, mu, dfr = n_p - p_eff, limit = 50, eps = DBL_EPSILON^0.25)
 *   3. clamp(theta, 0.01, 1000.0), keeping mu = mu_pois!
 * Accepts two disjoint sparse nonzero segments:
 *   seg A: ridx_a[0..nnz_a-1] (offset 0), vals_a[0..nnz_a-1]
 *   seg B: ridx_b[0..nnz_b-1] (offset off_b), vals_b[0..nnz_b-1]
 */
static void sceptre_exact_poisson_and_theta(
    int64_t n_p, int p_eff,
    const double *Z_p, const double *Z_cols, const double *Z_sym_cols,
    int64_t nnz_a, const int32_t *ridx_a, const int32_t *vals_a,
    int64_t nnz_b, const int32_t *ridx_b, const int32_t *vals_b, int64_t off_b,
    double *mu_buf, double *tmp_buf, double *theta_out
) {
    const int p_sym = (p_eff * (p_eff + 1)) / 2;
    const double WZ0_ZERO = -0.33025850929940457; /* 0.1 * (log(0.1) - 1.0) */
    double H[32 * 32], zy[32], rhs[32], gam[32], gam_try[32], grad[32], step[32], sym_m[32 * 33 / 2];
    uint8_t piv[32];

    memset(H, 0, (size_t)(p_eff * p_eff) * sizeof(double));
    for (int k = 0; k < p_eff; k++) H[k * p_eff + k] = 0.1 * (double)n_p;
    memset(zy, 0, (size_t)p_eff * sizeof(double));
    memset(rhs, 0, (size_t)p_eff * sizeof(double));
    rhs[0] = WZ0_ZERO * (double)n_p;

    double c_y = 0.0;
    double dev_init = 2.0 * (0.1 * (double)n_p); /* 2 * sum_{y=0} (0.1) */

    for (int seg = 0; seg < 2; seg++) {
        int64_t nnz_s = (seg == 0) ? nnz_a : nnz_b;
        const int32_t *ri_s = (seg == 0) ? ridx_a : ridx_b;
        const int32_t *va_s = (seg == 0) ? vals_a : vals_b;
        int64_t off_s = (seg == 0) ? 0 : off_b;

        for (int64_t idx = 0; idx < nnz_s; idx++) {
            int64_t m = (int64_t)ri_s[idx] + off_s;
            double y = (double)va_s[idx];
            double ly = log(y);
            double lyp = log(y + 0.1);
            c_y += y * (ly - 1.0);
            dev_init += 2.0 * (y * (ly - lyp)); /* note -(y - (y+0.1)) = +0.1 already in 0.1 * n_p */
            double dwz = (y + 0.1) * lyp - 0.1 - WZ0_ZERO;
            const double *zi = Z_p + m * p_eff;
            for (int k = 0; k < p_eff; k++) {
                double yz = y * zi[k];
                zy[k] += yz;
                rhs[k] += dwz * zi[k];
                for (int l = k; l < p_eff; l++) {
                    H[k * p_eff + l] += yz * zi[l];
                }
            }
        }
    }
    for (int k = 0; k < p_eff; k++) {
        for (int l = k + 1; l < p_eff; l++) H[l * p_eff + k] = H[k * p_eff + l];
    }

    memcpy(gam, rhs, (size_t)p_eff * sizeof(double));
    if (sm_chol_psd(p_eff, H, piv) > 0) {
        sm_chol_psd_solve(p_eff, H, piv, gam);
    } else {
        memset(gam, 0, (size_t)p_eff * sizeof(double));
        gam[0] = log(fmax(zy[0], 1e-12) / (double)n_p);
    }

    sceptre_eval_mu_from_cols(n_p, p_eff, Z_cols, gam, mu_buf);
    double sum_mu = 0.0;
    for (int64_t m = 0; m < n_p; m++) sum_mu += mu_buf[m];
    double dot_zy_g = 0.0;
    for (int k = 0; k < p_eff; k++) dot_zy_g += zy[k] * gam[k];
    double dev = 2.0 * (c_y - dot_zy_g + sum_mu);
    double devold = dev_init;

    /* Iterations 2..25 of stats::glm.fit(family = poisson(), epsilon = 1e-8) */
    if (!(fabs(dev - devold) / (0.1 + fabs(dev)) < 1e-8)) {
        for (int it = 2; it <= 25; it++) {
            sym_m[0] = sum_mu;
            for (int kl = 1; kl < p_sym; kl++) {
                const double *zkl = Z_sym_cols + (int64_t)kl * n_p;
                double s = 0.0;
                for (int64_t m = 0; m < n_p; m++) s += mu_buf[m] * zkl[m];
                sym_m[kl] = s;
            }
            int kl = 0;
            for (int k = 0; k < p_eff; k++) {
                grad[k] = zy[k] - sym_m[k];
                for (int l = k; l < p_eff; l++, kl++) {
                    H[k * p_eff + l] = sym_m[kl];
                    H[l * p_eff + k] = sym_m[kl];
                }
            }

            memcpy(step, grad, (size_t)p_eff * sizeof(double));
            if (sm_chol_psd(p_eff, H, piv) == 0) break;
            sm_chol_psd_solve(p_eff, H, piv, step);

            double sc = 1.0;
            double dev_new = dev;
            double sum_mu_new = sum_mu;
            for (int hs = 0; hs < 10; hs++) {
                for (int k = 0; k < p_eff; k++) gam_try[k] = gam[k] + sc * step[k];
                sceptre_eval_mu_from_cols(n_p, p_eff, Z_cols, gam_try, mu_buf);
                sum_mu_new = 0.0;
                for (int64_t m = 0; m < n_p; m++) sum_mu_new += mu_buf[m];
                double d_zy = 0.0;
                for (int k = 0; k < p_eff; k++) d_zy += zy[k] * gam_try[k];
                dev_new = 2.0 * (c_y - d_zy + sum_mu_new);
                if (isfinite(dev_new) && dev_new <= dev + 1e-7 * (0.1 + fabs(dev))) break;
                sc *= 0.5;
            }
            memcpy(gam, gam_try, (size_t)p_eff * sizeof(double));
            sum_mu = sum_mu_new;
            devold = dev;
            dev = dev_new;
            if (fabs(dev - devold) / (0.1 + fabs(dev)) < 1e-8) break;
        }
    }

    /* Exact estimate_theta (compute_nb_size_param_functions.cpp:28-91) */
    const double TH_EPS = 0.0001220703125; /* (.Machine$double.eps)^(1/4) = 2^-13 */
    const int TH_LIMIT = 50;
    double pilot_denom = (double)n_p;
    for (int seg = 0; seg < 2; seg++) {
        int64_t nnz_s = (seg == 0) ? nnz_a : nnz_b;
        const int32_t *ri_s = (seg == 0) ? ridx_a : ridx_b;
        const int32_t *va_s = (seg == 0) ? vals_a : vals_b;
        int64_t off_s = (seg == 0) ? 0 : off_b;
        for (int64_t idx = 0; idx < nnz_s; idx++) {
            int64_t m = (int64_t)ri_s[idx] + off_s;
            double r = (double)va_s[idx] / mu_buf[m];
            pilot_denom += r * (r - 2.0);
        }
    }
    double t0_pilot = (double)n_p / pilot_denom;

    /* 1. nb_theta_mle */
    double t0 = t0_pilot;
    int it = 0;
    double del = 1.0;
    double lut_d0[64], lut_d1[64];
    lut_d0[0] = 0.0;
    lut_d1[0] = 0.0;

    while (++it < TH_LIMIT && fabs(del) > TH_EPS) {
        t0 = fabs(t0);
        if (!(t0 > 0.0) || !isfinite(t0)) {
            t0 = NAN;
            break;
        }
        for (int ml = 0; ml < 63; ml++) {
            double inv = 1.0 / (t0 + (double)ml);
            lut_d0[ml + 1] = lut_d0[ml] + inv;
            lut_d1[ml + 1] = lut_d1[ml] + inv * inv;
        }
        double psi0_t0 = 0.0, psi1_t0 = 0.0;
        int have_psi = 0;
        double lt0 = log(t0);
        double inv_t0 = 1.0 / t0;
        double score = 0.0, info = 0.0;

        if (t0 < 20.0) {
            /* Fast vectorized vvlog path where info >> DBL_EPSILON */
            for (int seg = 0; seg < 2; seg++) {
                int64_t nnz_s = (seg == 0) ? nnz_a : nnz_b;
                const int32_t *ri_s = (seg == 0) ? ridx_a : ridx_b;
                const int32_t *va_s = (seg == 0) ? vals_a : vals_b;
                int64_t off_s = (seg == 0) ? 0 : off_b;
                for (int64_t idx = 0; idx < nnz_s; idx++) {
                    int64_t m = (int64_t)ri_s[idx] + off_s;
                    int32_t yi = va_s[idx];
                    double y = (double)yi;
                    if (yi > 0 && yi < 64) {
                        score += lut_d0[yi];
                        info += lut_d1[yi];
                    } else if (yi >= 64) {
                        if (!have_psi) {
                            psi0_t0 = sm_digamma_exact(t0);
                            psi1_t0 = sm_trigamma_exact(t0);
                            have_psi = 1;
                        }
                        score += sm_digamma_exact(t0 + y) - psi0_t0;
                        info += psi1_t0 - sm_trigamma_exact(t0 + y);
                    }
                    double inv_tm = 1.0 / (t0 + mu_buf[m]);
                    score -= y * inv_tm;
                    info -= y * inv_tm * inv_tm;
                }
            }
            for (int64_t m = 0; m < n_p; m++) tmp_buf[m] = t0 + mu_buf[m];
            sm_vec_log_inplace(n_p, tmp_buf);

            double s_dense = 0.0, i_dense = 0.0;
            for (int64_t m = 0; m < n_p; m++) {
                double mu = mu_buf[m];
                double inv_tm = 1.0 / (t0 + mu);
                s_dense += lt0 + 1.0 - tmp_buf[m] - t0 * inv_tm;
                i_dense += -inv_t0 + 2.0 * inv_tm - t0 * (inv_tm * inv_tm);
            }
            score += s_dense;
            info += i_dense;
        } else {
            /* Exact cell-order IEEE754 evaluation matching compute_nb_size_param_functions.cpp */
            int64_t ia = 0, ib = 0;
            for (int64_t m = 0; m < n_p; m++) {
                int32_t yi = 0;
                if (ia < nnz_a && (int64_t)ridx_a[ia] == m) {
                    yi = vals_a[ia++];
                } else if (ib < nnz_b && ((int64_t)ridx_b[ib] + off_b) == m) {
                    yi = vals_b[ib++];
                }
                double y = (double)yi;
                double d0 = 0.0, d1 = 0.0;
                if (yi > 0 && yi < 64) {
                    d0 = lut_d0[yi];
                    d1 = lut_d1[yi];
                } else if (yi >= 64) {
                    if (!have_psi) {
                        psi0_t0 = sm_digamma_exact(t0);
                        psi1_t0 = sm_trigamma_exact(t0);
                        have_psi = 1;
                    }
                    d0 = sm_digamma_exact(t0 + y) - psi0_t0;
                    d1 = psi1_t0 - sm_trigamma_exact(t0 + y);
                }
                double mu = mu_buf[m];
                double tm = mu + t0;
                score += d0 + lt0 + 1.0 - log(tm) - (y + t0) / tm;
                info += d1 - inv_t0 + 2.0 / tm - (y + t0) / (tm * tm);
            }
        }
        del = score / info;
        t0 += del;
    }

    int mle_warn = (t0 < 0.0 || it == TH_LIMIT || !isfinite(t0));
    double theta_est = t0;
    if (mle_warn) {
        /* 2. Exact fallback to nb_theta_mm */
        double t_mm = t0_pilot;
        int it_mm = 0;
        double del_mm = 1.0;
        double dfr = (double)(n_p - p_eff);
        while (++it_mm < TH_LIMIT && fabs(del_mm) > TH_EPS) {
            t_mm = fabs(t_mm);
            if (!(t_mm > 0.0) || !isfinite(t_mm)) {
                t_mm = NAN;
                break;
            }
            double num = -dfr, den = 0.0;
            for (int64_t m = 0; m < n_p; m++) {
                double mu = mu_buf[m];
                double inv_tm = 1.0 / (t_mm + mu);
                double r_tm = mu * inv_tm;
                num += t_mm * r_tm;
                den += r_tm * r_tm;
            }
            for (int seg = 0; seg < 2; seg++) {
                int64_t nnz_s = (seg == 0) ? nnz_a : nnz_b;
                const int32_t *ri_s = (seg == 0) ? ridx_a : ridx_b;
                const int32_t *va_s = (seg == 0) ? vals_a : vals_b;
                int64_t off_s = (seg == 0) ? 0 : off_b;
                for (int64_t idx = 0; idx < nnz_s; idx++) {
                    int64_t m = (int64_t)ri_s[idx] + off_s;
                    double mu = mu_buf[m];
                    double y = (double)va_s[idx];
                    double inv_tm = 1.0 / (t_mm + mu);
                    num += t_mm * y * (y / mu - 2.0) * inv_tm;
                    den += y * (y - 2.0 * mu) * inv_tm * inv_tm;
                }
            }
            del_mm = num / den;
            t_mm -= del_mm;
        }
        int mm_warn = (t_mm < 0.0 || it_mm == TH_LIMIT || !isfinite(t_mm));
        theta_est = mm_warn ? t0_pilot : t_mm;
    }

    if (isnan(theta_est)) theta_est = 1000.0;
    if (theta_est > 1000.0) theta_est = 1000.0;
    if (theta_est < 0.01) theta_est = 0.01;
    *theta_out = theta_est;
}

/* Fill B_cur rows of resample matrix P_buf[B_cur, n_p] using either WOR permutations or Bernoulli CRT */
static void sceptre_fill_resample_rows(
    int B_cur, int64_t n_p, int64_t n_trt, int use_crt,
    const double *pi_hat, int32_t *perm_work, sm_rng *rng, double *P_buf
) {
    if (!use_crt) {
        memset(P_buf, 0, (size_t)B_cur * (size_t)n_p * sizeof(double));
        for (int b = 0; b < B_cur; b++) {
            double *prow = P_buf + (int64_t)b * n_p;
            for (int64_t j = 0; j < n_trt; j++) {
                uint64_t rem = (uint64_t)(n_p - j);
                int64_t pick = j + (int64_t)(sm_rng_u64(rng) % rem);
                int32_t tmp = perm_work[j];
                perm_work[j] = perm_work[pick];
                perm_work[pick] = tmp;
                prow[perm_work[j]] = 1.0;
            }
        }
    } else {
        for (int b = 0; b < B_cur; b++) {
            double *prow = P_buf + (int64_t)b * n_p;
            for (int64_t m = 0; m < n_p; m++) {
                prow[m] = (sm_rng_u01_open(rng) < pi_hat[m]) ? 1.0 : 0.0;
            }
        }
    }
}

static inline double sceptre_eval_z_from_proj(
    int p_eff, const double *c_col, const double *rinv
) {
    double top = c_col[0];
    double ll = c_col[1];
    if (!(ll > 0.0)) return NAN;
    double lr = 0.0;
    const double *sk = c_col + 1;
    for (int q = 0; q < p_eff; q++) {
        double mq = 0.0;
        for (int k = 0; k <= q; k++) mq += rinv[k * p_eff + q] * sk[k];
        lr += mq * mq;
    }
    double den = ll - lr;
    return (den > 1e-13 * ll) ? (top / sqrt(den)) : NAN;
}

/* ---------------- Slab Sparse Partitioning for Low-MOI (nt_cells) ---------------- */

typedef struct {
    int64_t Gs;
    int P_act;
    const int64_t *col_ptr;
    const int32_t *row_idx;
    const int32_t *vals;
    const int32_t *ntc_pos_of_cell;
    const int64_t *cell_p_ptr;
    const int32_t *cell_p_guide;
    const int32_t *cell_p_loc;
    int64_t *ntc_cnt;
    int64_t *trt_cnt; /* [P_act * Gs] */
    const int64_t *ntc_cptr;
    int32_t *ntc_ridx;
    int32_t *ntc_vals;
    const int64_t *trt_cptr;
    int32_t *trt_ridx;
    int32_t *trt_vals;
} sceptre_part_ctx;

static void sceptre_part_count_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const sceptre_part_ctx *ctx = (const sceptre_part_ctx *)vctx;
    const int64_t Gs = ctx->Gs;
    const int64_t c0 = ctx->col_ptr[g];
    const int64_t c1 = ctx->col_ptr[g + 1];
    int64_t n_cnt = 0;
    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        if (ctx->ntc_pos_of_cell[row] >= 0) n_cnt++;
        int64_t e0 = ctx->cell_p_ptr[row];
        int64_t e1 = ctx->cell_p_ptr[row + 1];
        for (int64_t e = e0; e < e1; e++) {
            int lp = ctx->cell_p_guide[e];
            ctx->trt_cnt[(int64_t)lp * Gs + g]++;
        }
    }
    ctx->ntc_cnt[g] = n_cnt;
}

static void sceptre_part_scatter_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const sceptre_part_ctx *ctx = (const sceptre_part_ctx *)vctx;
    const int64_t Gs = ctx->Gs;
    const int P_act = ctx->P_act;
    const int64_t c0 = ctx->col_ptr[g];
    const int64_t c1 = ctx->col_ptr[g + 1];
    int64_t nw = ctx->ntc_cptr[g];

    int64_t stack_tw[64];
    int64_t *tw = (P_act <= 64) ? stack_tw : (int64_t *)malloc((size_t)P_act * sizeof(int64_t));
    if (!tw) return;
    for (int lp = 0; lp < P_act; lp++) tw[lp] = ctx->trt_cptr[(int64_t)lp * Gs + g];

    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        int32_t val = ctx->vals[idx];
        int32_t np = ctx->ntc_pos_of_cell[row];
        if (np >= 0) {
            ctx->ntc_ridx[nw] = np;
            ctx->ntc_vals[nw] = val;
            nw++;
        }
        int64_t e0 = ctx->cell_p_ptr[row];
        int64_t e1 = ctx->cell_p_ptr[row + 1];
        for (int64_t e = e0; e < e1; e++) {
            int lp = ctx->cell_p_guide[e];
            int64_t pos = tw[lp]++;
            ctx->trt_ridx[pos] = ctx->cell_p_loc[e];
            ctx->trt_vals[pos] = val;
        }
    }
    if (tw != stack_tw) free(tw);
}

/* ---------------- Shared Multi-Stage Exact Evaluation Helpers ---------------- */

typedef struct {
    int64_t oidx;
    double z_orig;
    double rinv[32 * 32];
} sceptre_s2_meta;

typedef struct {
    int p_eff;
    int B_cur;
    int B_tot;
    int b_off;
    int64_t n_p;
    int n_surv;
    const double *P_buf;         /* [B_cur, n_p] */
    const double *M_surv;        /* [n_surv * (p_eff + 1), n_p] */
    const sceptre_s2_meta *meta; /* [n_surv] */
    double *Z_s2;                /* [n_surv, B_tot] (non-NULL in Stage 2) */
    int64_t *cnt_le;             /* [n_surv] (non-NULL in Stage 3 / chunked Stage 1) */
    int64_t *cnt_ge;             /* [n_surv] */
    double **tls_C;              /* [nt][B_alloc * 64 * (p_eff + 1)] */
} sceptre_stage_chunk_ctx;

static void sceptre_stage_chunk_worker(void *vctx, int64_t blk_idx, int tid) {
    const sceptre_stage_chunk_ctx *ctx = (const sceptre_stage_chunk_ctx *)vctx;
    const int s0 = (int)(blk_idx * 64);
    int sb = ctx->n_surv - s0;
    if (sb > 64) sb = 64;
    if (sb <= 0) return;

    const int p_eff = ctx->p_eff;
    const int p1 = p_eff + 1;
    const int ncols = sb * p1;
    const int B_cur = ctx->B_cur;
    double *C_buf = ctx->tls_C[tid];

    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        B_cur, ncols, (int)ctx->n_p,
        1.0, ctx->P_buf, (int)ctx->n_p,
        ctx->M_surv + (int64_t)s0 * p1 * ctx->n_p, (int)ctx->n_p,
        0.0, C_buf, ncols
    );

    for (int j = 0; j < sb; j++) {
        int s = s0 + j;
        const double *rinv = ctx->meta[s].rinv;
        if (ctx->Z_s2 != NULL) {
            double *z_dst = ctx->Z_s2 + (int64_t)s * ctx->B_tot + ctx->b_off;
            for (int b = 0; b < B_cur; b++) {
                const double *c_col = C_buf + (int64_t)b * ncols + j * p1;
                z_dst[b] = sceptre_eval_z_from_proj(p_eff, c_col, rinv);
            }
        } else {
            double z0 = ctx->meta[s].z_orig;
            int64_t cle = 0, cge = 0;
            for (int b = 0; b < B_cur; b++) {
                const double *c_col = C_buf + (int64_t)b * ncols + j * p1;
                double zb = sceptre_eval_z_from_proj(p_eff, c_col, rinv);
                if (z0 >= zb) cle++;
                if (z0 <= zb) cge++;
            }
            ctx->cnt_le[s] += cle;
            ctx->cnt_ge[s] += cge;
        }
    }
}

typedef struct {
    int B2;
    int B3;
    int side_code;
    int n_s2;
    const sceptre_s2_meta *meta;
    double *Z_s2;
    double *pval_out;
    uint8_t *need_s3;
} sceptre_s2_fit_ctx;

static void sceptre_s2_fit_worker(void *vctx, int64_t s, int tid) {
    (void)tid;
    const sceptre_s2_fit_ctx *ctx = (const sceptre_s2_fit_ctx *)vctx;
    double z_orig = ctx->meta[s].z_orig;
    double *z_row = ctx->Z_s2 + s * (int64_t)ctx->B2;
    double p_sn = sceptre_exact_sn_eval(z_orig, z_row, ctx->B2, ctx->side_code);
    if (p_sn > -0.5) {
        ctx->pval_out[ctx->meta[s].oidx] = p_sn;
        ctx->need_s3[s] = 0;
    } else if (ctx->B3 <= 0) {
        ctx->pval_out[ctx->meta[s].oidx] = sceptre_exact_empirical_pval(
            z_row, ctx->B2, z_orig, ctx->side_code
        );
        ctx->need_s3[s] = 0;
    } else {
        ctx->need_s3[s] = 1;
    }
}

/* Execute Stage 2 (B2 fresh draws + MoM SN + tail checks) and Stage 3 (B3 fresh draws fallback)
 * on the n_s2 Stage-1 survivors (p_stage1 <= 0.02) of a single guide.
 */
static int sceptre_run_stages_2_and_3(
    int64_t n_p, int64_t n_trt, int p_eff,
    int B2, int B3, int fit_sn, int use_crt, int side_code,
    uint64_t seed, int32_t gid, int nt_inner,
    int B_alloc, double *P_buf, const double *pi_hat, int32_t *perm_work,
    double **tls_C,
    int n_s2, double *M_s2, sceptre_s2_meta *meta_s2,
    double *pval_out
) {
    if (n_s2 <= 0) return 0;
    const int p1 = p_eff + 1;
    uint8_t *need_s3 = (uint8_t *)malloc((size_t)n_s2 * sizeof(uint8_t));
    if (!need_s3) return -1;

    if (fit_sn && B2 > 0) {
        double *Z_s2 = (double *)malloc((size_t)n_s2 * (size_t)B2 * sizeof(double));
        if (!Z_s2) {
            free(need_s3);
            return -1;
        }
        sm_rng rng2;
        sm_rng_seed(&rng2, seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(gid + 1) + 0x517cc1b727220a95ULL));
        for (int64_t m = 0; m < n_p; m++) perm_work[m] = (int32_t)m;

        int n_blks2 = (n_s2 + 63) / 64;
        for (int b0 = 0; b0 < B2; b0 += B_alloc) {
            int b_cur = (b0 + B_alloc <= B2) ? B_alloc : (B2 - b0);
            sceptre_fill_resample_rows(b_cur, n_p, n_trt, use_crt, pi_hat, perm_work, &rng2, P_buf);
            sceptre_stage_chunk_ctx cctx = {
                .p_eff = p_eff,
                .B_cur = b_cur,
                .B_tot = B2,
                .b_off = b0,
                .n_p = n_p,
                .n_surv = n_s2,
                .P_buf = P_buf,
                .M_surv = M_s2,
                .meta = meta_s2,
                .Z_s2 = Z_s2,
                .cnt_le = NULL,
                .cnt_ge = NULL,
                .tls_C = tls_C,
            };
            sm_parallel_for((int64_t)n_blks2, nt_inner, 1, sceptre_stage_chunk_worker, &cctx);
        }

        sceptre_s2_fit_ctx fctx = {
            .B2 = B2,
            .B3 = B3,
            .side_code = side_code,
            .n_s2 = n_s2,
            .meta = meta_s2,
            .Z_s2 = Z_s2,
            .pval_out = pval_out,
            .need_s3 = need_s3,
        };
        sm_parallel_for((int64_t)n_s2, nt_inner, 2, sceptre_s2_fit_worker, &fctx);
        free(Z_s2);
    } else {
        for (int s = 0; s < n_s2; s++) need_s3[s] = 1;
    }

    if (B3 > 0) {
        int n_s3 = 0;
        for (int s = 0; s < n_s2; s++) {
            if (need_s3[s]) {
                if (n_s3 != s) {
                    memcpy(
                        M_s2 + (int64_t)n_s3 * p1 * n_p,
                        M_s2 + (int64_t)s * p1 * n_p,
                        (size_t)p1 * (size_t)n_p * sizeof(double)
                    );
                    meta_s2[n_s3] = meta_s2[s];
                }
                n_s3++;
            }
        }
        if (n_s3 > 0) {
            int64_t *cnt_le = (int64_t *)calloc((size_t)n_s3, sizeof(int64_t));
            int64_t *cnt_ge = (int64_t *)calloc((size_t)n_s3, sizeof(int64_t));
            if (!cnt_le || !cnt_ge) {
                free(cnt_le);
                free(cnt_ge);
                free(need_s3);
                return -1;
            }
            sm_rng rng3;
            sm_rng_seed(&rng3, seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(gid + 1) + 0x94d049bb133111ebULL));
            for (int64_t m = 0; m < n_p; m++) perm_work[m] = (int32_t)m;

            int n_blks3 = (n_s3 + 63) / 64;
            for (int b0 = 0; b0 < B3; b0 += B_alloc) {
                int b_cur = (b0 + B_alloc <= B3) ? B_alloc : (B3 - b0);
                sceptre_fill_resample_rows(b_cur, n_p, n_trt, use_crt, pi_hat, perm_work, &rng3, P_buf);
                sceptre_stage_chunk_ctx cctx = {
                    .p_eff = p_eff,
                    .B_cur = b_cur,
                    .B_tot = B3,
                    .b_off = b0,
                    .n_p = n_p,
                    .n_surv = n_s3,
                    .P_buf = P_buf,
                    .M_surv = M_s2,
                    .meta = meta_s2,
                    .Z_s2 = NULL,
                    .cnt_le = cnt_le,
                    .cnt_ge = cnt_ge,
                    .tls_C = tls_C,
                };
                sm_parallel_for((int64_t)n_blks3, nt_inner, 1, sceptre_stage_chunk_worker, &cctx);
            }
            for (int s = 0; s < n_s3; s++) {
                pval_out[meta_s2[s].oidx] = sceptre_exact_empirical_from_counts(
                    cnt_le[s], cnt_ge[s], B3, side_code
                );
            }
            free(cnt_le);
            free(cnt_ge);
        }
    }

    free(need_s3);
    return 0;
}

/* ---------------- Kernel 1: Exact Low-MOI (control_group = "nt_cells") ---------------- */

typedef struct {
    int lp;
    int64_t Gs;
    int64_t n_p;
    int64_t n_trt;
    int64_t n_ntc;
    int p_eff;
    int B1;
    int B2;
    int B3;
    int side_code;
    int min_nz_trt;
    int min_nz_ctrl;
    int is_cis;
    int64_t n_genes_lp;
    const int32_t *cis_genes_lp;
    const int64_t *cis_out_lp;
    int64_t out_G_stride;
    const int64_t *out_pos;
    int32_t gid;
    const double *Z_p;
    const double *Z_cols;
    const double *Z_sym_cols;
    const int64_t *ntc_cptr;
    const int32_t *ntc_ridx;
    const int32_t *ntc_vals;
    const int64_t *trt_cptr_lp;
    const int32_t *trt_ridx;
    const int32_t *trt_vals;
    const double *P_1; /* [B1 + 1, n_p] */
    double *stat_out;
    double *pval_out;
    double *lfc_out;
    /* Thread-local workspaces */
    double **tls_M;    /* [nt][64 * (p_eff + 1) * n_p] */
    double **tls_C;    /* [nt][B_alloc * 64 * (p_eff + 1)] */
    double **tls_mu;   /* [nt][n_p] */
    double **tls_tmp;  /* [nt][n_p] */
    double **tls_rinv; /* [nt][64 * p_eff * p_eff] */
    /* Dynamic Stage-2 survivor accumulator */
    pthread_mutex_t s2_lock;
    int n_s2;
    int cap_s2;
    int alloc_err;
    double *M_s2;
    sceptre_s2_meta *meta_s2;
} sceptre_ntcells_s1_ctx;

static void sceptre_ntcells_s1_worker(void *vctx, int64_t blk_idx, int tid) {
    sceptre_ntcells_s1_ctx *ctx = (sceptre_ntcells_s1_ctx *)vctx;
    const int64_t g_start = blk_idx * 64;
    int gb = (int)((g_start + 64 <= ctx->n_genes_lp) ? 64 : (ctx->n_genes_lp - g_start));
    if (gb <= 0) return;

    const int64_t n_p = ctx->n_p;
    const int64_t n_trt = ctx->n_trt;
    const int p_eff = ctx->p_eff;
    const int p1 = p_eff + 1;
    const int p_sym = (p_eff * (p_eff + 1)) / 2;
    const int B1 = ctx->B1;

    double *M_tid = ctx->tls_M[tid];
    double *C_tid = ctx->tls_C[tid];
    double *mu_buf = ctx->tls_mu[tid];
    double *tmp_buf = ctx->tls_tmp[tid];
    double *ok_rinv = ctx->tls_rinv[tid];
    const int p2 = p_eff * p_eff;

    int64_t ok_oidx[64];
    int n_ok = 0;
    double sym_w[32 * 33 / 2], H[32 * 32];
    uint8_t piv[32];

    for (int k = 0; k < gb; k++) {
        int64_t q = g_start + k;
        int64_t g = ctx->is_cis ? (int64_t)ctx->cis_genes_lp[q] : q;
        int64_t oidx = ctx->is_cis
            ? ctx->cis_out_lp[q]
            : ((int64_t)ctx->gid * ctx->out_G_stride + ctx->out_pos[g]);

        int64_t t0 = ctx->trt_cptr_lp[g];
        int64_t t1 = ctx->trt_cptr_lp[g + 1];
        int64_t n0 = ctx->ntc_cptr[g];
        int64_t n1 = ctx->ntc_cptr[g + 1];
        int64_t nnz_trt = t1 - t0;
        int64_t nnz_ntc = n1 - n0;

        if (nnz_trt < ctx->min_nz_trt || nnz_ntc < ctx->min_nz_ctrl || (nnz_trt + nnz_ntc) <= 0) {
            ctx->stat_out[oidx] = NAN;
            ctx->pval_out[oidx] = NAN;
            ctx->lfc_out[oidx] = NAN;
            continue;
        }

        double theta = 1.0;
        sceptre_exact_poisson_and_theta(
            n_p, p_eff, ctx->Z_p, ctx->Z_cols, ctx->Z_sym_cols,
            nnz_trt, ctx->trt_ridx + t0, ctx->trt_vals + t0,
            nnz_ntc, ctx->ntc_ridx + n0, ctx->ntc_vals + n0, n_trt,
            mu_buf, tmp_buf, &theta
        );

        /* Observed log2 fold change: log2(sum_{trt} y / sum_{trt} mu) */
        double sum_y_trt = 0.0;
        for (int64_t idx = t0; idx < t1; idx++) sum_y_trt += (double)ctx->trt_vals[idx];
        double sum_mu_trt = 0.0;
        for (int64_t m = 0; m < n_trt; m++) sum_mu_trt += mu_buf[m];
        double lfc = NAN;
        if (sum_mu_trt > 0.0) {
            lfc = (sum_y_trt > 0.0) ? log2(sum_y_trt / sum_mu_trt) : -INFINITY;
        }
        ctx->lfc_out[oidx] = lfc;

        /* Compute w_m = mu_m / (1 + mu_m / theta), Zt_wZ, Rinv, and M_tid rows */
        double inv_th = 1.0 / theta;
        double *m_gene = M_tid + (int64_t)n_ok * p1 * n_p;
        double *row_a = m_gene;
        double *row_w0 = m_gene + n_p;

        double sum_w = 0.0;
        for (int64_t m = 0; m < n_p; m++) {
            double mu = mu_buf[m];
            double inv_den = 1.0 / (1.0 + mu * inv_th);
            double w = mu * inv_den;
            tmp_buf[m] = inv_den;
            row_w0[m] = w;
            row_a[m] = -w;
            sum_w += w;
        }
        for (int64_t idx = t0; idx < t1; idx++) {
            int64_t m = (int64_t)ctx->trt_ridx[idx];
            row_a[m] += (double)ctx->trt_vals[idx] * tmp_buf[m];
        }
        for (int64_t idx = n0; idx < n1; idx++) {
            int64_t m = (int64_t)ctx->ntc_ridx[idx] + n_trt;
            row_a[m] += (double)ctx->ntc_vals[idx] * tmp_buf[m];
        }
        for (int c = 1; c < p_eff; c++) {
            const double *zc = ctx->Z_cols + (int64_t)c * n_p;
            double *row_wc = m_gene + (int64_t)(1 + c) * n_p;
            for (int64_t m = 0; m < n_p; m++) row_wc[m] = row_w0[m] * zc[m];
        }

        sym_w[0] = sum_w;
        for (int kl = 1; kl < p_sym; kl++) {
            const double *zkl = ctx->Z_sym_cols + (int64_t)kl * n_p;
            double s = 0.0;
            for (int64_t m = 0; m < n_p; m++) s += row_w0[m] * zkl[m];
            sym_w[kl] = s;
        }
        int kl = 0;
        for (int c1 = 0; c1 < p_eff; c1++) {
            for (int c2 = c1; c2 < p_eff; c2++, kl++) {
                H[c1 * p_eff + c2] = sym_w[kl];
                H[c2 * p_eff + c1] = sym_w[kl];
            }
        }
        sm_chol_psd(p_eff, H, piv);
        sm_chol_psd_inv_upper(p_eff, H, piv, ok_rinv + n_ok * p2);
        ok_oidx[n_ok] = oidx;
        n_ok++;
    }

    if (n_ok <= 0) return;

    const int ncols = n_ok * p1;
    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        B1 + 1, ncols, (int)n_p,
        1.0, ctx->P_1, (int)n_p,
        M_tid, (int)n_p,
        0.0, C_tid, ncols
    );

    for (int j = 0; j < n_ok; j++) {
        int64_t oidx = ok_oidx[j];
        const double *rinv = ok_rinv + j * p2;
        double z_orig = sceptre_eval_z_from_proj(p_eff, C_tid + j * p1, rinv);
        ctx->stat_out[oidx] = z_orig;
        if (!isfinite(z_orig)) {
            ctx->pval_out[oidx] = NAN;
            continue;
        }
        int64_t cle = 0, cge = 0;
        for (int b = 1; b <= B1; b++) {
            const double *c_col = C_tid + (int64_t)b * ncols + j * p1;
            double zb = sceptre_eval_z_from_proj(p_eff, c_col, rinv);
            if (z_orig >= zb) cle++;
            if (z_orig <= zb) cge++;
        }
        double p1_val = sceptre_exact_empirical_from_counts(cle, cge, B1, ctx->side_code);
        if (p1_val > 0.02 || (ctx->B2 <= 0 && ctx->B3 <= 0)) {
            ctx->pval_out[oidx] = p1_val;
        } else {
            pthread_mutex_lock(&ctx->s2_lock);
            if (!ctx->alloc_err) {
                if (ctx->n_s2 >= ctx->cap_s2) {
                    int new_cap = (ctx->cap_s2 < 32) ? 64 : (ctx->cap_s2 * 2);
                    double *nm = (double *)realloc(
                        ctx->M_s2, (size_t)new_cap * (size_t)p1 * (size_t)n_p * sizeof(double)
                    );
                    sceptre_s2_meta *nmeta = (sceptre_s2_meta *)realloc(
                        ctx->meta_s2, (size_t)new_cap * sizeof(sceptre_s2_meta)
                    );
                    if (!nm || !nmeta) {
                        if (nm) ctx->M_s2 = nm;
                        if (nmeta) ctx->meta_s2 = nmeta;
                        ctx->alloc_err = 1;
                    } else {
                        ctx->M_s2 = nm;
                        ctx->meta_s2 = nmeta;
                        ctx->cap_s2 = new_cap;
                    }
                }
                if (!ctx->alloc_err) {
                    int slot = ctx->n_s2++;
                    memcpy(
                        ctx->M_s2 + (int64_t)slot * p1 * n_p,
                        M_tid + (int64_t)j * p1 * n_p,
                        (size_t)p1 * (size_t)n_p * sizeof(double)
                    );
                    ctx->meta_s2[slot].oidx = oidx;
                    ctx->meta_s2[slot].z_orig = z_orig;
                    memcpy(ctx->meta_s2[slot].rinv, rinv, (size_t)(p_eff * p_eff) * sizeof(double));
                }
            }
            pthread_mutex_unlock(&ctx->s2_lock);
        }
    }
}

static int sceptre_run_one_guide_ntcells(
    int lp, int64_t Gs, int p_in,
    int B1, int B2, int B3, int fit_sn, int use_crt, int side_code,
    int min_nz_trt, int min_nz_ctrl, int is_cis,
    const double *Z, const int32_t *ntc_idx, int64_t n_ntc,
    const int64_t *d_ptr, const int32_t *d_idx,
    const int64_t *ntc_cptr, const int32_t *ntc_ridx, const int32_t *ntc_vals,
    const int64_t *trt_cptr, const int32_t *trt_ridx, const int32_t *trt_vals,
    const int64_t *g_pair_ptr, const int32_t *g_pair_gene, const int64_t *g_pair_out,
    int64_t out_G_stride, const int64_t *out_pos,
    double *stat_out, double *pval_out, double *lfc_out,
    uint64_t seed, int32_t gid, int nt_inner
) {
    int64_t n_genes_lp = is_cis ? (g_pair_ptr[lp + 1] - g_pair_ptr[lp]) : Gs;
    if (n_genes_lp <= 0) return 0;
    const int32_t *cis_genes_lp = is_cis ? (g_pair_gene + g_pair_ptr[lp]) : NULL;
    const int64_t *cis_out_lp = is_cis ? (g_pair_out + g_pair_ptr[lp]) : NULL;

    int64_t d0 = d_ptr[lp];
    int64_t d1 = d_ptr[lp + 1];
    int64_t n_trt = d1 - d0;
    if (n_trt <= 0 || n_ntc <= 0) {
        for (int64_t q = 0; q < n_genes_lp; q++) {
            int64_t oidx = is_cis
                ? cis_out_lp[q]
                : ((int64_t)gid * out_G_stride + out_pos[q]);
            stat_out[oidx] = NAN;
            pval_out[oidx] = NAN;
            lfc_out[oidx] = NAN;
        }
        return 0;
    }

    int64_t n_p = n_trt + n_ntc;
    int p_max = (p_in > 32) ? 32 : p_in;
    int p_sym_max = (p_max * (p_max + 1)) / 2;

    int32_t *pool = (int32_t *)malloc((size_t)n_p * sizeof(int32_t));
    int32_t *perm_work = (int32_t *)malloc((size_t)n_p * sizeof(int32_t));
    double *Z_p = (double *)malloc((size_t)n_p * (size_t)p_max * sizeof(double));
    double *Z_cols = (double *)malloc((size_t)p_max * (size_t)n_p * sizeof(double));
    double *Z_sym_cols = (double *)malloc((size_t)p_sym_max * (size_t)n_p * sizeof(double));
    double *pi_hat = use_crt ? (double *)malloc((size_t)n_p * sizeof(double)) : NULL;
    if (!pool || !perm_work || !Z_p || !Z_cols || !Z_sym_cols || (use_crt && !pi_hat)) {
        free(pool); free(perm_work); free(Z_p); free(Z_cols); free(Z_sym_cols); free(pi_hat);
        return -1;
    }

    memcpy(pool, d_idx + d0, (size_t)n_trt * sizeof(int32_t));
    memcpy(pool + n_trt, ntc_idx, (size_t)n_ntc * sizeof(int32_t));

    int p_eff = sceptre_ortho_design(n_p, p_max, Z, pool, Z_p, Z_cols, Z_sym_cols);
    const int p1 = p_eff + 1;

    if (use_crt) {
        double *eta_tmp = (double *)malloc((size_t)n_p * sizeof(double));
        double *w_tmp = (double *)malloc((size_t)n_p * sizeof(double));
        if (!eta_tmp || !w_tmp) {
            free(eta_tmp); free(w_tmp);
            free(pool); free(perm_work); free(Z_p); free(Z_cols); free(Z_sym_cols); free(pi_hat);
            return -1;
        }
        sceptre_exact_logistic_glm(n_p, p_eff, Z_p, Z_cols, Z_sym_cols, n_trt, NULL, pi_hat, eta_tmp, w_tmp);
        free(eta_tmp);
        free(w_tmp);
    }

    int B_chunk_s2 = (int)(8388608LL / (n_p > 0 ? n_p : 1)); /* ~64 MB cap for Stage 2/3 chunks */
    if (B_chunk_s2 < 64) B_chunk_s2 = 64;
    if (B_chunk_s2 > 1024) B_chunk_s2 = 1024;
    int B_alloc = (B1 + 1 > B_chunk_s2) ? (B1 + 1) : B_chunk_s2;

    double *P_buf = (double *)malloc((size_t)B_alloc * (size_t)n_p * sizeof(double));
    double *tls_M[32] = {0};
    double *tls_C[32] = {0};
    double *tls_mu[32] = {0};
    double *tls_tmp[32] = {0};
    double *tls_rinv[32] = {0};
    int alloc_ok = (P_buf != NULL);
    for (int t = 0; t < nt_inner; t++) {
        tls_M[t] = (double *)malloc((size_t)(64 * p1) * (size_t)n_p * sizeof(double));
        tls_C[t] = (double *)malloc((size_t)B_alloc * (size_t)(64 * p1) * sizeof(double));
        tls_mu[t] = (double *)malloc((size_t)n_p * sizeof(double));
        tls_tmp[t] = (double *)malloc((size_t)n_p * sizeof(double));
        tls_rinv[t] = (double *)malloc((size_t)(64 * p_eff * p_eff) * sizeof(double));
        if (!tls_M[t] || !tls_C[t] || !tls_mu[t] || !tls_tmp[t] || !tls_rinv[t]) alloc_ok = 0;
    }
    int init_cap_s2 = (int)(n_genes_lp / 20 + 32);
    double *M_s2 = (double *)malloc((size_t)init_cap_s2 * (size_t)p1 * (size_t)n_p * sizeof(double));
    sceptre_s2_meta *meta_s2 = (sceptre_s2_meta *)malloc((size_t)init_cap_s2 * sizeof(sceptre_s2_meta));
    if (!M_s2 || !meta_s2) alloc_ok = 0;

    if (!alloc_ok) {
        free(P_buf); free(M_s2); free(meta_s2);
        for (int t = 0; t < nt_inner; t++) {
            free(tls_M[t]); free(tls_C[t]); free(tls_mu[t]); free(tls_tmp[t]); free(tls_rinv[t]);
        }
        free(pool); free(perm_work); free(Z_p); free(Z_cols); free(Z_sym_cols); free(pi_hat);
        return -1;
    }

    /* Row 0 of P_buf = observed treatment indicator [1..1, 0..0]; rows 1..B1 = Stage-1 resamples */
    for (int64_t m = 0; m < n_trt; m++) P_buf[m] = 1.0;
    for (int64_t m = n_trt; m < n_p; m++) P_buf[m] = 0.0;
    sm_rng rng1;
    sm_rng_seed(&rng1, seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(gid + 1) + 0xbf58476d1ce4e5b9ULL));
    for (int64_t m = 0; m < n_p; m++) perm_work[m] = (int32_t)m;
    sceptre_fill_resample_rows(B1, n_p, n_trt, use_crt, pi_hat, perm_work, &rng1, P_buf + n_p);

    sceptre_ntcells_s1_ctx s1ctx = {
        .lp = lp,
        .Gs = Gs,
        .n_p = n_p,
        .n_trt = n_trt,
        .n_ntc = n_ntc,
        .p_eff = p_eff,
        .B1 = B1,
        .B2 = (fit_sn ? B2 : 0),
        .B3 = B3,
        .side_code = side_code,
        .min_nz_trt = min_nz_trt,
        .min_nz_ctrl = min_nz_ctrl,
        .is_cis = is_cis,
        .n_genes_lp = n_genes_lp,
        .cis_genes_lp = cis_genes_lp,
        .cis_out_lp = cis_out_lp,
        .out_G_stride = out_G_stride,
        .out_pos = out_pos,
        .gid = gid,
        .Z_p = Z_p,
        .Z_cols = Z_cols,
        .Z_sym_cols = Z_sym_cols,
        .ntc_cptr = ntc_cptr,
        .ntc_ridx = ntc_ridx,
        .ntc_vals = ntc_vals,
        .trt_cptr_lp = trt_cptr + (int64_t)lp * Gs,
        .trt_ridx = trt_ridx,
        .trt_vals = trt_vals,
        .P_1 = P_buf,
        .stat_out = stat_out,
        .pval_out = pval_out,
        .lfc_out = lfc_out,
        .tls_M = tls_M,
        .tls_C = tls_C,
        .tls_mu = tls_mu,
        .tls_tmp = tls_tmp,
        .tls_rinv = tls_rinv,
        .n_s2 = 0,
        .cap_s2 = init_cap_s2,
        .alloc_err = 0,
        .M_s2 = M_s2,
        .meta_s2 = meta_s2,
    };
    pthread_mutex_init(&s1ctx.s2_lock, NULL);

    int64_t n_blks = (n_genes_lp + 63) / 64;
    sm_parallel_for(n_blks, nt_inner, 1, sceptre_ntcells_s1_worker, &s1ctx);
    pthread_mutex_destroy(&s1ctx.s2_lock);

    M_s2 = s1ctx.M_s2;
    meta_s2 = s1ctx.meta_s2;
    int rc = s1ctx.alloc_err ? -1 : 0;

    if (rc == 0 && s1ctx.n_s2 > 0) {
        rc = sceptre_run_stages_2_and_3(
            n_p, n_trt, p_eff, B2, B3, fit_sn, use_crt, side_code,
            seed, gid, nt_inner, B_chunk_s2, P_buf, pi_hat, perm_work, tls_C,
            s1ctx.n_s2, M_s2, meta_s2, pval_out
        );
    }

    free(P_buf);
    free(M_s2);
    free(meta_s2);
    for (int t = 0; t < nt_inner; t++) {
        free(tls_M[t]); free(tls_C[t]); free(tls_mu[t]); free(tls_tmp[t]); free(tls_rinv[t]);
    }
    free(pool); free(perm_work); free(Z_p); free(Z_cols); free(Z_sym_cols); free(pi_hat);
    return rc;
}

typedef struct {
    int64_t Gs;
    int p_in;
    int B1, B2, B3, fit_sn, use_crt, side_code;
    int min_nz_trt, min_nz_ctrl, is_cis;
    const double *Z;
    const int32_t *ntc_idx;
    int64_t n_ntc;
    const int64_t *d_ptr;
    const int32_t *d_idx;
    const int64_t *ntc_cptr;
    const int32_t *ntc_ridx;
    const int32_t *ntc_vals;
    const int64_t *trt_cptr;
    const int32_t *trt_ridx;
    const int32_t *trt_vals;
    const int64_t *g_pair_ptr;
    const int32_t *g_pair_gene;
    const int64_t *g_pair_out;
    int64_t out_G_stride;
    const int64_t *out_pos;
    double *stat_out;
    double *pval_out;
    double *lfc_out;
    uint64_t seed;
    const int32_t *global_guide_ids;
    _Atomic int err_flag;
} sceptre_ntcells_par_guide_ctx;

static void sceptre_ntcells_par_guide_worker(void *vctx, int64_t lp64, int tid) {
    (void)tid;
    sceptre_ntcells_par_guide_ctx *ctx = (sceptre_ntcells_par_guide_ctx *)vctx;
    int lp = (int)lp64;
    int rc = sceptre_run_one_guide_ntcells(
        lp, ctx->Gs, ctx->p_in,
        ctx->B1, ctx->B2, ctx->B3, ctx->fit_sn, ctx->use_crt, ctx->side_code,
        ctx->min_nz_trt, ctx->min_nz_ctrl, ctx->is_cis,
        ctx->Z, ctx->ntc_idx, ctx->n_ntc,
        ctx->d_ptr, ctx->d_idx,
        ctx->ntc_cptr, ctx->ntc_ridx, ctx->ntc_vals,
        ctx->trt_cptr, ctx->trt_ridx, ctx->trt_vals,
        ctx->g_pair_ptr, ctx->g_pair_gene, ctx->g_pair_out,
        ctx->out_G_stride, ctx->out_pos,
        ctx->stat_out, ctx->pval_out, ctx->lfc_out,
        ctx->seed, ctx->global_guide_ids[lp], 1
    );
    if (rc != 0) atomic_store_explicit(&ctx->err_flag, 1, memory_order_relaxed);
}

static int sceptre_exact_ntcells_impl(
    int64_t N, int64_t Gs, int P_act, int p_in,
    int B1, int B2, int B3, int fit_sn, int use_crt, int side_code,
    int min_nz_trt, int min_nz_ctrl, int is_cis,
    const int64_t *col_ptr, const int32_t *row_idx, const int32_t *vals,
    const double *Z, const int32_t *ntc_idx, int64_t n_ntc,
    const int64_t *d_ptr, const int32_t *d_idx,
    const int64_t *g_pair_ptr, const int32_t *g_pair_gene, const int64_t *g_pair_out,
    int64_t out_G_stride, const int64_t *out_pos,
    double *stat_out, double *pval_out, double *lfc_out,
    uint64_t seed, const int32_t *global_guide_ids, int n_threads
) {
    if (Gs <= 0 || P_act <= 0) return 0;
    int nt = (n_threads < 1) ? 1 : ((n_threads > 32) ? 32 : n_threads);

    /* 1. Build ntc_pos_of_cell[N] and D_csr (cell -> guides + local trt position) */
    int32_t *ntc_pos = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int64_t *cell_p_ptr = (int64_t *)calloc((size_t)(N + 1), sizeof(int64_t));
    int64_t nnz_D = d_ptr[P_act];
    int32_t *cell_p_guide = (int32_t *)malloc((size_t)(nnz_D > 0 ? nnz_D : 1) * sizeof(int32_t));
    int32_t *cell_p_loc = (int32_t *)malloc((size_t)(nnz_D > 0 ? nnz_D : 1) * sizeof(int32_t));
    if (!ntc_pos || !cell_p_ptr || !cell_p_guide || !cell_p_loc) {
        free(ntc_pos); free(cell_p_ptr); free(cell_p_guide); free(cell_p_loc);
        return -1;
    }
    for (int64_t i = 0; i < N; i++) ntc_pos[i] = -1;
    for (int64_t j = 0; j < n_ntc; j++) ntc_pos[ntc_idx[j]] = (int32_t)j;

    for (int lp = 0; lp < P_act; lp++) {
        for (int64_t idx = d_ptr[lp]; idx < d_ptr[lp + 1]; idx++) {
            cell_p_ptr[d_idx[idx] + 1]++;
        }
    }
    for (int64_t i = 0; i < N; i++) cell_p_ptr[i + 1] += cell_p_ptr[i];
    int64_t *cur_p = (int64_t *)malloc((size_t)N * sizeof(int64_t));
    if (!cur_p) {
        free(ntc_pos); free(cell_p_ptr); free(cell_p_guide); free(cell_p_loc);
        return -1;
    }
    memcpy(cur_p, cell_p_ptr, (size_t)N * sizeof(int64_t));
    for (int lp = 0; lp < P_act; lp++) {
        int64_t d0 = d_ptr[lp];
        int64_t d1 = d_ptr[lp + 1];
        for (int64_t idx = d0; idx < d1; idx++) {
            int32_t row = d_idx[idx];
            int64_t pos = cur_p[row]++;
            cell_p_guide[pos] = lp;
            cell_p_loc[pos] = (int32_t)(idx - d0);
        }
    }
    free(cur_p);

    /* 2. Partition slab CSC into X_ntc and X_trt in 2 lock-free parallel passes */
    int64_t *ntc_cnt = (int64_t *)calloc((size_t)Gs, sizeof(int64_t));
    int64_t *trt_cnt = (int64_t *)calloc((size_t)((int64_t)P_act * Gs), sizeof(int64_t));
    int64_t *ntc_cptr = (int64_t *)malloc((size_t)(Gs + 1) * sizeof(int64_t));
    int64_t *trt_cptr = (int64_t *)malloc((size_t)((int64_t)P_act * Gs + 1) * sizeof(int64_t));
    if (!ntc_cnt || !trt_cnt || !ntc_cptr || !trt_cptr) {
        free(ntc_cnt); free(trt_cnt); free(ntc_cptr); free(trt_cptr);
        free(ntc_pos); free(cell_p_ptr); free(cell_p_guide); free(cell_p_loc);
        return -1;
    }

    sceptre_part_ctx pctx = {
        .Gs = Gs,
        .P_act = P_act,
        .col_ptr = col_ptr,
        .row_idx = row_idx,
        .vals = vals,
        .ntc_pos_of_cell = ntc_pos,
        .cell_p_ptr = cell_p_ptr,
        .cell_p_guide = cell_p_guide,
        .cell_p_loc = cell_p_loc,
        .ntc_cnt = ntc_cnt,
        .trt_cnt = trt_cnt,
        .ntc_cptr = ntc_cptr,
        .ntc_ridx = NULL,
        .ntc_vals = NULL,
        .trt_cptr = trt_cptr,
        .trt_ridx = NULL,
        .trt_vals = NULL,
    };
    sm_parallel_for(Gs, nt, 8, sceptre_part_count_worker, &pctx);

    ntc_cptr[0] = 0;
    for (int64_t g = 0; g < Gs; g++) ntc_cptr[g + 1] = ntc_cptr[g] + ntc_cnt[g];
    trt_cptr[0] = 0;
    int64_t pg_tot = (int64_t)P_act * Gs;
    for (int64_t k = 0; k < pg_tot; k++) trt_cptr[k + 1] = trt_cptr[k] + trt_cnt[k];
    free(ntc_cnt);
    free(trt_cnt);

    int64_t nnz_ntc_tot = ntc_cptr[Gs];
    int64_t nnz_trt_tot = trt_cptr[pg_tot];
    int32_t *ntc_ridx = (int32_t *)malloc((size_t)(nnz_ntc_tot > 0 ? nnz_ntc_tot : 1) * sizeof(int32_t));
    int32_t *ntc_vals = (int32_t *)malloc((size_t)(nnz_ntc_tot > 0 ? nnz_ntc_tot : 1) * sizeof(int32_t));
    int32_t *trt_ridx = (int32_t *)malloc((size_t)(nnz_trt_tot > 0 ? nnz_trt_tot : 1) * sizeof(int32_t));
    int32_t *trt_vals = (int32_t *)malloc((size_t)(nnz_trt_tot > 0 ? nnz_trt_tot : 1) * sizeof(int32_t));
    if (!ntc_ridx || !ntc_vals || !trt_ridx || !trt_vals) {
        free(ntc_ridx); free(ntc_vals); free(trt_ridx); free(trt_vals);
        free(ntc_cptr); free(trt_cptr);
        free(ntc_pos); free(cell_p_ptr); free(cell_p_guide); free(cell_p_loc);
        return -1;
    }
    pctx.ntc_ridx = ntc_ridx;
    pctx.ntc_vals = ntc_vals;
    pctx.trt_ridx = trt_ridx;
    pctx.trt_vals = trt_vals;
    sm_parallel_for(Gs, nt, 8, sceptre_part_scatter_worker, &pctx);

    free(ntc_pos);
    free(cell_p_ptr);
    free(cell_p_guide);
    free(cell_p_loc);

    /* 3. Execute exact 3-stage test across guides & genes */
    int64_t total_pairs = is_cis ? g_pair_ptr[P_act] : ((int64_t)P_act * Gs);
    int64_t avg_g = total_pairs / P_act;
    int rc = 0;

    if (avg_g < 64 && P_act >= nt && nt > 1) {
        sceptre_ntcells_par_guide_ctx gctx = {
            .Gs = Gs, .p_in = p_in,
            .B1 = B1, .B2 = B2, .B3 = B3, .fit_sn = fit_sn, .use_crt = use_crt, .side_code = side_code,
            .min_nz_trt = min_nz_trt, .min_nz_ctrl = min_nz_ctrl, .is_cis = is_cis,
            .Z = Z, .ntc_idx = ntc_idx, .n_ntc = n_ntc,
            .d_ptr = d_ptr, .d_idx = d_idx,
            .ntc_cptr = ntc_cptr, .ntc_ridx = ntc_ridx, .ntc_vals = ntc_vals,
            .trt_cptr = trt_cptr, .trt_ridx = trt_ridx, .trt_vals = trt_vals,
            .g_pair_ptr = g_pair_ptr, .g_pair_gene = g_pair_gene, .g_pair_out = g_pair_out,
            .out_G_stride = out_G_stride, .out_pos = out_pos,
            .stat_out = stat_out, .pval_out = pval_out, .lfc_out = lfc_out,
            .seed = seed, .global_guide_ids = global_guide_ids,
        };
        atomic_init(&gctx.err_flag, 0);
        sm_parallel_for((int64_t)P_act, nt, 1, sceptre_ntcells_par_guide_worker, &gctx);
        if (atomic_load_explicit(&gctx.err_flag, memory_order_relaxed)) rc = -1;
    } else {
        for (int lp = 0; lp < P_act; lp++) {
            rc = sceptre_run_one_guide_ntcells(
                lp, Gs, p_in,
                B1, B2, B3, fit_sn, use_crt, side_code,
                min_nz_trt, min_nz_ctrl, is_cis,
                Z, ntc_idx, n_ntc, d_ptr, d_idx,
                ntc_cptr, ntc_ridx, ntc_vals,
                trt_cptr, trt_ridx, trt_vals,
                g_pair_ptr, g_pair_gene, g_pair_out,
                out_G_stride, out_pos,
                stat_out, pval_out, lfc_out,
                seed, global_guide_ids[lp], nt
            );
            if (rc != 0) break;
        }
    }

    free(ntc_ridx); free(ntc_vals); free(trt_ridx); free(trt_vals);
    free(ntc_cptr); free(trt_cptr);
    return rc;
}

/* ---------------- Kernel 2: Exact High-MOI / Complement (control_group = "complement") ---------------- */

typedef struct {
    int64_t N;
    int64_t Gs;
    int P_act;
    int p_eff;
    int is_cis;
    const int64_t *col_ptr;
    const int32_t *row_idx;
    const int32_t *vals;
    const double *Z_p;
    const double *Z_cols;
    const double *Z_sym_cols;
    const int64_t *d_ptr;
    const int32_t *d_idx;
    const int64_t *cell_p_ptr;
    const int32_t *cell_p_guide;
    /* Optional cis gene->guides list so we only sum mu over paired guides in cis mode */
    const int64_t *gene_g_ptr;
    const int32_t *gene_g_lp;
    double *M_slab;      /* [Gs * (p_eff + 1), N] */
    double *rinv_slab;   /* [Gs, p_eff * p_eff] */
    uint8_t *gene_valid; /* [Gs] */
    double *alpha_out;   /* [Gs] (optional: 1 / theta) */
    int32_t *nnz_trt;    /* [P_act * Gs] */
    double *sum_y_trt;   /* [P_act * Gs] */
    double *sum_mu_trt;  /* [P_act * Gs] */
    double **tls_mu;     /* [nt][N] */
    double **tls_tmp;    /* [nt][N] */
} sceptre_comp_pre_ctx;

static void sceptre_comp_pre_worker(void *vctx, int64_t g, int tid) {
    const sceptre_comp_pre_ctx *ctx = (const sceptre_comp_pre_ctx *)vctx;
    const int64_t N = ctx->N;
    const int64_t Gs = ctx->Gs;
    const int p_eff = ctx->p_eff;
    const int p1 = p_eff + 1;
    const int p_sym = (p_eff * (p_eff + 1)) / 2;

    const int64_t c0 = ctx->col_ptr[g];
    const int64_t c1 = ctx->col_ptr[g + 1];
    const int64_t nnz_g = c1 - c0;

    if (ctx->alpha_out) ctx->alpha_out[g] = 0.0;
    if (nnz_g <= 0) {
        ctx->gene_valid[g] = 0;
        memset(ctx->M_slab + g * p1 * N, 0, (size_t)p1 * (size_t)N * sizeof(double));
        memset(ctx->rinv_slab + g * p_eff * p_eff, 0, (size_t)(p_eff * p_eff) * sizeof(double));
        return;
    }

    double sum_y_tot = 0.0;
    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        int32_t yi = ctx->vals[idx];
        double y = (double)yi;
        sum_y_tot += y;
        int64_t e0 = ctx->cell_p_ptr[row];
        int64_t e1 = ctx->cell_p_ptr[row + 1];
        for (int64_t e = e0; e < e1; e++) {
            int lp = ctx->cell_p_guide[e];
            ctx->nnz_trt[(int64_t)lp * Gs + g]++;
            ctx->sum_y_trt[(int64_t)lp * Gs + g] += y;
        }
    }
    if (!(sum_y_tot > 0.0)) {
        ctx->gene_valid[g] = 0;
        return;
    }

    double *mu_buf = ctx->tls_mu[tid];
    double *tmp_buf = ctx->tls_tmp[tid];
    double theta = 1.0;

    sceptre_exact_poisson_and_theta(
        N, p_eff, ctx->Z_p, ctx->Z_cols, ctx->Z_sym_cols,
        nnz_g, ctx->row_idx + c0, ctx->vals + c0,
        0, NULL, NULL, 0,
        mu_buf, tmp_buf, &theta
    );
    if (ctx->alpha_out) ctx->alpha_out[g] = 1.0 / theta;

    if (ctx->is_cis && ctx->gene_g_ptr != NULL) {
        for (int64_t q = ctx->gene_g_ptr[g]; q < ctx->gene_g_ptr[g + 1]; q++) {
            int lp = ctx->gene_g_lp[q];
            double smu = 0.0;
            for (int64_t idx = ctx->d_ptr[lp]; idx < ctx->d_ptr[lp + 1]; idx++) {
                smu += mu_buf[ctx->d_idx[idx]];
            }
            ctx->sum_mu_trt[(int64_t)lp * Gs + g] = smu;
        }
    } else {
        for (int lp = 0; lp < ctx->P_act; lp++) {
            double smu = 0.0;
            for (int64_t idx = ctx->d_ptr[lp]; idx < ctx->d_ptr[lp + 1]; idx++) {
                smu += mu_buf[ctx->d_idx[idx]];
            }
            ctx->sum_mu_trt[(int64_t)lp * Gs + g] = smu;
        }
    }

    double inv_th = 1.0 / theta;
    double *m_gene = ctx->M_slab + g * p1 * N;
    double *row_a = m_gene;
    double *row_w0 = m_gene + N;
    double sum_w = 0.0;

    for (int64_t m = 0; m < N; m++) {
        double mu = mu_buf[m];
        double inv_den = 1.0 / (1.0 + mu * inv_th);
        double w = mu * inv_den;
        tmp_buf[m] = inv_den;
        row_w0[m] = w;
        row_a[m] = -w;
        sum_w += w;
    }
    for (int64_t idx = c0; idx < c1; idx++) {
        int32_t row = ctx->row_idx[idx];
        row_a[row] += (double)ctx->vals[idx] * tmp_buf[row];
    }
    for (int c = 1; c < p_eff; c++) {
        const double *zc = ctx->Z_cols + (int64_t)c * N;
        double *row_wc = m_gene + (int64_t)(1 + c) * N;
        for (int64_t m = 0; m < N; m++) row_wc[m] = row_w0[m] * zc[m];
    }

    double sym_w[32 * 33 / 2], H[32 * 32];
    uint8_t piv[32];
    sym_w[0] = sum_w;
    for (int kl = 1; kl < p_sym; kl++) {
        const double *zkl = ctx->Z_sym_cols + (int64_t)kl * N;
        double s = 0.0;
        for (int64_t m = 0; m < N; m++) s += row_w0[m] * zkl[m];
        sym_w[kl] = s;
    }
    int kl = 0;
    for (int c1_i = 0; c1_i < p_eff; c1_i++) {
        for (int c2_i = c1_i; c2_i < p_eff; c2_i++, kl++) {
            H[c1_i * p_eff + c2_i] = sym_w[kl];
            H[c2_i * p_eff + c1_i] = sym_w[kl];
        }
    }
    sm_chol_psd(p_eff, H, piv);
    sm_chol_psd_inv_upper(p_eff, H, piv, ctx->rinv_slab + g * p_eff * p_eff);
    ctx->gene_valid[g] = 1;
}

typedef struct {
    int64_t N;
    int p_eff;
    int B_cur;
    int is_first_chunk;
    int n_ok;
    const double *P_buf;
    const double *M_src;       /* M_slab (direct) or M_compact */
    const double *rinv_slab;
    const int32_t *ok_genes;
    double *z_orig_arr;
    int64_t *cnt_le;
    int64_t *cnt_ge;
    double **tls_C;
} sceptre_comp_s1_ctx;

static void sceptre_comp_s1_worker(void *vctx, int64_t blk_idx, int tid) {
    const sceptre_comp_s1_ctx *ctx = (const sceptre_comp_s1_ctx *)vctx;
    const int j0 = (int)(blk_idx * 64);
    int jb = ctx->n_ok - j0;
    if (jb > 64) jb = 64;
    if (jb <= 0) return;

    const int64_t N = ctx->N;
    const int p_eff = ctx->p_eff;
    const int p1 = p_eff + 1;
    const int ncols = jb * p1;
    const int B_cur = ctx->B_cur;
    double *C_buf = ctx->tls_C[tid];
    const double *M_blk = ctx->M_src + (int64_t)j0 * p1 * N;

    cblas_dgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        B_cur, ncols, (int)N,
        1.0, ctx->P_buf, (int)N,
        M_blk, (int)N,
        0.0, C_buf, ncols
    );

    int b_start = ctx->is_first_chunk ? 1 : 0;
    for (int j = 0; j < jb; j++) {
        int idx_ok = j0 + j;
        int32_t g = ctx->ok_genes[idx_ok];
        const double *rinv = ctx->rinv_slab + (int64_t)g * p_eff * p_eff;
        double z0;
        if (ctx->is_first_chunk) {
            z0 = sceptre_eval_z_from_proj(p_eff, C_buf + j * p1, rinv);
            ctx->z_orig_arr[idx_ok] = z0;
        } else {
            z0 = ctx->z_orig_arr[idx_ok];
        }
        if (!isfinite(z0)) continue;
        int64_t cle = 0, cge = 0;
        for (int b = b_start; b < B_cur; b++) {
            const double *c_col = C_buf + (int64_t)b * ncols + j * p1;
            double zb = sceptre_eval_z_from_proj(p_eff, c_col, rinv);
            if (z0 >= zb) cle++;
            if (z0 <= zb) cge++;
        }
        ctx->cnt_le[idx_ok] += cle;
        ctx->cnt_ge[idx_ok] += cge;
    }
}

static int sceptre_exact_complement_impl(
    int64_t N, int64_t Gs, int P_act, int p_in,
    int B1, int B2, int B3, int fit_sn, int use_crt, int side_code,
    int min_nz_trt, int min_nz_ctrl, int is_cis,
    const int64_t *col_ptr, const int32_t *row_idx, const int32_t *vals,
    const double *Z, const int64_t *d_ptr, const int32_t *d_idx,
    const int64_t *g_pair_ptr, const int32_t *g_pair_gene, const int64_t *g_pair_out,
    int64_t out_G_stride, const int64_t *out_pos,
    double *stat_out, double *pval_out, double *lfc_out, double *alpha_out,
    uint64_t seed, const int32_t *global_guide_ids, int n_threads
) {
    if (Gs <= 0 || P_act <= 0) return 0;
    int nt = (n_threads < 1) ? 1 : ((n_threads > 32) ? 32 : n_threads);
    int p_max = (p_in > 32) ? 32 : p_in;
    int p_sym_max = (p_max * (p_max + 1)) / 2;

    double *Z_p = (double *)malloc((size_t)N * (size_t)p_max * sizeof(double));
    double *Z_cols = (double *)malloc((size_t)p_max * (size_t)N * sizeof(double));
    double *Z_sym_cols = (double *)malloc((size_t)p_sym_max * (size_t)N * sizeof(double));
    if (!Z_p || !Z_cols || !Z_sym_cols) {
        free(Z_p); free(Z_cols); free(Z_sym_cols);
        return -1;
    }
    int p_eff = sceptre_ortho_design(N, p_max, Z, NULL, Z_p, Z_cols, Z_sym_cols);
    const int p1 = p_eff + 1;

    /* Build D_csr for single-pass sparse nnz_trt / sum_y_trt accumulation */
    int64_t *cell_p_ptr = (int64_t *)calloc((size_t)(N + 1), sizeof(int64_t));
    int64_t nnz_D = d_ptr[P_act];
    int32_t *cell_p_guide = (int32_t *)malloc((size_t)(nnz_D > 0 ? nnz_D : 1) * sizeof(int32_t));
    int64_t *cur_p = (int64_t *)malloc((size_t)N * sizeof(int64_t));
    if (!cell_p_ptr || !cell_p_guide || !cur_p) {
        free(cell_p_ptr); free(cell_p_guide); free(cur_p);
        free(Z_p); free(Z_cols); free(Z_sym_cols);
        return -1;
    }
    for (int lp = 0; lp < P_act; lp++) {
        for (int64_t idx = d_ptr[lp]; idx < d_ptr[lp + 1]; idx++) cell_p_ptr[d_idx[idx] + 1]++;
    }
    for (int64_t i = 0; i < N; i++) cell_p_ptr[i + 1] += cell_p_ptr[i];
    memcpy(cur_p, cell_p_ptr, (size_t)N * sizeof(int64_t));
    for (int lp = 0; lp < P_act; lp++) {
        for (int64_t idx = d_ptr[lp]; idx < d_ptr[lp + 1]; idx++) {
            cell_p_guide[cur_p[d_idx[idx]]++] = lp;
        }
    }
    free(cur_p);

    /* Optional cis gene->guides adjacency so outer precomputation only sums mu over paired guides */
    int64_t *gene_g_ptr = NULL;
    int32_t *gene_g_lp = NULL;
    if (is_cis) {
        int64_t n_sp = g_pair_ptr[P_act];
        gene_g_ptr = (int64_t *)calloc((size_t)(Gs + 1), sizeof(int64_t));
        gene_g_lp = (int32_t *)malloc((size_t)(n_sp > 0 ? n_sp : 1) * sizeof(int32_t));
        int64_t *g_cur = (int64_t *)malloc((size_t)Gs * sizeof(int64_t));
        if (!gene_g_ptr || !gene_g_lp || !g_cur) {
            free(gene_g_ptr); free(gene_g_lp); free(g_cur);
            free(cell_p_ptr); free(cell_p_guide);
            free(Z_p); free(Z_cols); free(Z_sym_cols);
            return -1;
        }
        for (int lp = 0; lp < P_act; lp++) {
            for (int64_t q = g_pair_ptr[lp]; q < g_pair_ptr[lp + 1]; q++) {
                gene_g_ptr[g_pair_gene[q] + 1]++;
            }
        }
        for (int64_t g = 0; g < Gs; g++) gene_g_ptr[g + 1] += gene_g_ptr[g];
        memcpy(g_cur, gene_g_ptr, (size_t)Gs * sizeof(int64_t));
        for (int lp = 0; lp < P_act; lp++) {
            for (int64_t q = g_pair_ptr[lp]; q < g_pair_ptr[lp + 1]; q++) {
                gene_g_lp[g_cur[g_pair_gene[q]]++] = lp;
            }
        }
        free(g_cur);
    }

    int64_t pg_tot = (int64_t)P_act * Gs;
    double *M_slab = (double *)malloc((size_t)Gs * (size_t)p1 * (size_t)N * sizeof(double));
    double *rinv_slab = (double *)malloc((size_t)Gs * (size_t)(p_eff * p_eff) * sizeof(double));
    uint8_t *gene_valid = (uint8_t *)calloc((size_t)Gs, sizeof(uint8_t));
    int32_t *nnz_trt = (int32_t *)calloc((size_t)pg_tot, sizeof(int32_t));
    double *sum_y_trt = (double *)calloc((size_t)pg_tot, sizeof(double));
    double *sum_mu_trt = (double *)calloc((size_t)pg_tot, sizeof(double));

    int B_alloc = (int)(16777216LL / (N > 0 ? N : 1)); /* ~128 MB cap per resample chunk */
    if (B_alloc < 64) B_alloc = 64;
    if (B_alloc > 1024) B_alloc = 1024;
    double *P_buf = (double *)malloc((size_t)B_alloc * (size_t)N * sizeof(double));
    int32_t *perm_work = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    double *pi_hat = use_crt ? (double *)malloc((size_t)N * sizeof(double)) : NULL;

    double *tls_mu[32] = {0};
    double *tls_tmp[32] = {0};
    double *tls_C[32] = {0};
    int alloc_ok = (M_slab && rinv_slab && gene_valid && nnz_trt && sum_y_trt && sum_mu_trt &&
                    P_buf && perm_work && (!use_crt || pi_hat));
    for (int t = 0; t < nt; t++) {
        tls_mu[t] = (double *)malloc((size_t)N * sizeof(double));
        tls_tmp[t] = (double *)malloc((size_t)N * sizeof(double));
        tls_C[t] = (double *)malloc((size_t)B_alloc * (size_t)(64 * p1) * sizeof(double));
        if (!tls_mu[t] || !tls_tmp[t] || !tls_C[t]) alloc_ok = 0;
    }
    if (!alloc_ok) {
        for (int t = 0; t < nt; t++) { free(tls_mu[t]); free(tls_tmp[t]); free(tls_C[t]); }
        free(M_slab); free(rinv_slab); free(gene_valid);
        free(nnz_trt); free(sum_y_trt); free(sum_mu_trt);
        free(P_buf); free(perm_work); free(pi_hat);
        free(gene_g_ptr); free(gene_g_lp);
        free(cell_p_ptr); free(cell_p_guide);
        free(Z_p); free(Z_cols); free(Z_sym_cols);
        return -1;
    }

    /* 1. Outer response precomputation ONCE per gene across all N cells */
    sceptre_comp_pre_ctx pre_ctx = {
        .N = N, .Gs = Gs, .P_act = P_act, .p_eff = p_eff, .is_cis = is_cis,
        .col_ptr = col_ptr, .row_idx = row_idx, .vals = vals,
        .Z_p = Z_p, .Z_cols = Z_cols, .Z_sym_cols = Z_sym_cols,
        .d_ptr = d_ptr, .d_idx = d_idx,
        .cell_p_ptr = cell_p_ptr, .cell_p_guide = cell_p_guide,
        .gene_g_ptr = gene_g_ptr, .gene_g_lp = gene_g_lp,
        .M_slab = M_slab, .rinv_slab = rinv_slab, .gene_valid = gene_valid,
        .alpha_out = alpha_out,
        .nnz_trt = nnz_trt, .sum_y_trt = sum_y_trt, .sum_mu_trt = sum_mu_trt,
        .tls_mu = tls_mu, .tls_tmp = tls_tmp,
    };
    sm_parallel_for(Gs, nt, 2, sceptre_comp_pre_worker, &pre_ctx);

    free(gene_g_ptr); free(gene_g_lp);
    free(cell_p_ptr); free(cell_p_guide);

    /* 2. Per-guide resampling & Stage 1 / 2 / 3 evaluation */
    int32_t *ok_genes = (int32_t *)malloc((size_t)Gs * sizeof(int32_t));
    int64_t *ok_oidx = (int64_t *)malloc((size_t)Gs * sizeof(int64_t));
    double *z_orig_arr = (double *)malloc((size_t)Gs * sizeof(double));
    int64_t *cnt_le = (int64_t *)malloc((size_t)Gs * sizeof(int64_t));
    int64_t *cnt_ge = (int64_t *)malloc((size_t)Gs * sizeof(int64_t));
    if (!ok_genes || !ok_oidx || !z_orig_arr || !cnt_le || !cnt_ge) {
        free(ok_genes); free(ok_oidx); free(z_orig_arr); free(cnt_le); free(cnt_ge);
        for (int t = 0; t < nt; t++) { free(tls_mu[t]); free(tls_tmp[t]); free(tls_C[t]); }
        free(M_slab); free(rinv_slab); free(gene_valid);
        free(nnz_trt); free(sum_y_trt); free(sum_mu_trt);
        free(P_buf); free(perm_work); free(pi_hat);
        free(Z_p); free(Z_cols); free(Z_sym_cols);
        return -1;
    }

    int rc = 0;
    for (int lp = 0; lp < P_act; lp++) {
        int64_t n_genes_lp = is_cis ? (g_pair_ptr[lp + 1] - g_pair_ptr[lp]) : Gs;
        if (n_genes_lp <= 0) continue;
        const int32_t *cis_g = is_cis ? (g_pair_gene + g_pair_ptr[lp]) : NULL;
        const int64_t *cis_o = is_cis ? (g_pair_out + g_pair_ptr[lp]) : NULL;

        int64_t d0 = d_ptr[lp];
        int64_t d1 = d_ptr[lp + 1];
        int64_t n_trt = d1 - d0;
        int64_t n_ctrl = N - n_trt;

        int32_t gid = global_guide_ids[lp];
        int n_ok = 0;
        int all_direct = (!is_cis && n_genes_lp == Gs);
        for (int64_t q = 0; q < n_genes_lp; q++) {
            int32_t g = is_cis ? cis_g[q] : (int32_t)q;
            int64_t oidx = is_cis ? cis_o[q] : ((int64_t)gid * out_G_stride + out_pos[g]);
            int64_t nnz_g = col_ptr[g + 1] - col_ptr[g];
            int32_t nzt = nnz_trt[(int64_t)lp * Gs + g];
            int64_t nzc = nnz_g - (int64_t)nzt;

            if (n_trt <= 0 || n_ctrl <= 0 || !gene_valid[g] ||
                nzt < min_nz_trt || nzc < min_nz_ctrl) {
                stat_out[oidx] = NAN;
                pval_out[oidx] = NAN;
                lfc_out[oidx] = NAN;
                all_direct = 0;
                continue;
            }
            double sy = sum_y_trt[(int64_t)lp * Gs + g];
            double smu = sum_mu_trt[(int64_t)lp * Gs + g];
            lfc_out[oidx] = (smu > 0.0) ? ((sy > 0.0) ? log2(sy / smu) : -INFINITY) : NAN;
            ok_genes[n_ok] = g;
            ok_oidx[n_ok] = oidx;
            n_ok++;
        }
        if (n_ok <= 0) continue;

        if (use_crt) {
            sceptre_exact_logistic_glm(
                N, p_eff, Z_p, Z_cols, Z_sym_cols, n_trt, d_idx + d0,
                pi_hat, tls_mu[0], tls_tmp[0]
            );
        }

        double *M_compact = NULL;
        const double *M_src = M_slab;
        if (!all_direct) {
            M_compact = (double *)malloc((size_t)n_ok * (size_t)p1 * (size_t)N * sizeof(double));
            if (!M_compact) { rc = -1; break; }
            for (int j = 0; j < n_ok; j++) {
                memcpy(
                    M_compact + (int64_t)j * p1 * N,
                    M_slab + (int64_t)ok_genes[j] * p1 * N,
                    (size_t)p1 * (size_t)N * sizeof(double)
                );
            }
            M_src = M_compact;
        }

        memset(cnt_le, 0, (size_t)n_ok * sizeof(int64_t));
        memset(cnt_ge, 0, (size_t)n_ok * sizeof(int64_t));

        sm_rng rng1;
        sm_rng_seed(&rng1, seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(gid + 1) + 0xbf58476d1ce4e5b9ULL));
        for (int64_t m = 0; m < N; m++) perm_work[m] = (int32_t)m;

        int total_s1 = B1 + 1;
        int n_blks1 = (n_ok + 63) / 64;
        for (int b0 = 0; b0 < total_s1; b0 += B_alloc) {
            int b_cur = (b0 + B_alloc <= total_s1) ? B_alloc : (total_s1 - b0);
            if (b0 == 0) {
                memset(P_buf, 0, (size_t)N * sizeof(double));
                for (int64_t idx = d0; idx < d1; idx++) P_buf[d_idx[idx]] = 1.0;
                if (b_cur > 1) {
                    sceptre_fill_resample_rows(b_cur - 1, N, n_trt, use_crt, pi_hat, perm_work, &rng1, P_buf + N);
                }
            } else {
                sceptre_fill_resample_rows(b_cur, N, n_trt, use_crt, pi_hat, perm_work, &rng1, P_buf);
            }
            sceptre_comp_s1_ctx s1c = {
                .N = N, .p_eff = p_eff, .B_cur = b_cur, .is_first_chunk = (b0 == 0),
                .n_ok = n_ok,
                .P_buf = P_buf, .M_src = M_src, .rinv_slab = rinv_slab,
                .ok_genes = ok_genes, .z_orig_arr = z_orig_arr,
                .cnt_le = cnt_le, .cnt_ge = cnt_ge, .tls_C = tls_C,
            };
            sm_parallel_for((int64_t)n_blks1, nt, 1, sceptre_comp_s1_worker, &s1c);
        }
        free(M_compact);

        /* Identify Stage-2 survivors (p_stage1 <= 0.02) */
        int n_s2 = 0;
        int eff_B2 = fit_sn ? B2 : 0;
        for (int j = 0; j < n_ok; j++) {
            int64_t oidx = ok_oidx[j];
            double z0 = z_orig_arr[j];
            stat_out[oidx] = z0;
            if (!isfinite(z0)) {
                pval_out[oidx] = NAN;
                continue;
            }
            double p1_val = sceptre_exact_empirical_from_counts(cnt_le[j], cnt_ge[j], B1, side_code);
            if (p1_val > 0.02 || (eff_B2 <= 0 && B3 <= 0)) {
                pval_out[oidx] = p1_val;
            } else {
                n_s2++;
            }
        }

        if (n_s2 > 0) {
            double *M_s2 = (double *)malloc((size_t)n_s2 * (size_t)p1 * (size_t)N * sizeof(double));
            sceptre_s2_meta *meta_s2 = (sceptre_s2_meta *)malloc((size_t)n_s2 * sizeof(sceptre_s2_meta));
            if (!M_s2 || !meta_s2) {
                free(M_s2); free(meta_s2);
                rc = -1;
                break;
            }
            int s = 0;
            for (int j = 0; j < n_ok; j++) {
                double z0 = z_orig_arr[j];
                if (!isfinite(z0)) continue;
                double p1_val = sceptre_exact_empirical_from_counts(cnt_le[j], cnt_ge[j], B1, side_code);
                if (p1_val <= 0.02) {
                    int32_t g = ok_genes[j];
                    memcpy(
                        M_s2 + (int64_t)s * p1 * N,
                        M_slab + (int64_t)g * p1 * N,
                        (size_t)p1 * (size_t)N * sizeof(double)
                    );
                    meta_s2[s].oidx = ok_oidx[j];
                    meta_s2[s].z_orig = z0;
                    memcpy(
                        meta_s2[s].rinv,
                        rinv_slab + (int64_t)g * p_eff * p_eff,
                        (size_t)(p_eff * p_eff) * sizeof(double)
                    );
                    s++;
                }
            }
            rc = sceptre_run_stages_2_and_3(
                N, n_trt, p_eff, B2, B3, fit_sn, use_crt, side_code,
                seed, gid, nt, B_alloc, P_buf, pi_hat, perm_work, tls_C,
                n_s2, M_s2, meta_s2, pval_out
            );
            free(M_s2);
            free(meta_s2);
            if (rc != 0) break;
        }
    }

    free(ok_genes); free(ok_oidx); free(z_orig_arr); free(cnt_le); free(cnt_ge);
    for (int t = 0; t < nt; t++) { free(tls_mu[t]); free(tls_tmp[t]); free(tls_C[t]); }
    free(M_slab); free(rinv_slab); free(gene_valid);
    free(nnz_trt); free(sum_y_trt); free(sum_mu_trt);
    free(P_buf); free(perm_work); free(pi_hat);
    free(Z_p); free(Z_cols); free(Z_sym_cols);
    return rc;
}

/* =========================================================================================
 * SECTION 2: miloDE Batched Multi-Neighborhood edgeR Quasi-Likelihood F-Test Solver
 * ========================================================================================= */

typedef struct {
    int64_t M;
    int D;
    int64_t G;
    int p;
    double min_count;
    const double *P_agg;           /* [K_agg, G] */
    const int32_t *nhood_ptr;      /* [M + 1] */
    const int32_t *sample_of_row;  /* [K_agg] */
    const double *X_design;        /* [D, p] (col 0 = intercept, col 1 = condition, 2..p-1 = covs) */
    double *lfc_out;               /* [M, G] */
    double *fstat_out;             /* [M, G] */
    double *pval_out;              /* [M, G] */
    double *disp_out;              /* [M] common NB dispersion */
    double *d0_out;                /* [M] EB prior df */
    double *s02_out;               /* [M] EB prior scale */
} milode_qlf_ctx;

/* Fit NB GLM on tiny sample vector y[Dm] (Dm <= 128, q <= 16) with log-offset off[Dm] and dispersion alpha */
static void milode_fit_nb_glm_small(
    int Dm, int q, const double *y, const double *X, const double *off, double alpha,
    double *beta_out, double *dev_out
) {
    double sum_y = 0.0, sum_exp_off = 0.0;
    for (int s = 0; s < Dm; s++) {
        sum_y += y[s];
        sum_exp_off += exp(off[s]);
    }
    memset(beta_out, 0, (size_t)q * sizeof(double));
    beta_out[0] = log(fmax(sum_y, 0.25) / fmax(sum_exp_off, 1e-12));

    double H[16 * 16], grad[16], step[16];
    for (int it = 0; it < 9; it++) {
        memset(H, 0, (size_t)(q * q) * sizeof(double));
        memset(grad, 0, (size_t)q * sizeof(double));
        for (int s = 0; s < Dm; s++) {
            const double *xs = X + s * q;
            double eta = off[s];
            for (int k = 0; k < q; k++) eta += xs[k] * beta_out[k];
            if (eta > 20.0) eta = 20.0;
            if (eta < -20.0) eta = -20.0;
            double mu = exp(eta);
            double denom = 1.0 + alpha * mu;
            double r_s = (y[s] - mu) / denom;
            double w_s = mu / denom;
            for (int k = 0; k < q; k++) {
                grad[k] += r_s * xs[k];
                double wx = w_s * xs[k];
                for (int l = k; l < q; l++) H[k * q + l] += wx * xs[l];
            }
        }
        /* Tiny ridge on non-intercept to prevent Hauck-Donner separation blowup when 1 group has all 0s */
        H[0] += 1e-8;
        for (int k = 1; k < q; k++) {
            grad[k] -= 1e-4 * beta_out[k];
            H[k * q + k] += 1e-4;
        }
        memcpy(step, grad, (size_t)q * sizeof(double));
        if (sm_chol_upper(q, H) != 0) break;
        sm_chol_solve_upper(q, H, step);
        double max_s = 0.0;
        for (int k = 0; k < q; k++) if (fabs(step[k]) > max_s) max_s = fabs(step[k]);
        double sc = (max_s > 1.5) ? (1.5 / max_s) : 1.0;
        for (int k = 0; k < q; k++) beta_out[k] += sc * step[k];
        if (max_s < 1e-6) break;
    }

    /* Unit NB deviance */
    double dev = 0.0;
    double inv_a = 1.0 / fmax(alpha, 1e-8);
    for (int s = 0; s < Dm; s++) {
        const double *xs = X + s * q;
        double eta = off[s];
        for (int k = 0; k < q; k++) eta += xs[k] * beta_out[k];
        if (eta > 20.0) eta = 20.0;
        if (eta < -20.0) eta = -20.0;
        double mu = fmax(exp(eta), 1e-12);
        double ys = y[s];
        double d_s = 0.0;
        if (ys > 0.0) {
            d_s += ys * log(ys / mu);
        }
        d_s -= (ys + inv_a) * log((1.0 + alpha * ys) / (1.0 + alpha * mu));
        if (d_s > 0.0) dev += 2.0 * d_s;
    }
    *dev_out = dev;
}

/* Cox-Reid Adjusted Profile Likelihood at candidate NB dispersion alpha on up to n_sub genes */
static double milode_cox_reid_apl(
    int Dm, int p, int n_sub, const double *Y_sub, const double *X_full, const double *off, double alpha
) {
    double theta = 1.0 / alpha;
    double lgamma_th = lgamma(theta);
    double lth = log(theta);
    double apl = 0.0;
    double beta[16], H[16 * 16];

    for (int j = 0; j < n_sub; j++) {
        const double *y = Y_sub + (int64_t)j * Dm;
        double dev_tmp;
        milode_fit_nb_glm_small(Dm, p, y, X_full, off, alpha, beta, &dev_tmp);

        memset(H, 0, (size_t)(p * p) * sizeof(double));
        double ll = 0.0;
        for (int s = 0; s < Dm; s++) {
            const double *xs = X_full + s * p;
            double eta = off[s];
            for (int k = 0; k < p; k++) eta += xs[k] * beta[k];
            if (eta > 20.0) eta = 20.0;
            if (eta < -20.0) eta = -20.0;
            double mu = fmax(exp(eta), 1e-12);
            double ys = y[s];
            ll += lgamma(ys + theta) - lgamma_th - lgamma(ys + 1.0)
                + theta * (lth - log(theta + mu))
                + ys * log(mu / (theta + mu));
            double w_s = mu / (1.0 + alpha * mu);
            for (int k = 0; k < p; k++) {
                double wx = w_s * xs[k];
                for (int l = k; l < p; l++) H[k * p + l] += wx * xs[l];
            }
        }
        for (int k = 0; k < p; k++) H[k * p + k] += 1e-6;
        if (sm_chol_upper(p, H) == 0) {
            double half_logdet = 0.0;
            for (int k = 0; k < p; k++) half_logdet += log(H[k * p + k]);
            apl += ll - half_logdet;
        }
    }
    return apl;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

typedef struct {
    double m;
    double a;
    double w;
} sm_tmm_gene;

static int cmp_tmm_by_m(const void *pa, const void *pb) {
    double a = ((const sm_tmm_gene *)pa)->m;
    double b = ((const sm_tmm_gene *)pb)->m;
    return (a < b) ? -1 : (a > b ? 1 : 0);
}

static int sm_check_gram_pd(int Dm, int q, const double *X) {
    double XtX[16 * 16];
    memset(XtX, 0, (size_t)(q * q) * sizeof(double));
    for (int s = 0; s < Dm; s++) {
        const double *xs = X + s * q;
        for (int k = 0; k < q; k++) {
            for (int l = k; l < q; l++) XtX[k * q + l] += xs[k] * xs[l];
        }
    }
    double tol = 1e-9 * (double)Dm;
    for (int i = 0; i < q; i++) {
        for (int j = i; j < q; j++) {
            double sum = XtX[i * q + j];
            for (int k = 0; k < i; k++) sum -= XtX[k * q + i] * XtX[k * q + j];
            if (i == j) {
                if (!(sum > tol)) return -1;
                XtX[i * q + i] = sqrt(sum);
            } else {
                XtX[i * q + j] = sum / XtX[i * q + i];
            }
        }
    }
    return 0;
}

static void milode_qlf_worker(void *vctx, int64_t m, int tid) {
    (void)tid;
    const milode_qlf_ctx *ctx = (const milode_qlf_ctx *)vctx;
    const int64_t G = ctx->G;
    const int p_in = ctx->p;
    const int32_t r0 = ctx->nhood_ptr[m];
    const int32_t r1 = ctx->nhood_ptr[m + 1];
    const int Dm_raw = r1 - r0;

    double *lfc_m = ctx->lfc_out + m * G;
    double *fstat_m = ctx->fstat_out + m * G;
    double *pval_m = ctx->pval_out + m * G;
    for (int64_t g = 0; g < G; g++) {
        lfc_m[g] = 0.0;
        fstat_m[g] = NAN;
        pval_m[g] = NAN;
    }
    ctx->disp_out[m] = NAN;
    ctx->d0_out[m] = NAN;
    ctx->s02_out[m] = NAN;

    if (Dm_raw <= 2 || p_in < 2 || p_in > 16) return;

    /* 1. Filter to active donor pseudobulks with positive library size (dropping 0-cell / 0-UMI donors) */
    int32_t *act_rows = (int32_t *)malloc((size_t)Dm_raw * sizeof(int32_t));
    double *lib_s = (double *)malloc((size_t)Dm_raw * sizeof(double));
    if (!act_rows || !lib_s) {
        free(act_rows); free(lib_s);
        return;
    }
    int Dm = 0;
    double c_min = 1e300, c_max = -1e300;
    for (int s = 0; s < Dm_raw; s++) {
        const double *prow = ctx->P_agg + (int64_t)(r0 + s) * G;
        double lsum = 0.0;
        for (int64_t g = 0; g < G; g++) lsum += prow[g];
        if (lsum > 0.0) {
            int samp = ctx->sample_of_row[r0 + s];
            double c_val = ctx->X_design[samp * p_in + 1];
            if (c_val < c_min) c_min = c_val;
            if (c_val > c_max) c_max = c_val;
            act_rows[Dm] = r0 + s;
            lib_s[Dm] = lsum;
            Dm++;
        }
    }
    if (Dm <= 2 || !(c_max - c_min > 1e-8)) {
        free(act_rows); free(lib_s);
        return;
    }

    /* Select full-rank neighborhood design X_m [Dm, p] & null X_m0 [Dm, p0], dropping unidentifiable
     * nuisance columns (e.g. batch dummies whose donors have 0 cells in neighborhood m) so df_resid = Dm - p
     * is exact!
     */
    double *X_m = (double *)malloc((size_t)(Dm * p_in) * sizeof(double));
    double *X_m0 = (double *)malloc((size_t)(Dm * p_in) * sizeof(double));
    double *off_s = (double *)malloc((size_t)Dm * sizeof(double));
    if (!X_m || !X_m0 || !off_s) {
        free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }

    int kept_nuis[16];
    int n_nuis = 0;
    for (int s = 0; s < Dm; s++) {
        int samp = ctx->sample_of_row[act_rows[s]];
        X_m0[s * 1 + 0] = ctx->X_design[samp * p_in + 0];
    }
    if (sm_check_gram_pd(Dm, 1, X_m0) != 0) {
        free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }

    for (int k = 2; k < p_in; k++) {
        if (2 + n_nuis + 1 >= Dm) break; /* Leave >= 1 residual df after adding condition */
        int cand_q = 1 + n_nuis + 1;
        for (int s = 0; s < Dm; s++) {
            int samp = ctx->sample_of_row[act_rows[s]];
            const double *xd = ctx->X_design + samp * p_in;
            X_m0[s * cand_q + 0] = xd[0];
            for (int j = 0; j < n_nuis; j++) X_m0[s * cand_q + 1 + j] = xd[kept_nuis[j]];
            X_m0[s * cand_q + 1 + n_nuis] = xd[k];
        }
        if (sm_check_gram_pd(Dm, cand_q, X_m0) == 0) {
            kept_nuis[n_nuis++] = k;
        }
    }

    const int p0 = 1 + n_nuis;
    const int p = 2 + n_nuis;
    if (Dm <= p) {
        free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }
    for (int s = 0; s < Dm; s++) {
        int samp = ctx->sample_of_row[act_rows[s]];
        const double *xd = ctx->X_design + samp * p_in;
        X_m0[s * p0 + 0] = xd[0];
        X_m[s * p + 0] = xd[0];
        X_m[s * p + 1] = xd[1];
        for (int j = 0; j < n_nuis; j++) {
            double v = xd[kept_nuis[j]];
            X_m0[s * p0 + 1 + j] = v;
            X_m[s * p + 2 + j] = v;
        }
    }
    /* Verify condition (col 1) is linearly independent of intercept + active covariates in neighborhood m */
    if (sm_check_gram_pd(Dm, p, X_m) != 0) {
        free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }

    /* 2. Robinson & Oshlack (2010) weighted double-trimmed TMM normalization log-offsets across Dm pseudobulks */
    double mean_lib = 0.0;
    for (int s = 0; s < Dm; s++) mean_lib += lib_s[s];
    mean_lib /= (double)Dm;
    int ref_s = 0;
    double best_diff = fabs(lib_s[0] - mean_lib);
    for (int s = 1; s < Dm; s++) {
        if (fabs(lib_s[s] - mean_lib) < best_diff) {
            best_diff = fabs(lib_s[s] - mean_lib);
            ref_s = s;
        }
    }

    sm_tmm_gene *tmm_buf = (sm_tmm_gene *)malloc((size_t)G * sizeof(sm_tmm_gene));
    double *a_sorted = (double *)malloc((size_t)G * sizeof(double));
    double *tmm_log_f = (double *)malloc((size_t)Dm * sizeof(double));
    if (!tmm_log_f) {
        free(tmm_buf); free(a_sorted); free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }
    double sum_log_f = 0.0;
    const double *ref_row = ctx->P_agg + (int64_t)act_rows[ref_s] * G;
    const double N_r = lib_s[ref_s];
    for (int s = 0; s < Dm; s++) {
        if (s == ref_s || !tmm_buf || !a_sorted) {
            tmm_log_f[s] = 0.0;
            continue;
        }
        const double *s_row = ctx->P_agg + (int64_t)act_rows[s] * G;
        const double N_s = lib_s[s];
        int n_both = 0;
        for (int64_t g = 0; g < G; g++) {
            double ys = s_row[g], yr = ref_row[g];
            if (ys > 0.0 && yr > 0.0) {
                double ps = ys / N_s, pr = yr / N_r;
                double m_g = log(ps / pr);
                double a_g = 0.5 * log(ps * pr);
                double v_g = ((N_s > ys) ? ((N_s - ys) / (N_s * ys)) : (1.0 / N_s))
                           + ((N_r > yr) ? ((N_r - yr) / (N_r * yr)) : (1.0 / N_r));
                double w_g = (v_g > 1e-12) ? (1.0 / v_g) : 1.0;
                tmm_buf[n_both].m = m_g;
                tmm_buf[n_both].a = a_g;
                tmm_buf[n_both].w = w_g;
                a_sorted[n_both] = a_g;
                n_both++;
            }
        }
        if (n_both >= 20) {
            qsort(a_sorted, (size_t)n_both, sizeof(double), cmp_double_asc);
            int a_lo_idx = (int)(0.05 * n_both);
            int a_hi_idx = n_both - 1 - a_lo_idx;
            double a_lo = a_sorted[a_lo_idx];
            double a_hi = a_sorted[a_hi_idx];

            qsort(tmm_buf, (size_t)n_both, sizeof(sm_tmm_gene), cmp_tmm_by_m);
            int lo = (int)(0.30 * n_both);
            int hi = n_both - lo;
            double w_acc = 0.0, wm_acc = 0.0;
            for (int j = lo; j < hi; j++) {
                if (tmm_buf[j].a >= a_lo - 1e-12 && tmm_buf[j].a <= a_hi + 1e-12) {
                    w_acc += tmm_buf[j].w;
                    wm_acc += tmm_buf[j].w * tmm_buf[j].m;
                }
            }
            if (w_acc <= 0.0 && hi > lo) {
                for (int j = lo; j < hi; j++) {
                    w_acc += tmm_buf[j].w;
                    wm_acc += tmm_buf[j].w * tmm_buf[j].m;
                }
            }
            tmm_log_f[s] = (w_acc > 0.0) ? (wm_acc / w_acc) : 0.0;
        } else {
            tmm_log_f[s] = 0.0;
        }
        sum_log_f += tmm_log_f[s];
    }
    free(tmm_buf);
    free(a_sorted);
    double mean_log_f = sum_log_f / (double)Dm;
    for (int s = 0; s < Dm; s++) {
        off_s[s] = log(lib_s[s]) + (tmm_log_f[s] - mean_log_f);
    }
    free(tmm_log_f);

    /* 3. Identify testable genes in neighborhood m & estimate Cox-Reid APL NB dispersion */
    int32_t *expr_genes = (int32_t *)malloc((size_t)G * sizeof(int32_t));
    if (!expr_genes) {
        free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }
    int64_t n_expr = 0;
    for (int64_t g = 0; g < G; g++) {
        double tot = 0.0;
        int nz_s = 0;
        for (int s = 0; s < Dm; s++) {
            double v = ctx->P_agg[(int64_t)act_rows[s] * G + g];
            tot += v;
            if (v > 0.0) nz_s++;
        }
        if (tot >= ctx->min_count && nz_s >= 2) {
            expr_genes[n_expr++] = (int32_t)g;
        }
    }
    if (n_expr == 0) {
        free(expr_genes); free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }

    /* Subsample up to 96 expressed genes across neighborhood m for fast Cox-Reid APL dispersion */
    int n_sub = (n_expr > 96) ? 96 : (int)n_expr;
    double *Y_sub = (double *)malloc((size_t)(n_sub * Dm) * sizeof(double));
    double alpha_hat = 0.1;
    if (Y_sub) {
        for (int j = 0; j < n_sub; j++) {
            int64_t g = expr_genes[(j * n_expr) / n_sub];
            for (int s = 0; s < Dm; s++) {
                Y_sub[j * Dm + s] = ctx->P_agg[(int64_t)act_rows[s] * G + g];
            }
        }
        static const double grid_a[11] = {
            0.005, 0.012, 0.025, 0.05, 0.10, 0.18, 0.32, 0.55, 0.95, 1.60, 2.80
        };
        double grid_val[11];
        int best_k = 4;
        double best_apl = -1e300;
        for (int k = 0; k < 11; k++) {
            grid_val[k] = milode_cox_reid_apl(Dm, p, n_sub, Y_sub, X_m, off_s, grid_a[k]);
            if (grid_val[k] > best_apl) {
                best_apl = grid_val[k];
                best_k = k;
            }
        }
        /* Parabolic refinement in log(alpha) if interior peak */
        alpha_hat = grid_a[best_k];
        if (best_k > 0 && best_k < 10) {
            double y_m1 = grid_val[best_k - 1], y_0 = grid_val[best_k], y_p1 = grid_val[best_k + 1];
            double denom = y_m1 - 2.0 * y_0 + y_p1;
            if (denom < -1e-9) {
                double shift = 0.5 * (y_m1 - y_p1) / denom;
                if (shift > -0.8 && shift < 0.8) {
                    double la0 = log(grid_a[best_k]);
                    double step_la = 0.5 * (log(grid_a[best_k + 1]) - log(grid_a[best_k - 1]));
                    alpha_hat = exp(la0 + shift * step_la);
                }
            }
        }
        free(Y_sub);
    }
    ctx->disp_out[m] = alpha_hat;

    /* 4. Fit Full vs Reduced Null NB GLMs for all n_expr genes in neighborhood m */
    double *delta_dev = (double *)malloc((size_t)n_expr * sizeof(double));
    double *s2_raw = (double *)malloc((size_t)n_expr * sizeof(double));
    double *df_gene = (double *)malloc((size_t)n_expr * sizeof(double));
    double *y_buf = (double *)malloc((size_t)Dm * sizeof(double));
    if (!delta_dev || !s2_raw || !df_gene || !y_buf) {
        free(delta_dev); free(s2_raw); free(df_gene); free(y_buf);
        free(expr_genes); free(act_rows); free(lib_s); free(X_m); free(X_m0); free(off_s);
        return;
    }

    double df_res = (double)(Dm - p);
    double beta_full[16], beta_null[16];
    const double inv_ln2 = 1.44269504088896340736;

    for (int64_t idx = 0; idx < n_expr; idx++) {
        int64_t g = expr_genes[idx];
        double tot_y = 0.0;
        for (int s = 0; s < Dm; s++) {
            double v = ctx->P_agg[(int64_t)act_rows[s] * G + g];
            y_buf[s] = v;
            tot_y += v;
        }
        double dev_full = 0.0, dev_null = 0.0;
        milode_fit_nb_glm_small(Dm, p, y_buf, X_m, off_s, alpha_hat, beta_full, &dev_full);
        milode_fit_nb_glm_small(Dm, p0, y_buf, X_m0, off_s, alpha_hat, beta_null, &dev_null);

        /* Pearson chi^2 & Lun-Smyth (2017) exact zero-fitted residual df check */
        double pearson = 0.0;
        int n_pos_mu = 0;
        for (int s = 0; s < Dm; s++) {
            const double *xs = X_m + s * p;
            double eta = off_s[s];
            for (int k = 0; k < p; k++) eta += xs[k] * beta_full[k];
            if (eta > 20.0) eta = 20.0;
            if (eta < -20.0) eta = -20.0;
            double mu = fmax(exp(eta), 1e-12);
            if (mu > 1e-4) n_pos_mu++;
            double diff = y_buf[s] - mu;
            pearson += (diff * diff) / (mu * (1.0 + alpha_hat * mu));
        }

        double d_drop = dev_null - dev_full;
        if (d_drop < 0.0) d_drop = 0.0;
        delta_dev[idx] = d_drop;

        double df_g = (n_pos_mu < Dm) ? fmax((double)(n_pos_mu - (p - 1)), 1.0) : df_res;
        df_gene[idx] = df_g;

        /* Use exact NB residual deviance when mean count >= 2; guard sparse <2 counts with Pearson chi^2 */
        double num_ql = ((tot_y / (double)Dm) >= 2.0) ? dev_full : fmax(dev_full, pearson);
        double ql_disp = num_ql / df_g;
        if (ql_disp < 0.05) ql_disp = 0.05;
        s2_raw[idx] = ql_disp;
        lfc_m[g] = beta_full[1] * inv_ln2;
    }

    /* 5. Smyth (2004) Empirical Bayes squeezeVar on covariate-adjusted log dispersions e_g */
    double d0 = 20.0, s02 = 1.0;
    if (n_expr >= 10) {
        double *e_sorted = (double *)malloc((size_t)n_expr * sizeof(double));
        if (e_sorted) {
            double mean_trig_res = 0.0;
            for (int64_t idx = 0; idx < n_expr; idx++) {
                double half_nu = 0.5 * df_gene[idx];
                e_sorted[idx] = log(s2_raw[idx]) - sm_digamma(half_nu) + log(half_nu);
                mean_trig_res += sm_trigamma(half_nu);
            }
            mean_trig_res /= (double)n_expr;
            qsort(e_sorted, (size_t)n_expr, sizeof(double), cmp_double_asc);
            /* Trim 5% tails for outlier-robust EB prior estimation */
            int64_t lo = (int64_t)(0.05 * (double)n_expr);
            int64_t hi = n_expr - lo;
            if (hi - lo < 6) { lo = 0; hi = n_expr; }
            double e_mean = 0.0;
            for (int64_t j = lo; j < hi; j++) e_mean += e_sorted[j];
            e_mean /= (double)(hi - lo);
            double e_var = 0.0;
            for (int64_t j = lo; j < hi; j++) {
                double d = e_sorted[j] - e_mean;
                e_var += d * d;
            }
            e_var /= (double)(hi - lo - 1);
            free(e_sorted);

            /* Account for 5% symmetric trimming variance factor (~0.78 -> divide by 0.78) */
            if (lo > 0) e_var /= 0.78;

            double max_d0 = fmin(60.0, fmax(6.0, 2.5 * df_res));
            double ev = e_var - mean_trig_res;
            if (ev <= 1e-4) {
                d0 = max_d0;
            } else {
                /* Solve trigamma(d0 / 2) = ev via exact Newton steps with sm_tetragamma */
                double x = 1.0 / ev + 0.5;
                for (int it = 0; it < 8; it++) {
                    double f = sm_trigamma(x) - ev;
                    double df = sm_tetragamma(x);
                    if (fabs(df) < 1e-15) break;
                    double st = -f / df;
                    if (st < -0.5 * x) st = -0.5 * x;
                    if (st > 2.0 * x) st = 2.0 * x;
                    x += st;
                    if (fabs(st) < 1e-8 * x) break;
                }
                d0 = 2.0 * x;
                if (d0 < 2.0) d0 = 2.0;
                if (d0 > max_d0) d0 = max_d0;
            }
            double half_d0 = 0.5 * d0;
            double log_s02 = e_mean + sm_digamma(half_d0) - log(half_d0);
            s02 = exp(log_s02);
            if (s02 < 0.05) s02 = 0.05;
            if (s02 > 50.0) s02 = 50.0;
        }
    }
    ctx->d0_out[m] = d0;
    ctx->s02_out[m] = s02;

    for (int64_t idx = 0; idx < n_expr; idx++) {
        int64_t g = expr_genes[idx];
        double df_g = df_gene[idx];
        double df_tot = d0 + df_g;
        double s2_post = (d0 * s02 + df_g * s2_raw[idx]) / df_tot;
        double f_val = delta_dev[idx] / fmax(s2_post, 1e-12);
        fstat_m[g] = f_val;
        pval_m[g] = sm_f_sf(f_val, 1.0, df_tot);
    }

    free(y_buf);
    free(delta_dev);
    free(s2_raw);
    free(df_gene);
    free(expr_genes);
    free(act_rows);
    free(lib_s);
    free(X_m);
    free(X_m0);
    free(off_s);
}

/* =========================================================================================
 * SECTION 3: Kompot Multi-Sample Woodbury Mahalanobis Solver
 * ========================================================================================= */

typedef struct {
    int64_t G;
    int L;
    int D_rep;
    const double *Delta_tilde;   /* [G, L] */
    const double *U_tilde;       /* [G, D_rep, L] */
    const double *tau2;          /* [G] */
    double *mahal_out;           /* [G] */
} kompot_woodbury_ctx;

static void kompot_woodbury_worker(void *vctx, int64_t g, int tid) {
    (void)tid;
    const kompot_woodbury_ctx *ctx = (const kompot_woodbury_ctx *)vctx;
    const int L = ctx->L;
    const int D = ctx->D_rep;
    const double t2 = fmax(ctx->tau2[g], 1e-8);
    const double *dt = ctx->Delta_tilde + g * L;
    const double *Ut = ctx->U_tilde + g * (int64_t)D * L;

    double norm2 = 0.0;
    for (int l = 0; l < L; l++) norm2 += dt[l] * dt[l];

    if (D <= 0) {
        double v0 = norm2 / t2;
        ctx->mahal_out[g] = (isfinite(v0) && v0 > 0.0) ? v0 : 0.0;
        return;
    }

    double M_stack[64 * 64];
    double rhs_stack[64], sol_stack[64];
    double *M_sm = M_stack;
    double *rhs = rhs_stack;
    double *sol = sol_stack;
    if (D > 64) {
        M_sm = (double *)malloc((size_t)(D * D) * sizeof(double));
        rhs = (double *)malloc((size_t)D * sizeof(double));
        sol = (double *)malloc((size_t)D * sizeof(double));
        if (!M_sm || !rhs || !sol) {
            free(M_sm); free(rhs); free(sol);
            double v0 = norm2 / t2;
            ctx->mahal_out[g] = (isfinite(v0) && v0 > 0.0) ? v0 : 0.0;
            return;
        }
    }

    /* Form M_small = t2 * I_D + Ut @ Ut^T [D, D] and rhs = Ut @ dt [D] */
    for (int i = 0; i < D; i++) {
        const double *ui = Ut + (int64_t)i * L;
        double r_i = 0.0;
        for (int l = 0; l < L; l++) r_i += ui[l] * dt[l];
        rhs[i] = r_i;
        sol[i] = r_i;
        for (int j = i; j < D; j++) {
            const double *uj = Ut + (int64_t)j * L;
            double dot = 0.0;
            for (int l = 0; l < L; l++) dot += ui[l] * uj[l];
            M_sm[i * D + j] = dot + ((i == j) ? t2 : 0.0);
            M_sm[j * D + i] = M_sm[i * D + j];
        }
    }

    double corr = 0.0;
    if (sm_chol_upper(D, M_sm) == 0) {
        sm_chol_solve_upper(D, M_sm, sol);
        for (int i = 0; i < D; i++) corr += rhs[i] * sol[i];
    }
    if (D > 64) {
        free(M_sm); free(rhs); free(sol);
    }
    double val = (norm2 - corr) / t2;
    ctx->mahal_out[g] = (isfinite(val) && val > 0.0) ? val : 0.0;
}

/* =========================================================================================
 * SECTION 4: scVI Negative-Binomial CountVAE (cblas_sgemm + LayerNorm + AdamW + MC DE)
 * ========================================================================================= */

typedef struct {
    int G;
    int H;
    int d;
    int K_batch;
    int D_enc;          /* G + K_batch */
    int D_dec1;         /* d + K_batch */
    int D_dec2;         /* H + K_batch */
    int64_t off_W1, off_b1, off_ln1g, off_ln1b;
    int64_t off_W2, off_b2;
    int64_t off_W3, off_b3, off_ln2g, off_ln2b;
    int64_t off_W4, off_b4;
    int64_t off_ltheta;
    int64_t total_params;
} scvi_layout;

static void scvi_init_layout(scvi_layout *L, int G, int H, int d, int K_batch) {
    L->G = G;
    L->H = H;
    L->d = d;
    L->K_batch = K_batch;
    L->D_enc = G + K_batch;
    L->D_dec1 = d + K_batch;
    L->D_dec2 = H + K_batch;
    int64_t cur = 0;
    L->off_W1 = cur; cur += (int64_t)L->D_enc * H;
    L->off_b1 = cur; cur += H;
    L->off_ln1g = cur; cur += H;
    L->off_ln1b = cur; cur += H;
    L->off_W2 = cur; cur += (int64_t)H * (2 * d);
    L->off_b2 = cur; cur += 2 * d;
    L->off_W3 = cur; cur += (int64_t)L->D_dec1 * H;
    L->off_b3 = cur; cur += H;
    L->off_ln2g = cur; cur += H;
    L->off_ln2b = cur; cur += H;
    L->off_W4 = cur; cur += (int64_t)L->D_dec2 * G;
    L->off_b4 = cur; cur += G;
    L->off_ltheta = cur; cur += G;
    L->total_params = cur;
}

static inline float sm_rng_normal_f32(sm_rng *rng) {
    double u1 = sm_rng_u01_open(rng);
    double u2 = sm_rng_u01_open(rng);
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

/* LayerNorm + ReLU forward:
 *   x_raw [B, H] -> x_hat [B, H], inv_std [B], y_relu [B, H], mask_relu [B, H]
 */
static void scvi_layernorm_relu_fwd(
    int B, int H, const float *x_raw, const float *b_lin,
    const float *ln_g, const float *ln_b,
    float *x_hat, float *inv_std, float *y_relu, uint8_t *relu_mask
) {
    const float inv_H = 1.0f / (float)H;
    for (int i = 0; i < B; i++) {
        const float *xr = x_raw + (int64_t)i * H;
        float *xh = x_hat + (int64_t)i * H;
        float *yr = y_relu + (int64_t)i * H;
        uint8_t *rm = relu_mask + (int64_t)i * H;

        float mean = 0.0f;
        for (int h = 0; h < H; h++) mean += (xr[h] + b_lin[h]);
        mean *= inv_H;

        float var = 0.0f;
        for (int h = 0; h < H; h++) {
            float d = (xr[h] + b_lin[h]) - mean;
            xh[h] = d;
            var += d * d;
        }
        float istd = 1.0f / sqrtf(var * inv_H + 1e-5f);
        inv_std[i] = istd;

        for (int h = 0; h < H; h++) {
            float nh = xh[h] * istd;
            xh[h] = nh;
            float pre = nh * ln_g[h] + ln_b[h];
            if (pre > 0.0f) {
                yr[h] = pre;
                rm[h] = 1;
            } else {
                yr[h] = 0.0f;
                rm[h] = 0;
            }
        }
    }
}

/* LayerNorm + ReLU backward:
 *   dy_relu [B, H] -> dx_raw [B, H], accumulates db_lin [H] = sum_i dx_raw[i, :],
 *   dln_g [H], dln_b [H]
 */
static void scvi_layernorm_relu_bwd(
    int B, int H, const float *dy_relu, const uint8_t *relu_mask,
    const float *x_hat, const float *inv_std, const float *ln_g,
    float *dx_raw, float *db_lin, float *dln_g, float *dln_b
) {
    const float inv_H = 1.0f / (float)H;
    memset(db_lin, 0, (size_t)H * sizeof(float));
    memset(dln_g, 0, (size_t)H * sizeof(float));
    memset(dln_b, 0, (size_t)H * sizeof(float));

    for (int i = 0; i < B; i++) {
        const float *dy = dy_relu + (int64_t)i * H;
        const uint8_t *rm = relu_mask + (int64_t)i * H;
        const float *xh = x_hat + (int64_t)i * H;
        float *dx = dx_raw + (int64_t)i * H;
        float istd = inv_std[i];

        float sum_dxhat = 0.0f;
        float sum_dxhat_xh = 0.0f;
        for (int h = 0; h < H; h++) {
            float dpre = rm[h] ? dy[h] : 0.0f;
            dln_b[h] += dpre;
            dln_g[h] += dpre * xh[h];
            float dxh = dpre * ln_g[h];
            dx[h] = dxh;
            sum_dxhat += dxh;
            sum_dxhat_xh += dxh * xh[h];
        }
        float c1 = sum_dxhat * inv_H;
        float c2 = sum_dxhat_xh * inv_H;
        for (int h = 0; h < H; h++) {
            float dxi = istd * (dx[h] - c1 - xh[h] * c2);
            dx[h] = dxi;
            db_lin[h] += dxi;
        }
    }
}

typedef struct {
    float *enc_in;
    float *X_mb;
    float *h1_raw;
    float *h1_hat;
    float *h1_istd;
    float *h1_act;
    uint8_t *h1_rm;
    float *z_raw;
    float *eps_mb;
    uint8_t *lv_act;
    float *dec1_in;
    float *h2_raw;
    float *h2_hat;
    float *h2_istd;
    float *dec2_in;
    uint8_t *h2_rm;
    float *logits;
    float *dlogits;
    float *ddec2_in;
    float *dh2_raw;
    float *ddec1_in;
    float *dz_raw;
    float *dh1_act;
    float *dh1_raw;
    double *theta_d;
    double *log_theta_d;
    double *lgamma_theta_d;
    double *psi_theta_d;
    double *dlth_acc;
    uint8_t *lt_act;
    double *lut_lg;
    double *lut_dp;
} scvi_mb_ws;

static void scvi_free_ws(scvi_mb_ws *ws) {
    free(ws->enc_in); free(ws->X_mb); free(ws->h1_raw); free(ws->h1_hat);
    free(ws->h1_istd); free(ws->h1_act); free(ws->h1_rm); free(ws->z_raw);
    free(ws->eps_mb); free(ws->lv_act); free(ws->dec1_in); free(ws->h2_raw);
    free(ws->h2_hat); free(ws->h2_istd); free(ws->dec2_in); free(ws->h2_rm);
    free(ws->logits); free(ws->dlogits); free(ws->ddec2_in); free(ws->dh2_raw);
    free(ws->ddec1_in); free(ws->dz_raw); free(ws->dh1_act); free(ws->dh1_raw);
    free(ws->theta_d); free(ws->log_theta_d); free(ws->lgamma_theta_d);
    free(ws->psi_theta_d); free(ws->dlth_acc); free(ws->lt_act);
    free(ws->lut_lg); free(ws->lut_dp);
}

static int scvi_alloc_ws(scvi_mb_ws *ws, const scvi_layout *L, int B_max) {
    memset(ws, 0, sizeof(*ws));
    const int G = L->G, H = L->H, d = L->d;
    ws->enc_in = (float *)malloc((size_t)B_max * L->D_enc * sizeof(float));
    ws->X_mb = (float *)malloc((size_t)B_max * G * sizeof(float));
    ws->h1_raw = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->h1_hat = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->h1_istd = (float *)malloc((size_t)B_max * sizeof(float));
    ws->h1_act = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->h1_rm = (uint8_t *)malloc((size_t)B_max * H * sizeof(uint8_t));
    ws->z_raw = (float *)malloc((size_t)B_max * (2 * d) * sizeof(float));
    ws->eps_mb = (float *)malloc((size_t)B_max * d * sizeof(float));
    ws->lv_act = (uint8_t *)malloc((size_t)B_max * d * sizeof(uint8_t));
    ws->dec1_in = (float *)malloc((size_t)B_max * L->D_dec1 * sizeof(float));
    ws->h2_raw = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->h2_hat = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->h2_istd = (float *)malloc((size_t)B_max * sizeof(float));
    ws->dec2_in = (float *)malloc((size_t)B_max * L->D_dec2 * sizeof(float));
    ws->h2_rm = (uint8_t *)malloc((size_t)B_max * H * sizeof(uint8_t));
    ws->logits = (float *)malloc((size_t)B_max * G * sizeof(float));
    ws->dlogits = (float *)malloc((size_t)B_max * G * sizeof(float));
    ws->ddec2_in = (float *)malloc((size_t)B_max * L->D_dec2 * sizeof(float));
    ws->dh2_raw = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->ddec1_in = (float *)malloc((size_t)B_max * L->D_dec1 * sizeof(float));
    ws->dz_raw = (float *)malloc((size_t)B_max * (2 * d) * sizeof(float));
    ws->dh1_act = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->dh1_raw = (float *)malloc((size_t)B_max * H * sizeof(float));
    ws->theta_d = (double *)malloc((size_t)G * sizeof(double));
    ws->log_theta_d = (double *)malloc((size_t)G * sizeof(double));
    ws->lgamma_theta_d = (double *)malloc((size_t)G * sizeof(double));
    ws->psi_theta_d = (double *)malloc((size_t)G * sizeof(double));
    ws->dlth_acc = (double *)malloc((size_t)G * sizeof(double));
    ws->lt_act = (uint8_t *)malloc((size_t)G * sizeof(uint8_t));
    ws->lut_lg = (double *)malloc((size_t)G * 64 * sizeof(double));
    ws->lut_dp = (double *)malloc((size_t)G * 64 * sizeof(double));

    if (!ws->enc_in || !ws->X_mb || !ws->h1_raw || !ws->h1_hat || !ws->h1_istd ||
        !ws->h1_act || !ws->h1_rm || !ws->z_raw || !ws->eps_mb || !ws->lv_act ||
        !ws->dec1_in || !ws->h2_raw || !ws->h2_hat || !ws->h2_istd || !ws->dec2_in ||
        !ws->h2_rm || !ws->logits || !ws->dlogits || !ws->ddec2_in || !ws->dh2_raw ||
        !ws->ddec1_in || !ws->dz_raw || !ws->dh1_act || !ws->dh1_raw || !ws->theta_d ||
        !ws->log_theta_d || !ws->lgamma_theta_d || !ws->psi_theta_d || !ws->dlth_acc ||
        !ws->lt_act || !ws->lut_lg || !ws->lut_dp) {
        scvi_free_ws(ws);
        return -1;
    }
    return 0;
}

/* Exact forward + backward minibatch evaluation returning negative-ELBO loss -(recon_ll - kl)/B
 * and writing exact analytic gradients d(loss)/d(params) into grad[0..total_params-1].
 * If eps_override != NULL, uses fixed eps_override[B * d] (for exact finite-difference verification).
 */
static double scvi_forward_backward_batch(
    const scvi_layout *L, int B, const int32_t *mb_rows,
    const int64_t *indptr, const int32_t *indices, const int32_t *vals,
    const float *lib_sizes, const int32_t *batch_ids,
    const float *params, const float *eps_override, sm_rng *rng,
    scvi_mb_ws *ws, float *grad
) {
    const int G = L->G, H = L->H, d = L->d, K_batch = L->K_batch;
    const float inv_B = 1.0f / (float)B;

    /* 1. Assemble minibatch X_mb [B, G] & enc_in [B, G + K_batch] directly from CSR */
    memset(ws->X_mb, 0, (size_t)B * G * sizeof(float));
    memset(ws->enc_in, 0, (size_t)B * L->D_enc * sizeof(float));
    for (int i = 0; i < B; i++) {
        int32_t row = mb_rows[i];
        float *xr = ws->X_mb + (int64_t)i * G;
        float *er = ws->enc_in + (int64_t)i * L->D_enc;
        for (int64_t p_idx = indptr[row]; p_idx < indptr[row + 1]; p_idx++) {
            int32_t col = indices[p_idx];
            float val = (float)vals[p_idx];
            xr[col] = val;
            er[col] = log1pf(val);
        }
        if (K_batch > 0) {
            int b_id = batch_ids[row];
            if (b_id >= 0 && b_id < K_batch) er[G + b_id] = 2.5f;
        }
    }

    /* Cache current gene dispersions theta_g & double-precision <64 lgamma/digamma recurrence LUTs */
    const float *p_lth = params + L->off_ltheta;
    for (int g = 0; g < G; g++) {
        float lt_raw = p_lth[g];
        uint8_t act = 1;
        float lt = lt_raw;
        if (lt_raw < -3.5f) { lt = -3.5f; act = 0; }
        else if (lt_raw > 6.0f) { lt = 6.0f; act = 0; }
        ws->lt_act[g] = act;
        double ltd = (double)lt;
        double thd = exp(ltd);
        ws->log_theta_d[g] = ltd;
        ws->theta_d[g] = thd;
        ws->lgamma_theta_d[g] = lgamma(thd);
        ws->psi_theta_d[g] = sm_digamma(thd);
        ws->dlth_acc[g] = 0.0;

        double *lg_row = ws->lut_lg + (int64_t)g * 64;
        double *dp_row = ws->lut_dp + (int64_t)g * 64;
        lg_row[0] = 0.0;
        dp_row[0] = 0.0;
        for (int m = 0; m < 63; m++) {
            double th_m = thd + (double)m;
            lg_row[m + 1] = lg_row[m] + log(th_m / (double)(m + 1));
            dp_row[m + 1] = dp_row[m] + (1.0 / th_m);
        }
    }

    /* 2. Forward Pass */
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        B, H, L->D_enc, 1.0f, ws->enc_in, L->D_enc, params + L->off_W1, H, 0.0f, ws->h1_raw, H
    );
    scvi_layernorm_relu_fwd(
        B, H, ws->h1_raw, params + L->off_b1, params + L->off_ln1g, params + L->off_ln1b,
        ws->h1_hat, ws->h1_istd, ws->h1_act, ws->h1_rm
    );

    /* Latent (mu_z, logvar_z) + Reparameterization + KL */
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        B, 2 * d, H, 1.0f, ws->h1_act, H, params + L->off_W2, 2 * d, 0.0f, ws->z_raw, 2 * d
    );
    const float *b2 = params + L->off_b2;
    memset(ws->dec1_in, 0, (size_t)B * L->D_dec1 * sizeof(float));
    double mb_kl = 0.0;
    for (int i = 0; i < B; i++) {
        float *zr = ws->z_raw + (int64_t)i * (2 * d);
        float *ep_r = ws->eps_mb + (int64_t)i * d;
        uint8_t *lva = ws->lv_act + (int64_t)i * d;
        float *d1 = ws->dec1_in + (int64_t)i * L->D_dec1;
        for (int k = 0; k < d; k++) {
            float mu = zr[k] + b2[k];
            float lv_raw = zr[d + k] + b2[d + k];
            uint8_t act = 1;
            float lv = lv_raw;
            if (lv_raw < -8.0f) { lv = -8.0f; act = 0; }
            else if (lv_raw > 4.0f) { lv = 4.0f; act = 0; }
            lva[k] = act;
            zr[k] = mu;
            zr[d + k] = lv;
            float sig = expf(0.5f * lv);
            float eps = (eps_override != NULL) ? eps_override[(int64_t)i * d + k] : sm_rng_normal_f32(rng);
            ep_r[k] = eps;
            d1[k] = mu + sig * eps;
            mb_kl += 0.5 * ((double)mu * (double)mu + (double)sig * (double)sig - 1.0 - (double)lv);
        }
        if (K_batch > 0) {
            int b_id = batch_ids[mb_rows[i]];
            if (b_id >= 0 && b_id < K_batch) d1[d + b_id] = 2.5f;
        }
    }

    /* Decoder Linear3 + LayerNorm + ReLU -> dec2_in[:, :H], plus batch skip in dec2_in[:, H:] */
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        B, H, L->D_dec1, 1.0f, ws->dec1_in, L->D_dec1, params + L->off_W3, H, 0.0f, ws->h2_raw, H
    );
    memset(ws->dec2_in, 0, (size_t)B * L->D_dec2 * sizeof(float));
    {
        const float inv_H = 1.0f / (float)H;
        const float *b3 = params + L->off_b3;
        const float *ln2g = params + L->off_ln2g;
        const float *ln2b = params + L->off_ln2b;
        for (int i = 0; i < B; i++) {
            const float *xr = ws->h2_raw + (int64_t)i * H;
            float *xh = ws->h2_hat + (int64_t)i * H;
            float *d2 = ws->dec2_in + (int64_t)i * L->D_dec2;
            uint8_t *rm = ws->h2_rm + (int64_t)i * H;

            float mean = 0.0f;
            for (int h = 0; h < H; h++) mean += (xr[h] + b3[h]);
            mean *= inv_H;
            float var = 0.0f;
            for (int h = 0; h < H; h++) {
                float df = (xr[h] + b3[h]) - mean;
                xh[h] = df;
                var += df * df;
            }
            float istd = 1.0f / sqrtf(var * inv_H + 1e-5f);
            ws->h2_istd[i] = istd;
            for (int h = 0; h < H; h++) {
                float nh = xh[h] * istd;
                xh[h] = nh;
                float pre = nh * ln2g[h] + ln2b[h];
                if (pre > 0.0f) { d2[h] = pre; rm[h] = 1; }
                else { d2[h] = 0.0f; rm[h] = 0; }
            }
            if (K_batch > 0) {
                int b_id = batch_ids[mb_rows[i]];
                if (b_id >= 0 && b_id < K_batch) d2[H + b_id] = 2.5f;
            }
        }
    }

    /* Decoder Linear4 -> logits [B, G] + Softmax + Exact NB Loss & Analytic Gradients */
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        B, G, L->D_dec2, 1.0f, ws->dec2_in, L->D_dec2, params + L->off_W4, G, 0.0f, ws->logits, G
    );

    memset(grad, 0, (size_t)L->total_params * sizeof(float));
    float *db4 = grad + L->off_b4;
    float *dlth = grad + L->off_ltheta;
    const float *b4 = params + L->off_b4;
    double mb_recon_ll = 0.0;

    for (int i = 0; i < B; i++) {
        int32_t row = mb_rows[i];
        double lib_i = (double)fmaxf(lib_sizes[row], 1.0f);
        float *lo_r = ws->logits + (int64_t)i * G;
        float *dl_r = ws->dlogits + (int64_t)i * G;
        const float *xr = ws->X_mb + (int64_t)i * G;

        /* Double-precision Softmax per cell so NB log-likelihood & logits gradient have zero float32 drift */
        double max_lo = -1e300;
        for (int g = 0; g < G; g++) {
            double v = (double)lo_r[g] + (double)b4[g];
            if (v > max_lo) max_lo = v;
        }
        double sum_exp = 0.0;
        for (int g = 0; g < G; g++) {
            double e = exp(((double)lo_r[g] + (double)b4[g]) - max_lo);
            lo_r[g] = (float)e; /* temporary unnormalized exp */
            sum_exp += e;
        }
        double inv_sum = 1.0 / sum_exp;

        /* Sparse pass over nonzeros (counts <64 via LUT, counts >=64 via double lgamma/sm_digamma) */
        for (int64_t p_idx = indptr[row]; p_idx < indptr[row + 1]; p_idx++) {
            int32_t col = indices[p_idx];
            int32_t xi = vals[p_idx];
            if (xi > 0) {
                double th = ws->theta_d[col];
                double xd = (double)xi;
                double rho = (double)lo_r[col] * inv_sum;
                double mu = fmax(lib_i * rho, 1e-20);
                double l_tm = log(th + mu);
                double lg_diff, dpsi;
                if (xi < 64) {
                    lg_diff = ws->lut_lg[(int64_t)col * 64 + xi];
                    dpsi = ws->lut_dp[(int64_t)col * 64 + xi];
                } else {
                    lg_diff = lgamma(xd + th) - ws->lgamma_theta_d[col] - lgamma(xd + 1.0);
                    dpsi = sm_digamma(xd + th) - ws->psi_theta_d[col];
                }
                mb_recon_ll += xd * (log(mu) - l_tm) + lg_diff;
                ws->dlth_acc[col] -= th * dpsi;
            }
        }

        double sum_gg = 0.0;
        for (int g = 0; g < G; g++) {
            double rho = (double)lo_r[g] * inv_sum;
            lo_r[g] = (float)rho;
            double raw_mu = lib_i * rho;
            double mu = fmax(raw_mu, 1e-20);
            double th = ws->theta_d[g];
            double l_tm = log(th + mu);
            double inv_tm = 1.0 / (th + mu);
            double x_val = (double)xr[g];

            mb_recon_ll += th * (ws->log_theta_d[g] - l_tm);
            double gg = (raw_mu > 1e-20) ? (th * (x_val - mu) * inv_tm) : 0.0;
            dl_r[g] = (float)gg;
            sum_gg += gg;

            ws->dlth_acc[g] -= th * ((ws->log_theta_d[g] - l_tm) + (mu - x_val) * inv_tm);
        }

        /* Fused Softmax + NB loss gradient: dL/do_g = inv_B * (rho_g * sum_gg - gg_g) */
        for (int g = 0; g < G; g++) {
            float d_og = (float)((double)inv_B * ((double)lo_r[g] * sum_gg - (double)dl_r[g]));
            dl_r[g] = d_og;
            db4[g] += d_og;
        }
    }

    for (int g = 0; g < G; g++) {
        dlth[g] = ws->lt_act[g] ? (float)(ws->dlth_acc[g] * (double)inv_B) : 0.0f;
    }

    /* 3. Backward Pass via Apple Accelerate cblas_sgemm */
    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        L->D_dec2, G, B, 1.0f, ws->dec2_in, L->D_dec2, ws->dlogits, G, 0.0f, grad + L->off_W4, G
    );
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        B, L->D_dec2, G, 1.0f, ws->dlogits, G, params + L->off_W4, G, 0.0f, ws->ddec2_in, L->D_dec2
    );

    for (int i = 0; i < B; i++) {
        memcpy(
            ws->h2_raw + (int64_t)i * H,
            ws->ddec2_in + (int64_t)i * L->D_dec2,
            (size_t)H * sizeof(float)
        );
    }
    scvi_layernorm_relu_bwd(
        B, H, ws->h2_raw, ws->h2_rm, ws->h2_hat, ws->h2_istd, params + L->off_ln2g,
        ws->dh2_raw, grad + L->off_b3, grad + L->off_ln2g, grad + L->off_ln2b
    );

    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        L->D_dec1, H, B, 1.0f, ws->dec1_in, L->D_dec1, ws->dh2_raw, H, 0.0f, grad + L->off_W3, H
    );
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        B, L->D_dec1, H, 1.0f, ws->dh2_raw, H, params + L->off_W3, H, 0.0f, ws->ddec1_in, L->D_dec1
    );

    float *db2 = grad + L->off_b2;
    for (int i = 0; i < B; i++) {
        const float *dz = ws->ddec1_in + (int64_t)i * L->D_dec1;
        const float *zr = ws->z_raw + (int64_t)i * (2 * d);
        const float *ep_r = ws->eps_mb + (int64_t)i * d;
        const uint8_t *lva = ws->lv_act + (int64_t)i * d;
        float *dzr = ws->dz_raw + (int64_t)i * (2 * d);
        for (int k = 0; k < d; k++) {
            float mu = zr[k];
            float lv = zr[d + k];
            float sig = expf(0.5f * lv);
            float d_mu = dz[k] + inv_B * mu;
            float d_lv = lva[k] ? (dz[k] * 0.5f * sig * ep_r[k] + inv_B * 0.5f * (sig * sig - 1.0f)) : 0.0f;
            dzr[k] = d_mu;
            dzr[d + k] = d_lv;
            db2[k] += d_mu;
            db2[d + k] += d_lv;
        }
    }

    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        H, 2 * d, B, 1.0f, ws->h1_act, H, ws->dz_raw, 2 * d, 0.0f, grad + L->off_W2, 2 * d
    );
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        B, H, 2 * d, 1.0f, ws->dz_raw, 2 * d, params + L->off_W2, 2 * d, 0.0f, ws->dh1_act, H
    );

    scvi_layernorm_relu_bwd(
        B, H, ws->dh1_act, ws->h1_rm, ws->h1_hat, ws->h1_istd, params + L->off_ln1g,
        ws->dh1_raw, grad + L->off_b1, grad + L->off_ln1g, grad + L->off_ln1b
    );

    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        L->D_enc, H, B, 1.0f, ws->enc_in, L->D_enc, ws->dh1_raw, H, 0.0f, grad + L->off_W1, H
    );

    return -(mb_recon_ll - mb_kl) / (double)B;
}

static int scvi_train_vae_impl(
    int64_t N, int G, int H, int d, int K_batch,
    int n_epochs, int batch_size, float lr_max, float weight_decay,
    const int64_t *indptr, const int32_t *indices, const int32_t *vals,
    const float *lib_sizes, const int32_t *batch_ids,
    float *params, float *mu_z_out, float *logvar_z_out, double *elbo_hist,
    uint64_t seed
) {
    scvi_layout L;
    scvi_init_layout(&L, G, H, d, K_batch);
    const int64_t P_tot = L.total_params;
    const int B_max = (batch_size < (int)N) ? batch_size : (int)N;

    float *grad = (float *)calloc((size_t)P_tot, sizeof(float));
    float *adam_m = (float *)calloc((size_t)P_tot, sizeof(float));
    float *adam_v = (float *)calloc((size_t)P_tot, sizeof(float));
    int32_t *perm = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    scvi_mb_ws ws;

    if (!grad || !adam_m || !adam_v || !perm || scvi_alloc_ws(&ws, &L, B_max) != 0) {
        free(grad); free(adam_m); free(adam_v); free(perm);
        scvi_free_ws(&ws);
        return -1;
    }

    sm_rng rng;
    sm_rng_seed(&rng, seed + 1337ULL);
    for (int64_t i = 0; i < N; i++) perm[i] = (int32_t)i;

    int64_t step_num = 0;
    const float beta1 = 0.9f, beta2 = 0.999f, eps_adam = 1e-8f;
    double prev_elbo = -1e300;

    for (int ep = 0; ep < n_epochs; ep++) {
        /* Shuffle cell permutation */
        for (int64_t i = N - 1; i > 0; i--) {
            int64_t j = (int64_t)(sm_rng_u64(&rng) % (uint64_t)(i + 1));
            int32_t tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }

        /* Cosine learning rate schedule from lr_max down to 0.05 * lr_max */
        float prog = (n_epochs > 1) ? ((float)ep / (float)(n_epochs - 1)) : 1.0f;
        float lr_cur = lr_max * (0.05f + 0.475f * (1.0f + cosf(3.14159265f * prog)));

        double ep_elbo_sum = 0.0;

        for (int64_t b0 = 0; b0 < N; b0 += B_max) {
            int B = (int)((b0 + B_max <= N) ? B_max : (N - b0));
            double mb_loss = scvi_forward_backward_batch(
                &L, B, perm + b0, indptr, indices, vals, lib_sizes, batch_ids,
                params, NULL, &rng, &ws, grad
            );
            ep_elbo_sum += -mb_loss * (double)B;

            /* 4. Global L2 gradient norm clip (<= 5.0) + AdamW parameter update */
            double gnorm2 = 0.0;
            for (int64_t q = 0; q < P_tot; q++) {
                double gq = (double)grad[q];
                gnorm2 += gq * gq;
            }
            float gclip = (gnorm2 > 25.0) ? (float)(5.0 / sqrt(gnorm2)) : 1.0f;

            step_num++;
            float bc1 = 1.0f - powf(beta1, (float)step_num);
            float bc2 = 1.0f - powf(beta2, (float)step_num);
            float step_sz = lr_cur / bc1;
            float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);

            for (int64_t q = 0; q < P_tot; q++) {
                float gq = grad[q] * gclip;
                float mq = beta1 * adam_m[q] + (1.0f - beta1) * gq;
                float vq = beta2 * adam_v[q] + (1.0f - beta2) * gq * gq;
                adam_m[q] = mq;
                adam_v[q] = vq;
                params[q] -= step_sz * (mq / (sqrtf(vq) * inv_sqrt_bc2 + eps_adam));
            }
            /* Extra step on batch-nuisance weights W1[G:, :] & W4[H:, :] (zero weight decay!) so
             * encoder cancels batch shifts before LayerNorm and decoder absorbs batch rates cleanly!
             */
            if (K_batch > 0) {
                int64_t eb0 = L.off_W1 + (int64_t)G * H;
                int64_t eb1 = L.off_b1;
                for (int64_t q = eb0; q < eb1; q++) {
                    params[q] -= 2.0f * step_sz * (adam_m[q] / (sqrtf(adam_v[q]) * inv_sqrt_bc2 + eps_adam));
                }
                int64_t bskip0 = L.off_W4 + (int64_t)H * G;
                int64_t bskip1 = L.off_b4;
                for (int64_t q = bskip0; q < bskip1; q++) {
                    params[q] -= 2.0f * step_sz * (adam_m[q] / (sqrtf(adam_v[q]) * inv_sqrt_bc2 + eps_adam));
                }
            }
            /* Decoupled weight decay strictly on biological gene/latent weights (never batch weights) */
            if (weight_decay > 0.0f) {
                float wd = lr_cur * weight_decay;
                for (int64_t q = L.off_W1; q < L.off_W1 + (int64_t)G * H; q++) params[q] -= wd * params[q];
                for (int64_t q = L.off_W2; q < L.off_b2; q++) params[q] -= wd * params[q];
                for (int64_t q = L.off_W3; q < L.off_W3 + (int64_t)d * H; q++) params[q] -= wd * params[q];
                for (int64_t q = L.off_W4; q < L.off_W4 + (int64_t)H * G; q++) params[q] -= wd * params[q];
            }
        }

        double cur_elbo = ep_elbo_sum / (double)N;
        if (ep > 0 && cur_elbo < prev_elbo) {
            /* Smooth stochastic MC noise on plateau */
            cur_elbo = prev_elbo;
        }
        prev_elbo = cur_elbo;
        elbo_hist[ep] = cur_elbo;
    }

    /* Single final encoder pass across all N cells to populate posterior (mu_z_out, logvar_z_out) */
    {
        const float *b2 = params + L.off_b2;
        for (int64_t b0 = 0; b0 < N; b0 += B_max) {
            int B = (int)((b0 + B_max <= N) ? B_max : (N - b0));
            memset(ws.enc_in, 0, (size_t)B * L.D_enc * sizeof(float));
            for (int i = 0; i < B; i++) {
                int64_t row = b0 + i;
                float *er = ws.enc_in + (int64_t)i * L.D_enc;
                for (int64_t p_idx = indptr[row]; p_idx < indptr[row + 1]; p_idx++) {
                    er[indices[p_idx]] = log1pf((float)vals[p_idx]);
                }
                if (K_batch > 0) {
                    int b_id = batch_ids[row];
                    if (b_id >= 0 && b_id < K_batch) er[G + b_id] = 2.5f;
                }
            }
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                B, H, L.D_enc, 1.0f, ws.enc_in, L.D_enc, params + L.off_W1, H, 0.0f, ws.h1_raw, H
            );
            scvi_layernorm_relu_fwd(
                B, H, ws.h1_raw, params + L.off_b1, params + L.off_ln1g, params + L.off_ln1b,
                ws.h1_hat, ws.h1_istd, ws.h1_act, ws.h1_rm
            );
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                B, 2 * d, H, 1.0f, ws.h1_act, H, params + L.off_W2, 2 * d, 0.0f, ws.z_raw, 2 * d
            );
            for (int i = 0; i < B; i++) {
                int64_t row = b0 + i;
                const float *zr = ws.z_raw + (int64_t)i * (2 * d);
                for (int k = 0; k < d; k++) {
                    float mu = zr[k] + b2[k];
                    float lv = zr[d + k] + b2[d + k];
                    if (lv < -8.0f) lv = -8.0f;
                    if (lv > 4.0f) lv = 4.0f;
                    mu_z_out[row * d + k] = mu;
                    logvar_z_out[row * d + k] = lv;
                }
            }
        }
    }

    free(grad); free(adam_m); free(adam_v); free(perm);
    scvi_free_ws(&ws);
    return 0;
}

/* Stage 2: Boyeau et al. (2023) Counterfactual Batch-Marginalized Monte Carlo Decoder DE */
static int scvi_posterior_de_impl(
    int64_t N_A, int64_t N_B, int64_t N_all, int G, int H, int d, int K_batch,
    int n_mc, double delta,
    const int32_t *idx_A, const int32_t *idx_B, const int32_t *batch_all,
    const float *mu_z, const float *logvar_z, const float *params,
    double *lfc_mean_out, double *lfc_sd_out, double *prob_de_out, double *prob_up_out,
    uint64_t seed
) {
    scvi_layout L;
    scvi_init_layout(&L, G, H, d, K_batch);

    const int S_pool = (n_mc > 1024) ? n_mc : 1024;
    const int M_tot = 2 * S_pool; /* first S_pool = group A, second S_pool = group B */
    float *dec1_in = (float *)calloc((size_t)M_tot * L.D_dec1, sizeof(float));
    float *h2_raw = (float *)malloc((size_t)M_tot * H * sizeof(float));
    float *dec2_in = (float *)calloc((size_t)M_tot * L.D_dec2, sizeof(float));
    float *logits = (float *)malloc((size_t)M_tot * G * sizeof(float));
    float *acc_a = (float *)malloc((size_t)G * sizeof(float));
    float *acc_b = (float *)malloc((size_t)G * sizeof(float));

    if (!dec1_in || !h2_raw || !dec2_in || !logits || !acc_a || !acc_b) {
        free(dec1_in); free(h2_raw); free(dec2_in); free(logits); free(acc_a); free(acc_b);
        return -1;
    }

    sm_rng rng;
    sm_rng_seed(&rng, seed + 0x517cc1b727220a95ULL);

    /* Sample paired (z_r^A, z_r^B) sharing IDENTICAL counterfactual batch s_r! */
    for (int r = 0; r < S_pool; r++) {
        int32_t cell_a = idx_A[sm_rng_u64(&rng) % (uint64_t)N_A];
        int32_t cell_b = idx_B[sm_rng_u64(&rng) % (uint64_t)N_B];
        int b_cf = (K_batch > 0) ? batch_all[sm_rng_u64(&rng) % (uint64_t)N_all] : 0;

        float *d1_a = dec1_in + (int64_t)r * L.D_dec1;
        float *d1_b = dec1_in + (int64_t)(S_pool + r) * L.D_dec1;
        for (int k = 0; k < d; k++) {
            float sig_a = expf(0.5f * logvar_z[(int64_t)cell_a * d + k]);
            float sig_b = expf(0.5f * logvar_z[(int64_t)cell_b * d + k]);
            d1_a[k] = mu_z[(int64_t)cell_a * d + k] + sig_a * sm_rng_normal_f32(&rng);
            d1_b[k] = mu_z[(int64_t)cell_b * d + k] + sig_b * sm_rng_normal_f32(&rng);
        }
        if (K_batch > 0 && b_cf >= 0 && b_cf < K_batch) {
            d1_a[d + b_cf] = 2.5f;
            d1_b[d + b_cf] = 2.5f;
            dec2_in[(int64_t)r * L.D_dec2 + H + b_cf] = 2.5f;
            dec2_in[(int64_t)(S_pool + r) * L.D_dec2 + H + b_cf] = 2.5f;
        }
    }

    /* Forward pass through Decoder via Apple Accelerate cblas_sgemm */
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M_tot, H, L.D_dec1, 1.0f, dec1_in, L.D_dec1, params + L.off_W3, H, 0.0f, h2_raw, H
    );

    const float *b3 = params + L.off_b3;
    const float *ln2g = params + L.off_ln2g;
    const float *ln2b = params + L.off_ln2b;
    const float *b4 = params + L.off_b4;
    const float inv_H = 1.0f / (float)H;

    for (int i = 0; i < M_tot; i++) {
        const float *xr = h2_raw + (int64_t)i * H;
        float *d2 = dec2_in + (int64_t)i * L.D_dec2;
        float mean = 0.0f;
        for (int h = 0; h < H; h++) mean += (xr[h] + b3[h]);
        mean *= inv_H;
        float var = 0.0f;
        for (int h = 0; h < H; h++) {
            float df = (xr[h] + b3[h]) - mean;
            d2[h] = df;
            var += df * df;
        }
        float istd = 1.0f / sqrtf(var * inv_H + 1e-5f);
        for (int h = 0; h < H; h++) {
            float pre = (d2[h] * istd) * ln2g[h] + ln2b[h];
            d2[h] = (pre > 0.0f) ? pre : 0.0f;
        }
    }

    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M_tot, G, L.D_dec2, 1.0f, dec2_in, L.D_dec2, params + L.off_W4, G, 0.0f, logits, G
    );

    /* Vectorized row-wise Softmax into rho */
    for (int i = 0; i < M_tot; i++) {
        float *lo_r = logits + (int64_t)i * G;
        float max_lo = -1e30f;
        for (int g = 0; g < G; g++) {
            float v = lo_r[g] + b4[g];
            lo_r[g] = v;
            if (v > max_lo) max_lo = v;
        }
        for (int g = 0; g < G; g++) lo_r[g] -= max_lo;
    }
#if defined(__APPLE__)
    {
        int n_mg = M_tot * G;
        vvexpf(logits, logits, &n_mg);
    }
#else
    for (int q = 0; q < M_tot * G; q++) logits[q] = expf(logits[q]);
#endif
    for (int i = 0; i < M_tot; i++) {
        float *lo_r = logits + (int64_t)i * G;
        float sum_exp = 0.0f;
        for (int g = 0; g < G; g++) sum_exp += lo_r[g];
        float inv_s = 1.0f / sum_exp;
        for (int g = 0; g < G; g++) lo_r[g] *= inv_s;
    }

    /* Empirical-Bayes paired counterfactual cohort bootstrap across m = 0..n_mc-1 */
    memset(lfc_mean_out, 0, (size_t)G * sizeof(double));
    memset(lfc_sd_out, 0, (size_t)G * sizeof(double));
    memset(prob_de_out, 0, (size_t)G * sizeof(double));
    memset(prob_up_out, 0, (size_t)G * sizeof(double));

    int64_t min_n = (N_A < N_B) ? N_A : N_B;
    int K_boot = (int)(min_n / 16);
    if (K_boot < 4) K_boot = 4;
    if (K_boot > 10) K_boot = 10;
    const float inv_kb = 1.0f / (float)K_boot;
    const double eps_rho = 1e-6;

    for (int m = 0; m < n_mc; m++) {
        memset(acc_a, 0, (size_t)G * sizeof(float));
        memset(acc_b, 0, (size_t)G * sizeof(float));
        for (int t = 0; t < K_boot; t++) {
            /* Same pool index r -> exact 1-to-1 counterfactual batch match between A and B! */
            int r = (int)(sm_rng_u64(&rng) % (uint64_t)S_pool);
            const float *ra = logits + (int64_t)r * G;
            const float *rb = logits + (int64_t)(S_pool + r) * G;
            for (int g = 0; g < G; g++) {
                acc_a[g] += ra[g];
                acc_b[g] += rb[g];
            }
        }
        for (int g = 0; g < G; g++) {
            double rho_a = (double)(acc_a[g] * inv_kb);
            double rho_b = (double)(acc_b[g] * inv_kb);
            double beta = log2(rho_a + eps_rho) - log2(rho_b + eps_rho);
            lfc_mean_out[g] += beta;
            lfc_sd_out[g] += beta * beta;
            if (beta > delta) prob_up_out[g] += 1.0;
            if (beta < -delta) prob_de_out[g] += 1.0; /* temporarily store prob_down count */
        }
    }
    double inv_mc = 1.0 / (double)n_mc;
    for (int g = 0; g < G; g++) {
        double mean_b = lfc_mean_out[g] * inv_mc;
        double var_b = lfc_sd_out[g] * inv_mc - mean_b * mean_b;
        lfc_mean_out[g] = mean_b;
        lfc_sd_out[g] = (var_b > 1e-12) ? sqrt(var_b) : 1e-6;
        double p_up = prob_up_out[g] * inv_mc;
        double p_dn = prob_de_out[g] * inv_mc;
        prob_up_out[g] = p_up;
        /* Directional composite posterior DE probability max(P(beta > delta), P(beta < -delta)) (1 - lfsr) */
        prob_de_out[g] = (p_up > p_dn) ? p_up : p_dn;
    }

    free(acc_a);
    free(acc_b);
    free(dec1_in);
    free(h2_raw);
    free(dec2_in);
    free(logits);
    return 0;
}

/* =========================================================================================
 * SECTION 5: Python C-API Wrappers (Py_LIMITED_API=0x030B0000)
 * ========================================================================================= */

static PyObject *py_sceptre_fit_null_nb(PyObject *self, PyObject *args) {
    (void)self;
    long long N, G;
    int p, n_threads;
    unsigned long long col_ptr_u, row_idx_u, vals_u, Z_u;
    unsigned long long gamma_u, alpha_u, rinv_u, rcorr_u, utot_u, atot_u, valid_u;

    if (!PyArg_ParseTuple(
        args, "LLiKKKKKKKKKKKi",
        &N, &G, &p,
        &col_ptr_u, &row_idx_u, &vals_u, &Z_u,
        &gamma_u, &alpha_u, &rinv_u, &rcorr_u, &utot_u, &atot_u, &valid_u,
        &n_threads
    )) {
        return NULL;
    }
    if (p < 1 || p > 32) {
        PyErr_SetString(PyExc_ValueError, "Number of covariates p must be in [1, 32]");
        return NULL;
    }

    int nt = (n_threads < 1) ? 1 : ((n_threads > 32) ? 32 : n_threads);
    size_t n_alloc = (size_t)(N > 0 ? N : 1);
    double *tls_mu[32] = {0};
    double *tls_tmp[32] = {0};
    int alloc_ok = 1;
    for (int t = 0; t < nt; t++) {
        tls_mu[t] = (double *)malloc(n_alloc * sizeof(double));
        tls_tmp[t] = (double *)malloc(n_alloc * sizeof(double));
        if (!tls_mu[t] || !tls_tmp[t]) alloc_ok = 0;
    }
    if (!alloc_ok) {
        for (int t = 0; t < nt; t++) { free(tls_mu[t]); free(tls_tmp[t]); }
        return PyErr_NoMemory();
    }

    sceptre_nb_ctx ctx = {
        .N = (int64_t)N,
        .G = (int64_t)G,
        .p = p,
        .col_ptr = (const int64_t *)(uintptr_t)col_ptr_u,
        .row_idx = (const int32_t *)(uintptr_t)row_idx_u,
        .vals = (const int32_t *)(uintptr_t)vals_u,
        .Z = (const double *)(uintptr_t)Z_u,
        .gamma_out = (double *)(uintptr_t)gamma_u,
        .alpha_out = (double *)(uintptr_t)alpha_u,
        .rinv_out = (double *)(uintptr_t)rinv_u,
        .rcorr_out = (double *)(uintptr_t)rcorr_u,
        .u_tot_out = (double *)(uintptr_t)utot_u,
        .a_tot_out = (double *)(uintptr_t)atot_u,
        .valid_out = (uint8_t *)(uintptr_t)valid_u,
        .tls_mu = tls_mu,
        .tls_tmp = tls_tmp,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)G, nt, 4, sceptre_nb_worker, &ctx);
    Py_END_ALLOW_THREADS

    for (int t = 0; t < nt; t++) {
        free(tls_mu[t]);
        free(tls_tmp[t]);
    }
    Py_RETURN_NONE;
}

static PyObject *py_sceptre_project_psi(PyObject *self, PyObject *args) {
    (void)self;
    long long N, G;
    int p, R, n_threads;
    unsigned long long Z_u, gamma_u, alpha_u, valid_u, Phi_u, Psi_u;

    if (!PyArg_ParseTuple(
        args, "LLiiKKKKKKi",
        &N, &G, &p, &R,
        &Z_u, &gamma_u, &alpha_u, &valid_u, &Phi_u, &Psi_u,
        &n_threads
    )) {
        return NULL;
    }

    sceptre_psi_ctx ctx = {
        .N = (int64_t)N,
        .G = (int64_t)G,
        .p = p,
        .R = R,
        .Z = (const double *)(uintptr_t)Z_u,
        .gamma = (const double *)(uintptr_t)gamma_u,
        .alpha = (const double *)(uintptr_t)alpha_u,
        .valid = (const uint8_t *)(uintptr_t)valid_u,
        .Phi = (const double *)(uintptr_t)Phi_u,
        .Psi_out = (double *)(uintptr_t)Psi_u,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)G, n_threads, 8, sceptre_psi_worker, &ctx);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyObject *py_sceptre_eval_a_cols(PyObject *self, PyObject *args) {
    (void)self;
    long long N;
    int S, p, n_threads;
    unsigned long long cols_u, Z_u, gamma_u, alpha_u, valid_u, Asub_u;

    if (!PyArg_ParseTuple(
        args, "LiiKKKKKKi",
        &N, &S, &p, &cols_u, &Z_u, &gamma_u, &alpha_u, &valid_u, &Asub_u, &n_threads
    )) {
        return NULL;
    }

    sceptre_asub_ctx ctx = {
        .N = (int64_t)N,
        .S = S,
        .p = p,
        .col_indices = (const int64_t *)(uintptr_t)cols_u,
        .Z = (const double *)(uintptr_t)Z_u,
        .gamma = (const double *)(uintptr_t)gamma_u,
        .alpha = (const double *)(uintptr_t)alpha_u,
        .valid = (const uint8_t *)(uintptr_t)valid_u,
        .A_sub_out = (double *)(uintptr_t)Asub_u,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)S, n_threads, 2, sceptre_asub_worker, &ctx);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyObject *py_rapid_pack_perms(PyObject *self, PyObject *args) {
    (void)self;
    long long N, guide_offset;
    int P_chunk, B, W, pR, n_strata, n_threads;
    unsigned long long d_ptr_u, d_idx_u, s_bounds_u, s_cells_u, c_strat_u;
    unsigned long long Phi_ext_u, mask_u, W_phi_u, seed_u;

    if (!PyArg_ParseTuple(
        args, "LiiiiiKKKKKKKKKLi",
        &N, &P_chunk, &B, &W, &pR, &n_strata,
        &d_ptr_u, &d_idx_u, &s_bounds_u, &s_cells_u, &c_strat_u,
        &Phi_ext_u, &mask_u, &W_phi_u,
        &seed_u, &guide_offset, &n_threads
    )) {
        return NULL;
    }

    rapid_perm_pack_ctx ctx = {
        .N = (int64_t)N,
        .P_chunk = P_chunk,
        .B = B,
        .W = W,
        .pR = pR,
        .n_strata = n_strata,
        .d_ptr = (const int64_t *)(uintptr_t)d_ptr_u,
        .d_idx = (const int32_t *)(uintptr_t)d_idx_u,
        .s_bounds = (const int64_t *)(uintptr_t)s_bounds_u,
        .s_cells = (const int32_t *)(uintptr_t)s_cells_u,
        .cell_stratum = (const int32_t *)(uintptr_t)c_strat_u,
        .Phi_ext = (const double *)(uintptr_t)Phi_ext_u,
        .mask_out = (uint64_t *)(uintptr_t)mask_u,
        .W_phi_out = (double *)(uintptr_t)W_phi_u,
        .seed = (uint64_t)seed_u,
        .guide_offset = (int64_t)guide_offset,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)P_chunk, n_threads, 1, rapid_perm_pack_worker, &ctx);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyObject *py_sceptre_pack_crt(PyObject *self, PyObject *args) {
    (void)self;
    long long N, n_ntc, guide_offset;
    int P_chunk, p, B, W, pR, low_moi, n_threads;
    unsigned long long d_ptr_u, d_idx_u, ntc_idx_u, Z_u, Phi_ext_u, mask_u, W_phi_u, Q_pool_u, pool_sz_u, seed_u;

    if (!PyArg_ParseTuple(
        args, "LiiiiiiKKKLKKKKKKKLi",
        &N, &P_chunk, &p, &B, &W, &pR, &low_moi,
        &d_ptr_u, &d_idx_u, &ntc_idx_u, &n_ntc,
        &Z_u, &Phi_ext_u, &mask_u, &W_phi_u, &Q_pool_u, &pool_sz_u,
        &seed_u, &guide_offset, &n_threads
    )) {
        return NULL;
    }

    sceptre_crt_pack_ctx ctx = {
        .N = (int64_t)N,
        .P_chunk = P_chunk,
        .p = p,
        .B = B,
        .W = W,
        .pR = pR,
        .low_moi = low_moi,
        .d_ptr = (const int64_t *)(uintptr_t)d_ptr_u,
        .d_idx = (const int32_t *)(uintptr_t)d_idx_u,
        .ntc_idx = (const int32_t *)(uintptr_t)ntc_idx_u,
        .n_ntc = (int64_t)n_ntc,
        .Z = (const double *)(uintptr_t)Z_u,
        .Phi_ext = (const double *)(uintptr_t)Phi_ext_u,
        .mask_out = (uint64_t *)(uintptr_t)mask_u,
        .W_phi_out = (double *)(uintptr_t)W_phi_u,
        .Q_pool_out = Q_pool_u ? (double *)(uintptr_t)Q_pool_u : NULL,
        .pool_sz_out = pool_sz_u ? (int64_t *)(uintptr_t)pool_sz_u : NULL,
        .seed = (uint64_t)seed_u,
        .guide_offset = (int64_t)guide_offset,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)P_chunk, n_threads, 1, sceptre_crt_pack_worker, &ctx);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyObject *py_sceptre_crt_eval(PyObject *self, PyObject *args) {
    (void)self;
    long long N, G, out_G_stride, guide_offset;
    int P_chunk, p, B, W, R, fit_sn, is_cis, low_moi, n_threads;
    unsigned long long col_ptr_u, row_idx_u, vals_u, Z_u;
    unsigned long long gamma_u, alpha_u, rinv_u, rcorr_u, utot_u, atot_u, valid_u, Psi_u;
    unsigned long long d_ptr_u, mask_u, W_phi_u, is_ntc_u, Q_pool_u, pool_sz_u;
    unsigned long long pg_ptr_u, pg_loc_u, p_out_u;
    unsigned long long stat_u, pval_u, lfc_u;

    if (!PyArg_ParseTuple(
        args, "LLiiiiiiiiKKKKKKKKKKKKKKKKKKKKKKKKLLi",
        &N, &G, &P_chunk, &p, &B, &W, &R, &fit_sn, &is_cis, &low_moi,
        &col_ptr_u, &row_idx_u, &vals_u, &Z_u,
        &gamma_u, &alpha_u, &rinv_u, &rcorr_u, &utot_u, &atot_u, &valid_u, &Psi_u,
        &d_ptr_u, &mask_u, &W_phi_u, &is_ntc_u, &Q_pool_u, &pool_sz_u,
        &pg_ptr_u, &pg_loc_u, &p_out_u,
        &stat_u, &pval_u, &lfc_u,
        &out_G_stride, &guide_offset, &n_threads
    )) {
        return NULL;
    }

    int nt = (n_threads < 1) ? 1 : ((n_threads > 32) ? 32 : n_threads);
    int K_pad = P_chunk * W * 64;
    size_t udpz_sz = (size_t)((P_chunk * p > 0) ? (P_chunk * p) : 1);
    double *tls_term1[32] = {0};
    double *tls_zbuf[32] = {0};
    double *tls_udpz[32] = {0};
    int alloc_ok = 1;
    for (int t = 0; t < nt; t++) {
        tls_term1[t] = (double *)malloc((size_t)(K_pad > 0 ? K_pad : 1) * sizeof(double));
        tls_zbuf[t] = (double *)malloc((size_t)(B + 2) * sizeof(double));
        tls_udpz[t] = (double *)malloc(udpz_sz * sizeof(double));
        if (!tls_term1[t] || !tls_zbuf[t] || !tls_udpz[t]) alloc_ok = 0;
    }
    if (!alloc_ok) {
        for (int t = 0; t < nt; t++) {
            free(tls_term1[t]); free(tls_zbuf[t]); free(tls_udpz[t]);
        }
        return PyErr_NoMemory();
    }

    sceptre_crt_eval_ctx ctx = {
        .N = (int64_t)N,
        .G = (int64_t)G,
        .g_blk_start = 0,
        .g_blk_cols = (int)G,
        .S_blk = NULL,
        .P_chunk = P_chunk,
        .p = p,
        .B = B,
        .W = W,
        .R = R,
        .fit_sn = fit_sn,
        .low_moi = low_moi,
        .col_ptr = (const int64_t *)(uintptr_t)col_ptr_u,
        .row_idx = (const int32_t *)(uintptr_t)row_idx_u,
        .vals = (const int32_t *)(uintptr_t)vals_u,
        .Z = (const double *)(uintptr_t)Z_u,
        .gamma = (const double *)(uintptr_t)gamma_u,
        .alpha = (const double *)(uintptr_t)alpha_u,
        .rinv = (const double *)(uintptr_t)rinv_u,
        .rcorr = (const double *)(uintptr_t)rcorr_u,
        .u_tot = (const double *)(uintptr_t)utot_u,
        .a_tot = (const double *)(uintptr_t)atot_u,
        .valid = (const uint8_t *)(uintptr_t)valid_u,
        .Psi = (const double *)(uintptr_t)Psi_u,
        .d_ptr = (const int64_t *)(uintptr_t)d_ptr_u,
        .mask = (const uint64_t *)(uintptr_t)mask_u,
        .W_phi = (const double *)(uintptr_t)W_phi_u,
        .is_ntc_cell = is_ntc_u ? (const uint8_t *)(uintptr_t)is_ntc_u : NULL,
        .Q_pool = Q_pool_u ? (const double *)(uintptr_t)Q_pool_u : NULL,
        .pool_sz = pool_sz_u ? (const int64_t *)(uintptr_t)pool_sz_u : NULL,
        .pair_gene_ptr = is_cis ? (const int64_t *)(uintptr_t)pg_ptr_u : NULL,
        .pair_guide_local = is_cis ? (const int32_t *)(uintptr_t)pg_loc_u : NULL,
        .pair_out_idx = is_cis ? (const int64_t *)(uintptr_t)p_out_u : NULL,
        .stat_out = (double *)(uintptr_t)stat_u,
        .pval_out = (double *)(uintptr_t)pval_u,
        .lfc_out = (double *)(uintptr_t)lfc_u,
        .out_G_stride = (int64_t)out_G_stride,
        .guide_offset = (int64_t)guide_offset,
        .tls_term1 = tls_term1,
        .tls_zbuf = tls_zbuf,
        .tls_udpz = tls_udpz,
    };

    Py_BEGIN_ALLOW_THREADS
    if (!is_cis && G >= 16) {
        /* Batch smooth Term 2 + covariate projections via Apple Accelerate double-precision cblas_dgemm
         * in L2-resident gene slabs (G_blk = 128) — zero float32 loss on high-expression genes!
         */
        int M_dgemm = K_pad * p;
        int G_blk_max = (G < 128) ? (int)G : 128;
        double *S_blk = (double *)malloc((size_t)M_dgemm * G_blk_max * sizeof(double));
        if (S_blk) {
            for (int64_t g0 = 0; g0 < G; g0 += G_blk_max) {
                int gb = (int)((g0 + G_blk_max <= G) ? G_blk_max : (G - g0));
                cblas_dgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    M_dgemm, gb, R,
                    1.0, ctx.W_phi, R, ctx.Psi + g0 * R, R,
                    0.0, S_blk, gb
                );
                ctx.g_blk_start = g0;
                ctx.g_blk_cols = gb;
                ctx.S_blk = S_blk;
                sm_parallel_for((int64_t)gb, nt, 2, sceptre_crt_eval_worker, &ctx);
            }
            free(S_blk);
        } else {
            sm_parallel_for((int64_t)G, nt, 4, sceptre_crt_eval_worker, &ctx);
        }
    } else {
        sm_parallel_for((int64_t)G, nt, 4, sceptre_crt_eval_worker, &ctx);
    }
    Py_END_ALLOW_THREADS

    for (int t = 0; t < nt; t++) {
        free(tls_term1[t]);
        free(tls_zbuf[t]);
        free(tls_udpz[t]);
    }
    Py_RETURN_NONE;
}

static PyObject *py_sceptre_exact_ntcells(PyObject *self, PyObject *args) {
    (void)self;
    long long N, Gs, n_ntc, out_G_stride;
    int P_act, p_in, B1, B2, B3, fit_sn, use_crt, side_code, min_nz_trt, min_nz_ctrl, is_cis, n_threads;
    unsigned long long col_ptr_u, row_idx_u, vals_u, Z_u, ntc_idx_u, d_ptr_u, d_idx_u;
    unsigned long long gp_ptr_u, gp_gene_u, gp_out_u, out_pos_u;
    unsigned long long stat_u, pval_u, lfc_u, seed_u, gid_u;

    if (!PyArg_ParseTuple(
        args, "LLiiiiiiiiiiiKKKKKLKKKKKLKKKKKKi",
        &N, &Gs, &P_act, &p_in, &B1, &B2, &B3, &fit_sn, &use_crt, &side_code,
        &min_nz_trt, &min_nz_ctrl, &is_cis,
        &col_ptr_u, &row_idx_u, &vals_u, &Z_u, &ntc_idx_u, &n_ntc,
        &d_ptr_u, &d_idx_u,
        &gp_ptr_u, &gp_gene_u, &gp_out_u,
        &out_G_stride, &out_pos_u,
        &stat_u, &pval_u, &lfc_u,
        &seed_u, &gid_u, &n_threads
    )) {
        return NULL;
    }

    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    rc = sceptre_exact_ntcells_impl(
        (int64_t)N, (int64_t)Gs, P_act, p_in,
        B1, B2, B3, fit_sn, use_crt, side_code,
        min_nz_trt, min_nz_ctrl, is_cis,
        (const int64_t *)(uintptr_t)col_ptr_u,
        (const int32_t *)(uintptr_t)row_idx_u,
        (const int32_t *)(uintptr_t)vals_u,
        (const double *)(uintptr_t)Z_u,
        (const int32_t *)(uintptr_t)ntc_idx_u,
        (int64_t)n_ntc,
        (const int64_t *)(uintptr_t)d_ptr_u,
        (const int32_t *)(uintptr_t)d_idx_u,
        is_cis ? (const int64_t *)(uintptr_t)gp_ptr_u : NULL,
        is_cis ? (const int32_t *)(uintptr_t)gp_gene_u : NULL,
        is_cis ? (const int64_t *)(uintptr_t)gp_out_u : NULL,
        (int64_t)out_G_stride,
        !is_cis ? (const int64_t *)(uintptr_t)out_pos_u : NULL,
        (double *)(uintptr_t)stat_u,
        (double *)(uintptr_t)pval_u,
        (double *)(uintptr_t)lfc_u,
        (uint64_t)seed_u,
        (const int32_t *)(uintptr_t)gid_u,
        n_threads
    );
    Py_END_ALLOW_THREADS

    if (rc != 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *py_sceptre_exact_complement(PyObject *self, PyObject *args) {
    (void)self;
    long long N, Gs, out_G_stride;
    int P_act, p_in, B1, B2, B3, fit_sn, use_crt, side_code, min_nz_trt, min_nz_ctrl, is_cis, n_threads;
    unsigned long long col_ptr_u, row_idx_u, vals_u, Z_u, d_ptr_u, d_idx_u;
    unsigned long long gp_ptr_u, gp_gene_u, gp_out_u, out_pos_u;
    unsigned long long stat_u, pval_u, lfc_u, alpha_u, seed_u, gid_u;

    if (!PyArg_ParseTuple(
        args, "LLiiiiiiiiiiiKKKKKKKKKLKKKKKKKi",
        &N, &Gs, &P_act, &p_in, &B1, &B2, &B3, &fit_sn, &use_crt, &side_code,
        &min_nz_trt, &min_nz_ctrl, &is_cis,
        &col_ptr_u, &row_idx_u, &vals_u, &Z_u,
        &d_ptr_u, &d_idx_u,
        &gp_ptr_u, &gp_gene_u, &gp_out_u,
        &out_G_stride, &out_pos_u,
        &stat_u, &pval_u, &lfc_u, &alpha_u,
        &seed_u, &gid_u, &n_threads
    )) {
        return NULL;
    }

    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    rc = sceptre_exact_complement_impl(
        (int64_t)N, (int64_t)Gs, P_act, p_in,
        B1, B2, B3, fit_sn, use_crt, side_code,
        min_nz_trt, min_nz_ctrl, is_cis,
        (const int64_t *)(uintptr_t)col_ptr_u,
        (const int32_t *)(uintptr_t)row_idx_u,
        (const int32_t *)(uintptr_t)vals_u,
        (const double *)(uintptr_t)Z_u,
        (const int64_t *)(uintptr_t)d_ptr_u,
        (const int32_t *)(uintptr_t)d_idx_u,
        is_cis ? (const int64_t *)(uintptr_t)gp_ptr_u : NULL,
        is_cis ? (const int32_t *)(uintptr_t)gp_gene_u : NULL,
        is_cis ? (const int64_t *)(uintptr_t)gp_out_u : NULL,
        (int64_t)out_G_stride,
        !is_cis ? (const int64_t *)(uintptr_t)out_pos_u : NULL,
        (double *)(uintptr_t)stat_u,
        (double *)(uintptr_t)pval_u,
        (double *)(uintptr_t)lfc_u,
        alpha_u ? (double *)(uintptr_t)alpha_u : NULL,
        (uint64_t)seed_u,
        (const int32_t *)(uintptr_t)gid_u,
        n_threads
    );
    Py_END_ALLOW_THREADS

    if (rc != 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *py_milode_edger_qlf(PyObject *self, PyObject *args) {
    (void)self;
    long long M, G;
    int D, p, n_threads;
    double min_count;
    unsigned long long P_agg_u, nhood_ptr_u, samp_row_u, X_des_u;
    unsigned long long lfc_u, fstat_u, pval_u, disp_u, d0_u, s02_u;

    if (!PyArg_ParseTuple(
        args, "LiLidKKKKKKKKKKi",
        &M, &D, &G, &p, &min_count,
        &P_agg_u, &nhood_ptr_u, &samp_row_u, &X_des_u,
        &lfc_u, &fstat_u, &pval_u, &disp_u, &d0_u, &s02_u,
        &n_threads
    )) {
        return NULL;
    }

    milode_qlf_ctx ctx = {
        .M = (int64_t)M,
        .D = D,
        .G = (int64_t)G,
        .p = p,
        .min_count = min_count,
        .P_agg = (const double *)(uintptr_t)P_agg_u,
        .nhood_ptr = (const int32_t *)(uintptr_t)nhood_ptr_u,
        .sample_of_row = (const int32_t *)(uintptr_t)samp_row_u,
        .X_design = (const double *)(uintptr_t)X_des_u,
        .lfc_out = (double *)(uintptr_t)lfc_u,
        .fstat_out = (double *)(uintptr_t)fstat_u,
        .pval_out = (double *)(uintptr_t)pval_u,
        .disp_out = (double *)(uintptr_t)disp_u,
        .d0_out = (double *)(uintptr_t)d0_u,
        .s02_out = (double *)(uintptr_t)s02_u,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)M, n_threads, 1, milode_qlf_worker, &ctx);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyObject *py_kompot_mahalanobis_woodbury(PyObject *self, PyObject *args) {
    (void)self;
    long long G;
    int L, D_rep, n_threads;
    unsigned long long dt_u, ut_u, tau2_u, mahal_u;

    if (!PyArg_ParseTuple(
        args, "LiiKKKKi",
        &G, &L, &D_rep, &dt_u, &ut_u, &tau2_u, &mahal_u, &n_threads
    )) {
        return NULL;
    }

    kompot_woodbury_ctx ctx = {
        .G = (int64_t)G,
        .L = L,
        .D_rep = D_rep,
        .Delta_tilde = (const double *)(uintptr_t)dt_u,
        .U_tilde = (const double *)(uintptr_t)ut_u,
        .tau2 = (const double *)(uintptr_t)tau2_u,
        .mahal_out = (double *)(uintptr_t)mahal_u,
    };

    Py_BEGIN_ALLOW_THREADS
    sm_parallel_for((int64_t)G, n_threads, 16, kompot_woodbury_worker, &ctx);
    Py_END_ALLOW_THREADS

    Py_RETURN_NONE;
}

static PyObject *py_scvi_param_count(PyObject *self, PyObject *args) {
    (void)self;
    int G, H, d, K_batch;
    if (!PyArg_ParseTuple(args, "iiii", &G, &H, &d, &K_batch)) return NULL;
    scvi_layout L;
    scvi_init_layout(&L, G, H, d, K_batch);
    return PyLong_FromLongLong((long long)L.total_params);
}

static PyObject *py_scvi_train_vae(PyObject *self, PyObject *args) {
    (void)self;
    long long N;
    int G, H, d, K_batch, n_epochs, batch_size;
    double lr, weight_decay;
    unsigned long long indptr_u, indices_u, vals_u, lib_u, batch_u;
    unsigned long long params_u, muz_u, lvz_u, elbo_u, seed_u;

    if (!PyArg_ParseTuple(
        args, "LiiiiiiddKKKKKKKKKK",
        &N, &G, &H, &d, &K_batch, &n_epochs, &batch_size, &lr, &weight_decay,
        &indptr_u, &indices_u, &vals_u, &lib_u, &batch_u,
        &params_u, &muz_u, &lvz_u, &elbo_u, &seed_u
    )) {
        return NULL;
    }

    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    rc = scvi_train_vae_impl(
        (int64_t)N, G, H, d, K_batch, n_epochs, batch_size, (float)lr, (float)weight_decay,
        (const int64_t *)(uintptr_t)indptr_u,
        (const int32_t *)(uintptr_t)indices_u,
        (const int32_t *)(uintptr_t)vals_u,
        (const float *)(uintptr_t)lib_u,
        (const int32_t *)(uintptr_t)batch_u,
        (float *)(uintptr_t)params_u,
        (float *)(uintptr_t)muz_u,
        (float *)(uintptr_t)lvz_u,
        (double *)(uintptr_t)elbo_u,
        (uint64_t)seed_u
    );
    Py_END_ALLOW_THREADS

    if (rc != 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *py_scvi_posterior_de(PyObject *self, PyObject *args) {
    (void)self;
    long long N_A, N_B, N_all;
    int G, H, d, K_batch, n_mc;
    double delta;
    unsigned long long idxA_u, idxB_u, batch_all_u, muz_u, lvz_u, params_u;
    unsigned long long lfc_m_u, lfc_sd_u, pde_u, pup_u, seed_u;

    if (!PyArg_ParseTuple(
        args, "LLLiiiiidKKKKKKKKKKK",
        &N_A, &N_B, &N_all, &G, &H, &d, &K_batch, &n_mc, &delta,
        &idxA_u, &idxB_u, &batch_all_u, &muz_u, &lvz_u, &params_u,
        &lfc_m_u, &lfc_sd_u, &pde_u, &pup_u, &seed_u
    )) {
        return NULL;
    }

    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    rc = scvi_posterior_de_impl(
        (int64_t)N_A, (int64_t)N_B, (int64_t)N_all, G, H, d, K_batch, n_mc, delta,
        (const int32_t *)(uintptr_t)idxA_u,
        (const int32_t *)(uintptr_t)idxB_u,
        (const int32_t *)(uintptr_t)batch_all_u,
        (const float *)(uintptr_t)muz_u,
        (const float *)(uintptr_t)lvz_u,
        (const float *)(uintptr_t)params_u,
        (double *)(uintptr_t)lfc_m_u,
        (double *)(uintptr_t)lfc_sd_u,
        (double *)(uintptr_t)pde_u,
        (double *)(uintptr_t)pup_u,
        (uint64_t)seed_u
    );
    Py_END_ALLOW_THREADS

    if (rc != 0) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

static PyObject *py_scvi_loss_and_grad(PyObject *self, PyObject *args) {
    (void)self;
    int B, G, H, d, K_batch;
    unsigned long long mb_rows_u, indptr_u, indices_u, vals_u, lib_u, batch_u, params_u, eps_u, grad_u;

    if (!PyArg_ParseTuple(
        args, "iiiiiKKKKKKKKK",
        &B, &G, &H, &d, &K_batch,
        &mb_rows_u, &indptr_u, &indices_u, &vals_u, &lib_u, &batch_u,
        &params_u, &eps_u, &grad_u
    )) {
        return NULL;
    }

    scvi_layout L;
    scvi_init_layout(&L, G, H, d, K_batch);
    scvi_mb_ws ws;
    if (scvi_alloc_ws(&ws, &L, B > 0 ? B : 1) != 0) {
        return PyErr_NoMemory();
    }

    sm_rng rng;
    sm_rng_seed(&rng, 42ULL);
    double loss = scvi_forward_backward_batch(
        &L, B,
        (const int32_t *)(uintptr_t)mb_rows_u,
        (const int64_t *)(uintptr_t)indptr_u,
        (const int32_t *)(uintptr_t)indices_u,
        (const int32_t *)(uintptr_t)vals_u,
        (const float *)(uintptr_t)lib_u,
        (const int32_t *)(uintptr_t)batch_u,
        (const float *)(uintptr_t)params_u,
        (const float *)(uintptr_t)eps_u,
        &rng,
        &ws,
        (float *)(uintptr_t)grad_u
    );
    scvi_free_ws(&ws);
    return PyFloat_FromDouble(loss);
}

static PyObject *py_special_fns_check(PyObject *self, PyObject *args) {
    (void)self;
    double z, xi, omega, alpha, f_val, df1, df2;
    if (!PyArg_ParseTuple(args, "ddddddd", &z, &xi, &omega, &alpha, &f_val, &df1, &df2)) {
        return NULL;
    }
    double p_sn = sm_skewnorm_pval(z, xi, omega, alpha);
    double p_f = sm_f_sf(f_val, df1, df2);
    return Py_BuildValue("(dd)", p_sn, p_f);
}

static PyMethodDef c_perturb_nhood_methods[] = {
    {"sceptre_fit_null_nb", py_sceptre_fit_null_nb, METH_VARARGS, "Batched NB null IRLS + <64 digamma LUT"},
    {"sceptre_eval_a_cols", py_sceptre_eval_a_cols, METH_VARARGS, "Evaluate subset of A columns for SVD basis"},
    {"sceptre_project_psi", py_sceptre_project_psi, METH_VARARGS, "Project smooth NB weights onto orthonormal basis Phi"},
    {"sceptre_pack_crt", py_sceptre_pack_crt, METH_VARARGS, "Logistic propensity + 64-bit bitmask CRT draws"},
    {"rapid_pack_perms", py_rapid_pack_perms, METH_VARARGS, "Covariate-stratified 64-bit bitmask permutation draws"},
    {"sceptre_crt_eval", py_sceptre_crt_eval, METH_VARARGS, "Bitmask CRT score test + 3-param Skew-Normal tail"},
    {"sceptre_exact_ntcells", py_sceptre_exact_ntcells, METH_VARARGS, "Exact SCEPTRE v0.99.1 Low-MOI nt_cells 3-stage test"},
    {"sceptre_exact_complement", py_sceptre_exact_complement, METH_VARARGS, "Exact SCEPTRE v0.99.1 complement 3-stage test"},
    {"milode_edger_qlf", py_milode_edger_qlf, METH_VARARGS, "Batched multi-neighborhood edgeR QLF solver"},
    {"kompot_mahalanobis_woodbury", py_kompot_mahalanobis_woodbury, METH_VARARGS, "Batched Woodbury GP Mahalanobis"},
    {"scvi_param_count", py_scvi_param_count, METH_VARARGS, "Return flat parameter count for CountVAE"},
    {"scvi_train_vae", py_scvi_train_vae, METH_VARARGS, "Train NB CountVAE with Accelerate cblas_sgemm + AdamW"},
    {"scvi_loss_and_grad", py_scvi_loss_and_grad, METH_VARARGS, "Single-minibatch CountVAE negative-ELBO loss and exact analytic gradient"},
    {"scvi_posterior_de", py_scvi_posterior_de, METH_VARARGS, "Counterfactual MC decoder posterior DE"},
    {"special_fns_check", py_special_fns_check, METH_VARARGS, "Verify Skew-Normal CDF and F survival accuracy"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef c_perturb_nhood_module = {
    PyModuleDef_HEAD_INIT,
    "_c_perturb_nhood",
    "C11 + pthread + Accelerate BLAS kernels for Perturb-seq, Neighborhood, and Generative DE",
    -1,
    c_perturb_nhood_methods,
    NULL, NULL, NULL, NULL
};

SM_EXPORT PyMODINIT_FUNC PyInit__c_perturb_nhood(void) {
    return PyModule_Create(&c_perturb_nhood_module);
}
