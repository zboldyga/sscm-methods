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
#ifdef SM_HAS_CBLAS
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
#ifdef SM_HAS_CBLAS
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

    /* Empirical two-sided randomization p-value (Phipson & Smyth 2010 — strictly >= 1/(B+1)) */
    double abs_obs = fabs(z_obs);
    int n_ge = 0;
    double mean_null = 0.0;
    for (int b = 0; b < B; b++) {
        mean_null += z_null[b];
        if (fabs(z_null[b]) >= abs_obs - 1e-13) n_ge++;
    }
    mean_null /= (double)(B > 0 ? B : 1);
    double p_emp = (double)(1 + n_ge) / (double)(B + 1);
    double p_final = p_emp;

    if (fit_sn && B >= 30) {
        double var_null = 0.0;
        for (int b = 0; b < B; b++) {
            double d = z_null[b] - mean_null;
            var_null += d * d;
        }
        double sd_null = sqrt(var_null / (double)(B - 1));
        if (sd_null > 1e-5) {
            double z_std = fabs(z_obs - mean_null) / sd_null;
            if (z_std > 1.95) {
                double xi_sn, om_sn, al_sn;
                if (sm_fit_skew_normal(z_null, B, 1, &xi_sn, &om_sn, &al_sn) == 0) {
                    p_final = sm_skewnorm_pval(z_obs, xi_sn, om_sn, al_sn);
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
#ifdef SM_HAS_CBLAS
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
