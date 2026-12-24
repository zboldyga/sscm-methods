/* common.h: Shared C11 multi-threading, SIMD/SWAR bitops, RNG, special functions, and BLAS header
 * for standalone `sscm_methods._core` C11 accelerators (`Py_LIMITED_API=0x030B0000`).
 */
#ifndef SSCM_METHODS_COMMON_H
#define SSCM_METHODS_COMMON_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#define SM_HAS_CBLAS 1
#elif defined(SM_USE_OPENBLAS)
#include <cblas.h>
#define SM_HAS_CBLAS 1
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SM_HAS_NEON 1
#endif

static inline int sm_popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

static inline int sm_ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}

/* ---------------- Lightweight work-stealing / atomic-counter pthread parallel_for ---------------- */

typedef void (*sm_par_fn)(void *ctx, int64_t idx, int tid);

typedef struct {
    sm_par_fn fn;
    void *ctx;
    int64_t n_items;
    int64_t grain;
    _Atomic int64_t next_idx;
} sm_par_state;

typedef struct {
    sm_par_state *st;
    int tid;
} sm_worker_arg;

static void *sm_worker_entry(void *varg) {
    sm_worker_arg *wa = (sm_worker_arg *)varg;
    sm_par_state *st = wa->st;
    int tid = wa->tid;
    int64_t g = st->grain;
    for (;;) {
        int64_t i0 = atomic_fetch_add_explicit(&st->next_idx, g, memory_order_relaxed);
        if (i0 >= st->n_items) break;
        int64_t i1 = i0 + g;
        if (i1 > st->n_items) i1 = st->n_items;
        for (int64_t i = i0; i < i1; i++) {
            st->fn(st->ctx, i, tid);
        }
    }
    return NULL;
}

static inline void sm_parallel_for(int64_t n_items, int n_threads, int64_t grain, sm_par_fn fn, void *ctx) {
    if (n_items <= 0) return;
    if (grain < 1) grain = 1;
    if (n_threads <= 1 || n_items <= grain) {
        for (int64_t i = 0; i < n_items; i++) fn(ctx, i, 0);
        return;
    }
    int nt = n_threads > 32 ? 32 : n_threads;
    int64_t max_tasks = (n_items + grain - 1) / grain;
    if ((int64_t)nt > max_tasks) nt = (int)max_tasks;
    if (nt <= 1) {
        for (int64_t i = 0; i < n_items; i++) fn(ctx, i, 0);
        return;
    }

    sm_par_state st;
    st.fn = fn;
    st.ctx = ctx;
    st.n_items = n_items;
    st.grain = grain;
    atomic_init(&st.next_idx, 0);

    pthread_t th[32];
    sm_worker_arg args[32];
    for (int t = 1; t < nt; t++) {
        args[t].st = &st;
        args[t].tid = t;
        pthread_create(&th[t], NULL, sm_worker_entry, &args[t]);
    }
    args[0].st = &st;
    args[0].tid = 0;
    sm_worker_entry(&args[0]);
    for (int t = 1; t < nt; t++) {
        pthread_join(th[t], NULL);
    }
}

/* ---------------- Deterministic SplitMix64 / Xoshiro256+ PRNG ---------------- */

typedef struct {
    uint64_t s[4];
} sm_rng;

static inline uint64_t sm_splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void sm_rng_seed(sm_rng *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = sm_splitmix64(&x);
}

static inline uint64_t sm_rng_u64(sm_rng *r) {
    const uint64_t res = r->s[0] + r->s[3];
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = (r->s[3] << 45) | (r->s[3] >> 19);
    return res;
}

/* Uniform in (0, 1) strictly away from 0 and 1 */
static inline double sm_rng_u01_open(sm_rng *r) {
    return ((double)(sm_rng_u64(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

/* ---------------- Fast Special Functions: Digamma, Trigamma, & Acklam Inverse Normal ---------------- */

static inline double sm_digamma(double x) {
    double res = 0.0;
    while (x < 6.0) {
        res -= 1.0 / x;
        x += 1.0;
    }
    double r = 1.0 / x;
    res += log(x) - 0.5 * r;
    double r2 = r * r;
    res -= r2 * ((1.0 / 12.0) - r2 * ((1.0 / 120.0) - r2 * (1.0 / 252.0)));
    return res;
}

static inline double sm_trigamma(double x) {
    double res = 0.0;
    while (x < 6.0) {
        res += 1.0 / (x * x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    res += r + 0.5 * r2 + r2 * r * ((1.0 / 6.0) - r2 * ((1.0 / 30.0) - r2 * (1.0 / 42.0)));
    return res;
}

/* Acklam's rational approximation to Phi^{-1}(p) (< 1.15e-9 full-range relative accuracy) */
static inline double sm_ndtri(double p) {
    if (p <= 1e-300) p = 1e-300;
    if (p >= 1.0 - 1e-16) p = 1.0 - 1e-16;
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    const double p_low = 0.02425;
    const double p_high = 1.0 - p_low;
    if (p < p_low) {
        double q = sqrt(-2.0 * log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
}

static inline double sm_norm_cdf(double z) {
    return 0.5 * erfc(-z * 0.70710678118654752440);
}

#endif /* SSCM_METHODS_COMMON_H */
