/* proof_methods_sorts_and_kernels.c: Standalone Formal CBMC & Concrete ASan/UBSan Proofs for `sscm-methods`
 *
 * Self-contained over `sscm_c_api.h` + `methods_core.h` (zero internal `sscm` C header coupling):
 *   1. `harness_wcx_sort_u32` / `harness_wcx_sort_sz` / `harness_wcx_f64_order_key`:
 *      `wcx_sort_insertion == wcx_sort_radix_u32 == wcx_sort_radix_sz` (including equal-key stability,
 *      skipped radix passes, odd/even copyback) and total order of `wcx_f64_order_key` (`-0.0 == +0.0`, `NaN -> ~0ULL`).
 *   2. `harness_methods_wilcoxon`: `sscm_wilcoxon_slab_core` analytical implicit-zero midranks & tie correction
 *      vs loop-explicit dense Mann-Whitney-Wilcoxon oracle (`ref_group in {-1, 0, 1}`, `tie_correct in {0, 1}`,
 *      negative/zero/positive values, ties, and `group_id == -1` exclusion).
 *   3. `harness_methods_morans_i`: `sscm_morans_i_sparse_core` & `sscm_csr_morans_slab_core` `0-ULP` identity
 *      against dense spatial Moran's I oracle on the `N = 4` `Z * 2^-6` fixed-point lattice + `den == 0.0` iff constant column.
 */
#include "cbmc_preinclude.h"
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SSCM_RADIX_BITS
#ifdef __CPROVER__
#define SSCM_RADIX_BITS 2u
#else
#define SSCM_RADIX_BITS 8u
#endif
#endif

#ifndef SSCM_RADIX_PASSES64
#ifdef __CPROVER__
#define SSCM_RADIX_PASSES64 4
#else
#define SSCM_RADIX_PASSES64 8
#endif
#endif

#include "../../src/sscm_methods/_core/methods_core.h"

#ifdef __CPROVER__
uint8_t nondet_u8(void);
uint32_t nondet_u32(void);
uint64_t nondet_u64(void);
int32_t nondet_i32(void);
double nondet_double(void);

#ifdef SSCM_CBMC_COVER_PASS
#define METHODS_ASSERT(cond, msg) ((void)(cond))
#define METHODS_COVER(cond) __CPROVER_cover(cond)
#else
#define METHODS_ASSERT(cond, msg) __CPROVER_assert((cond), (msg))
#define METHODS_COVER(cond) ((void)0)
#endif
#define METHODS_ASSUME(cond) __CPROVER_assume(cond)

static inline uint32_t methods_range_u32(uint32_t lo, uint32_t hi) {
    uint32_t v = nondet_u32();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}
static inline int32_t methods_range_i32(int32_t lo, int32_t hi) {
    int32_t v = nondet_i32();
    __CPROVER_assume(v >= lo && v <= hi);
    return v;
}
#else
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t g_cov_bits = 0ULL;
static int g_cov_max = -1;

static inline uint64_t rng_next(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint8_t nondet_u8(void) { return (uint8_t)rng_next(); }
static inline uint64_t nondet_u64(void) { return rng_next(); }
static inline uint32_t methods_range_u32(uint32_t lo, uint32_t hi) {
    return lo + (uint32_t)(rng_next() % (uint64_t)(hi - lo + 1u));
}
static inline int32_t methods_range_i32(int32_t lo, int32_t hi) {
    return lo + (int32_t)(rng_next() % (uint64_t)(uint32_t)(hi - lo + 1));
}
static inline double nondet_double(void) {
    uint32_t kind = methods_range_u32(0u, 7u);
    if (kind == 0u) return NAN;
    if (kind == 1u) return -0.0;
    if (kind == 2u) return 0.0;
    if (kind == 3u) return INFINITY;
    if (kind == 4u) return -INFINITY;
    if (kind == 5u) return DBL_MIN * 0.25;
    return ((double)methods_range_i32(-64, 64)) * 0.125;
}
#define METHODS_ASSERT(cond, msg)                                                      \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "[METHODS-FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            abort();                                                                   \
        }                                                                              \
    } while (0)
#define METHODS_ASSUME(cond) do { if (!(cond)) return; } while (0)
#define METHODS_COVER_AT(cond, id)                                                     \
    do {                                                                               \
        if ((id) > g_cov_max) g_cov_max = (id);                                        \
        if (cond) g_cov_bits |= (1ULL << (id));                                        \
    } while (0)
#define METHODS_COVER(cond) METHODS_COVER_AT((cond), __COUNTER__)
#endif

static inline uint64_t f64_bits(double x) {
    uint64_t u = 0ULL;
    memcpy(&u, &x, 8u);
    return u;
}

#define assert_f64_0ulp_allow_negzero(got, ref, msg)                                   \
    do {                                                                               \
        double _got_f = (got);                                                         \
        double _ref_f = (ref);                                                         \
        if (!(_got_f == 0.0 && _ref_f == 0.0)) {                                       \
            METHODS_ASSERT(f64_bits(_got_f) == f64_bits(_ref_f), msg);                 \
        }                                                                              \
    } while (0)

/* ---------------------------------------------------------------- Minimal self-contained `sscm_c_api_v1` harness */

#define M_MAX_N 4
#define M_MAX_G 4

struct sscm_view_handle {
    int64_t n_rows;
    int64_t n_cols;
    int has_dup_cols;
    uint8_t nz[M_MAX_N][M_MAX_G];
    double val[M_MAX_N][M_MAX_G];
};

struct sscm_row_cursor {
    const struct sscm_view_handle *h;
    int err;
};

static int mock_unwrap_view(
    PyObject *view_obj,
    const sscm_view_handle **out_handle,
    int64_t *out_n_rows,
    int64_t *out_n_cols,
    int *out_max_slots,
    int *out_has_dup_cols
) {
    const struct sscm_view_handle *h = (const struct sscm_view_handle *)view_obj;
    if (!h) return -1;
    *out_handle = h;
    *out_n_rows = h->n_rows;
    *out_n_cols = h->n_cols;
    *out_max_slots = 1;
    *out_has_dup_cols = h->has_dup_cols;
    return 0;
}

static int mock_parallel_for(
    const sscm_view_handle *handle,
    int64_t n_items,
    int nthreads,
    size_t extra_scratch_bytes,
    sscm_ext_item_fn fn,
    void *ctx
) {
    (void)nthreads;
    void *extra = NULL;
    if (extra_scratch_bytes > 0u) {
        extra = calloc(extra_scratch_bytes, 1u);
        if (!extra) return METHODS_ENOMEM;
    }
    struct sscm_row_cursor cur = {handle, 0};
    for (int64_t i = 0; i < n_items; i++) {
        fn(ctx, i, 0, &cur, extra);
        if (cur.err != 0) break;
    }
    free(extra);
    return cur.err;
}

static int mock_should_stop(sscm_row_cursor *cursor) {
    return cursor ? (cursor->err != 0) : 0;
}

static void mock_set_error(sscm_row_cursor *cursor, int err_code) {
    if (cursor && cursor->err == 0) cursor->err = err_code;
}

static size_t mock_decode_row_f64(
    sscm_row_cursor *cursor,
    int64_t ro,
    int32_t *out_cols,
    double *out_vals
) {
    if (!cursor || !cursor->h || ro < 0 || ro >= cursor->h->n_rows) return (size_t)-1;
    const struct sscm_view_handle *h = cursor->h;
    size_t m = 0u;
    for (int64_t c = 0; c < h->n_cols; c++) {
        if (h->nz[ro][c]) {
            out_cols[m] = (int32_t)c;
            if (out_vals) out_vals[m] = h->val[ro][c];
            m++;
        }
    }
    return m;
}

static size_t mock_row_buf_cap(const sscm_view_handle *handle) {
    return (handle && handle->n_cols > 0) ? (size_t)handle->n_cols : 1u;
}

static const sscm_c_api_v1 MOCK_C_API_V1 = {
    SSCM_C_API_VERSION,
    mock_unwrap_view,
    mock_parallel_for,
    mock_should_stop,
    mock_set_error,
    mock_decode_row_f64,
    mock_row_buf_cap,
};

/* ---------------------------------------------------------------- 1. `wcx_sort` & `wcx_f64_order_key` proofs */

static void gen_wcx_symbolic_ents(wcx_ent *orig, size_t n, int *out_has_eq_key, uint64_t *out_diff) {
    const unsigned n_dig = (unsigned)SSCM_RADIX_PASSES64;
    const uint64_t dmask = (1ULL << SSCM_RADIX_BITS) - 1ULL;
    const uint64_t full_k_mask =
        (SSCM_RADIX_BITS * n_dig >= 64u) ? ~0ULL : ((1ULL << (SSCM_RADIX_BITS * n_dig)) - 1ULL);
    uint64_t base_k = nondet_u64() & full_k_mask;
    unsigned b1 = methods_range_u32(1u, n_dig - 1u);
    unsigned b2 = methods_range_u32(1u, n_dig - 1u);
    uint64_t vary_mask = dmask | (dmask << (SSCM_RADIX_BITS * b1)) | (dmask << (SSCM_RADIX_BITS * b2));
    int has_eq = 0;
    uint64_t diff = 0ULL;
    for (size_t i = 0u; i < n; i++) {
        uint64_t k = (base_k & ~vary_mask) | (nondet_u64() & vary_mask);
        if (i > 0u && (nondet_u8() & 3u) == 0u) k = orig[i - 1u].key;
        orig[i].key = k;
        orig[i].grp = methods_range_i32(-1, 7);
        orig[i].pad = (int32_t)i;
        if (i > 0u) diff |= (k ^ orig[0].key);
        for (size_t j = 0u; j < i; j++) {
            if (orig[j].key == k) has_eq = 1;
        }
    }
    *out_has_eq_key = has_eq;
    *out_diff = diff;
}

void harness_wcx_sort_u32(void) {
    size_t n = (size_t)methods_range_u32(0u, 4u);
    wcx_ent orig[4], a_ins[4], a_u32[4], tmp[4];
    memset(orig, 0, sizeof(orig));

    int has_eq_key = 0;
    uint64_t diff = 0ULL;
    gen_wcx_symbolic_ents(orig, n, &has_eq_key, &diff);

    memcpy(a_ins, orig, sizeof(orig));
    memcpy(a_u32, orig, sizeof(orig));

    wcx_sort_insertion(a_ins, n);
    wcx_sort_radix_u32(a_u32, tmp, n);

    for (size_t i = 0u; i < n; i++) {
        if (i > 0u) {
            METHODS_ASSERT(a_ins[i - 1u].key <= a_ins[i].key, "wcx_sort ascending key");
            if (a_ins[i - 1u].key == a_ins[i].key) {
                METHODS_ASSERT(a_ins[i - 1u].pad < a_ins[i].pad, "wcx_sort stability on equal keys");
            }
        }
        METHODS_ASSERT(
            a_u32[i].key == a_ins[i].key && a_u32[i].grp == a_ins[i].grp && a_u32[i].pad == a_ins[i].pad,
            "wcx_sort_radix_u32 == wcx_sort_insertion"
        );
    }

    const unsigned top_sh = SSCM_RADIX_BITS * ((unsigned)SSCM_RADIX_PASSES64 - 1u);
    METHODS_COVER(n == 4u && has_eq_key != 0);
    METHODS_COVER(n >= 2u && diff == 0ULL);
    METHODS_COVER((diff >> top_sh) != 0ULL && (diff & ((1ULL << SSCM_RADIX_BITS) - 1ULL)) == 0ULL);
}

void harness_wcx_sort_sz(void) {
    size_t n = (size_t)methods_range_u32(0u, 4u);
    wcx_ent orig[4], a_ins[4], a_sz[4], tmp[4];
    memset(orig, 0, sizeof(orig));

    int has_eq_key = 0;
    uint64_t diff = 0ULL;
    gen_wcx_symbolic_ents(orig, n, &has_eq_key, &diff);

    memcpy(a_ins, orig, sizeof(orig));
    memcpy(a_sz, orig, sizeof(orig));

    wcx_sort_insertion(a_ins, n);
    wcx_sort_radix_sz(a_sz, tmp, n);

    for (size_t i = 0u; i < n; i++) {
        METHODS_ASSERT(
            a_sz[i].key == a_ins[i].key && a_sz[i].grp == a_ins[i].grp && a_sz[i].pad == a_ins[i].pad,
            "wcx_sort_radix_sz == wcx_sort_insertion"
        );
    }

    const unsigned top_sh = SSCM_RADIX_BITS * ((unsigned)SSCM_RADIX_PASSES64 - 1u);
    METHODS_COVER(n == 4u && has_eq_key != 0);
    METHODS_COVER((diff >> top_sh) != 0ULL && (diff & ((1ULL << SSCM_RADIX_BITS) - 1ULL)) != 0ULL);
}

void harness_wcx_f64_order_key(void) {
    double x = nondet_double();
    double y = nondet_double();
    uint64_t kx = wcx_f64_order_key(x);
    uint64_t ky = wcx_f64_order_key(y);

    METHODS_ASSERT(isnan(x) == (kx == WCX_F64_NAN_KEY), "NaN iff key == WCX_F64_NAN_KEY (~0ULL)");
    METHODS_ASSERT(isnan(y) == (ky == WCX_F64_NAN_KEY), "NaN iff key == WCX_F64_NAN_KEY (~0ULL)");
    if (x == 0.0) {
        METHODS_ASSERT(kx == WCX_F64_ZERO_KEY, "both -0.0 and +0.0 canonicalize to WCX_F64_ZERO_KEY");
    }
    if (!isnan(x) && !isnan(y)) {
        METHODS_ASSERT(kx < WCX_F64_NAN_KEY && ky < WCX_F64_NAN_KEY, "non-NaN keys strictly precede NaN");
        METHODS_ASSERT((kx <= ky) == (x <= y), "wcx_f64_order_key(x) <= wcx_f64_order_key(y) <==> x <= y");
        METHODS_ASSERT((kx == ky) == (x == y), "wcx_f64_order_key(x) == wcx_f64_order_key(y) <==> x == y");
    }

    METHODS_COVER(isnan(x));
    METHODS_COVER(x == 0.0 && (f64_bits(x) >> 63) == 1ULL);
    METHODS_COVER(!isnan(x) && !isnan(y) && x < 0.0 && y < 0.0 && x < y);
    METHODS_COVER(isfinite(x) && x != 0.0 && fabs(x) < DBL_MIN);
}

/* ---------------------------------------------------------------- 2. `sscm_wilcoxon_slab_core` proof */

static void ref_dense_wilcoxon(
    const double A[M_MAX_N][M_MAX_G],
    int64_t N_out, int64_t G_out,
    const int32_t *group_id, int32_t K, int32_t ref_group, int tie_correct,
    double *exp_z
) {
    for (int32_t g = 0; g < K; g++) {
        for (int64_t c = 0; c < G_out; c++) exp_z[(size_t)g * (size_t)G_out + (size_t)c] = 0.0;
    }
    for (int64_t c = 0; c < G_out; c++) {
        if (ref_group < 0) {
            double vals[M_MAX_N];
            int32_t grps[M_MAX_N];
            int64_t n = 0;
            int64_t grp_n[4] = {0};
            for (int64_t r = 0; r < N_out; r++) {
                int32_t g = group_id[r];
                if (g < 0 || g >= K) continue;
                grp_n[g]++;
                vals[n] = A[r][c];
                grps[n] = g;
                n++;
            }
            if (n == 0) continue;
            for (int64_t i = 1; i < n; i++) {
                double vx = vals[i];
                int32_t gx = grps[i];
                int64_t j = i;
                while (j > 0 && vals[j - 1] > vx) {
                    vals[j] = vals[j - 1];
                    grps[j] = grps[j - 1];
                    j--;
                }
                vals[j] = vx;
                grps[j] = gx;
            }
            double rsum[4] = {0.0};
            double tie_sum = 0.0;
            int64_t i = 0;
            while (i < n) {
                int64_t j = i + 1;
                while (j < n && vals[j] == vals[i]) j++;
                double t = (double)(j - i);
                double mid = 0.5 * ((double)(i + 1) + (double)j);
                if (tie_correct && j - i > 1) tie_sum += t * (t * t - 1.0);
                for (int64_t u = i; u < j; u++) rsum[grps[u]] += mid;
                i = j;
            }
            double tc = 1.0;
            if (tie_correct && n >= 2) {
                double nd = (double)n;
                tc = 1.0 - tie_sum / (nd * (nd * nd - 1.0));
                if (tc < 0.0) tc = 0.0;
            }
            for (int32_t g = 0; g < K; g++) {
                int64_t n1 = grp_n[g], n2 = n - n1;
                double dvar = tc * (double)n1 * (double)n2 * ((double)n + 1.0) / 12.0;
                double num = rsum[g] - 0.5 * (double)n1 * ((double)n + 1.0);
                double z = 0.0;
                if (n1 > 0 && n2 > 0 && dvar > 0.0 && num != 0.0) {
                    z = num / sqrt(dvar);
                }
                exp_z[(size_t)g * (size_t)G_out + (size_t)c] = z;
            }
        } else {
            for (int32_t g = 0; g < K; g++) {
                if (g == ref_group) {
                    exp_z[(size_t)g * (size_t)G_out + (size_t)c] = 0.0;
                    continue;
                }
                double vals[M_MAX_N];
                int32_t is_g[M_MAX_N];
                int64_t n = 0, ng = 0, nr = 0;
                for (int64_t r = 0; r < N_out; r++) {
                    if (group_id[r] == g || group_id[r] == ref_group) {
                        vals[n] = A[r][c];
                        is_g[n] = (group_id[r] == g);
                        if (is_g[n]) ng++;
                        else nr++;
                        n++;
                    }
                }
                if (ng == 0 || nr == 0) {
                    exp_z[(size_t)g * (size_t)G_out + (size_t)c] = 0.0;
                    continue;
                }
                for (int64_t i = 1; i < n; i++) {
                    double vx = vals[i];
                    int32_t gx = is_g[i];
                    int64_t j = i;
                    while (j > 0 && vals[j - 1] > vx) {
                        vals[j] = vals[j - 1];
                        is_g[j] = is_g[j - 1];
                        j--;
                    }
                    vals[j] = vx;
                    is_g[j] = gx;
                }
                double rg_sum = 0.0, tie_sum = 0.0;
                int64_t i = 0;
                while (i < n) {
                    int64_t j = i + 1;
                    while (j < n && vals[j] == vals[i]) j++;
                    double t = (double)(j - i);
                    double mid = 0.5 * ((double)(i + 1) + (double)j);
                    if (tie_correct && j - i > 1) tie_sum += t * (t * t - 1.0);
                    for (int64_t u = i; u < j; u++) if (is_g[u]) rg_sum += mid;
                    i = j;
                }
                double tc = 1.0;
                if (tie_correct && n >= 2) {
                    double nd = (double)n;
                    tc = 1.0 - tie_sum / (nd * (nd * nd - 1.0));
                    if (tc < 0.0) tc = 0.0;
                }
                double u_stat = rg_sum - 0.5 * (double)ng * ((double)ng + 1.0);
                double dvar = tc * (double)ng * (double)nr * ((double)n + 1.0) / 12.0;
                double num = u_stat - 0.5 * (double)ng * (double)nr;
                exp_z[(size_t)g * (size_t)G_out + (size_t)c] =
                    (dvar > 0.0 && num != 0.0) ? (num / sqrt(dvar)) : 0.0;
            }
        }
    }
}

void harness_methods_wilcoxon(void) {
#ifdef __CPROVER__
    const int64_t N = 3, G = 2;
#else
    const int64_t N = 4, G = 2;
#endif
    struct sscm_view_handle vh = {0};
    vh.n_rows = N;
    vh.n_cols = G;

    static const double pow2_scales[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
    for (int64_t r = 0; r < N; r++) {
        uint32_t cnt = (r == 1) ? 0u : methods_range_u32(0u, 2u);
        double sc = pow2_scales[methods_range_u32(0u, 4u)];
        double v = (cnt > 0u) ? ((double)cnt * sc) : 0.0;
        vh.nz[r][0] = (uint8_t)(v != 0.0);
        vh.val[r][0] = v;
        vh.nz[r][1] = 0u;
        vh.val[r][1] = 0.0;
    }

    const int32_t K = 2;
#ifdef SSCM_WCX_G2
    int32_t g2_val = (int32_t)(SSCM_WCX_G2);
#else
    int32_t g2_val = methods_range_i32(-1, 1);
#endif
    int32_t group_id[4] = {0, 1, g2_val, (N > 3) ? methods_range_i32(0, 1) : 0};
#ifdef SSCM_WCX_REF
    int32_t ref_grp = (int32_t)(SSCM_WCX_REF);
#else
    int32_t ref_grp = (methods_range_u32(0u, 1u) == 0u) ? -1 : (int32_t)methods_range_u32(0u, 1u);
#endif
#ifdef SSCM_WCX_TIE
    int tie_c = (int)(SSCM_WCX_TIE);
#else
    int tie_c = (int)methods_range_u32(0u, 1u);
#endif

    double got_z[4] = {0.0}, exp_z[4] = {0.0};
    METHODS_ASSERT(
        sscm_wilcoxon_slab_core(&MOCK_C_API_V1, &vh, N, G, 1, group_id, K, ref_grp, tie_c, 1, got_z) == METHODS_OK,
        "wilcoxon_slab_core"
    );
    ref_dense_wilcoxon(vh.val, N, G, group_id, K, ref_grp, tie_c, exp_z);
    for (int i = 0; i < 4; i++) {
        METHODS_ASSERT(fabs(got_z[i] - exp_z[i]) <= 1e-12, "wilcoxon_slab_core matches dense MWW oracle to <= 1e-12");
    }

#ifdef __CPROVER__
    METHODS_COVER(vh.val[0][0] < 0.0 && vh.val[2][0] > 0.0);
    METHODS_COVER(vh.val[0][0] == vh.val[2][0] && vh.val[0][0] > 0.0);
#else
    METHODS_COVER(ref_grp == -1 && tie_c == 1);
    METHODS_COVER(ref_grp >= 0 && group_id[2] == -1);
#endif
}

/* ---------------------------------------------------------------- 3. `morans_i` sparse & dense slab proof */

void harness_methods_morans_i(void) {
    const int64_t N = 4, G = 4;
    struct sscm_view_handle vh = {0};
    vh.n_rows = N;
    vh.n_cols = G;

    static const double pos_pow2[3] = {0.5, 1.0, 2.0};
    double s0_r = pos_pow2[methods_range_u32(0u, 2u)];
    double s1_r = pos_pow2[methods_range_u32(0u, 2u)];
    uint32_t c11 = methods_range_u32(2u, 7u);

    vh.nz[0][0] = 1u; vh.val[0][0] = 1.0 * s0_r;
    vh.nz[1][1] = 1u; vh.val[1][1] = (double)c11 * s1_r;
    vh.nz[3][1] = 1u; vh.val[3][1] = 1.0;
    /* Col 2: all-zero constant column (`den == 0.0`) */
    vh.nz[2][3] = 1u; vh.val[2][3] = 2.0;

    double W[4][4] = {{0.0}};
    W[0][1] = (double)methods_range_u32(1u, 7u) * 0.25;
    W[1][2] = 0.5;
    W[2][3] = 1.25;
    W[3][0] = -0.25;

    int64_t wip[5] = {0};
    int32_t widx[16] = {0};
    double wdat[16] = {0.0};
    double rc_sum[4] = {0.0};
    double s0 = 0.0;
    int64_t wnnz = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (W[i][j] != 0.0) {
                widx[wnnz] = j;
                wdat[wnnz] = W[i][j];
                wnnz++;
                rc_sum[i] += W[i][j];
                rc_sum[j] += W[i][j];
                s0 += W[i][j];
            }
        }
        wip[i + 1] = wnnz;
    }

    double sp_num[4] = {0.0}, sp_den[4] = {0.0};
    int rc_sp = METHODS_OK;
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 1
    rc_sp = sscm_morans_i_sparse_core(
        &MOCK_C_API_V1, &vh, N, G, 1, 0,
        wip, widx, wdat, wnnz, rc_sum, s0, 0, 0, 1, sp_num, sp_den
    );
    METHODS_ASSERT(rc_sp == METHODS_OK, "morans_i_sparse_core executes sparse analytical path");
#endif

    double dn_num[4] = {0.0}, dn_den[4] = {0.0};
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 2
    double slab[16];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) slab[r * 4 + c] = vh.val[r][c];
    }
    METHODS_ASSERT(
        sscm_csr_morans_slab_core(&MOCK_C_API_V1, N, (int32_t)G, wip, widx, wdat, wnnz, slab, 0, 1, dn_num, dn_den) == METHODS_OK,
        "csr_morans_slab_core"
    );
#endif

    for (int c = 0; c < 4; c++) {
        int is_const = (vh.val[0][c] == vh.val[1][c] && vh.val[1][c] == vh.val[2][c] && vh.val[2][c] == vh.val[3][c]);
        double mu = 0.25 * (vh.val[0][c] + vh.val[1][c] + vh.val[2][c] + vh.val[3][c]);
        double z[4] = {vh.val[0][c] - mu, vh.val[1][c] - mu, vh.val[2][c] - mu, vh.val[3][c] - mu};
        double ref_den = z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3];
        double ref_num = 0.0;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) ref_num += z[i] * W[i][j] * z[j];
        }
        if (is_const) {
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 1
            METHODS_ASSERT(sp_den[c] == 0.0 && sp_num[c] == 0.0, "sparse moran den == 0 iff constant col");
#endif
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 2
            METHODS_ASSERT(dn_den[c] == 0.0 && dn_num[c] == 0.0, "dense moran den == 0 iff constant col");
#endif
        } else {
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 1
            METHODS_ASSERT(sp_den[c] > 0.0, "non-constant col has sparse den > 0");
            assert_f64_0ulp_allow_negzero(sp_den[c], ref_den, "morans_i_sparse den 0-ULP");
            assert_f64_0ulp_allow_negzero(sp_num[c], ref_num, "morans_i_sparse num 0-ULP");
#endif
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 2
            METHODS_ASSERT(dn_den[c] > 0.0, "non-constant col has dense den > 0");
            assert_f64_0ulp_allow_negzero(dn_den[c], ref_den, "csr_morans_slab den 0-ULP");
            assert_f64_0ulp_allow_negzero(dn_num[c], ref_num, "csr_morans_slab num 0-ULP");
#endif
        }
    }

#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 1
    METHODS_COVER(rc_sp == METHODS_OK && sp_den[0] > 0.0 && sp_den[2] == 0.0);
#endif
#if !defined(SSCM_MORAN_PART) || SSCM_MORAN_PART == 2
    METHODS_COVER(dn_den[0] > 0.0 && dn_den[2] == 0.0);
#endif
}

#ifndef __CPROVER__
int main(void) {
    for (uint64_t i = 0; i < 4000ULL; i++) harness_wcx_sort_u32();
    for (uint64_t i = 0; i < 4000ULL; i++) harness_wcx_sort_sz();
    for (uint64_t i = 0; i < 5000ULL; i++) harness_wcx_f64_order_key();
    for (uint64_t i = 0; i < 3000ULL; i++) harness_methods_wilcoxon();
    for (uint64_t i = 0; i < 3000ULL; i++) harness_methods_morans_i();
    int tot = g_cov_max + 1;
    int hit = 0;
    for (int b = 0; b < tot; b++) {
        if ((g_cov_bits >> b) & 1ULL) hit++;
    }
    printf("[CBMC-CONCRETE PASS] covers_hit=%d/%d\n", hit, tot);
    return (hit == tot) ? 0 : 1;
}
#endif
