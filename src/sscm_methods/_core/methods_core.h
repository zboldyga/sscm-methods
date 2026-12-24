/* methods_core.h: Pure ISO C11 headless statistical & spatial kernels for `sscm-methods`.
 *
 * Zero `<Python.h>` dependencies; consumes only `sscm_c_api.h` (`sscm_c_api_v1`).
 * Exposes:
 *   - `wcx_ent`, `wcx_sort_insertion`, `wcx_sort_radix_u32`, `wcx_sort_radix_sz`, `wcx_sort`, `wcx_f64_order_key`
 *   - `sscm_wilcoxon_slab_core`
 *   - `sscm_csr_morans_slab_core`
 *   - `sscm_morans_i_sparse_core`
 */
#ifndef SSCM_METHODS_CORE_H
#define SSCM_METHODS_CORE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "sscm_c_api.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define METHODS_UNUSED
#define METHODS_RESTRICT __restrict
#else
#define METHODS_UNUSED __attribute__((unused))
#define METHODS_RESTRICT restrict
#endif

#define METHODS_OK               0
#define METHODS_EINVAL          -1
#define METHODS_ENOMEM          -2
#define METHODS_ECORRUPT        -3
#define METHODS_EINTR           -4
#define MORAN_FALLBACK_DENSE   -99

#define METHODS_MAXT           256

static inline int collect_slot_err(int rc, const int *slot_err, int n_slots) {
    if (rc != METHODS_OK) return rc;
    for (int s = 0; s < n_slots; s++) {
        if (slot_err[s] != METHODS_OK) return slot_err[s];
    }
    return METHODS_OK;
}

/* ---------------------------------------------------------------- 1. Mann-Whitney-Wilcoxon (`sscm_wilcoxon_slab_core`) */

typedef struct {
    uint64_t key;
    int32_t grp;
    int32_t pad;
} wcx_ent;

METHODS_UNUSED static void wcx_sort_insertion(wcx_ent *a, size_t n) {
    for (size_t i = 1u; i < n; i++) {
        wcx_ent x = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u].key > x.key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = x;
    }
}

#ifndef SSCM_RADIX_BITS
#define SSCM_RADIX_BITS 8u
#endif
#ifndef SSCM_RADIX_PASSES64
#define SSCM_RADIX_PASSES64 ((int)((64u + SSCM_RADIX_BITS - 1u) / SSCM_RADIX_BITS))
#endif

METHODS_UNUSED static void wcx_sort_radix_u32(wcx_ent *a, wcx_ent *tmp, size_t n) {
    if (n <= 1u) return;
    wcx_ent *src = a;
    wcx_ent *dst = tmp;
    const int r_bkts = (int)(1u << SSCM_RADIX_BITS);
    const uint64_t r_mask = (1ULL << SSCM_RADIX_BITS) - 1ULL;
    const int n_passes = SSCM_RADIX_PASSES64;
    uint32_t cnt[1u << SSCM_RADIX_BITS] = {0};
    const uint64_t k0 = src[0].key;
    uint64_t diff = 0ULL;
    for (size_t i = 0u; i < n; i++) {
        uint64_t k = src[i].key;
        diff |= (k ^ k0);
        cnt[k & r_mask]++;
    }
    if (diff == 0ULL) return;
    if ((diff & r_mask) != 0ULL) {
        uint32_t off = 0u;
        for (int b = 0; b < r_bkts; b++) {
            uint32_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[src[i].key & r_mask]++] = src[i];
        wcx_ent *sw = src;
        src = dst;
        dst = sw;
    }
    for (int p = 1; p < n_passes; p++) {
        unsigned sh = SSCM_RADIX_BITS * (unsigned)p;
        if (((diff >> sh) & r_mask) == 0ULL) continue;
        memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0u; i < n; i++) cnt[(src[i].key >> sh) & r_mask]++;
        uint32_t off = 0u;
        for (int b = 0; b < r_bkts; b++) {
            uint32_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[(src[i].key >> sh) & r_mask]++] = src[i];
        wcx_ent *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(wcx_ent) * n);
}

METHODS_UNUSED static void wcx_sort_radix_sz(wcx_ent *a, wcx_ent *tmp, size_t n) {
    if (n <= 1u) return;
    wcx_ent *src = a;
    wcx_ent *dst = tmp;
    const int r_bkts = (int)(1u << SSCM_RADIX_BITS);
    const uint64_t r_mask = (1ULL << SSCM_RADIX_BITS) - 1ULL;
    const int n_passes = SSCM_RADIX_PASSES64;
    uint64_t diff = 0ULL;
    const uint64_t k0 = src[0].key;
    for (size_t i = 1u; i < n; i++) diff |= (src[i].key ^ k0);
    if (diff == 0ULL) return;
    for (int p = 0; p < n_passes; p++) {
        unsigned sh = SSCM_RADIX_BITS * (unsigned)p;
        if (((diff >> sh) & r_mask) == 0ULL) continue;
        size_t cnt[1u << SSCM_RADIX_BITS] = {0};
        for (size_t i = 0u; i < n; i++) cnt[(src[i].key >> sh) & r_mask]++;
        size_t off = 0u;
        for (int b = 0; b < r_bkts; b++) {
            size_t c = cnt[b];
            cnt[b] = off;
            off += c;
        }
        for (size_t i = 0u; i < n; i++) dst[cnt[(src[i].key >> sh) & r_mask]++] = src[i];
        wcx_ent *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != a) memcpy(a, src, sizeof(wcx_ent) * n);
}

METHODS_UNUSED static void wcx_sort(wcx_ent *a, wcx_ent *tmp, size_t n) {
#ifdef __CPROVER__
    __CPROVER_assert(n <= 48u, "cbmc wcx_sort n <= 48 (radix proved == insertion in Suite 2)");
    wcx_sort_insertion(a, n);
    (void)tmp;
    return;
#endif
    if (n <= 48u) {
        wcx_sort_insertion(a, n);
        return;
    }
    uint64_t n64 = (uint64_t)n;
    if (n64 <= 0xFFFFFFFFULL) {
        wcx_sort_radix_u32(a, tmp, n);
    } else {
        wcx_sort_radix_sz(a, tmp, n);
    }
}

#define WCX_F64_NAN_KEY  (~0ULL)
#define WCX_F64_ZERO_KEY (1ULL << 63)

static inline uint64_t wcx_f64_order_key(double y) {
    if (isnan(y)) return WCX_F64_NAN_KEY;
    if (y == 0.0) y = 0.0;
    uint64_t u = 0ULL;
    memcpy(&u, &y, 8u);
    return (u >> 63) ? ~u : (u ^ (1ULL << 63));
}

typedef struct {
    const sscm_c_api_v1 *api;
    int64_t N_out;
    int64_t G_out;
    const int32_t *group_id;
    int32_t K;
    int32_t ref_group;
    int tie_correct;
    int64_t total_ranked_rows;
    const int64_t *grp_n;
    int32_t c_lo;
    int32_t M_win;
    int64_t block_rows;
    int64_t n_blocks;
    size_t row_cap;
    double *row_vals_slots;
    int32_t *row_cols_slots;
    uint32_t *blk_cnt;
    int64_t *col_off;
    int64_t *blk_cur;
    wcx_ent *entries;
    int n_slots;
    char **slot_bufs;
    size_t *slot_caps;
    int *slot_err;
    double *out_z;
} wcx_ctx;

static void wcx_pass0_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)extra_scratch;
    wcx_ctx *ctx = (wcx_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots || !cursor) return;
    const sscm_c_api_v1 *api = ctx->api;
    const int32_t c_lo = ctx->c_lo;
    const int32_t c_hi = c_lo + ctx->M_win;
    const int full_win = (c_lo == 0 && (int64_t)c_hi == ctx->G_out);
    const size_t M = (size_t)ctx->M_win;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N_out) ? (r0 + ctx->block_rows) : ctx->N_out;

    size_t cnt_off = (size_t)blk * M;
#ifdef __CPROVER__
    int32_t cols_stk[16];
    int32_t *cols = cols_stk;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(ctx->row_cap <= 16u, "cbmc wcx row_cap <= 16");
#endif
#else
    int32_t *cols = ctx->row_cols_slots + (size_t)slot * ctx->row_cap;
#endif

    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->group_id[ro];
        if (g < 0 || g >= ctx->K) continue;

        size_t m = api->decode_row_f64(cursor, ro, cols, NULL);
        if (m == (size_t)-1) {
            ctx->slot_err[slot] = METHODS_ECORRUPT;
            api->set_error(cursor, METHODS_ECORRUPT);
            return;
        }
        if (full_win) {
            for (size_t j = 0u; j < m; j++) {
                ctx->blk_cnt[cnt_off + (size_t)cols[j]]++;
            }
        } else {
            for (size_t j = 0u; j < m; j++) {
                int32_t co = cols[j];
                if (co >= c_lo && co < c_hi) ctx->blk_cnt[cnt_off + (size_t)(co - c_lo)]++;
            }
        }
        if (((ro - r0) & 15) == 15 && api->should_stop(cursor)) return;
    }
}

static void wcx_pass1_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)extra_scratch;
    wcx_ctx *ctx = (wcx_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots || !cursor) return;
    const sscm_c_api_v1 *api = ctx->api;
    const int32_t c_lo = ctx->c_lo;
    const int32_t c_hi = c_lo + ctx->M_win;
    const int full_win = (c_lo == 0 && (int64_t)c_hi == ctx->G_out);
    const size_t M = (size_t)ctx->M_win;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N_out) ? (r0 + ctx->block_rows) : ctx->N_out;

    size_t cur_off = (size_t)blk * M;
#ifdef __CPROVER__
    int32_t cols_stk[16];
    double vals_stk[16];
    int32_t *cols = cols_stk;
    double *vals = vals_stk;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(ctx->row_cap <= 16u, "cbmc wcx row_cap <= 16");
#endif
#else
    int32_t *cols = ctx->row_cols_slots + (size_t)slot * ctx->row_cap;
    double *vals = ctx->row_vals_slots + (size_t)slot * ctx->row_cap;
#endif

    for (int64_t ro = r0; ro < r1; ro++) {
        int32_t g = ctx->group_id[ro];
        if (g < 0 || g >= ctx->K) continue;

        size_t m = api->decode_row_f64(cursor, ro, cols, vals);
        if (m == (size_t)-1) {
            ctx->slot_err[slot] = METHODS_ECORRUPT;
            api->set_error(cursor, METHODS_ECORRUPT);
            return;
        }
        if (full_win) {
            for (size_t j = 0u; j < m; j++) {
                int32_t widx = cols[j];
                int64_t pos = ctx->blk_cur[cur_off + (size_t)widx];
                if (pos >= ctx->col_off[widx + 1]) {
                    ctx->slot_err[slot] = METHODS_ECORRUPT;
                    api->set_error(cursor, METHODS_ECORRUPT);
                    return;
                }
                ctx->blk_cur[cur_off + (size_t)widx] = pos + 1;
                ctx->entries[pos].key = wcx_f64_order_key(vals[j]);
                ctx->entries[pos].grp = g;
                ctx->entries[pos].pad = 0;
            }
        } else {
            for (size_t j = 0u; j < m; j++) {
                int32_t co = cols[j];
                if (co >= c_lo && co < c_hi) {
                    int32_t widx = co - c_lo;
                    int64_t pos = ctx->blk_cur[cur_off + (size_t)widx];
                    if (pos >= ctx->col_off[widx + 1]) {
                        ctx->slot_err[slot] = METHODS_ECORRUPT;
                        api->set_error(cursor, METHODS_ECORRUPT);
                        return;
                    }
                    ctx->blk_cur[cur_off + (size_t)widx] = pos + 1;
                    ctx->entries[pos].key = wcx_f64_order_key(vals[j]);
                    ctx->entries[pos].grp = g;
                    ctx->entries[pos].pad = 0;
                }
            }
        }
        if (((ro - r0) & 15) == 15 && api->should_stop(cursor)) return;
    }
}

static void wcx_pass2_item(void *vctx, int64_t item, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)cursor;
    (void)extra_scratch;
    wcx_ctx *ctx = (wcx_ctx *)vctx;
    if (slot >= 0 && slot < ctx->n_slots && ctx->slot_err[slot] != METHODS_OK) return;

    const int32_t w = (int32_t)item;
    const int32_t K = ctx->K;
    const int64_t G_out = ctx->G_out;
    const int64_t col = (int64_t)ctx->c_lo + (int64_t)w;
    const int64_t p0 = ctx->col_off[w];
    const int64_t p1 = ctx->col_off[w + 1];
    size_t nnz = (size_t)(p1 - p0);

    if (nnz == 0u) {
        for (int32_t g = 0; g < K; g++) {
            ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = 0.0;
        }
        return;
    }

    const size_t b_tmp = (nnz > 48u) ? (((nnz * sizeof(wcx_ent)) + 15u) & ~(size_t)15u) : 0u;
    const size_t b_kd = (((size_t)K * sizeof(double)) + 15u) & ~(size_t)15u;
    const size_t b_ki64 = (((size_t)K * sizeof(int64_t)) + 15u) & ~(size_t)15u;
    const size_t b_ki32 = (((size_t)K * sizeof(int32_t)) + 15u) & ~(size_t)15u;
    const size_t col_need = b_tmp + ((ctx->ref_group < 0) ? (b_kd + b_ki64) : (2u * b_kd + b_ki64 + 2u * b_ki32));
#ifdef __CPROVER__
    (void)col_need;
    char *sbuf = NULL;
    const int use_slot = 0;
    wcx_ent loc_arr[16];
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(nnz <= 16u, "cbmc small-store wcx column nnz <= 16");
#endif
    for (size_t u = 0u; u < nnz; u++) loc_arr[u] = ctx->entries[(size_t)p0 + u];
    wcx_ent *arr = loc_arr;
#else
    char *sbuf = (slot >= 0 && slot < ctx->n_slots && ctx->slot_caps[slot] >= col_need) ? ctx->slot_bufs[slot] : NULL;
    const int use_slot = (sbuf != NULL);
    wcx_ent *arr = ctx->entries + p0;
#endif
    if (nnz > 48u) {
        wcx_ent *tmp = use_slot ? (wcx_ent *)sbuf : (wcx_ent *)malloc(sizeof(wcx_ent) * nnz);
        if (!tmp) {
            if (slot >= 0 && slot < ctx->n_slots) ctx->slot_err[slot] = METHODS_ENOMEM;
            return;
        }
        wcx_sort(arr, tmp, nnz);
        if (!use_slot) free(tmp);
    } else {
        wcx_sort(arr, NULL, nnz);
    }

    size_t nnz_all = nnz;
    while (nnz > 0u && arr[nnz - 1u].key == WCX_F64_NAN_KEY) nnz--;
    if (nnz < nnz_all) {
        if (ctx->ref_group < 0) {
            for (int32_t g = 0; g < K; g++) {
                ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = NAN;
            }
            return;
        }
        int ref_has_nan = 0;
        for (size_t u = nnz; u < nnz_all; u++) {
            if (arr[u].grp == ctx->ref_group) {
                ref_has_nan = 1;
                break;
            }
        }
        if (ref_has_nan) {
            for (int32_t g = 0; g < K; g++) {
                ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] =
                    (g == ctx->ref_group || ctx->grp_n[g] == 0) ? 0.0 : NAN;
            }
            return;
        }
    }

    if (ctx->ref_group < 0) {
        const int64_t N = ctx->total_ranked_rows;
#ifdef __CPROVER__
        double rsum_stk[8] = {0.0};
        int64_t gnnz_stk[8] = {0};
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(K <= 8, "cbmc small-store wcx K <= 8");
#endif
        double *rsum = rsum_stk;
        int64_t *gnnz = gnnz_stk;
#else
        double *rsum = NULL;
        int64_t *gnnz = NULL;
        if (use_slot) {
            char *ap = sbuf + b_tmp;
            rsum = (double *)ap;
            ap += b_kd;
            gnnz = (int64_t *)ap;
            memset(rsum, 0, sizeof(double) * (size_t)K);
            memset(gnnz, 0, sizeof(int64_t) * (size_t)K);
        } else {
            rsum = (double *)calloc((size_t)K, sizeof(double));
            gnnz = (int64_t *)calloc((size_t)K, sizeof(int64_t));
            if (!rsum || !gnnz) {
                free(rsum);
                free(gnnz);
                if (slot >= 0 && slot < ctx->n_slots) ctx->slot_err[slot] = METHODS_ENOMEM;
                return;
            }
        }
#endif

        size_t n_neg = 0u;
        while (n_neg < nnz && arr[n_neg].key < WCX_F64_ZERO_KEY) n_neg++;
        int64_t n_zeros = N - (int64_t)nnz;
        double tie_sum = ctx->tie_correct
                             ? ((double)n_zeros * ((double)n_zeros * (double)n_zeros - 1.0))
                             : 0.0;

        size_t i = 0u;
        while (i < n_neg) {
            size_t j = i + 1u;
            while (j < n_neg && arr[j].key == arr[i].key) j++;
            size_t t = j - i;
            double midrank = 0.5 * ((double)(i + 1u) + (double)j);
            if (ctx->tie_correct && t > 1u) {
                double td = (double)t;
                tie_sum += td * (td * td - 1.0);
            }
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g >= 0) {
                    rsum[g] += midrank;
                    gnnz[g]++;
                }
            }
            i = j;
        }

        double pos_offset = (double)n_zeros;
        while (i < nnz) {
            size_t j = i + 1u;
            while (j < nnz && arr[j].key == arr[i].key) j++;
            size_t t = j - i;
            double midrank = pos_offset + 0.5 * ((double)(i + 1u) + (double)j);
            if (ctx->tie_correct && t > 1u) {
                double td = (double)t;
                tie_sum += td * (td * td - 1.0);
            }
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g >= 0) {
                    rsum[g] += midrank;
                    gnnz[g]++;
                }
            }
            i = j;
        }

        double zero_mid = (double)n_neg + 0.5 * ((double)n_zeros + 1.0);
        double tc = 1.0;
        if (ctx->tie_correct && N >= 2) {
            double nd = (double)N;
            tc = 1.0 - tie_sum / (nd * (nd * nd - 1.0));
            if (tc < 0.0) tc = 0.0;
        }

        for (int32_t g = 0; g < K; g++) {
            int64_t n1 = ctx->grp_n[g];
            int64_t n2 = N - n1;
            int64_t z_g = n1 - gnnz[g];
            double W = rsum[g] + (double)z_g * zero_mid;
            double denom_var = tc * (double)n1 * (double)n2 * ((double)N + 1.0) / 12.0;
            double z = 0.0;
            if (n1 > 0 && n2 > 0 && denom_var > 0.0) {
                z = (W - 0.5 * (double)n1 * ((double)N + 1.0)) / sqrt(denom_var);
            }
            ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = z;
        }
#ifndef __CPROVER__
        if (!use_slot) {
            free(rsum);
            free(gnnz);
        }
#endif
    } else {
        const int32_t ref = ctx->ref_group;
        const int64_t n_r = ctx->grp_n[ref];
#ifdef __CPROVER__
        double U_gr_stk[8] = {0.0};
        double T_gr_stk[8] = {0.0};
        int64_t gnnz_stk[8] = {0};
        int32_t run_cnt_stk[8] = {0};
        int32_t run_grps_stk[8] = {0};
#ifndef SSCM_CBMC_COVER_PASS
        __CPROVER_assert(K <= 8, "cbmc small-store wcx K <= 8");
#endif
        double *U_gr = U_gr_stk;
        double *T_gr = T_gr_stk;
        int64_t *gnnz = gnnz_stk;
        int32_t *run_cnt = run_cnt_stk;
        int32_t *run_grps = run_grps_stk;
#else
        double *U_gr = NULL;
        double *T_gr = NULL;
        int64_t *gnnz = NULL;
        int32_t *run_cnt = NULL;
        int32_t *run_grps = NULL;
        if (use_slot) {
            char *ap = sbuf + b_tmp;
            U_gr = (double *)ap;
            ap += b_kd;
            T_gr = (double *)ap;
            ap += b_kd;
            gnnz = (int64_t *)ap;
            ap += b_ki64;
            run_cnt = (int32_t *)ap;
            ap += b_ki32;
            run_grps = (int32_t *)ap;
            memset(U_gr, 0, sizeof(double) * (size_t)K);
            memset(T_gr, 0, sizeof(double) * (size_t)K);
            memset(gnnz, 0, sizeof(int64_t) * (size_t)K);
            memset(run_cnt, 0, sizeof(int32_t) * (size_t)K);
        } else {
            U_gr = (double *)calloc((size_t)K, sizeof(double));
            T_gr = (double *)calloc((size_t)K, sizeof(double));
            gnnz = (int64_t *)calloc((size_t)K, sizeof(int64_t));
            run_cnt = (int32_t *)calloc((size_t)K, sizeof(int32_t));
            run_grps = (int32_t *)malloc(sizeof(int32_t) * (size_t)K);
            if (!U_gr || !T_gr || !gnnz || !run_cnt || !run_grps) {
                free(U_gr);
                free(T_gr);
                free(gnnz);
                free(run_cnt);
                free(run_grps);
                if (slot >= 0 && slot < ctx->n_slots) ctx->slot_err[slot] = METHODS_ENOMEM;
                return;
            }
        }
#endif

        size_t n_neg = 0u;
        int64_t r_neg_tot = 0;
        int64_t r_pos_tot = 0;
        for (size_t u = 0u; u < nnz; u++) {
            if (arr[u].key < WCX_F64_ZERO_KEY) {
                n_neg++;
                if (arr[u].grp == ref) r_neg_tot++;
            } else if (arr[u].grp == ref) {
                r_pos_tot++;
            }
        }
        const int64_t z_r = n_r - r_neg_tot - r_pos_tot;

        double T_r_only = 0.0;
        int64_t r_seen_neg = 0;
        size_t i = 0u;
        while (i < n_neg) {
            size_t j = i + 1u;
            while (j < n_neg && arr[j].key == arr[i].key) j++;
            int32_t n_touch = 0;
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g < 0) continue;
                if (run_cnt[g] == 0) run_grps[n_touch++] = g;
                run_cnt[g]++;
                gnnz[g]++;
            }
            double c_r = (double)run_cnt[ref];
            if (c_r > 1.0) T_r_only += c_r * (c_r * c_r - 1.0);
            double r_base = (double)r_seen_neg + 0.5 * c_r;
            for (int32_t t = 0; t < n_touch; t++) {
                int32_t g = run_grps[t];
                double cg = (double)run_cnt[g];
                run_cnt[g] = 0;
                if (g == ref) continue;
                U_gr[g] += cg * r_base;
                if (ctx->tie_correct) T_gr[g] += cg * (cg * cg - 1.0) + 3.0 * cg * c_r * (cg + c_r);
            }
            r_seen_neg += (int64_t)c_r;
            i = j;
        }

        int64_t r_seen_pos = 0;
        while (i < nnz) {
            size_t j = i + 1u;
            while (j < nnz && arr[j].key == arr[i].key) j++;
            int32_t n_touch = 0;
            for (size_t u = i; u < j; u++) {
                int32_t g = arr[u].grp;
                if (g < 0) continue;
                if (run_cnt[g] == 0) run_grps[n_touch++] = g;
                run_cnt[g]++;
                gnnz[g]++;
            }
            double c_r = (double)run_cnt[ref];
            if (c_r > 1.0) T_r_only += c_r * (c_r * c_r - 1.0);
            double r_base = (double)(r_neg_tot + z_r + r_seen_pos) + 0.5 * c_r;
            for (int32_t t = 0; t < n_touch; t++) {
                int32_t g = run_grps[t];
                double cg = (double)run_cnt[g];
                run_cnt[g] = 0;
                if (g == ref) continue;
                U_gr[g] += cg * r_base;
                if (ctx->tie_correct) T_gr[g] += cg * (cg * cg - 1.0) + 3.0 * cg * c_r * (cg + c_r);
            }
            r_seen_pos += (int64_t)c_r;
            i = j;
        }

        double zero_r_base = (double)r_neg_tot + 0.5 * (double)z_r;
        for (int32_t g = 0; g < K; g++) {
            if (g == ref) {
                ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = 0.0;
                continue;
            }
            int64_t n_g = ctx->grp_n[g];
            int64_t z_g = n_g - gnnz[g];
            int64_t N_pair = n_g + n_r;
            double U_val = U_gr[g] + (double)z_g * zero_r_base;
            double tc = 1.0;
            if (ctx->tie_correct && N_pair >= 2) {
                double t0 = (double)(z_g + z_r);
                double T_tot = T_r_only + T_gr[g] + t0 * (t0 * t0 - 1.0);
                double npd = (double)N_pair;
                tc = 1.0 - T_tot / (npd * (npd * npd - 1.0));
                if (tc < 0.0) tc = 0.0;
            }
            double denom_var = tc * (double)n_g * (double)n_r * ((double)N_pair + 1.0) / 12.0;
            double z = 0.0;
            if (n_g > 0 && n_r > 0 && denom_var > 0.0) {
                z = (U_val - 0.5 * (double)n_g * (double)n_r) / sqrt(denom_var);
            }
            ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = z;
        }
        if (nnz < nnz_all) {
            for (size_t u = nnz; u < nnz_all; u++) {
                int32_t g = arr[u].grp;
                if (g >= 0 && g < K && g != ref && n_r > 0) {
                    ctx->out_z[(size_t)g * (size_t)G_out + (size_t)col] = NAN;
                }
            }
        }

#ifndef __CPROVER__
        if (!use_slot) {
            free(U_gr);
            free(T_gr);
            free(gnnz);
            free(run_cnt);
            free(run_grps);
        }
#endif
    }
}

METHODS_UNUSED static int sscm_wilcoxon_slab_core(
    const sscm_c_api_v1 *api,
    const sscm_view_handle *handle,
    int64_t N_out,
    int64_t G_out,
    int max_slots,
    const int32_t *group_id,
    int32_t K,
    int32_t ref_group,
    int tie_correct,
    int nthreads,
    double *out_z
) {
    if (!api || K <= 0 || ref_group < -1 || ref_group >= K) return METHODS_EINVAL;
    if (G_out > 0) memset(out_z, 0, sizeof(double) * (size_t)K * (size_t)G_out);
    if (N_out == 0 || G_out == 0) return METHODS_OK;

#ifdef __CPROVER__
    int64_t grp_n_stk[8] = {0};
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(K <= 8, "cbmc small-store wcx K <= 8");
#endif
    int64_t *grp_n = grp_n_stk;
#else
    int64_t *grp_n = (int64_t *)calloc((size_t)K, sizeof(int64_t));
    if (!grp_n) return METHODS_ENOMEM;
#endif
    int64_t N_valid = 0;
    for (int64_t ro = 0; ro < N_out; ro++) {
        int32_t g = group_id[ro];
        if (g < -1 || g >= K) {
#ifndef __CPROVER__
            free(grp_n);
#endif
            return METHODS_EINVAL;
        }
        if (g >= 0) {
            grp_n[g]++;
            N_valid++;
        }
    }
    if (N_valid == 0) {
#ifndef __CPROVER__
        free(grp_n);
#endif
        return METHODS_OK;
    }

    int max_t = (max_slots > 2) ? (max_slots - 2) : METHODS_MAXT;
    int nt = nthreads < 1 ? 1 : (nthreads > max_t ? max_t : nthreads);
    const int n_slots = nt + 2;

    int64_t block_rows = 2048;
    if (N_out / block_rows < (int64_t)nt * 2) {
        block_rows = N_out / ((int64_t)nt * 4);
        if (block_rows < 64) block_rows = 64;
    }
    int64_t n_blocks = (N_out + block_rows - 1) / block_rows;

    int32_t M_max = 8192;
    size_t max_by_mem = ((size_t)32 << 20) / ((size_t)n_blocks * sizeof(int64_t));
    if (max_by_mem < 64u) max_by_mem = 64u;
    if ((int64_t)max_by_mem < (int64_t)M_max) M_max = (int32_t)max_by_mem;
    if ((int64_t)M_max > G_out) M_max = (int32_t)G_out;
    if (M_max < 1) M_max = 1;

    size_t row_cap = api->row_buf_cap(handle);
    if (row_cap < 1u) row_cap = 1u;

#ifdef __CPROVER__
    uint32_t blk_cnt_stk[16] = {0};
    int64_t blk_cur_stk[16] = {0};
    int64_t col_off_stk[17] = {0};
    int slot_err_stk[16] = {0};
    wcx_ent entries_stk[16] = {{0}};
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((size_t)n_blocks * (size_t)M_max <= 16u, "cbmc wcx n_blocks * M_max <= 16");
    __CPROVER_assert((size_t)M_max <= 16u, "cbmc wcx M_max <= 16");
    __CPROVER_assert((size_t)n_slots <= 16u, "cbmc wcx n_slots <= 16");
#endif
    uint32_t *blk_cnt = blk_cnt_stk;
    int64_t *blk_cur = blk_cur_stk;
    int64_t *col_off = col_off_stk;
    double *row_vals_slots = NULL;
    int32_t *row_cols_slots = NULL;
    char **slot_bufs = NULL;
    size_t *slot_caps = NULL;
    int *slot_err = slot_err_stk;
    wcx_ent *entries = entries_stk;
    size_t ent_cap = 16u;
#else
    uint32_t *blk_cnt = (uint32_t *)malloc((size_t)n_blocks * (size_t)M_max * sizeof(uint32_t));
    int64_t *blk_cur = (int64_t *)malloc((size_t)n_blocks * (size_t)M_max * sizeof(int64_t));
    int64_t *col_off = (int64_t *)malloc(((size_t)M_max + 1u) * sizeof(int64_t));
    double *row_vals_slots = (double *)malloc((size_t)n_slots * row_cap * sizeof(double));
    int32_t *row_cols_slots = (int32_t *)malloc((size_t)n_slots * row_cap * sizeof(int32_t));
    char **slot_bufs = (char **)calloc((size_t)n_slots, sizeof(char *));
    size_t *slot_caps = (size_t *)calloc((size_t)n_slots, sizeof(size_t));
    int *slot_err = (int *)calloc((size_t)n_slots, sizeof(int));

    if (!blk_cnt || !blk_cur || !col_off || !row_vals_slots || !row_cols_slots ||
        !slot_bufs || !slot_caps || !slot_err) {
        free(grp_n);
        free(blk_cnt);
        free(blk_cur);
        free(col_off);
        free(row_vals_slots);
        free(row_cols_slots);
        free(slot_bufs);
        free(slot_caps);
        free(slot_err);
        return METHODS_ENOMEM;
    }

    wcx_ent *entries = NULL;
    size_t ent_cap = 0u;
#endif
    int rc = METHODS_OK;

    int64_t c0 = 0;
    while (c0 < G_out) {
        int32_t M_win = (int32_t)((G_out - c0 < M_max) ? (G_out - c0) : M_max);
        memset(blk_cnt, 0, (size_t)n_blocks * (size_t)M_win * sizeof(uint32_t));
        memset(slot_err, 0, (size_t)n_slots * sizeof(int));

        wcx_ctx ctx = {0};
        ctx.api = api;
        ctx.N_out = N_out;
        ctx.G_out = G_out;
        ctx.group_id = group_id;
        ctx.K = K;
        ctx.ref_group = ref_group;
        ctx.tie_correct = tie_correct;
        ctx.total_ranked_rows = N_valid;
        ctx.grp_n = grp_n;
        ctx.c_lo = (int32_t)c0;
        ctx.M_win = M_win;
        ctx.block_rows = block_rows;
        ctx.n_blocks = n_blocks;
        ctx.row_cap = row_cap;
        ctx.row_vals_slots = row_vals_slots;
        ctx.row_cols_slots = row_cols_slots;
        ctx.blk_cnt = blk_cnt;
        ctx.col_off = col_off;
        ctx.blk_cur = blk_cur;
        ctx.entries = NULL;
        ctx.n_slots = n_slots;
        ctx.slot_bufs = slot_bufs;
        ctx.slot_caps = slot_caps;
        ctx.slot_err = slot_err;
        ctx.out_z = out_z;

        rc = api->parallel_for(handle, n_blocks, nt, 0u, wcx_pass0_item, &ctx);
        rc = collect_slot_err(rc, slot_err, n_slots);
        if (rc != METHODS_OK) break;

        col_off[0] = 0;
        size_t max_col_nnz = 0u;
        for (int32_t w = 0; w < M_win; w++) {
            int64_t s = col_off[w];
            for (int64_t b = 0; b < n_blocks; b++) {
                blk_cur[(size_t)b * (size_t)M_win + (size_t)w] = s;
                s += (int64_t)blk_cnt[(size_t)b * (size_t)M_win + (size_t)w];
            }
            col_off[w + 1] = s;
            size_t cnnz = (size_t)(s - col_off[w]);
            if (cnnz > max_col_nnz) max_col_nnz = cnnz;
        }
        size_t tot_nnz = (size_t)col_off[M_win];
        if (tot_nnz == 0u) {
            c0 += M_win;
            continue;
        }
        if (tot_nnz > ent_cap) {
#ifdef __CPROVER__
#ifndef SSCM_CBMC_COVER_PASS
            __CPROVER_assert(tot_nnz <= 16u, "cbmc small-store wcx tot_nnz <= 16");
#endif
            rc = METHODS_ENOMEM;
            break;
#else
            size_t nc = tot_nnz + (tot_nnz >> 2) + 1024u;
            wcx_ent *nb = (wcx_ent *)realloc(entries, sizeof(wcx_ent) * nc);
            if (!nb) {
                rc = METHODS_ENOMEM;
                break;
            }
            entries = nb;
            ent_cap = nc;
#endif
        }
        ctx.entries = entries;
        rc = api->parallel_for(handle, n_blocks, nt, 0u, wcx_pass1_item, &ctx);
        rc = collect_slot_err(rc, slot_err, n_slots);
        if (rc != METHODS_OK) break;

        int nt_p2 = ((int64_t)nt < (int64_t)M_win) ? nt : (int)M_win;
        if (nt_p2 < 1) nt_p2 = 1;
        const size_t b_tmp_max = (max_col_nnz > 48u) ? (((max_col_nnz * sizeof(wcx_ent)) + 15u) & ~(size_t)15u) : 0u;
        const size_t b_kd = (((size_t)K * sizeof(double)) + 15u) & ~(size_t)15u;
        const size_t b_ki64 = (((size_t)K * sizeof(int64_t)) + 15u) & ~(size_t)15u;
        const size_t b_ki32 = (((size_t)K * sizeof(int32_t)) + 15u) & ~(size_t)15u;
        const size_t col_aux = (ref_group < 0) ? (b_kd + b_ki64) : (2u * b_kd + b_ki64 + 2u * b_ki32);
        const size_t need_extra = b_tmp_max + col_aux;
        size_t max_per_slot = ((size_t)256 << 20) / (size_t)nt_p2;
        if (max_per_slot > ((size_t)32 << 20)) max_per_slot = ((size_t)32 << 20);
        size_t target_cap = (need_extra <= max_per_slot) ? need_extra : max_per_slot;
#ifndef __CPROVER__
        if (target_cap > 0u) {
            int p2_slots = nt_p2 + 2;
            if (p2_slots > n_slots) p2_slots = n_slots;
            for (int s = 0; s < p2_slots; s++) {
                if (slot_caps[s] < target_cap) {
                    size_t nc = target_cap + (target_cap >> 3) + 64u;
                    if (nc > max_per_slot) nc = max_per_slot;
                    char *nb = (char *)realloc(slot_bufs[s], nc);
                    if (nb) {
                        slot_bufs[s] = nb;
                        slot_caps[s] = nc;
                    }
                }
            }
        }
#else
        (void)target_cap;
#endif

        rc = api->parallel_for(NULL, M_win, nt_p2, 0u, wcx_pass2_item, &ctx);
        rc = collect_slot_err(rc, slot_err, n_slots);
        if (rc != METHODS_OK) break;
        c0 += M_win;
    }

#ifndef __CPROVER__
    for (int s = 0; s < n_slots; s++) free(slot_bufs[s]);
    free(slot_bufs);
    free(slot_caps);
    free(slot_err);
    free(entries);
    free(row_vals_slots);
    free(row_cols_slots);
    free(grp_n);
    free(blk_cnt);
    free(blk_cur);
    free(col_off);
#endif
    return rc;
}

/* ---------------------------------------------------------------- 2. Dense-Slab Spatial Moran's I (`sscm_csr_morans_slab_core`) */

typedef struct {
    const sscm_c_api_v1 *api;
    int64_t N;
    int32_t B;
    void *slab;
    int is_f32;
    int64_t block_rows;
    int n_slots;
    double *slot_sum;
    double *slot_min;
    double *slot_max;
    const double *mu;
    const uint8_t *is_const;
    double *slot_den;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    double *slot_num;
    double *slot_lag;
} moran_dense_ctx;

static void moran_sum_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)cursor;
    (void)extra_scratch;
    moran_dense_ctx *ctx = (moran_dense_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots) return;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    double *METHODS_RESTRICT lsum = ctx->slot_sum + (size_t)slot * (size_t)B;
    double *METHODS_RESTRICT lmin = ctx->slot_min + (size_t)slot * (size_t)B;
    double *METHODS_RESTRICT lmax = ctx->slot_max + (size_t)slot * (size_t)B;

    if (ctx->is_f32) {
        const float *S = (const float *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            const float *METHODS_RESTRICT xi = S + (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                double v = (double)xi[c];
                lsum[c] += v;
                if (v < lmin[c]) lmin[c] = v;
                if (v > lmax[c]) lmax[c] = v;
            }
        }
    } else {
        const double *S = (const double *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            const double *METHODS_RESTRICT xi = S + (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                double v = xi[c];
                lsum[c] += v;
                if (v < lmin[c]) lmin[c] = v;
                if (v > lmax[c]) lmax[c] = v;
            }
        }
    }
}

static void moran_center_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)cursor;
    (void)extra_scratch;
    moran_dense_ctx *ctx = (moran_dense_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots) return;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    const double *METHODS_RESTRICT mu = ctx->mu;
    const uint8_t *METHODS_RESTRICT ic = ctx->is_const;
    double *METHODS_RESTRICT lden = ctx->slot_den + (size_t)slot * (size_t)B;

    if (ctx->is_f32) {
        float *S = (float *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            size_t r_off = (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                if (ic[c]) {
                    S[r_off + (size_t)c] = 0.0f;
                } else {
                    double z = (double)S[r_off + (size_t)c] - mu[c];
                    lden[c] += z * z;
                    S[r_off + (size_t)c] = (float)z;
                }
            }
        }
    } else {
        double *S = (double *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            size_t r_off = (size_t)i * (size_t)B;
            for (int32_t c = 0; c < B; c++) {
                if (ic[c]) {
                    S[r_off + (size_t)c] = 0.0;
                } else {
                    double z = S[r_off + (size_t)c] - mu[c];
                    lden[c] += z * z;
                    S[r_off + (size_t)c] = z;
                }
            }
        }
    }
}

static void moran_lag_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)extra_scratch;
    moran_dense_ctx *ctx = (moran_dense_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots) return;
    const sscm_c_api_v1 *api = ctx->api;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    double *METHODS_RESTRICT lnum = ctx->slot_num + (size_t)slot * (size_t)B;
    double *METHODS_RESTRICT lag = ctx->slot_lag + (size_t)slot * (size_t)B;

    if (ctx->is_f32) {
        const float *S = (const float *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            int64_t p0 = ctx->w_indptr[i];
            int64_t p1 = ctx->w_indptr[i + 1];
            if (p0 >= p1) continue;
            size_t ri_off = (size_t)i * (size_t)B;
            int64_t p = p0;
            {
                double w0 = ctx->w_data[p];
                size_t r0_off = (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] = w0 * (double)S[r0_off + (size_t)c];
                p++;
            }
            for (; p < p1; p++) {
                double wij = ctx->w_data[p];
                size_t rj_off = (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] += wij * (double)S[rj_off + (size_t)c];
            }
            for (int32_t c = 0; c < B; c++) {
                lnum[c] += (double)S[ri_off + (size_t)c] * lag[c];
            }
            if ((i & 255) == 0 && cursor && api->should_stop(cursor)) return;
        }
    } else {
        const double *S = (const double *)ctx->slab;
        for (int64_t i = r0; i < r1; i++) {
            int64_t p0 = ctx->w_indptr[i];
            int64_t p1 = ctx->w_indptr[i + 1];
            if (p0 >= p1) continue;
            size_t ri_off = (size_t)i * (size_t)B;
            int64_t p = p0;
            {
                double w0 = ctx->w_data[p];
                size_t r0_off = (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] = w0 * S[r0_off + (size_t)c];
                p++;
            }
            for (; p < p1; p++) {
                double wij = ctx->w_data[p];
                size_t rj_off = (size_t)ctx->w_indices[p] * (size_t)B;
                for (int32_t c = 0; c < B; c++) lag[c] += wij * S[rj_off + (size_t)c];
            }
            for (int32_t c = 0; c < B; c++) {
                lnum[c] += S[ri_off + (size_t)c] * lag[c];
            }
            if ((i & 255) == 0 && cursor && api->should_stop(cursor)) return;
        }
    }
}

METHODS_UNUSED static int sscm_csr_morans_slab_core(
    const sscm_c_api_v1 *api,
    int64_t N,
    int32_t B_cols,
    const int64_t *w_indptr,
    const int32_t *w_indices,
    const double *w_data,
    int64_t w_nnz,
    void *slab_buf,
    int is_f32,
    int nthreads,
    double *out_num,
    double *out_den
) {
    if (!api) return METHODS_EINVAL;
    if (N <= 0 || B_cols <= 0) return METHODS_OK;
    if (w_indptr[0] < 0 || w_indptr[N] > w_nnz) return METHODS_EINVAL;
    for (int64_t i = 0; i < N; i++) {
        if (w_indptr[i] > w_indptr[i + 1]) return METHODS_EINVAL;
    }
    int64_t used_nnz = w_indptr[N];
    for (int64_t p = 0; p < used_nnz; p++) {
        if (w_indices[p] < 0 || w_indices[p] >= N) return METHODS_EINVAL;
    }

    int nt = nthreads < 1 ? 1 : (nthreads > METHODS_MAXT ? METHODS_MAXT : nthreads);
    int n_slots = nt + 2;
    int64_t block_rows = 512;
    if (N / block_rows < (int64_t)nt * 2) {
        block_rows = ((N / ((int64_t)nt * 4)) + 31) & ~(int64_t)31;
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (N + block_rows - 1) / block_rows;
    size_t sb_len = (size_t)n_slots * (size_t)B_cols;

#ifdef __CPROVER__
    double *buf = NULL;
    double *slot_sum = (double *)calloc(sb_len, sizeof(double));
    double *slot_min = (double *)malloc(sb_len * sizeof(double));
    double *slot_max = (double *)malloc(sb_len * sizeof(double));
    double *slot_den = (double *)calloc(sb_len, sizeof(double));
    double *slot_num = (double *)calloc(sb_len, sizeof(double));
    double *slot_lag = (double *)calloc(sb_len, sizeof(double));
    double *mu = (double *)calloc((size_t)B_cols, sizeof(double));
    uint8_t *is_const = (uint8_t *)calloc((size_t)B_cols, 1u);
#else
    double *buf = (double *)calloc(sb_len * 6u + (size_t)B_cols, sizeof(double));
    uint8_t *is_const = (uint8_t *)calloc((size_t)B_cols, 1u);
    if (!buf || !is_const) {
        free(buf);
        free(is_const);
        return METHODS_ENOMEM;
    }
    double *slot_sum = buf;
    double *slot_min = slot_sum + sb_len;
    double *slot_max = slot_min + sb_len;
    double *slot_den = slot_max + sb_len;
    double *slot_num = slot_den + sb_len;
    double *slot_lag = slot_num + sb_len;
    double *mu = slot_lag + sb_len;
#endif
    for (size_t i = 0u; i < sb_len; i++) {
        slot_min[i] = INFINITY;
        slot_max[i] = -INFINITY;
    }

    moran_dense_ctx ctx = {0};
    ctx.api = api;
    ctx.N = N;
    ctx.B = B_cols;
    ctx.slab = slab_buf;
    ctx.is_f32 = is_f32;
    ctx.block_rows = block_rows;
    ctx.n_slots = n_slots;
    ctx.slot_sum = slot_sum;
    ctx.slot_min = slot_min;
    ctx.slot_max = slot_max;
    ctx.mu = mu;
    ctx.is_const = is_const;
    ctx.slot_den = slot_den;
    ctx.w_indptr = w_indptr;
    ctx.w_indices = w_indices;
    ctx.w_data = w_data;
    ctx.slot_num = slot_num;
    ctx.slot_lag = slot_lag;

    int rc = api->parallel_for(NULL, n_blocks, nt, 0u, moran_sum_item, &ctx);
    if (rc == METHODS_OK) {
        for (int32_t c = 0; c < B_cols; c++) {
            double s = 0.0;
            double mn = INFINITY;
            double mx = -INFINITY;
            for (int k = 0; k < n_slots; k++) {
                size_t idx = (size_t)k * (size_t)B_cols + (size_t)c;
                s += slot_sum[idx];
                if (slot_min[idx] < mn) mn = slot_min[idx];
                if (slot_max[idx] > mx) mx = slot_max[idx];
            }
            mu[c] = s / (double)N;
            if (!(mx > mn) || (is_f32 && (float)(mx - mn) == 0.0f)) is_const[c] = 1u;
        }
        rc = api->parallel_for(NULL, n_blocks, nt, 0u, moran_center_item, &ctx);
    }
    if (rc == METHODS_OK && used_nnz > 0) {
        rc = api->parallel_for(NULL, n_blocks, nt, 0u, moran_lag_item, &ctx);
    }
    if (rc == METHODS_OK) {
        memset(out_num, 0, sizeof(double) * (size_t)B_cols);
        memset(out_den, 0, sizeof(double) * (size_t)B_cols);
        for (int k = 0; k < n_slots; k++) {
            size_t kb = (size_t)k * (size_t)B_cols;
            for (int32_t c = 0; c < B_cols; c++) {
                out_den[c] += slot_den[kb + (size_t)c];
                out_num[c] += slot_num[kb + (size_t)c];
            }
        }
        for (int32_t c = 0; c < B_cols; c++) {
            if (is_const[c]) {
                out_den[c] = 0.0;
                out_num[c] = 0.0;
            }
        }
    }

    free(is_const);
#ifdef __CPROVER__
    free(slot_sum); free(slot_min); free(slot_max);
    free(slot_den); free(slot_num); free(slot_lag); free(mu);
    (void)buf;
#else
    free(buf);
#endif
    return rc;
}

/* ---------------------------------------------------------------- 3. Tiled Sparse Moran's I (`sscm_morans_i_sparse_core`) */

typedef struct {
    uint16_t *col;
    double *val;
    size_t len;
    size_t cap;
} moran_sp_blk;

static inline int moran_sp_push(moran_sp_blk *b, uint16_t c, double v) {
#ifdef __CPROVER__
    if (b->cap == 0u) {
        b->col = (uint16_t *)malloc(16u * sizeof(uint16_t));
        b->val = (double *)malloc(16u * sizeof(double));
        b->cap = 16u;
    }
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(b->len < b->cap, "cbmc small-store moran_sp_push len < 16");
#endif
#else
    if (b->len == b->cap) {
        size_t ncap = b->cap ? (b->cap * 2u) : 256u;
        uint16_t *nc = (uint16_t *)realloc(b->col, ncap * sizeof(uint16_t));
        if (!nc) return METHODS_ENOMEM;
        b->col = nc;
        double *nv = (double *)realloc(b->val, ncap * sizeof(double));
        if (!nv) return METHODS_ENOMEM;
        b->val = nv;
        b->cap = ncap;
    }
#endif
    b->col[b->len] = c;
    b->val[b->len] = v;
    b->len++;
    return METHODS_OK;
}

typedef struct {
    const sscm_c_api_v1 *api;
    int64_t N;
    int32_t B;
    int is_f32;
    int64_t block_rows;
    int n_slots;
    size_t row_cap;
    double *row_vals_slots;
    int32_t *row_cols_slots;
    const double *rc_sum;
    int64_t *row_cnt;
    moran_sp_blk *blks;
    int64_t *slot_nnz;
    double *slot_sum;
    double *slot_sumsq;
    double *slot_cross;
    double *slot_min_nz;
    double *slot_max_nz;
    const int64_t *ip;
    uint16_t *flat_col;
    double *flat_val;
    const int64_t *w_indptr;
    const int32_t *w_indices;
    const double *w_data;
    double *slot_xwx;
    double *slot_row_x;
    uint32_t *slot_mark;
    int *slot_err;
} moran_sp_ctx;

static void moran_sp_extract_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)extra_scratch;
    moran_sp_ctx *ctx = (moran_sp_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots || !cursor || ctx->slot_err[slot] != METHODS_OK) return;
    const sscm_c_api_v1 *api = ctx->api;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    moran_sp_blk *bb = &ctx->blks[blk];

    size_t sb = (size_t)slot * (size_t)B;
    int64_t *METHODS_RESTRICT lnnz = ctx->slot_nnz + sb;
    double *METHODS_RESTRICT lsum = ctx->slot_sum + sb;
    double *METHODS_RESTRICT lssq = ctx->slot_sumsq + sb;
    double *METHODS_RESTRICT lcrs = ctx->slot_cross + sb;
    double *METHODS_RESTRICT lmin = ctx->slot_min_nz + sb;
    double *METHODS_RESTRICT lmax = ctx->slot_max_nz + sb;
    int32_t *cols = ctx->row_cols_slots + (size_t)slot * ctx->row_cap;
    double *vals = ctx->row_vals_slots + (size_t)slot * ctx->row_cap;

    for (int64_t ro = r0; ro < r1; ro++) {
        size_t m = api->decode_row_f64(cursor, ro, cols, vals);
        if (m == (size_t)-1) {
            ctx->slot_err[slot] = METHODS_ECORRUPT;
            api->set_error(cursor, METHODS_ECORRUPT);
            return;
        }
        if (m == 0u) {
            ctx->row_cnt[ro + 1] = 0;
            if (((ro - r0) & 15) == 15 && api->should_stop(cursor)) return;
            continue;
        }
        double rcw = ctx->rc_sum[ro];
        size_t before = bb->len;

        if (ctx->is_f32) {
            for (size_t j = 0u; j < m; j++) {
                int32_t co = cols[j];
                double vd = (double)(float)vals[j];
                if (vd == 0.0) continue;
                if (moran_sp_push(bb, (uint16_t)co, vd) != METHODS_OK) {
                    ctx->slot_err[slot] = METHODS_ENOMEM;
                    api->set_error(cursor, METHODS_ENOMEM);
                    return;
                }
                lnnz[co]++;
                lsum[co] += vd;
                lssq[co] += vd * vd;
                lcrs[co] += rcw * vd;
                if (vd < lmin[co]) lmin[co] = vd;
                if (vd > lmax[co]) lmax[co] = vd;
            }
        } else {
            for (size_t j = 0u; j < m; j++) {
                int32_t co = cols[j];
                double vd = vals[j];
                if (vd == 0.0) continue;
                if (moran_sp_push(bb, (uint16_t)co, vd) != METHODS_OK) {
                    ctx->slot_err[slot] = METHODS_ENOMEM;
                    api->set_error(cursor, METHODS_ENOMEM);
                    return;
                }
                lnnz[co]++;
                lsum[co] += vd;
                lssq[co] += vd * vd;
                lcrs[co] += rcw * vd;
                if (vd < lmin[co]) lmin[co] = vd;
                if (vd > lmax[co]) lmax[co] = vd;
            }
        }
        ctx->row_cnt[ro + 1] = (int64_t)(bb->len - before);
        if (((ro - r0) & 15) == 15 && api->should_stop(cursor)) return;
    }
}

static void moran_sp_copy_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)slot;
    (void)cursor;
    (void)extra_scratch;
    moran_sp_ctx *ctx = (moran_sp_ctx *)vctx;
    moran_sp_blk *bb = &ctx->blks[blk];
    if (bb->len == 0u) return;
    int64_t r0 = blk * ctx->block_rows;
    size_t dst = (size_t)ctx->ip[r0];
    for (size_t k = 0u; k < bb->len; k++) {
        ctx->flat_col[dst + k] = bb->col[k];
        ctx->flat_val[dst + k] = bb->val[k];
    }
}

static void moran_sp_lag_item(void *vctx, int64_t blk, int slot, sscm_row_cursor *cursor, void *extra_scratch) {
    (void)extra_scratch;
    moran_sp_ctx *ctx = (moran_sp_ctx *)vctx;
    if (slot < 0 || slot >= ctx->n_slots) return;
    const sscm_c_api_v1 *api = ctx->api;
    const int32_t B = ctx->B;
    const int64_t r0 = blk * ctx->block_rows;
    const int64_t r1 = (r0 + ctx->block_rows < ctx->N) ? (r0 + ctx->block_rows) : ctx->N;
    size_t sb = (size_t)slot * (size_t)B;
    double *METHODS_RESTRICT lxwx = ctx->slot_xwx + sb;
    double *METHODS_RESTRICT row_x = ctx->slot_row_x + sb;
    uint32_t *METHODS_RESTRICT mark = ctx->slot_mark + sb;
    memset(mark, 0, (size_t)B * sizeof(uint32_t));
    uint32_t tag = 1u;

    const int64_t *METHODS_RESTRICT ip = ctx->ip;
    const uint16_t *METHODS_RESTRICT fcol = ctx->flat_col;
    const double *METHODS_RESTRICT fval = ctx->flat_val;

    for (int64_t i = r0; i < r1; i++) {
        int64_t a0 = ip[i];
        int64_t a1 = ip[i + 1];
        if (a0 == a1) continue;
        int64_t wp0 = ctx->w_indptr[i];
        int64_t wp1 = ctx->w_indptr[i + 1];
        if (wp0 == wp1) continue;
        if (++tag == 0u) {
            memset(mark, 0, (size_t)B * sizeof(uint32_t));
            tag = 1u;
        }
        for (int64_t a = a0; a < a1; a++) {
            uint16_t c = fcol[a];
            mark[c] = tag;
            row_x[c] = fval[a];
        }
        for (int64_t wp = wp0; wp < wp1; wp++) {
            int32_t j = ctx->w_indices[wp];
            int64_t b0 = ip[j];
            int64_t b1 = ip[j + 1];
            if (b0 == b1) continue;
            double wij = ctx->w_data[wp];
            for (int64_t b = b0; b < b1; b++) {
                uint16_t c = fcol[b];
                if (mark[c] == tag) {
                    lxwx[c] += wij * row_x[c] * fval[b];
                }
            }
        }
        if ((i & 255) == 0 && cursor && api->should_stop(cursor)) return;
    }
}

METHODS_UNUSED static int sscm_morans_i_sparse_core(
    const sscm_c_api_v1 *api,
    const sscm_view_handle *handle,
    int64_t N,
    int64_t G_out,
    int max_slots,
    int has_dup_cols,
    const int64_t *w_indptr,
    const int32_t *w_indices,
    const double *w_data,
    int64_t w_nnz,
    const double *rc_sum,
    double s0,
    int is_f32,
    int w_checked,
    int nthreads,
    double *out_num,
    double *out_den
) {
    if (!api) return METHODS_EINVAL;
    if (N <= 0 || G_out <= 0) return METHODS_OK;
    if (has_dup_cols || G_out > 32768) return MORAN_FALLBACK_DENSE;
    const int32_t B = (int32_t)G_out;

    if (w_indptr[0] < 0 || w_indptr[N] > w_nnz) return METHODS_EINVAL;
    int64_t used_nnz = w_indptr[N];
    if (!w_checked) {
        for (int64_t i = 0; i < N; i++) {
            if (w_indptr[i] > w_indptr[i + 1]) return METHODS_EINVAL;
        }
        for (int64_t p = 0; p < used_nnz; p++) {
            if (w_indices[p] < 0 || w_indices[p] >= N) return METHODS_EINVAL;
        }
    }
    if (used_nnz == 0) {
        memset(out_num, 0, (size_t)B * sizeof(double));
        memset(out_den, 0, (size_t)B * sizeof(double));
        return METHODS_OK;
    }

    int max_t = (max_slots > 2) ? (max_slots - 2) : METHODS_MAXT;
    int nt = nthreads < 1 ? 1 : (nthreads > max_t ? max_t : nthreads);
    int n_slots = nt + 2;
    int64_t block_rows = 512;
    if (N / block_rows < (int64_t)nt * 2) {
        block_rows = ((N / ((int64_t)nt * 4)) + 31) & ~(int64_t)31;
        if (block_rows < 32) block_rows = 32;
    }
    int64_t n_blocks = (N + block_rows - 1) / block_rows;
    size_t sb_len = (size_t)n_slots * (size_t)B;
    size_t row_cap = api->row_buf_cap(handle);
    if (row_cap < 1u) row_cap = 1u;

    int64_t *ip = (int64_t *)calloc((size_t)(N + 1), sizeof(int64_t));
    moran_sp_blk *blks = (moran_sp_blk *)calloc((size_t)n_blocks, sizeof(moran_sp_blk));
    int64_t *slot_nnz = (int64_t *)calloc(sb_len, sizeof(int64_t));
#ifdef __CPROVER__
    double *dbuf = NULL;
    double *slot_sum = (double *)calloc(sb_len, sizeof(double));
    double *slot_sumsq = (double *)calloc(sb_len, sizeof(double));
    double *slot_cross = (double *)calloc(sb_len, sizeof(double));
    double *slot_min_nz = (double *)malloc(sb_len * sizeof(double));
    double *slot_max_nz = (double *)malloc(sb_len * sizeof(double));
    double *slot_xwx = (double *)calloc(sb_len, sizeof(double));
    double *slot_row_x = (double *)malloc(sb_len * sizeof(double));
    uint32_t *slot_mark = (uint32_t *)malloc(sb_len * sizeof(uint32_t));
    double *row_vals_slots = (double *)malloc((size_t)n_slots * row_cap * sizeof(double));
    int32_t *row_cols_slots = (int32_t *)malloc((size_t)n_slots * row_cap * sizeof(int32_t));
    int *slot_err = (int *)calloc((size_t)n_slots, sizeof(int));
#else
    double *dbuf = (double *)calloc(sb_len * 7u, sizeof(double));
    uint32_t *slot_mark = (uint32_t *)malloc(sb_len * sizeof(uint32_t));
    double *row_vals_slots = (double *)malloc((size_t)n_slots * row_cap * sizeof(double));
    int32_t *row_cols_slots = (int32_t *)malloc((size_t)n_slots * row_cap * sizeof(int32_t));
    int *slot_err = (int *)calloc((size_t)n_slots, sizeof(int));

    if (!ip || !blks || !slot_nnz || !dbuf || !slot_mark ||
        !row_vals_slots || !row_cols_slots || !slot_err) {
        free(ip);
        free(blks);
        free(slot_nnz);
        free(dbuf);
        free(slot_mark);
        free(row_vals_slots);
        free(row_cols_slots);
        free(slot_err);
        return METHODS_ENOMEM;
    }

    double *slot_sum = dbuf;
    double *slot_sumsq = slot_sum + sb_len;
    double *slot_cross = slot_sumsq + sb_len;
    double *slot_min_nz = slot_cross + sb_len;
    double *slot_max_nz = slot_min_nz + sb_len;
    double *slot_xwx = slot_max_nz + sb_len;
    double *slot_row_x = slot_xwx + sb_len;
#endif
    for (size_t i = 0u; i < sb_len; i++) {
        slot_min_nz[i] = INFINITY;
        slot_max_nz[i] = -INFINITY;
    }

    moran_sp_ctx ctx = {0};
    ctx.api = api;
    ctx.N = N;
    ctx.B = B;
    ctx.is_f32 = is_f32;
    ctx.block_rows = block_rows;
    ctx.n_slots = n_slots;
    ctx.row_cap = row_cap;
    ctx.row_vals_slots = row_vals_slots;
    ctx.row_cols_slots = row_cols_slots;
    ctx.rc_sum = rc_sum;
    ctx.row_cnt = ip;
    ctx.blks = blks;
    ctx.slot_nnz = slot_nnz;
    ctx.slot_sum = slot_sum;
    ctx.slot_sumsq = slot_sumsq;
    ctx.slot_cross = slot_cross;
    ctx.slot_min_nz = slot_min_nz;
    ctx.slot_max_nz = slot_max_nz;
    ctx.ip = ip;
    ctx.w_indptr = w_indptr;
    ctx.w_indices = w_indices;
    ctx.w_data = w_data;
    ctx.slot_xwx = slot_xwx;
    ctx.slot_row_x = slot_row_x;
    ctx.slot_mark = slot_mark;
    ctx.slot_err = slot_err;

    int rc = api->parallel_for(handle, n_blocks, nt, 0u, moran_sp_extract_item, &ctx);
    rc = collect_slot_err(rc, slot_err, n_slots);
    free(row_vals_slots);
    row_vals_slots = NULL;
    free(row_cols_slots);
    row_cols_slots = NULL;

    uint16_t *flat_col = NULL;
    double *flat_val = NULL;
    if (rc == METHODS_OK) {
        for (int64_t i = 0; i < N; i++) ip[i + 1] += ip[i];
        int64_t total_m = ip[N];
        if (total_m == 0) {
            memset(out_num, 0, (size_t)B * sizeof(double));
            memset(out_den, 0, (size_t)B * sizeof(double));
            goto cleanup;
        }
        for (int32_t c = 0; c < B; c++) {
            int64_t cnnz = 0;
            double s = 0.0;
            double ssq = 0.0;
            double mn = INFINITY;
            double mx = -INFINITY;
            for (int k = 0; k < n_slots; k++) {
                size_t idx = (size_t)k * (size_t)B + (size_t)c;
                cnnz += slot_nnz[idx];
                s += slot_sum[idx];
                ssq += slot_sumsq[idx];
                if (slot_min_nz[idx] < mn) mn = slot_min_nz[idx];
                if (slot_max_nz[idx] > mx) mx = slot_max_nz[idx];
            }
            if (cnnz == N && mx > mn && !(is_f32 && (float)(mx - mn) == 0.0f)) {
                double mu_c = s / (double)N;
                double den_c = ssq - (double)N * mu_c * mu_c;
                if (den_c <= 1e-6 * ssq) {
                    rc = MORAN_FALLBACK_DENSE;
                    goto cleanup;
                }
            }
        }
        if (total_m > (N * (int64_t)B) / 4) {
            rc = MORAN_FALLBACK_DENSE;
            goto cleanup;
        }

        flat_col = (uint16_t *)malloc((size_t)total_m * sizeof(uint16_t));
        flat_val = (double *)malloc((size_t)total_m * sizeof(double));
        if (!flat_col || !flat_val) {
            rc = METHODS_ENOMEM;
            goto cleanup;
        }
        ctx.flat_col = flat_col;
        ctx.flat_val = flat_val;
        rc = api->parallel_for(NULL, n_blocks, nt, 0u, moran_sp_copy_item, &ctx);
        for (int64_t b = 0; b < n_blocks; b++) {
            free(blks[b].col);
            blks[b].col = NULL;
            free(blks[b].val);
            blks[b].val = NULL;
        }
    }

    if (rc == METHODS_OK) {
        rc = api->parallel_for(NULL, n_blocks, nt, 0u, moran_sp_lag_item, &ctx);
    }

    if (rc == METHODS_OK) {
        for (int32_t c = 0; c < B; c++) {
            int64_t cnnz = 0;
            double s = 0.0;
            double ssq = 0.0;
            double crs = 0.0;
            double xwx = 0.0;
            double mn_nz = INFINITY;
            double mx_nz = -INFINITY;
            for (int k = 0; k < n_slots; k++) {
                size_t idx = (size_t)k * (size_t)B + (size_t)c;
                cnnz += slot_nnz[idx];
                s += slot_sum[idx];
                ssq += slot_sumsq[idx];
                crs += slot_cross[idx];
                xwx += slot_xwx[idx];
                if (slot_min_nz[idx] < mn_nz) mn_nz = slot_min_nz[idx];
                if (slot_max_nz[idx] > mx_nz) mx_nz = slot_max_nz[idx];
            }
            double mn;
            double mx;
            if (cnnz == 0) {
                mn = 0.0;
                mx = 0.0;
            } else if (cnnz < N) {
                mn = (mn_nz < 0.0) ? mn_nz : 0.0;
                mx = (mx_nz > 0.0) ? mx_nz : 0.0;
            } else {
                mn = mn_nz;
                mx = mx_nz;
            }
            if (!(mx > mn) || (is_f32 && (float)(mx - mn) == 0.0f)) {
                out_num[c] = 0.0;
                out_den[c] = 0.0;
            } else {
                double mu_c = s / (double)N;
                double den_c = ssq - (double)N * mu_c * mu_c;
                if (den_c <= 0.0) {
                    out_num[c] = 0.0;
                    out_den[c] = 0.0;
                } else {
                    out_num[c] = xwx - mu_c * crs + s0 * mu_c * mu_c;
                    out_den[c] = den_c;
                }
            }
        }
    }

cleanup:
    free(flat_col);
    free(flat_val);
    free(row_vals_slots);
    free(row_cols_slots);
    free(slot_err);
    for (int64_t b = 0; b < n_blocks; b++) {
        free(blks[b].col);
        free(blks[b].val);
    }
    free(blks);
    free(ip);
    free(slot_nnz);
#ifdef __CPROVER__
    free(slot_sum); free(slot_sumsq); free(slot_cross);
    free(slot_min_nz); free(slot_max_nz); free(slot_xwx); free(slot_row_x);
    (void)dbuf;
#else
    free(dbuf);
#endif
    free(slot_mark);
    return rc;
}

#endif /* SSCM_METHODS_CORE_H */
