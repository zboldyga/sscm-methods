/* c_combinatorial.c: High-performance C11 + pthread + Apple Accelerate kernels for:
 *   1. COMET (XL-mHG singleton thresholding + 64-bit packed bitmask AND + POPCNT + branch-and-bound)
 *   2. NS-Forest v4 (exact sparse cluster medians + 256-bin sparse-nonzero histogram RF with
 *      Sibling = Parent - SmallerChild subtraction + combinatorial F_beta CART barcode evaluation)
 *   3. Spapros (raw count upper q99 saturation scan + sparse-histogram OOB F1 tree refinement)
 *   4. ClusterDE (64-LUT digamma NB MLE + bounded-RAM cblas_ssyrk Gaussian copula + zero-short-circuited
 *      cblas_sgemm Cholesky NB null simulation)
 *   5. CHOIR (1-decode L2-resident uint8 quantization + 128-bit multi-permutation histogram RF)
 *
 * Strictly adheres to Py_LIMITED_API=0x030B0000 (buffer protocol only, zero NumPy C API dependency).
 */

#include "common.h"

/* =========================================================================================
 * Buffer Protocol Helpers (Py_LIMITED_API=0x030B0000)
 * ========================================================================================= */

static int get_ro_buf(PyObject *obj, Py_buffer *view, Py_ssize_t expected_bytes, const char *name) {
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) != 0) {
        return -1;
    }
    if (expected_bytes >= 0 && view->len != expected_bytes) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s buffer byte length mismatch: got %zd, expected %zd",
                     name, view->len, expected_bytes);
        return -1;
    }
    return 0;
}

static int get_rw_buf(PyObject *obj, Py_buffer *view, Py_ssize_t expected_bytes, const char *name) {
    if (PyObject_GetBuffer(obj, view, PyBUF_WRITABLE) != 0) {
        return -1;
    }
    if (expected_bytes >= 0 && view->len != expected_bytes) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s writable buffer byte length mismatch: got %zd, expected %zd",
                     name, view->len, expected_bytes);
        return -1;
    }
    return 0;
}

/* =========================================================================================
 * Shared Utilities: Log-Factorial Hypergeometric Tail, Quickselect, & Hybrid Quicksort
 * ========================================================================================= */

static double *build_log_fact(int32_t n) {
    double *lf = (double *)malloc((size_t)(n + 1) * sizeof(double));
    if (!lf) return NULL;
    lf[0] = 0.0;
    for (int32_t i = 1; i <= n; i++) {
        lf[i] = lf[i - 1] + log((double)i);
    }
    return lf;
}

static inline double hg_log_pmf(int32_t tp, int32_t pos, int32_t n_c, int32_t N, const double *lf) {
    int32_t fp = pos - tp;
    int32_t fn = n_c - tp;
    int32_t n_bg = N - n_c;
    int32_t tn = n_bg - fp;
    return (lf[n_c] - lf[tp] - lf[fn])
         + (lf[n_bg] - lf[fp] - lf[tn])
         - (lf[N] - lf[pos] - lf[N - pos]);
}

/* Exact upper-tail hypergeometric log p-value: ln P(X >= tp | N, n_c, pos) in [ -inf, 0.0 ] */
static inline double hg_log_pval(int32_t tp, int32_t pos, int32_t n_c, int32_t N, const double *lf) {
    int32_t min_tp = (n_c + pos > N) ? (n_c + pos - N) : 0;
    int32_t max_tp = (n_c < pos) ? n_c : pos;
    if (tp <= min_tp) return 0.0;
    if (tp > max_tp) return -INFINITY;

    int32_t mode = (int32_t)(((int64_t)(n_c + 1) * (int64_t)(pos + 1)) / (int64_t)(N + 2));
    if (tp >= mode) {
        double cur_lp = hg_log_pmf(tp, pos, n_c, N, lf);
        double sum_rel = 1.0;
        double term = 1.0;
        for (int32_t j = tp; j < max_tp; j++) {
            double num = (double)(n_c - j) * (double)(pos - j);
            double den = (double)(j + 1) * (double)(N - n_c - pos + j + 1);
            term *= num / den;
            sum_rel += term;
            if (term < 1e-16 * sum_rel) break;
        }
        double lp = cur_lp + log(sum_rel);
        return lp > 0.0 ? 0.0 : lp;
    } else {
        /* Sum strict lower tail P(X <= tp - 1) downward from tp - 1 (< mode) without log() in loop */
        double prev_lp = hg_log_pmf(tp - 1, pos, n_c, N, lf);
        double sum_rel = 1.0;
        double term = 1.0;
        for (int32_t j = tp - 1; j > min_tp; j--) {
            double num = (double)j * (double)(N - n_c - pos + j);
            double den = (double)(n_c - j + 1) * (double)(pos - j + 1);
            term *= num / den;
            sum_rel += term;
            if (term < 1e-16 * sum_rel) break;
        }
        double lp_lower = prev_lp + log(sum_rel);
        if (lp_lower < -1e-5) {
            double p_low = exp(lp_lower);
            return p_low >= 1.0 ? -INFINITY : log1p(-p_low);
        }
        /* Fallback when tp is extremely close to min_tp (upper tail ~ 1 - eps) */
        double lp_mode = hg_log_pmf(mode, pos, n_c, N, lf);
        double sum_u = 0.0;
        double lp_j = hg_log_pmf(tp, pos, n_c, N, lf);
        for (int32_t j = tp; j <= max_tp; j++) {
            double rel = exp(lp_j - lp_mode);
            sum_u += rel;
            if (j > mode && rel < 1e-16 * sum_u) break;
            if (j < max_tp) {
                double num = (double)(n_c - j) * (double)(pos - j);
                double den = (double)(j + 1) * (double)(N - n_c - pos + j + 1);
                lp_j += log(num / den);
            }
        }
        double lp = lp_mode + log(sum_u);
        return lp > 0.0 ? 0.0 : lp;
    }
}

/* Exact O(1) lower bound on hg_log_pval(tp, pos, n_c, N) when pos >= pos_min >= tp */
static inline double hg_lb_zero_fp(int32_t tp, int32_t n_c, int32_t N, const double *lf) {
    if (tp <= 0) return 0.0;
    if (tp > n_c) tp = n_c;
    return (lf[n_c] - lf[n_c - tp]) - (lf[N] - lf[N - tp]);
}

typedef struct {
    double val;
    int32_t row;
} nz_entry;

static void sort_nz_desc(nz_entry *a, int32_t n) {
    if (n <= 1) return;
    int32_t stack_lo[64];
    int32_t stack_hi[64];
    int sp = 0;
    stack_lo[0] = 0;
    stack_hi[0] = n - 1;
    sp = 1;

    while (sp > 0) {
        sp--;
        int32_t lo = stack_lo[sp];
        int32_t hi = stack_hi[sp];
        while (hi - lo > 16) {
            int32_t mid = lo + ((hi - lo) >> 1);
            if (a[mid].val > a[lo].val) { nz_entry t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
            if (a[hi].val > a[lo].val)  { nz_entry t = a[lo]; a[lo] = a[hi];  a[hi] = t;  }
            if (a[hi].val > a[mid].val) { nz_entry t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
            double piv = a[mid].val;
            int32_t i = lo;
            int32_t j = hi;
            for (;;) {
                while (a[i].val > piv) i++;
                while (a[j].val < piv) j--;
                if (i >= j) break;
                nz_entry t = a[i]; a[i] = a[j]; a[j] = t;
                i++;
                j--;
            }
            if (j - lo < hi - i) {
                if (i < hi) { stack_lo[sp] = i; stack_hi[sp] = hi; sp++; }
                hi = j;
            } else {
                if (lo < j) { stack_lo[sp] = lo; stack_hi[sp] = j; sp++; }
                lo = i;
            }
        }
        for (int32_t i = lo + 1; i <= hi; i++) {
            nz_entry key = a[i];
            int32_t j = i - 1;
            while (j >= lo && a[j].val < key.val) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = key;
        }
    }
}

/* Quickselect k-th smallest (0 <= k < n) in-place on double[n] using 3-way Dutch National Flag partition
 * (guaranteed O(n) even on heavily tied integer UMI counts, and preserves a[0..k-1] <= a[k] <= a[k+1..n-1]).
 */
static double quickselect_f64(double *a, int32_t n, int32_t k) {
    int32_t lo = 0;
    int32_t hi = n - 1;
    while (lo < hi) {
        if (hi - lo <= 16) {
            for (int32_t i = lo + 1; i <= hi; i++) {
                double v = a[i];
                int32_t j = i - 1;
                while (j >= lo && a[j] > v) {
                    a[j + 1] = a[j];
                    j--;
                }
                a[j + 1] = v;
            }
            return a[k];
        }
        int32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < a[lo]) { double t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[hi] < a[lo])  { double t = a[lo]; a[lo] = a[hi];  a[hi] = t;  }
        if (a[hi] < a[mid]) { double t = a[mid]; a[mid] = a[hi]; a[hi] = t; }
        double piv = a[mid];
        int32_t lt = lo;
        int32_t gt = hi;
        int32_t j = lo;
        while (j <= gt) {
            if (a[j] < piv) {
                double t = a[lt]; a[lt] = a[j]; a[j] = t;
                lt++;
                j++;
            } else if (a[j] > piv) {
                double t = a[j]; a[j] = a[gt]; a[gt] = t;
                gt--;
            } else {
                j++;
            }
        }
        if (k < lt) {
            hi = lt - 1;
        } else if (k > gt) {
            lo = gt + 1;
        } else {
            return piv;
        }
    }
    return a[lo];
}

/* Safe float64 split threshold guaranteeing lo_val <= thr < hi_val even for 1-ULP adjacent doubles */
static inline double safe_split_thr(double lo_val, double hi_val) {
    double mid = 0.5 * (lo_val + hi_val);
    if (mid >= hi_val) mid = nextafter(hi_val, -INFINITY);
    if (mid < lo_val) mid = lo_val;
    return mid;
}

/* =========================================================================================
 * 1. COMET Kernels: Singleton XL-mHG + 64-Bit Bitmask Packing & Gate Scanning
 * ========================================================================================= */

typedef struct {
    int32_t N;
    int32_t G;
    int32_t K;
    const int64_t *col_ptr;
    const int32_t *csc_row;
    const double *csc_val;
    const int32_t *clusters;
    const int32_t *clust_sizes;
    const double *log_fact;
    double xl_min_pct;
    int32_t xl_max_pos;
    double *thr_out;      /* [K, G] optimal threshold (either pos or neg depending on best enrichment) */
    double *thr_pos_out;  /* [K, G] optimal positive-gate threshold */
    double *logp_pos_out; /* [K, G] best positive-gate log pval */
    double *logp_neg_out; /* [K, G] best negative-gate log pval */
    int32_t *tp_pos_out;  /* [K, G] */
    int32_t *pos_pos_out; /* [K, G] */
    nz_entry **tls_entries;
    int32_t *tls_tp_cur;
    int32_t *tls_touched;
    uint8_t *tls_in_block;
} xlmhg_ctx;

static void xlmhg_col_worker(void *vctx, int64_t g64, int tid) {
    xlmhg_ctx *c = (xlmhg_ctx *)vctx;
    int32_t g = (int32_t)g64;
    int32_t K = c->K;
    int32_t N = c->N;
    int64_t p0 = c->col_ptr[g];
    int64_t p1 = c->col_ptr[g + 1];
    int32_t m = (int32_t)(p1 - p0);

    for (int32_t k = 0; k < K; k++) {
        int64_t kg = (int64_t)k * c->G + g;
        c->thr_out[kg] = 0.0;
        c->thr_pos_out[kg] = 0.0;
        c->logp_pos_out[kg] = 0.0;
        c->logp_neg_out[kg] = 0.0;
        c->tp_pos_out[kg] = 0;
        c->pos_pos_out[kg] = 0;
    }
    if (m == 0) return;

    nz_entry *arr = c->tls_entries[tid];
    int32_t *tp_cur = c->tls_tp_cur + (size_t)tid * (size_t)K;
    int32_t *touched = c->tls_touched + (size_t)tid * (size_t)K;
    uint8_t *in_blk = c->tls_in_block + (size_t)tid * (size_t)K;

    for (int32_t i = 0; i < m; i++) {
        arr[i].val = c->csc_val[p0 + i];
        arr[i].row = c->csc_row[p0 + i];
    }
    sort_nz_desc(arr, m);
    memset(tp_cur, 0, (size_t)K * sizeof(int32_t));

    /* Track best positive threshold and best negative threshold separately, then pick stronger for thr_out */
    double stack_thr_pos[256];
    double stack_thr_neg[256];
    double *best_thr_pos = K <= 256 ? stack_thr_pos : (double *)calloc((size_t)K, sizeof(double));
    double *best_thr_neg = K <= 256 ? stack_thr_neg : (double *)calloc((size_t)K, sizeof(double));
    if (K <= 256) {
        memset(best_thr_pos, 0, (size_t)K * sizeof(double));
        memset(best_thr_neg, 0, (size_t)K * sizeof(double));
    }

    int32_t idx = 0;
    while (idx < m) {
        double v_cur = arr[idx].val;
        int32_t b_start = idx;
        int32_t n_touch = 0;
        while (idx < m && arr[idx].val == v_cur) {
            int32_t r = arr[idx].row;
            int32_t k = c->clusters[r];
            if (k >= 0 && k < K) {
                if (!in_blk[k]) {
                    in_blk[k] = 1;
                    touched[n_touch++] = k;
                }
            }
            idx++;
        }
        int32_t pos_before = b_start;
        int32_t pos_after = idx;
        double thr_before = (b_start > 0) ? safe_split_thr(v_cur, arr[b_start - 1].val) : (v_cur + 1e-6);
        double thr_after = (idx < m) ? safe_split_thr(arr[idx].val, v_cur) : 0.0;

        /* 1. Before adding block: check g- (X <= thr_before) for clusters appearing in this block */
        if (pos_before >= 1) {
            int32_t pos_neg = N - pos_before;
            for (int32_t ti = 0; ti < n_touch; ti++) {
                int32_t k = touched[ti];
                int32_t n_c = c->clust_sizes[k];
                int32_t x_min = (int32_t)ceil(c->xl_min_pct * (double)n_c - 1e-12);
                if (x_min < 1) x_min = 1;
                int32_t tp_neg = n_c - tp_cur[k];
                if (tp_neg >= x_min && pos_neg < N) {
                    double lp = hg_log_pval(tp_neg, pos_neg, n_c, N, c->log_fact);
                    int64_t kg = (int64_t)k * c->G + g;
                    if (lp < c->logp_neg_out[kg]) {
                        c->logp_neg_out[kg] = lp;
                        best_thr_neg[k] = thr_before;
                    }
                }
            }
        }

        /* Increment tp_cur for entries in block */
        for (int32_t j = b_start; j < idx; j++) {
            int32_t k = c->clusters[arr[j].row];
            if (k >= 0 && k < K) tp_cur[k]++;
        }

        /* 2. After adding block: check g+ (X > thr_after) strictly enforcing pos_after <= xl_max_pos */
        for (int32_t ti = 0; ti < n_touch; ti++) {
            int32_t k = touched[ti];
            in_blk[k] = 0;
            int32_t n_c = c->clust_sizes[k];
            if (pos_after <= c->xl_max_pos) {
                int32_t x_min = (int32_t)ceil(c->xl_min_pct * (double)n_c - 1e-12);
                if (x_min < 1) x_min = 1;
                int32_t tp = tp_cur[k];
                if (tp >= x_min) {
                    double lp = hg_log_pval(tp, pos_after, n_c, N, c->log_fact);
                    int64_t kg = (int64_t)k * c->G + g;
                    if (lp < c->logp_pos_out[kg]) {
                        c->logp_pos_out[kg] = lp;
                        best_thr_pos[k] = thr_after;
                        c->tp_pos_out[kg] = tp;
                        c->pos_pos_out[kg] = pos_after;
                    }
                }
            }
        }
    }

    /* 3. Check g- at t = 0.0 (X == 0, pos_pos = m, pos_neg = N - m) across all K clusters */
    int32_t pos_neg0 = N - m;
    if (pos_neg0 > 0 && pos_neg0 < N) {
        for (int32_t k = 0; k < K; k++) {
            int32_t n_c = c->clust_sizes[k];
            int32_t x_min = (int32_t)ceil(c->xl_min_pct * (double)n_c - 1e-12);
            if (x_min < 1) x_min = 1;
            int32_t tp_neg = n_c - tp_cur[k];
            if (tp_neg >= x_min) {
                double lp = hg_log_pval(tp_neg, pos_neg0, n_c, N, c->log_fact);
                int64_t kg = (int64_t)k * c->G + g;
                if (lp <= c->logp_neg_out[kg] && lp < 0.0) {
                    c->logp_neg_out[kg] = lp;
                    best_thr_neg[k] = 0.0;
                }
            }
        }
    }

    for (int32_t k = 0; k < K; k++) {
        int64_t kg = (int64_t)k * c->G + g;
        c->thr_pos_out[kg] = best_thr_pos[k];
        if (c->logp_pos_out[kg] <= c->logp_neg_out[kg] && c->logp_pos_out[kg] < 0.0) {
            c->thr_out[kg] = best_thr_pos[k];
        } else if (c->logp_neg_out[kg] < 0.0) {
            c->thr_out[kg] = best_thr_neg[k];
        } else {
            c->thr_out[kg] = 0.0;
        }
    }

    if (K > 256) {
        free(best_thr_pos);
        free(best_thr_neg);
    }
}

/* Exact Wagner (2015) XL-mHG dynamic programming recursion over (k, w) lattice paths */
static double xlmhg_exact_pval_dp(int32_t N, int32_t K, int32_t X, int32_t L, double s_logp, const double *lf) {
    if (s_logp >= -1e-15) return 1.0;
    if (N <= 0 || K <= 0 || K >= N) return 1.0;
    if (L > N) L = N;
    if (X < 1) X = 1;
    if (L < X) return 1.0;

    int32_t W = N - K;
    double *dp = (double *)calloc((size_t)(K + 1), sizeof(double));
    if (!dp) return 1.0;
    dp[0] = 1.0;
    double pval = 0.0;

    for (int32_t n = 1; n <= L; n++) {
        double rem = (double)(N - (n - 1));
        int32_t k_hi = n < K ? n : K;
        int32_t k_lo = (n > W) ? (n - W) : 0;
        for (int32_t k = k_hi; k >= k_lo; k--) {
            int32_t w = n - k;
            double p_stay = (w >= 1 && k <= n - 1) ? dp[k] * (double)(W - (w - 1)) / rem : 0.0;
            double p_up = (k >= 1 && w <= W) ? dp[k - 1] * (double)(K - (k - 1)) / rem : 0.0;
            double p_reach = p_stay + p_up;
            if (p_reach > 0.0 && k >= X && hg_log_pval(k, n, K, N, lf) <= s_logp + 1e-12) {
                pval += p_reach;
                dp[k] = 0.0;
            } else {
                dp[k] = p_reach;
            }
        }
        if (k_lo > 0) dp[k_lo - 1] = 0.0;
    }
    free(dp);
    if (pval > 1.0) pval = 1.0;
    if (pval < 0.0) pval = 0.0;
    return pval;
}

static PyObject *py_comet_xlmhg_exact_pval(PyObject *self, PyObject *args) {
    (void)self;
    int N, K, X, L;
    double s_logp;
    if (!PyArg_ParseTuple(args, "iiiid", &N, &K, &X, &L, &s_logp)) {
        return NULL;
    }
    if (N < 0) {
        PyErr_SetString(PyExc_ValueError, "N must be >= 0");
        return NULL;
    }
    double *lf = build_log_fact(N > 0 ? N : 1);
    if (!lf) return PyErr_NoMemory();
    double pval = xlmhg_exact_pval_dp(N, K, X, L, s_logp, lf);
    free(lf);
    return PyFloat_FromDouble(pval);
}

static PyObject *py_comet_singleton_xlmhg(PyObject *self, PyObject *args) {
    (void)self;
    int N, G, K, n_threads;
    double xl_min_pct, xl_max_frac;
    PyObject *o_ip, *o_idx, *o_dat, *o_cl, *o_thr, *o_thrp, *o_lpp, *o_lpn, *o_tpp, *o_posp;
    if (!PyArg_ParseTuple(args, "iiiOOOOddiOOOOOO",
                          &N, &G, &K,
                          &o_ip, &o_idx, &o_dat, &o_cl,
                          &xl_min_pct, &xl_max_frac, &n_threads,
                          &o_thr, &o_thrp, &o_lpp, &o_lpn, &o_tpp, &o_posp)) {
        return NULL;
    }

    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_cl = {0};
    Py_buffer b_thr = {0}, b_thrp = {0}, b_lpp = {0}, b_lpn = {0}, b_tpp = {0}, b_posp = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    const int64_t *indptr = (const int64_t *)b_ip.buf;
    int64_t nnz = indptr[N];

    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(double), "data") < 0) goto fail;
    if (get_ro_buf(o_cl, &b_cl, (Py_ssize_t)N * (Py_ssize_t)sizeof(int32_t), "clusters") < 0) goto fail;
    Py_ssize_t kg_f64 = (Py_ssize_t)K * (Py_ssize_t)G * (Py_ssize_t)sizeof(double);
    Py_ssize_t kg_i32 = (Py_ssize_t)K * (Py_ssize_t)G * (Py_ssize_t)sizeof(int32_t);
    if (get_rw_buf(o_thr, &b_thr, kg_f64, "thr_out") < 0) goto fail;
    if (get_rw_buf(o_thrp, &b_thrp, kg_f64, "thr_pos_out") < 0) goto fail;
    if (get_rw_buf(o_lpp, &b_lpp, kg_f64, "logp_pos_out") < 0) goto fail;
    if (get_rw_buf(o_lpn, &b_lpn, kg_f64, "logp_neg_out") < 0) goto fail;
    if (get_rw_buf(o_tpp, &b_tpp, kg_i32, "tp_pos_out") < 0) goto fail;
    if (get_rw_buf(o_posp, &b_posp, kg_i32, "pos_pos_out") < 0) goto fail;

    int nt = n_threads < 1 ? 1 : (n_threads > 32 ? 32 : n_threads);
    int64_t *col_ptr = (int64_t *)calloc((size_t)(G + 1), sizeof(int64_t));
    int32_t *csc_row = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    double *csc_val = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int32_t *clust_sizes = (int32_t *)calloc((size_t)(K > 0 ? K : 1), sizeof(int32_t));
    double *log_fact = build_log_fact(N);

    if (!col_ptr || !csc_row || !csc_val || !clust_sizes || !log_fact) {
        free(col_ptr); free(csc_row); free(csc_val); free(clust_sizes); free(log_fact);
        PyErr_NoMemory();
        goto fail;
    }

    const int32_t *indices = (const int32_t *)b_idx.buf;
    const double *data = (const double *)b_dat.buf;
    const int32_t *clusters = (const int32_t *)b_cl.buf;

    int mem_err = 0;
    Py_BEGIN_ALLOW_THREADS
    for (int32_t r = 0; r < N; r++) {
        int32_t c_id = clusters[r];
        if (c_id >= 0 && c_id < K) clust_sizes[c_id]++;
    }
    for (int64_t p = 0; p < nnz; p++) {
        if (data[p] > 0.0) {
            col_ptr[indices[p] + 1]++;
        }
    }
    int32_t max_col_nnz = 0;
    for (int32_t g = 0; g < G; g++) {
        int32_t cnt = (int32_t)col_ptr[g + 1];
        if (cnt > max_col_nnz) max_col_nnz = cnt;
        col_ptr[g + 1] += col_ptr[g];
    }
    int64_t *head = (int64_t *)malloc((size_t)(G + 1) * sizeof(int64_t));
    nz_entry *tls_entries[32] = {0};
    int32_t *tls_tp_cur = (int32_t *)calloc((size_t)nt * (size_t)K, sizeof(int32_t));
    int32_t *tls_touched = (int32_t *)calloc((size_t)nt * (size_t)K, sizeof(int32_t));
    uint8_t *tls_in_block = (uint8_t *)calloc((size_t)nt * (size_t)K, sizeof(uint8_t));

    if (!head || !tls_tp_cur || !tls_touched || !tls_in_block) {
        mem_err = 1;
    } else {
        for (int t = 0; t < nt; t++) {
            tls_entries[t] = (nz_entry *)malloc((size_t)(max_col_nnz > 0 ? max_col_nnz : 1) * sizeof(nz_entry));
            if (!tls_entries[t]) mem_err = 1;
        }
    }

    if (!mem_err) {
        memcpy(head, col_ptr, (size_t)(G + 1) * sizeof(int64_t));
        for (int32_t r = 0; r < N; r++) {
            for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
                if (data[p] > 0.0) {
                    int32_t c_col = indices[p];
                    int64_t dst = head[c_col]++;
                    csc_row[dst] = r;
                    csc_val[dst] = data[p];
                }
            }
        }

        xlmhg_ctx ctx;
        ctx.N = N;
        ctx.G = G;
        ctx.K = K;
        ctx.col_ptr = col_ptr;
        ctx.csc_row = csc_row;
        ctx.csc_val = csc_val;
        ctx.clusters = clusters;
        ctx.clust_sizes = clust_sizes;
        ctx.log_fact = log_fact;
        ctx.xl_min_pct = xl_min_pct;
        ctx.xl_max_pos = (int32_t)floor(xl_max_frac * (double)N + 1e-12);
        if (ctx.xl_max_pos < 0) ctx.xl_max_pos = 0;
        if (ctx.xl_max_pos > N) ctx.xl_max_pos = N;
        ctx.thr_out = (double *)b_thr.buf;
        ctx.thr_pos_out = (double *)b_thrp.buf;
        ctx.logp_pos_out = (double *)b_lpp.buf;
        ctx.logp_neg_out = (double *)b_lpn.buf;
        ctx.tp_pos_out = (int32_t *)b_tpp.buf;
        ctx.pos_pos_out = (int32_t *)b_posp.buf;
        ctx.tls_entries = tls_entries;
        ctx.tls_tp_cur = tls_tp_cur;
        ctx.tls_touched = tls_touched;
        ctx.tls_in_block = tls_in_block;

        sm_parallel_for(G, nt, 8, xlmhg_col_worker, &ctx);
    }

    for (int t = 0; t < nt; t++) free(tls_entries[t]);
    free(head);
    free(tls_tp_cur);
    free(tls_touched);
    free(tls_in_block);
    free(col_ptr);
    free(csc_row);
    free(csc_val);
    free(clust_sizes);
    free(log_fact);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat); PyBuffer_Release(&b_cl);
    PyBuffer_Release(&b_thr); PyBuffer_Release(&b_thrp); PyBuffer_Release(&b_lpp); PyBuffer_Release(&b_lpn);
    PyBuffer_Release(&b_tpp); PyBuffer_Release(&b_posp);
    if (mem_err) return PyErr_NoMemory();
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_cl.buf) PyBuffer_Release(&b_cl);
    if (b_thr.buf) PyBuffer_Release(&b_thr);
    if (b_thrp.buf) PyBuffer_Release(&b_thrp);
    if (b_lpp.buf) PyBuffer_Release(&b_lpp);
    if (b_lpn.buf) PyBuffer_Release(&b_lpn);
    if (b_tpp.buf) PyBuffer_Release(&b_tpp);
    if (b_posp.buf) PyBuffer_Release(&b_posp);
    return NULL;
}

/* Pack CSR nonzeros > thresholds[m] into uint64_t masks_u64[M, W] in parallel over 64-row words */
typedef struct {
    int32_t N;
    int32_t G;
    int32_t M;
    int32_t W;
    const int64_t *indptr;
    const int32_t *indices;
    const double *data;
    const int32_t *col_to_cand; /* int32[G], -1 if not candidate */
    const double *thresholds;   /* double[M] */
    uint64_t *masks_u64;        /* uint64[M * W] */
} pack_mask_ctx;

static void pack_mask_word_worker(void *vctx, int64_t w64, int tid) {
    (void)tid;
    pack_mask_ctx *c = (pack_mask_ctx *)vctx;
    int32_t w = (int32_t)w64;
    int32_t r0 = w * 64;
    int32_t r1 = r0 + 64;
    if (r1 > c->N) r1 = c->N;

    for (int32_t m = 0; m < c->M; m++) {
        c->masks_u64[(int64_t)m * c->W + w] = 0ULL;
    }
    for (int32_t r = r0; r < r1; r++) {
        uint64_t bit = 1ULL << (r - r0);
        int64_t p_end = c->indptr[r + 1];
        for (int64_t p = c->indptr[r]; p < p_end; p++) {
            int32_t col = c->indices[p];
            int32_t m = c->col_to_cand[col];
            if (m >= 0 && c->data[p] > c->thresholds[m]) {
                c->masks_u64[(int64_t)m * c->W + w] |= bit;
            }
        }
    }
}

static PyObject *py_comet_pack_bitmasks_csr(PyObject *self, PyObject *args) {
    (void)self;
    int N, G, M, n_threads;
    PyObject *o_ip, *o_idx, *o_dat, *o_cand, *o_thr, *o_masks;
    if (!PyArg_ParseTuple(args, "iiiOOOOOiO",
                          &N, &G, &M, &o_ip, &o_idx, &o_dat, &o_cand, &o_thr, &n_threads, &o_masks)) {
        return NULL;
    }
    int W = (N + 63) / 64;
    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_cand = {0}, b_thr = {0}, b_masks = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[N];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(double), "data") < 0) goto fail;
    if (get_ro_buf(o_cand, &b_cand, (Py_ssize_t)M * (Py_ssize_t)sizeof(int32_t), "cand_cols") < 0) goto fail;
    if (get_ro_buf(o_thr, &b_thr, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "thresholds") < 0) goto fail;
    if (get_rw_buf(o_masks, &b_masks, (Py_ssize_t)M * (Py_ssize_t)W * (Py_ssize_t)sizeof(uint64_t), "masks_u64") < 0) goto fail;

    int32_t *col_to_cand = (int32_t *)malloc((size_t)(G > 0 ? G : 1) * sizeof(int32_t));
    if (!col_to_cand) { PyErr_NoMemory(); goto fail; }

    Py_BEGIN_ALLOW_THREADS
    for (int32_t g = 0; g < G; g++) col_to_cand[g] = -1;
    const int32_t *cand = (const int32_t *)b_cand.buf;
    for (int32_t m = 0; m < M; m++) {
        int32_t col = cand[m];
        if (col >= 0 && col < G) col_to_cand[col] = m;
    }
    pack_mask_ctx ctx = {
        .N = N, .G = G, .M = M, .W = W,
        .indptr = (const int64_t *)b_ip.buf,
        .indices = (const int32_t *)b_idx.buf,
        .data = (const double *)b_dat.buf,
        .col_to_cand = col_to_cand,
        .thresholds = (const double *)b_thr.buf,
        .masks_u64 = (uint64_t *)b_masks.buf
    };
    sm_parallel_for(W, n_threads, 4, pack_mask_word_worker, &ctx);
    free(col_to_cand);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_cand); PyBuffer_Release(&b_thr); PyBuffer_Release(&b_masks);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_cand.buf) PyBuffer_Release(&b_cand);
    if (b_thr.buf) PyBuffer_Release(&b_thr);
    if (b_masks.buf) PyBuffer_Release(&b_masks);
    return NULL;
}

/* Exact exhaustive 4-gate pairwise contingency counts for verification & dense queries */
typedef struct {
    int32_t M;
    int32_t W;
    int32_t N;
    int32_t n_c;
    int32_t n_cwords;
    const int32_t *c_words;
    const uint64_t *masks_u64;
    const uint64_t *c_mask_u64;
    const int32_t *t1;
    const int32_t *c1;
    int32_t *tp_pp, *pos_pp;
    int32_t *tp_pm, *pos_pm;
    int32_t *tp_mp, *pos_mp;
    int32_t *tp_mm, *pos_mm;
} pair_all_ctx;

static void pair_all_worker(void *vctx, int64_t i64, int tid) {
    (void)tid;
    pair_all_ctx *c = (pair_all_ctx *)vctx;
    int32_t i = (int32_t)i64;
    int32_t M = c->M;
    int32_t W = c->W;
    const uint64_t *mi = c->masks_u64 + (int64_t)i * W;
    int64_t out_idx = (int64_t)i * (2 * M - i - 1) / 2;
    int32_t t1_i = c->t1[i];
    int32_t c1_i = c->c1[i];

    for (int32_t j = i + 1; j < M; j++) {
        const uint64_t *mj = c->masks_u64 + (int64_t)j * W;
        int32_t c11 = 0;
        for (int32_t cw = 0; cw < c->n_cwords; cw++) {
            int32_t w = c->c_words[cw];
            c11 += sm_popcnt64(c->c_mask_u64[w] & mi[w] & mj[w]);
        }
        int32_t t11 = 0;
        for (int32_t w = 0; w < W; w++) {
            t11 += sm_popcnt64(mi[w] & mj[w]);
        }
        int32_t t1_j = c->t1[j];
        int32_t c1_j = c->c1[j];

        c->tp_pp[out_idx] = c11;
        c->pos_pp[out_idx] = t11;
        c->tp_pm[out_idx] = c1_i - c11;
        c->pos_pm[out_idx] = t1_i - t11;
        c->tp_mp[out_idx] = c1_j - c11;
        c->pos_mp[out_idx] = t1_j - t11;
        c->tp_mm[out_idx] = c->n_c - c1_i - c1_j + c11;
        c->pos_mm[out_idx] = c->N - t1_i - t1_j + t11;
        out_idx++;
    }
}

/* Helper: copy & sanitize [M, W_in] and [W_in] uint64 bitmasks into [M, W_act] and [W_act]
 * with all trailing padding bits (bit >= N) strictly masked to 0!
 */
static void sanitize_bitmasks_u64(
    int32_t M,
    int32_t W_in,
    int32_t W_act,
    int32_t N,
    const uint64_t *masks_in,
    const uint64_t *cmask_in,
    uint64_t *masks_clean,
    uint64_t *cmask_clean
) {
    if (W_act <= 0 || N <= 0) return;
    uint64_t tail_mask = (N % 64 == 0) ? ~0ULL : ((1ULL << (N % 64)) - 1ULL);
    for (int32_t w = 0; w < W_act; w++) {
        uint64_t cv = (w < W_in) ? cmask_in[w] : 0ULL;
        if (w == W_act - 1) cv &= tail_mask;
        cmask_clean[w] = cv;
    }
    for (int32_t m = 0; m < M; m++) {
        const uint64_t *src = masks_in + (int64_t)m * W_in;
        uint64_t *dst = masks_clean + (int64_t)m * W_act;
        for (int32_t w = 0; w < W_act; w++) {
            uint64_t v = (w < W_in) ? src[w] : 0ULL;
            if (w == W_act - 1) v &= tail_mask;
            dst[w] = v;
        }
    }
}

static PyObject *py_comet_pairwise_all_counts(PyObject *self, PyObject *args) {
    (void)self;
    int M, W, N, n_threads;
    PyObject *o_masks, *o_cmask;
    PyObject *o_tpp, *o_ppp, *o_tpm, *o_ppm, *o_tmp, *o_pmp, *o_tmm, *o_pmm;
    if (!PyArg_ParseTuple(args, "iiiOOiOOOOOOOO",
                          &M, &W, &N, &o_masks, &o_cmask, &n_threads,
                          &o_tpp, &o_ppp, &o_tpm, &o_ppm, &o_tmp, &o_pmp, &o_tmm, &o_pmm)) {
        return NULL;
    }
    int64_t n_pairs = (int64_t)M * (M - 1) / 2;
    Py_ssize_t pair_bytes = (Py_ssize_t)n_pairs * (Py_ssize_t)sizeof(int32_t);
    Py_buffer b_m = {0}, b_cm = {0};
    Py_buffer b_1 = {0}, b_2 = {0}, b_3 = {0}, b_4 = {0}, b_5 = {0}, b_6 = {0}, b_7 = {0}, b_8 = {0};

    if (get_ro_buf(o_masks, &b_m, (Py_ssize_t)M * W * (Py_ssize_t)sizeof(uint64_t), "masks_u64") < 0) return NULL;
    if (get_ro_buf(o_cmask, &b_cm, (Py_ssize_t)W * (Py_ssize_t)sizeof(uint64_t), "c_mask_u64") < 0) goto fail;
    if (get_rw_buf(o_tpp, &b_1, pair_bytes, "tp_pp") < 0) goto fail;
    if (get_rw_buf(o_ppp, &b_2, pair_bytes, "pos_pp") < 0) goto fail;
    if (get_rw_buf(o_tpm, &b_3, pair_bytes, "tp_pm") < 0) goto fail;
    if (get_rw_buf(o_ppm, &b_4, pair_bytes, "pos_pm") < 0) goto fail;
    if (get_rw_buf(o_tmp, &b_5, pair_bytes, "tp_mp") < 0) goto fail;
    if (get_rw_buf(o_pmp, &b_6, pair_bytes, "pos_mp") < 0) goto fail;
    if (get_rw_buf(o_tmm, &b_7, pair_bytes, "tp_mm") < 0) goto fail;
    if (get_rw_buf(o_pmm, &b_8, pair_bytes, "pos_mm") < 0) goto fail;

    int W_act = (N > 0) ? ((N + 63) / 64) : 0;
    size_t mw_act = (size_t)(M > 0 ? M : 1) * (size_t)(W_act > 0 ? W_act : 1);
    uint64_t *clean_masks = (uint64_t *)calloc(mw_act, sizeof(uint64_t));
    uint64_t *clean_cmask = (uint64_t *)calloc((size_t)(W_act > 0 ? W_act : 1), sizeof(uint64_t));
    int32_t *c_words = (int32_t *)malloc((size_t)(W_act > 0 ? W_act : 1) * sizeof(int32_t));
    int32_t *t1 = (int32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(int32_t));
    int32_t *c1 = (int32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(int32_t));
    if (!clean_masks || !clean_cmask || !c_words || !t1 || !c1) {
        free(clean_masks); free(clean_cmask); free(c_words); free(t1); free(c1);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    sanitize_bitmasks_u64(M, W, W_act, N, (const uint64_t *)b_m.buf, (const uint64_t *)b_cm.buf,
                          clean_masks, clean_cmask);
    int32_t n_c = 0;
    int32_t n_cw = 0;
    for (int32_t w = 0; w < W_act; w++) {
        uint64_t cw_val = clean_cmask[w];
        if (cw_val != 0ULL) {
            c_words[n_cw++] = w;
            n_c += sm_popcnt64(cw_val);
        }
    }
    for (int32_t m = 0; m < M; m++) {
        const uint64_t *mm = clean_masks + (int64_t)m * W_act;
        int32_t s_t = 0;
        int32_t s_c = 0;
        for (int32_t w = 0; w < W_act; w++) {
            s_t += sm_popcnt64(mm[w]);
        }
        for (int32_t cw = 0; cw < n_cw; cw++) {
            int32_t w = c_words[cw];
            s_c += sm_popcnt64(clean_cmask[w] & mm[w]);
        }
        t1[m] = s_t;
        c1[m] = s_c;
    }
    pair_all_ctx ctx = {
        .M = M, .W = W_act, .N = N, .n_c = n_c, .n_cwords = n_cw,
        .c_words = c_words, .masks_u64 = clean_masks, .c_mask_u64 = clean_cmask,
        .t1 = t1, .c1 = c1,
        .tp_pp = (int32_t *)b_1.buf, .pos_pp = (int32_t *)b_2.buf,
        .tp_pm = (int32_t *)b_3.buf, .pos_pm = (int32_t *)b_4.buf,
        .tp_mp = (int32_t *)b_5.buf, .pos_mp = (int32_t *)b_6.buf,
        .tp_mm = (int32_t *)b_7.buf, .pos_mm = (int32_t *)b_8.buf,
    };
    if (M > 1) {
        sm_parallel_for(M - 1, n_threads, 4, pair_all_worker, &ctx);
    }
    free(clean_masks); free(clean_cmask); free(c_words); free(t1); free(c1);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_m); PyBuffer_Release(&b_cm);
    PyBuffer_Release(&b_1); PyBuffer_Release(&b_2); PyBuffer_Release(&b_3); PyBuffer_Release(&b_4);
    PyBuffer_Release(&b_5); PyBuffer_Release(&b_6); PyBuffer_Release(&b_7); PyBuffer_Release(&b_8);
    Py_RETURN_NONE;

fail:
    if (b_m.buf) PyBuffer_Release(&b_m);
    if (b_cm.buf) PyBuffer_Release(&b_cm);
    if (b_1.buf) PyBuffer_Release(&b_1);
    if (b_2.buf) PyBuffer_Release(&b_2);
    if (b_3.buf) PyBuffer_Release(&b_3);
    if (b_4.buf) PyBuffer_Release(&b_4);
    if (b_5.buf) PyBuffer_Release(&b_5);
    if (b_6.buf) PyBuffer_Release(&b_6);
    if (b_7.buf) PyBuffer_Release(&b_7);
    if (b_8.buf) PyBuffer_Release(&b_8);
    return NULL;
}

/* Branch-and-bound top-K gate scanner across 1-, 2-, and 3-gene boolean gates */
typedef struct {
    double log_p;
    int32_t tp;
    int32_t fp;
    int32_t g1;
    int32_t g2;
    int32_t g3;
    int8_t comb_sz;
    uint8_t gate_bits; /* bit d = 1 means '+', 0 means '-' */
} gate_hit;

/* Strict total order over candidate hits so parallel thread heap merges are 100% deterministic */
static inline int hit_better(const gate_hit *a, const gate_hit *b) {
    if (a->log_p != b->log_p) return a->log_p < b->log_p;
    if (a->comb_sz != b->comb_sz) return a->comb_sz < b->comb_sz;
    if (a->fp != b->fp) return a->fp < b->fp;
    if (a->tp != b->tp) return a->tp > b->tp;
    if (a->g1 != b->g1) return a->g1 < b->g1;
    if (a->g2 != b->g2) return a->g2 < b->g2;
    if (a->g3 != b->g3) return a->g3 < b->g3;
    return a->gate_bits > b->gate_bits;
}

typedef struct {
    gate_hit *buf;
    int32_t cap;
    int32_t len;
    int32_t worst_idx;
    double worst_lp;
} topk_heap;

static inline void topk_push(topk_heap *h, gate_hit cand) {
    if (h->cap <= 0) return;
    if (h->len < h->cap) {
        h->buf[h->len++] = cand;
        if (h->len == h->cap) {
            int32_t wi = 0;
            for (int32_t i = 1; i < h->cap; i++) {
                if (hit_better(&h->buf[wi], &h->buf[i])) wi = i;
            }
            h->worst_idx = wi;
            h->worst_lp = h->buf[wi].log_p;
        }
        return;
    }
    if (hit_better(&cand, &h->buf[h->worst_idx])) {
        h->buf[h->worst_idx] = cand;
        int32_t wi = 0;
        for (int32_t i = 1; i < h->cap; i++) {
            if (hit_better(&h->buf[wi], &h->buf[i])) wi = i;
        }
        h->worst_idx = wi;
        h->worst_lp = h->buf[wi].log_p;
    }
}

typedef struct {
    int32_t M;
    int32_t W;
    int32_t N;
    int32_t n_c;
    int32_t min_tp;
    int32_t n_cwords;
    const int32_t *c_words;
    const uint64_t *masks_u64;
    const uint64_t *c_mask_u64;
    const int32_t *t1;
    const int32_t *c1;
    const double *log_fact;
    topk_heap *tls_heaps;
} scan_pair_ctx;

static void scan_pair_worker(void *vctx, int64_t i64, int tid) {
    scan_pair_ctx *c = (scan_pair_ctx *)vctx;
    topk_heap *h = &c->tls_heaps[tid];
    int32_t i = (int32_t)i64;
    int32_t M = c->M;
    int32_t W = c->W;
    int32_t N = c->N;
    int32_t n_c = c->n_c;
    int32_t min_tp = c->min_tp;
    const double *lf = c->log_fact;
    const uint64_t *mi = c->masks_u64 + (int64_t)i * W;
    int32_t t1_i = c->t1[i];
    int32_t c1_i = c->c1[i];

    for (int32_t j = i + 1; j < M; j++) {
        const uint64_t *mj = c->masks_u64 + (int64_t)j * W;
        int32_t c11 = 0;
        for (int32_t cw = 0; cw < c->n_cwords; cw++) {
            int32_t w = c->c_words[cw];
            c11 += sm_popcnt64(c->c_mask_u64[w] & mi[w] & mj[w]);
        }
        int32_t c1_j = c->c1[j];
        int32_t tp_arr[4] = {
            c11,                      /* -- wait: gate_bits: 3=++, 1=+-, 2=-+, 0=-- */
            c1_i - c11,
            c1_j - c11,
            n_c - c1_i - c1_j + c11
        };
        /* Note on gate_bits encoding: bit 0 = sign of g1 (1='+', 0='-'), bit 1 = sign of g2 (1='+', 0='-') */
        static const uint8_t gbits[4] = { 3, 1, 2, 0 };

        /* Branch-and-bound check using exact O(1) zero-FP hypergeometric lower bound BEFORE scanning W words! */
        double cur_worst = h->worst_lp;
        int any_viable = 0;
        for (int q = 0; q < 4; q++) {
            if (tp_arr[q] >= min_tp) {
                if (h->len < h->cap || hg_lb_zero_fp(tp_arr[q], n_c, N, lf) <= cur_worst + 1e-12) {
                    any_viable = 1;
                    break;
                }
            }
        }
        if (!any_viable) continue;

        int32_t t11 = 0;
        for (int32_t w = 0; w < W; w++) {
            t11 += sm_popcnt64(mi[w] & mj[w]);
        }
        int32_t t1_j = c->t1[j];
        int32_t pos_arr[4] = {
            t11,
            t1_i - t11,
            t1_j - t11,
            N - t1_i - t1_j + t11
        };

        for (int q = 0; q < 4; q++) {
            int32_t tp = tp_arr[q];
            int32_t pos = pos_arr[q];
            if (tp >= min_tp && pos > 0 && pos < N) {
                double lp = hg_log_pval(tp, pos, n_c, N, lf);
                if (lp < 0.0 && (h->len < h->cap || lp <= h->worst_lp + 1e-12)) {
                    gate_hit gh = {
                        .log_p = lp, .tp = tp, .fp = pos - tp,
                        .g1 = i, .g2 = j, .g3 = -1,
                        .comb_sz = 2, .gate_bits = gbits[q]
                    };
                    topk_push(h, gh);
                }
            }
        }
    }
}

static PyObject *py_comet_scan_cluster_gates(PyObject *self, PyObject *args) {
    (void)self;
    int M, W, N, max_comb, top_k, max_trip_cand, n_threads;
    double xl_min_pct;
    PyObject *o_masks, *o_cmask;
    PyObject *o_g1, *o_g2, *o_g3, *o_csz, *o_gb, *o_tp, *o_fp, *o_lp;
    if (!PyArg_ParseTuple(args, "iiiOOiidiiOOOOOOOO",
                          &M, &W, &N, &o_masks, &o_cmask,
                          &max_comb, &top_k, &xl_min_pct, &max_trip_cand, &n_threads,
                          &o_g1, &o_g2, &o_g3, &o_csz, &o_gb, &o_tp, &o_fp, &o_lp)) {
        return NULL;
    }

    Py_buffer b_m = {0}, b_cm = {0};
    Py_buffer b_g1 = {0}, b_g2 = {0}, b_g3 = {0}, b_csz = {0}, b_gb = {0}, b_tp = {0}, b_fp = {0}, b_lp = {0};
    Py_ssize_t k_i32 = (Py_ssize_t)top_k * (Py_ssize_t)sizeof(int32_t);
    Py_ssize_t k_f64 = (Py_ssize_t)top_k * (Py_ssize_t)sizeof(double);
    if (get_ro_buf(o_masks, &b_m, (Py_ssize_t)M * W * (Py_ssize_t)sizeof(uint64_t), "masks_u64") < 0) return NULL;
    if (get_ro_buf(o_cmask, &b_cm, (Py_ssize_t)W * (Py_ssize_t)sizeof(uint64_t), "c_mask_u64") < 0) goto fail;
    if (get_rw_buf(o_g1, &b_g1, k_i32, "out_g1") < 0) goto fail;
    if (get_rw_buf(o_g2, &b_g2, k_i32, "out_g2") < 0) goto fail;
    if (get_rw_buf(o_g3, &b_g3, k_i32, "out_g3") < 0) goto fail;
    if (get_rw_buf(o_csz, &b_csz, k_i32, "out_comb_sz") < 0) goto fail;
    if (get_rw_buf(o_gb, &b_gb, k_i32, "out_gate_bits") < 0) goto fail;
    if (get_rw_buf(o_tp, &b_tp, k_i32, "out_tp") < 0) goto fail;
    if (get_rw_buf(o_fp, &b_fp, k_i32, "out_fp") < 0) goto fail;
    if (get_rw_buf(o_lp, &b_lp, k_f64, "out_logp") < 0) goto fail;

    int nt = n_threads < 1 ? 1 : (n_threads > 32 ? 32 : n_threads);
    int W_act = (N > 0) ? ((N + 63) / 64) : 0;
    size_t mw_act = (size_t)(M > 0 ? M : 1) * (size_t)(W_act > 0 ? W_act : 1);
    uint64_t *clean_masks = (uint64_t *)calloc(mw_act, sizeof(uint64_t));
    uint64_t *clean_cmask = (uint64_t *)calloc((size_t)(W_act > 0 ? W_act : 1), sizeof(uint64_t));
    int32_t *c_words = (int32_t *)malloc((size_t)(W_act > 0 ? W_act : 1) * sizeof(int32_t));
    int32_t *t1 = (int32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(int32_t));
    int32_t *c1 = (int32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(int32_t));
    double *lf = build_log_fact(N);
    topk_heap tls_heaps[32] = {{0}};
    int mem_err = (!clean_masks || !clean_cmask || !c_words || !t1 || !c1 || !lf);
    for (int t = 0; t < nt && !mem_err; t++) {
        tls_heaps[t].buf = (gate_hit *)malloc((size_t)(top_k > 0 ? top_k : 1) * sizeof(gate_hit));
        if (!tls_heaps[t].buf) mem_err = 1;
        tls_heaps[t].cap = top_k;
        tls_heaps[t].len = 0;
        tls_heaps[t].worst_idx = 0;
        tls_heaps[t].worst_lp = 0.0;
    }

    int32_t n_found = 0;
    if (!mem_err && M > 0 && top_k > 0 && W_act > 0) {
        Py_BEGIN_ALLOW_THREADS
        sanitize_bitmasks_u64(M, W, W_act, N, (const uint64_t *)b_m.buf, (const uint64_t *)b_cm.buf,
                              clean_masks, clean_cmask);
        const uint64_t *masks = clean_masks;
        const uint64_t *cmask = clean_cmask;
        int32_t n_c = 0;
        int32_t n_cw = 0;
        for (int32_t w = 0; w < W_act; w++) {
            uint64_t v = cmask[w];
            if (v != 0ULL) {
                c_words[n_cw++] = w;
                n_c += sm_popcnt64(v);
            }
        }
        int32_t min_tp = (int32_t)ceil(xl_min_pct * (double)n_c - 1e-12);
        if (min_tp < 1) min_tp = 1;

        /* 1-gene gates (+ and -) */
        for (int32_t m = 0; m < M; m++) {
            const uint64_t *mm = masks + (int64_t)m * W_act;
            int32_t s_t = 0;
            int32_t s_c = 0;
            for (int32_t w = 0; w < W_act; w++) {
                s_t += sm_popcnt64(mm[w]);
            }
            for (int32_t cw = 0; cw < n_cw; cw++) {
                int32_t w = c_words[cw];
                s_c += sm_popcnt64(cmask[w] & mm[w]);
            }
            t1[m] = s_t;
            c1[m] = s_c;

            /* g+ */
            if (s_c >= min_tp && s_t > 0 && s_t < N) {
                double lp = hg_log_pval(s_c, s_t, n_c, N, lf);
                if (lp < 0.0) {
                    gate_hit gh = { .log_p = lp, .tp = s_c, .fp = s_t - s_c, .g1 = m, .g2 = -1, .g3 = -1, .comb_sz = 1, .gate_bits = 1 };
                    topk_push(&tls_heaps[0], gh);
                }
            }
            /* g- */
            int32_t tp_n = n_c - s_c;
            int32_t pos_n = N - s_t;
            if (tp_n >= min_tp && pos_n > 0 && pos_n < N) {
                double lp = hg_log_pval(tp_n, pos_n, n_c, N, lf);
                if (lp < 0.0) {
                    gate_hit gh = { .log_p = lp, .tp = tp_n, .fp = pos_n - tp_n, .g1 = m, .g2 = -1, .g3 = -1, .comb_sz = 1, .gate_bits = 0 };
                    topk_push(&tls_heaps[0], gh);
                }
            }
        }

        /* Seed worker heaps with singleton baseline so branch-and-bound prunes immediately! */
        for (int t = 1; t < nt; t++) {
            for (int32_t i = 0; i < tls_heaps[0].len; i++) {
                topk_push(&tls_heaps[t], tls_heaps[0].buf[i]);
            }
        }

        /* 2-gene gates (all M*(M-1)/2 pairs x 4 gates) */
        if (max_comb >= 2 && M >= 2) {
            scan_pair_ctx pctx = {
                .M = M, .W = W_act, .N = N, .n_c = n_c, .min_tp = min_tp,
                .n_cwords = n_cw, .c_words = c_words, .masks_u64 = masks,
                .c_mask_u64 = cmask, .t1 = t1, .c1 = c1, .log_fact = lf,
                .tls_heaps = tls_heaps
            };
            sm_parallel_for(M - 1, nt, 4, scan_pair_worker, &pctx);
        }

        /* Merge worker heaps into heap 0 (deduplicating singleton seeds) */
        topk_heap merged;
        merged.buf = (gate_hit *)malloc((size_t)top_k * sizeof(gate_hit));
        merged.cap = top_k;
        merged.len = 0;
        merged.worst_idx = 0;
        merged.worst_lp = 0.0;

        if (merged.buf) {
            for (int t = 0; t < nt; t++) {
                for (int32_t i = 0; i < tls_heaps[t].len; i++) {
                    gate_hit cand = tls_heaps[t].buf[i];
                    if (t > 0 && cand.comb_sz == 1) continue;
                    topk_push(&merged, cand);
                }
            }

            /* 3-gene gates (pruned M' <= max_trip_cand triplets x 8 gates via inclusion-exclusion) */
            if (max_comb >= 3 && M >= 3) {
                int32_t Mp = M < max_trip_cand ? M : max_trip_cand;
                int32_t *t2 = (int32_t *)calloc((size_t)Mp * (size_t)Mp, sizeof(int32_t));
                int32_t *c2 = (int32_t *)calloc((size_t)Mp * (size_t)Mp, sizeof(int32_t));
                uint64_t *m12 = (uint64_t *)malloc((size_t)W_act * sizeof(uint64_t));
                if (t2 && c2 && m12) {
                    for (int32_t i = 0; i < Mp; i++) {
                        const uint64_t *mi = masks + (int64_t)i * W_act;
                        for (int32_t j = i + 1; j < Mp; j++) {
                            const uint64_t *mj = masks + (int64_t)j * W_act;
                            int32_t s_c = 0, s_t = 0;
                            for (int32_t cw = 0; cw < n_cw; cw++) {
                                int32_t w = c_words[cw];
                                s_c += sm_popcnt64(cmask[w] & mi[w] & mj[w]);
                            }
                            for (int32_t w = 0; w < W_act; w++) {
                                s_t += sm_popcnt64(mi[w] & mj[w]);
                            }
                            c2[i * Mp + j] = s_c;
                            t2[i * Mp + j] = s_t;
                        }
                    }

                    static const uint8_t gb3[8] = { 7, 3, 5, 6, 1, 2, 4, 0 };
                    for (int32_t i = 0; i < Mp - 2; i++) {
                        const uint64_t *mi = masks + (int64_t)i * W_act;
                        for (int32_t j = i + 1; j < Mp - 1; j++) {
                            const uint64_t *mj = masks + (int64_t)j * W_act;
                            for (int32_t w = 0; w < W_act; w++) m12[w] = mi[w] & mj[w];
                            int32_t c_ij = c2[i * Mp + j];
                            int32_t t_ij = t2[i * Mp + j];

                            for (int32_t k = j + 1; k < Mp; k++) {
                                const uint64_t *mk = masks + (int64_t)k * W_act;
                                int32_t c111 = 0;
                                for (int32_t cw = 0; cw < n_cw; cw++) {
                                    int32_t w = c_words[cw];
                                    c111 += sm_popcnt64(cmask[w] & m12[w] & mk[w]);
                                }
                                int32_t c_ik = c2[i * Mp + k];
                                int32_t c_jk = c2[j * Mp + k];
                                int32_t tp3[8] = {
                                    c111,                                         /* +++ (7) */
                                    c_ij - c111,                                  /* ++- (3) */
                                    c_ik - c111,                                  /* +-+ (5) */
                                    c_jk - c111,                                  /* -++ (6) */
                                    c1[i] - c_ij - c_ik + c111,                   /* +-- (1) */
                                    c1[j] - c_ij - c_jk + c111,                   /* -+- (2) */
                                    c1[k] - c_ik - c_jk + c111,                   /* --+ (4) */
                                    n_c - c1[i] - c1[j] - c1[k] + c_ij + c_ik + c_jk - c111 /* --- (0) */
                                };
                                int viable = 0;
                                for (int q = 0; q < 8; q++) {
                                    if (tp3[q] >= min_tp && (merged.len < merged.cap || hg_lb_zero_fp(tp3[q], n_c, N, lf) <= merged.worst_lp + 1e-12)) {
                                        viable = 1;
                                        break;
                                    }
                                }
                                if (!viable) continue;

                                int32_t t111 = 0;
                                for (int32_t w = 0; w < W_act; w++) {
                                    t111 += sm_popcnt64(m12[w] & mk[w]);
                                }
                                int32_t t_ik = t2[i * Mp + k];
                                int32_t t_jk = t2[j * Mp + k];
                                int32_t pos3[8] = {
                                    t111,
                                    t_ij - t111,
                                    t_ik - t111,
                                    t_jk - t111,
                                    t1[i] - t_ij - t_ik + t111,
                                    t1[j] - t_ij - t_jk + t111,
                                    t1[k] - t_ik - t_jk + t111,
                                    N - t1[i] - t1[j] - t1[k] + t_ij + t_ik + t_jk - t111
                                };
                                for (int q = 0; q < 8; q++) {
                                    int32_t tp = tp3[q];
                                    int32_t pos = pos3[q];
                                    if (tp >= min_tp && pos > 0 && pos < N) {
                                        double lp = hg_log_pval(tp, pos, n_c, N, lf);
                                        if (lp < 0.0 && (merged.len < merged.cap || lp <= merged.worst_lp + 1e-12)) {
                                            gate_hit gh = {
                                                .log_p = lp, .tp = tp, .fp = pos - tp,
                                                .g1 = i, .g2 = j, .g3 = k,
                                                .comb_sz = 3, .gate_bits = gb3[q]
                                            };
                                            topk_push(&merged, gh);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                free(t2); free(c2); free(m12);
            }

            /* Sort merged hits best-first */
            n_found = merged.len;
            for (int32_t i = 1; i < n_found; i++) {
                gate_hit key = merged.buf[i];
                int32_t j = i - 1;
                while (j >= 0 && hit_better(&key, &merged.buf[j])) {
                    merged.buf[j + 1] = merged.buf[j];
                    j--;
                }
                merged.buf[j + 1] = key;
            }
            int32_t *og1 = (int32_t *)b_g1.buf;
            int32_t *og2 = (int32_t *)b_g2.buf;
            int32_t *og3 = (int32_t *)b_g3.buf;
            int32_t *ocsz = (int32_t *)b_csz.buf;
            int32_t *ogb = (int32_t *)b_gb.buf;
            int32_t *otp = (int32_t *)b_tp.buf;
            int32_t *ofp = (int32_t *)b_fp.buf;
            double *olp = (double *)b_lp.buf;
            for (int32_t i = 0; i < n_found; i++) {
                og1[i] = merged.buf[i].g1;
                og2[i] = merged.buf[i].g2;
                og3[i] = merged.buf[i].g3;
                ocsz[i] = merged.buf[i].comb_sz;
                ogb[i] = merged.buf[i].gate_bits;
                otp[i] = merged.buf[i].tp;
                ofp[i] = merged.buf[i].fp;
                olp[i] = merged.buf[i].log_p;
            }
            free(merged.buf);
        } else {
            mem_err = 1;
        }
        Py_END_ALLOW_THREADS
    }

    for (int t = 0; t < nt; t++) free(tls_heaps[t].buf);
    free(clean_masks); free(clean_cmask); free(c_words); free(t1); free(c1); free(lf);

    PyBuffer_Release(&b_m); PyBuffer_Release(&b_cm);
    PyBuffer_Release(&b_g1); PyBuffer_Release(&b_g2); PyBuffer_Release(&b_g3);
    PyBuffer_Release(&b_csz); PyBuffer_Release(&b_gb); PyBuffer_Release(&b_tp);
    PyBuffer_Release(&b_fp); PyBuffer_Release(&b_lp);
    if (mem_err) return PyErr_NoMemory();
    return PyLong_FromLong(n_found);

fail:
    if (b_m.buf) PyBuffer_Release(&b_m);
    if (b_cm.buf) PyBuffer_Release(&b_cm);
    if (b_g1.buf) PyBuffer_Release(&b_g1);
    if (b_g2.buf) PyBuffer_Release(&b_g2);
    if (b_g3.buf) PyBuffer_Release(&b_g3);
    if (b_csz.buf) PyBuffer_Release(&b_csz);
    if (b_gb.buf) PyBuffer_Release(&b_gb);
    if (b_tp.buf) PyBuffer_Release(&b_tp);
    if (b_fp.buf) PyBuffer_Release(&b_fp);
    if (b_lp.buf) PyBuffer_Release(&b_lp);
    return NULL;
}

/* =========================================================================================
 * 2. NS-Forest & Spapros Kernels: Sparse Cluster Medians, Column Quantiles, & Histogram RF
 * ========================================================================================= */

typedef struct {
    int32_t N;
    int32_t M;
    int32_t K;
    const int64_t *col_ptr;
    const int32_t *csc_row;
    const double *csc_val;
    const int32_t *clusters;
    const int32_t *clust_sizes;
    const uint8_t *active_kg; /* [K, M] */
    double *medians_out;      /* [K, M] */
} med_ctx;

static void cluster_median_col_worker(void *vctx, int64_t g64, int tid) {
    (void)tid;
    med_ctx *c = (med_ctx *)vctx;
    int32_t g = (int32_t)g64;
    int32_t K = c->K;
    int32_t M = c->M;
    int64_t p0 = c->col_ptr[g];
    int64_t p1 = c->col_ptr[g + 1];
    int32_t nnz_g = (int32_t)(p1 - p0);
    if (nnz_g == 0) return;

    int32_t stack_cnt[64];
    int32_t stack_off[65];
    int32_t *cnt = K <= 64 ? stack_cnt : (int32_t *)calloc((size_t)K, sizeof(int32_t));
    int32_t *off = K <= 64 ? stack_off : (int32_t *)malloc((size_t)(K + 1) * sizeof(int32_t));
    double *buf = (double *)malloc((size_t)nnz_g * sizeof(double));
    if (!cnt || !off || !buf) {
        if (K > 64) { free(cnt); free(off); }
        free(buf);
        return;
    }
    if (K <= 64) memset(cnt, 0, (size_t)K * sizeof(int32_t));

    for (int64_t p = p0; p < p1; p++) {
        int32_t k = c->clusters[c->csc_row[p]];
        if (k >= 0 && k < K && c->active_kg[(int64_t)k * M + g]) {
            cnt[k]++;
        }
    }
    off[0] = 0;
    for (int32_t k = 0; k < K; k++) {
        off[k + 1] = off[k] + cnt[k];
        cnt[k] = off[k];
    }
    for (int64_t p = p0; p < p1; p++) {
        int32_t k = c->clusters[c->csc_row[p]];
        if (k >= 0 && k < K && c->active_kg[(int64_t)k * M + g]) {
            double v = c->csc_val[p];
            if (v > 0.0) {
                buf[cnt[k]++] = v;
            }
        }
    }

    for (int32_t k = 0; k < K; k++) {
        if (!c->active_kg[(int64_t)k * M + g]) continue;
        int32_t n_k = c->clust_sizes[k];
        int32_t m_pos = cnt[k] - off[k];
        if (n_k <= 0 || m_pos < (n_k + 1) / 2) {
            c->medians_out[(int64_t)k * M + g] = 0.0;
            continue;
        }
        double *sub = buf + off[k];
        int32_t z = n_k - m_pos;
        if (n_k & 1) {
            int32_t mid = n_k / 2;
            c->medians_out[(int64_t)k * M + g] = (mid < z) ? 0.0 : quickselect_f64(sub, m_pos, mid - z);
        } else {
            int32_t lo = n_k / 2 - 1;
            int32_t hi = n_k / 2;
            double v_hi = quickselect_f64(sub, m_pos, hi - z);
            double v_lo = 0.0;
            if (lo >= z) {
                /* After quickselect at hi - z, elements 0 .. hi - z - 1 are <= v_hi! Max of left slice is exact lo - z! */
                double mx = sub[0];
                for (int32_t i = 1; i < hi - z; i++) {
                    if (sub[i] > mx) mx = sub[i];
                }
                v_lo = mx;
            }
            c->medians_out[(int64_t)k * M + g] = 0.5 * (v_lo + v_hi);
        }
    }

    if (K > 64) { free(cnt); free(off); }
    free(buf);
}

static PyObject *py_csr_cluster_medians(PyObject *self, PyObject *args) {
    (void)self;
    int N, M, K, n_threads;
    PyObject *o_ip, *o_idx, *o_dat, *o_cl, *o_act, *o_med;
    if (!PyArg_ParseTuple(args, "iiiOOOOOiO", &N, &M, &K, &o_ip, &o_idx, &o_dat, &o_cl, &o_act, &n_threads, &o_med)) {
        return NULL;
    }
    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_cl = {0}, b_act = {0}, b_med = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[N];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(double), "data") < 0) goto fail;
    if (get_ro_buf(o_cl, &b_cl, (Py_ssize_t)N * (Py_ssize_t)sizeof(int32_t), "clusters") < 0) goto fail;
    if (get_ro_buf(o_act, &b_act, (Py_ssize_t)K * M * (Py_ssize_t)sizeof(uint8_t), "active_kg") < 0) goto fail;
    if (get_rw_buf(o_med, &b_med, (Py_ssize_t)K * M * (Py_ssize_t)sizeof(double), "medians_out") < 0) goto fail;

    int64_t *col_ptr = (int64_t *)calloc((size_t)(M + 1), sizeof(int64_t));
    int32_t *csc_row = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    double *csc_val = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int32_t *clust_sizes = (int32_t *)calloc((size_t)(K > 0 ? K : 1), sizeof(int32_t));
    int64_t *head = (int64_t *)malloc((size_t)(M + 1) * sizeof(int64_t));
    if (!col_ptr || !csc_row || !csc_val || !clust_sizes || !head) {
        free(col_ptr); free(csc_row); free(csc_val); free(clust_sizes); free(head);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    const int64_t *indptr = (const int64_t *)b_ip.buf;
    const int32_t *indices = (const int32_t *)b_idx.buf;
    const double *data = (const double *)b_dat.buf;
    const int32_t *clusters = (const int32_t *)b_cl.buf;

    for (int32_t r = 0; r < N; r++) {
        int32_t k = clusters[r];
        if (k >= 0 && k < K) clust_sizes[k]++;
    }
    for (int64_t p = 0; p < nnz; p++) col_ptr[indices[p] + 1]++;
    for (int32_t g = 0; g < M; g++) col_ptr[g + 1] += col_ptr[g];
    memcpy(head, col_ptr, (size_t)(M + 1) * sizeof(int64_t));
    for (int32_t r = 0; r < N; r++) {
        for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
            int32_t c_col = indices[p];
            int64_t dst = head[c_col]++;
            csc_row[dst] = r;
            csc_val[dst] = data[p];
        }
    }
    memset(b_med.buf, 0, (size_t)K * (size_t)M * sizeof(double));
    med_ctx ctx = {
        .N = N, .M = M, .K = K,
        .col_ptr = col_ptr, .csc_row = csc_row, .csc_val = csc_val,
        .clusters = clusters, .clust_sizes = clust_sizes,
        .active_kg = (const uint8_t *)b_act.buf,
        .medians_out = (double *)b_med.buf
    };
    sm_parallel_for(M, n_threads, 8, cluster_median_col_worker, &ctx);

    free(col_ptr); free(csc_row); free(csc_val); free(clust_sizes); free(head);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_cl); PyBuffer_Release(&b_act); PyBuffer_Release(&b_med);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_cl.buf) PyBuffer_Release(&b_cl);
    if (b_act.buf) PyBuffer_Release(&b_act);
    if (b_med.buf) PyBuffer_Release(&b_med);
    return NULL;
}

/* Exact sparse column upper quantile (e.g. q = 0.99 for Spapros optical crowding) */
typedef struct {
    int32_t N;
    int32_t M;
    double q;
    const int64_t *col_ptr;
    const double *csc_val;
    double *q_out;
} quantile_ctx;

static void col_quantile_worker(void *vctx, int64_t g64, int tid) {
    (void)tid;
    quantile_ctx *c = (quantile_ctx *)vctx;
    int32_t g = (int32_t)g64;
    int32_t N = c->N;
    if (N <= 0) { c->q_out[g] = 0.0; return; }
    int64_t p0 = c->col_ptr[g];
    int64_t p1 = c->col_ptr[g + 1];
    int32_t m_pos = 0;
    double *buf = (double *)malloc((size_t)((p1 - p0) > 0 ? (p1 - p0) : 1) * sizeof(double));
    if (!buf) { c->q_out[g] = 0.0; return; }
    for (int64_t p = p0; p < p1; p++) {
        if (c->csc_val[p] > 0.0) buf[m_pos++] = c->csc_val[p];
    }
    int32_t z = N - m_pos;
    double pos_f = c->q * (double)(N - 1);
    int32_t lo = (int32_t)floor(pos_f);
    int32_t hi = (int32_t)ceil(pos_f);
    double frac = pos_f - (double)lo;

    if (hi < z) {
        c->q_out[g] = 0.0;
    } else if (lo == hi) {
        c->q_out[g] = quickselect_f64(buf, m_pos, lo - z);
    } else {
        double v_hi = quickselect_f64(buf, m_pos, hi - z);
        double v_lo = 0.0;
        if (lo >= z) {
            double mx = buf[0];
            for (int32_t i = 1; i < hi - z; i++) {
                if (buf[i] > mx) mx = buf[i];
            }
            v_lo = mx;
        }
        c->q_out[g] = v_lo + frac * (v_hi - v_lo);
    }
    free(buf);
}

static PyObject *py_csr_col_quantiles(PyObject *self, PyObject *args) {
    (void)self;
    int N, M, n_threads;
    double q;
    PyObject *o_ip, *o_idx, *o_dat, *o_out;
    if (!PyArg_ParseTuple(args, "iiOOOd" "iO", &N, &M, &o_ip, &o_idx, &o_dat, &q, &n_threads, &o_out)) {
        return NULL;
    }
    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_out = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[N];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(double), "data") < 0) goto fail;
    if (get_rw_buf(o_out, &b_out, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "q_out") < 0) goto fail;

    int64_t *col_ptr = (int64_t *)calloc((size_t)(M + 1), sizeof(int64_t));
    double *csc_val = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int64_t *head = (int64_t *)malloc((size_t)(M + 1) * sizeof(int64_t));
    if (!col_ptr || !csc_val || !head) {
        free(col_ptr); free(csc_val); free(head);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    const int32_t *indices = (const int32_t *)b_idx.buf;
    const double *data = (const double *)b_dat.buf;
    for (int64_t p = 0; p < nnz; p++) col_ptr[indices[p] + 1]++;
    for (int32_t g = 0; g < M; g++) col_ptr[g + 1] += col_ptr[g];
    memcpy(head, col_ptr, (size_t)(M + 1) * sizeof(int64_t));
    for (int64_t p = 0; p < nnz; p++) {
        csc_val[head[indices[p]]++] = data[p];
    }
    quantile_ctx ctx = {
        .N = N, .M = M, .q = q, .col_ptr = col_ptr, .csc_val = csc_val, .q_out = (double *)b_out.buf
    };
    sm_parallel_for(M, n_threads, 8, col_quantile_worker, &ctx);
    free(col_ptr); free(csc_val); free(head);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat); PyBuffer_Release(&b_out);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_out.buf) PyBuffer_Release(&b_out);
    return NULL;
}

/* =========================================================================================
 * 256-Bin Sparse-Nonzero Histogram Random Forest (with Sibling = Parent - SmallerChild!)
 * Used by NS-Forest Step 2 (Gini importance) & Spapros Step 3 (OOB F1 evaluation)
 * ========================================================================================= */

typedef struct {
    int32_t feat;
    uint8_t thr_bin;
    int32_t left;
    int32_t right;
    double prob1;
} hist_tree_node;

/* Build sparse-nonzero 256-bin histograms for a slice of sample_ids[s0..s1) across all M features */
static void build_sparse_node_hist(
    const int32_t *sample_ids,
    int32_t s0,
    int32_t s1,
    const uint8_t *boot_w,
    const uint8_t *y_bin,
    const int64_t *indptr,
    const int32_t *indices,
    const uint8_t *bin_val,
    int32_t M,
    int32_t * restrict h_tot, /* [M * 256] */
    int32_t * restrict h_pos, /* [M * 256] */
    int32_t *out_w_tot,
    int32_t *out_w_pos
) {
    memset(h_tot, 0, (size_t)M * 256 * sizeof(int32_t));
    memset(h_pos, 0, (size_t)M * 256 * sizeof(int32_t));
    int32_t w_tot = 0;
    int32_t w_pos = 0;

    for (int32_t idx = s0; idx < s1; idx++) {
        int32_t r = sample_ids[idx];
        int32_t w = (int32_t)boot_w[r];
        int32_t wy = y_bin[r] ? w : 0;
        w_tot += w;
        w_pos += wy;
        int64_t p_end = indptr[r + 1];
        if (wy) {
            for (int64_t p = indptr[r]; p < p_end; p++) {
                int32_t off = (indices[p] << 8) | (int32_t)bin_val[p];
                h_tot[off] += w;
                h_pos[off] += wy;
            }
        } else {
            for (int64_t p = indptr[r]; p < p_end; p++) {
                int32_t off = (indices[p] << 8) | (int32_t)bin_val[p];
                h_tot[off] += w;
            }
        }
    }

    /* Zero-bin recovery: hist[g, 0] = n_node - sum_{b>=1} hist[g, b] */
    for (int32_t g = 0; g < M; g++) {
        int32_t *ht = h_tot + (g << 8);
        int32_t *hp = h_pos + (g << 8);
        int32_t nz_t = 0;
        int32_t nz_p = 0;
        for (int b = 1; b < 256; b++) {
            nz_t += ht[b];
            nz_p += hp[b];
        }
        ht[0] = w_tot - nz_t;
        hp[0] = w_pos - nz_p;
    }
    *out_w_tot = w_tot;
    *out_w_pos = w_pos;
}

typedef struct {
    int32_t N;
    int32_t M;
    int32_t K;
    int32_t n_trees;
    int32_t max_depth;
    int32_t mtry;
    int32_t eval_oob;
    uint64_t seed;
    const int64_t *indptr;
    const int32_t *indices;
    const uint8_t *bin_val;
    const int64_t *col_ptr;
    const int32_t *csc_row;
    const uint8_t *csc_bin;
    const int32_t *clusters;
    double *gini_out;   /* [K, M] */
    double *oob_f1_out; /* [K] */
} sparse_rf_ctx;

typedef struct {
    int32_t node_id;
    int32_t depth;
    int32_t s0;
    int32_t s1;
    int32_t w_tot;
    int32_t w_pos;
    int32_t slab_idx;
} rf_stack_frame;

static void sparse_rf_cluster_worker(void *vctx, int64_t k64, int tid) {
    (void)tid;
    sparse_rf_ctx *c = (sparse_rf_ctx *)vctx;
    int32_t k = (int32_t)k64;
    int32_t N = c->N;
    int32_t M = c->M;
    int32_t max_d = c->max_depth > 12 ? 12 : c->max_depth;
    int32_t n_slabs = max_d + 2;

    uint8_t *y_bin = (uint8_t *)malloc((size_t)N * sizeof(uint8_t));
    uint8_t *boot_w = (uint8_t *)malloc((size_t)N * sizeof(uint8_t));
    uint8_t *goes_right = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
    int32_t *sample_ids = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *tmp_part = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *feat_perm = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *slab_tot = (int32_t *)malloc((size_t)n_slabs * (size_t)M * 256 * sizeof(int32_t));
    int32_t *slab_pos = (int32_t *)malloc((size_t)n_slabs * (size_t)M * 256 * sizeof(int32_t));
    double *oob_sum = c->eval_oob ? (double *)calloc((size_t)N, sizeof(double)) : NULL;
    int32_t *oob_cnt = c->eval_oob ? (int32_t *)calloc((size_t)N, sizeof(int32_t)) : NULL;
    int32_t max_nodes = (1 << (max_d + 1)) + 4;
    hist_tree_node *nodes = c->eval_oob ? (hist_tree_node *)malloc((size_t)max_nodes * sizeof(hist_tree_node)) : NULL;
    int32_t *cell_leaf = c->eval_oob ? (int32_t *)malloc((size_t)N * sizeof(int32_t)) : NULL;
    double *g_imp = c->gini_out + (int64_t)k * M;
    memset(g_imp, 0, (size_t)M * sizeof(double));

    if (!y_bin || !boot_w || !goes_right || !sample_ids || !tmp_part || !feat_perm || !slab_tot || !slab_pos ||
        (c->eval_oob && (!oob_sum || !oob_cnt || !nodes || !cell_leaf))) {
        free(y_bin); free(boot_w); free(goes_right); free(sample_ids); free(tmp_part);
        free(feat_perm); free(slab_tot); free(slab_pos);
        free(oob_sum); free(oob_cnt); free(nodes); free(cell_leaf);
        return;
    }

    int32_t n_pos_total = 0;
    for (int32_t i = 0; i < N; i++) {
        uint8_t y = (c->clusters[i] == k) ? 1 : 0;
        y_bin[i] = y;
        n_pos_total += y;
    }
    for (int32_t g = 0; g < M; g++) feat_perm[g] = g;
    if (n_pos_total == 0 || n_pos_total == N || M == 0) {
        if (c->eval_oob) c->oob_f1_out[k] = 0.0;
        free(y_bin); free(boot_w); free(goes_right); free(sample_ids); free(tmp_part);
        free(feat_perm); free(slab_tot); free(slab_pos);
        free(oob_sum); free(oob_cnt); free(nodes); free(cell_leaf);
        return;
    }

    /* Balanced class weighting factor so rare clusters get full Gini resolution */
    double pos_weight_f = (double)(N - n_pos_total) / (double)n_pos_total;
    if (pos_weight_f < 1.0) pos_weight_f = 1.0;
    if (pos_weight_f > 32.0) pos_weight_f = 32.0;

    for (int32_t t = 0; t < c->n_trees; t++) {
        sm_rng rng;
        sm_rng_seed(&rng, c->seed ^ ((uint64_t)k * 1000003ULL + (uint64_t)t * 0x9e3779b97f4a7c15ULL));

        memset(boot_w, 0, (size_t)N * sizeof(uint8_t));
        for (int32_t i = 0; i < N; i++) {
            int32_t idx = (int32_t)(sm_rng_u64(&rng) % (uint64_t)N);
            if (boot_w[idx] < 250) boot_w[idx]++;
        }
        int32_t n_inbag = 0;
        for (int32_t i = 0; i < N; i++) {
            if (boot_w[i] > 0) sample_ids[n_inbag++] = i;
        }
        if (n_inbag < 4) continue;

        int32_t root_wt = 0, root_wp = 0;
        int32_t *h0_tot = slab_tot;
        int32_t *h0_pos = slab_pos;
        build_sparse_node_hist(sample_ids, 0, n_inbag, boot_w, y_bin,
                               c->indptr, c->indices, c->bin_val, M,
                               h0_tot, h0_pos, &root_wt, &root_wp);

        double root_wn = (double)(root_wt - root_wp) + pos_weight_f * (double)root_wp;
        if (root_wn <= 0.0) continue;

        int32_t n_nodes = 1;
        if (nodes) {
            nodes[0].feat = -1;
            nodes[0].thr_bin = 0;
            nodes[0].left = -1;
            nodes[0].right = -1;
            nodes[0].prob1 = (pos_weight_f * (double)root_wp) / root_wn;
        }

        rf_stack_frame stack[32];
        int sp = 0;
        stack[sp++] = (rf_stack_frame){
            .node_id = 0, .depth = 0, .s0 = 0, .s1 = n_inbag,
            .w_tot = root_wt, .w_pos = root_wp, .slab_idx = 0
        };

        while (sp > 0) {
            rf_stack_frame fr = stack[--sp];
            if (fr.depth >= max_d || fr.w_pos == 0 || fr.w_pos == fr.w_tot || (fr.s1 - fr.s0) < 4) {
                continue;
            }

            const int32_t *ht_node = slab_tot + (size_t)fr.slab_idx * (size_t)M * 256;
            const int32_t *hp_node = slab_pos + (size_t)fr.slab_idx * (size_t)M * 256;

            double n_neg_v = (double)(fr.w_tot - fr.w_pos);
            double n_pos_v = pos_weight_f * (double)fr.w_pos;
            double wn_v = n_neg_v + n_pos_v;
            double base_score = (n_pos_v * n_pos_v) / wn_v;

            /* Sample mtry candidate features via partial Fisher-Yates */
            int32_t mtry = c->mtry < M ? c->mtry : M;
            for (int32_t j = 0; j < mtry; j++) {
                int32_t pick = j + (int32_t)(sm_rng_u64(&rng) % (uint64_t)(M - j));
                int32_t tmp = feat_perm[j]; feat_perm[j] = feat_perm[pick]; feat_perm[pick] = tmp;
            }

            int32_t best_feat = -1;
            uint8_t best_bin = 0;
            double best_gain = 1e-12;
            int32_t best_lt = 0, best_lp = 0;

            for (int32_t j = 0; j < mtry; j++) {
                int32_t g = feat_perm[j];
                const int32_t *ht = ht_node + (g << 8);
                const int32_t *hp = hp_node + (g << 8);
                if (ht[0] == fr.w_tot) continue; /* all zeros in this node */

                int32_t cum_t = 0;
                int32_t cum_p = 0;
                for (int b = 0; b < 255; b++) {
                    cum_t += ht[b];
                    cum_p += hp[b];
                    if (cum_t == 0) continue;
                    if (cum_t == fr.w_tot) break;

                    double l_pos = pos_weight_f * (double)cum_p;
                    double l_wn = (double)(cum_t - cum_p) + l_pos;
                    double r_pos = n_pos_v - l_pos;
                    double r_wn = wn_v - l_wn;
                    double gain = (l_pos * l_pos) / l_wn + (r_pos * r_pos) / r_wn - base_score;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_feat = g;
                        best_bin = (uint8_t)b;
                        best_lt = cum_t;
                        best_lp = cum_p;
                    }
                }
            }

            if (best_feat < 0) continue;
            g_imp[best_feat] += (2.0 * best_gain) / root_wn;

            /* Partition sample_ids[s0..s1) using CSC nonzeros of best_feat (zeros ALWAYS go left!) */
            int64_t cp0 = c->col_ptr[best_feat];
            int64_t cp1 = c->col_ptr[best_feat + 1];
            for (int64_t p = cp0; p < cp1; p++) {
                if (c->csc_bin[p] > best_bin) {
                    goes_right[c->csc_row[p]] = 1;
                }
            }
            int32_t n_left = 0;
            int32_t n_right = 0;
            int32_t span = fr.s1 - fr.s0;
            for (int32_t i = fr.s0; i < fr.s1; i++) {
                int32_t r = sample_ids[i];
                if (!goes_right[r]) {
                    sample_ids[fr.s0 + n_left++] = r;
                } else {
                    tmp_part[n_right++] = r;
                }
            }
            memcpy(sample_ids + fr.s0 + n_left, tmp_part, (size_t)n_right * sizeof(int32_t));
            for (int64_t p = cp0; p < cp1; p++) {
                goes_right[c->csc_row[p]] = 0;
            }

            int32_t mid = fr.s0 + n_left;
            int32_t left_id = -1, right_id = -1;
            if (nodes && n_nodes + 2 <= max_nodes) {
                left_id = n_nodes++;
                right_id = n_nodes++;
                nodes[fr.node_id].feat = best_feat;
                nodes[fr.node_id].thr_bin = best_bin;
                nodes[fr.node_id].left = left_id;
                nodes[fr.node_id].right = right_id;

                double lw_pos = pos_weight_f * (double)best_lp;
                double lw_tot = (double)(best_lt - best_lp) + lw_pos;
                double rw_pos = n_pos_v - lw_pos;
                double rw_tot = wn_v - lw_tot;

                nodes[left_id] = (hist_tree_node){ .feat = -1, .thr_bin = 0, .left = -1, .right = -1,
                                                   .prob1 = lw_tot > 0.0 ? lw_pos / lw_tot : 0.0 };
                nodes[right_id] = (hist_tree_node){ .feat = -1, .thr_bin = 0, .left = -1, .right = -1,
                                                    .prob1 = rw_tot > 0.0 ? rw_pos / rw_tot : 0.0 };
            }

            if (fr.depth + 1 >= max_d) continue;

            int32_t rt = fr.w_tot - best_lt;
            int32_t rp = fr.w_pos - best_lp;
            int left_splits = (best_lp > 0 && best_lp < best_lt && n_left >= 4);
            int right_splits = (rp > 0 && rp < rt && n_right >= 4);
            if (!left_splits && !right_splits) continue;

            /* Sibling = Parent - SmallerChild histogram subtraction (skipping pure leaf children!) */
            int32_t child_slab = fr.depth + 1;
            int32_t *h_parent_t = slab_tot + (size_t)fr.slab_idx * (size_t)M * 256;
            int32_t *h_parent_p = slab_pos + (size_t)fr.slab_idx * (size_t)M * 256;
            int32_t *h_small_t = slab_tot + (size_t)child_slab * (size_t)M * 256;
            int32_t *h_small_p = slab_pos + (size_t)child_slab * (size_t)M * 256;
            int32_t sm_wt = 0, sm_wp = 0;
            size_t total_bins = (size_t)M * 256;

            if (left_splits && !right_splits) {
                if (n_left <= n_right) {
                    build_sparse_node_hist(sample_ids, fr.s0, mid, boot_w, y_bin,
                                           c->indptr, c->indices, c->bin_val, M,
                                           h_parent_t, h_parent_p, &sm_wt, &sm_wp);
                    stack[sp++] = (rf_stack_frame){
                        .node_id = left_id, .depth = fr.depth + 1, .s0 = fr.s0, .s1 = mid,
                        .w_tot = sm_wt, .w_pos = sm_wp, .slab_idx = fr.slab_idx
                    };
                } else {
                    build_sparse_node_hist(sample_ids, mid, fr.s1, boot_w, y_bin,
                                           c->indptr, c->indices, c->bin_val, M,
                                           h_small_t, h_small_p, &sm_wt, &sm_wp);
                    for (size_t b = 0; b < total_bins; b++) {
                        h_parent_t[b] -= h_small_t[b];
                        h_parent_p[b] -= h_small_p[b];
                    }
                    stack[sp++] = (rf_stack_frame){
                        .node_id = left_id, .depth = fr.depth + 1, .s0 = fr.s0, .s1 = mid,
                        .w_tot = fr.w_tot - sm_wt, .w_pos = fr.w_pos - sm_wp, .slab_idx = fr.slab_idx
                    };
                }
            } else if (!left_splits && right_splits) {
                if (n_right <= n_left) {
                    build_sparse_node_hist(sample_ids, mid, fr.s1, boot_w, y_bin,
                                           c->indptr, c->indices, c->bin_val, M,
                                           h_parent_t, h_parent_p, &sm_wt, &sm_wp);
                    stack[sp++] = (rf_stack_frame){
                        .node_id = right_id, .depth = fr.depth + 1, .s0 = mid, .s1 = fr.s1,
                        .w_tot = sm_wt, .w_pos = sm_wp, .slab_idx = fr.slab_idx
                    };
                } else {
                    build_sparse_node_hist(sample_ids, fr.s0, mid, boot_w, y_bin,
                                           c->indptr, c->indices, c->bin_val, M,
                                           h_small_t, h_small_p, &sm_wt, &sm_wp);
                    for (size_t b = 0; b < total_bins; b++) {
                        h_parent_t[b] -= h_small_t[b];
                        h_parent_p[b] -= h_small_p[b];
                    }
                    stack[sp++] = (rf_stack_frame){
                        .node_id = right_id, .depth = fr.depth + 1, .s0 = mid, .s1 = fr.s1,
                        .w_tot = fr.w_tot - sm_wt, .w_pos = fr.w_pos - sm_wp, .slab_idx = fr.slab_idx
                    };
                }
            } else if (n_left <= n_right) {
                build_sparse_node_hist(sample_ids, fr.s0, mid, boot_w, y_bin,
                                       c->indptr, c->indices, c->bin_val, M,
                                       h_small_t, h_small_p, &sm_wt, &sm_wp);
                for (size_t b = 0; b < total_bins; b++) {
                    h_parent_t[b] -= h_small_t[b];
                    h_parent_p[b] -= h_small_p[b];
                }
                stack[sp++] = (rf_stack_frame){
                    .node_id = right_id, .depth = fr.depth + 1, .s0 = mid, .s1 = fr.s1,
                    .w_tot = fr.w_tot - sm_wt, .w_pos = fr.w_pos - sm_wp, .slab_idx = fr.slab_idx
                };
                stack[sp++] = (rf_stack_frame){
                    .node_id = left_id, .depth = fr.depth + 1, .s0 = fr.s0, .s1 = mid,
                    .w_tot = sm_wt, .w_pos = sm_wp, .slab_idx = child_slab
                };
            } else {
                build_sparse_node_hist(sample_ids, mid, fr.s1, boot_w, y_bin,
                                       c->indptr, c->indices, c->bin_val, M,
                                       h_small_t, h_small_p, &sm_wt, &sm_wp);
                for (size_t b = 0; b < total_bins; b++) {
                    h_parent_t[b] -= h_small_t[b];
                    h_parent_p[b] -= h_small_p[b];
                }
                stack[sp++] = (rf_stack_frame){
                    .node_id = left_id, .depth = fr.depth + 1, .s0 = fr.s0, .s1 = mid,
                    .w_tot = fr.w_tot - sm_wt, .w_pos = fr.w_pos - sm_wp, .slab_idx = fr.slab_idx
                };
                stack[sp++] = (rf_stack_frame){
                    .node_id = right_id, .depth = fr.depth + 1, .s0 = mid, .s1 = fr.s1,
                    .w_tot = sm_wt, .w_pos = sm_wp, .slab_idx = child_slab
                };
            }
            (void)span;
        }

        /* Optional OOB evaluation for Spapros Step 3 */
        if (c->eval_oob && nodes && n_nodes > 0) {
            /* Route all OOB cells level-by-level using CSC nonzeros of internal nodes */
            int32_t n_oob = 0;
            for (int32_t i = 0; i < N; i++) {
                if (boot_w[i] == 0) {
                    tmp_part[n_oob++] = i;
                    cell_leaf[i] = 0;
                } else {
                    cell_leaf[i] = -1;
                }
            }
            for (int32_t nid = 0; nid < n_nodes; nid++) {
                int32_t feat = nodes[nid].feat;
                if (feat < 0) continue;
                uint8_t thr = nodes[nid].thr_bin;
                int32_t lid = nodes[nid].left;
                int32_t rid = nodes[nid].right;
                int64_t cp0 = c->col_ptr[feat];
                int64_t cp1 = c->col_ptr[feat + 1];
                for (int64_t p = cp0; p < cp1; p++) {
                    int32_t r = c->csc_row[p];
                    if (cell_leaf[r] == nid && c->csc_bin[p] > thr) {
                        cell_leaf[r] = rid;
                    }
                }
                for (int32_t oi = 0; oi < n_oob; oi++) {
                    int32_t r = tmp_part[oi];
                    if (cell_leaf[r] == nid) cell_leaf[r] = lid;
                }
            }
            for (int32_t oi = 0; oi < n_oob; oi++) {
                int32_t r = tmp_part[oi];
                oob_sum[r] += nodes[cell_leaf[r]].prob1;
                oob_cnt[r] += 1;
            }
        }
    }

    /* Normalize Gini importances */
    double imp_sum = 0.0;
    for (int32_t g = 0; g < M; g++) imp_sum += g_imp[g];
    if (imp_sum > 0.0) {
        double inv = 1.0 / imp_sum;
        for (int32_t g = 0; g < M; g++) g_imp[g] *= inv;
    }

    if (c->eval_oob) {
        int32_t tp = 0, fp = 0, fn = 0;
        for (int32_t i = 0; i < N; i++) {
            double p1 = oob_cnt[i] > 0 ? (oob_sum[i] / (double)oob_cnt[i]) : 0.0;
            int pred = (p1 >= 0.5) ? 1 : 0;
            if (pred && y_bin[i]) tp++;
            else if (pred && !y_bin[i]) fp++;
            else if (!pred && y_bin[i]) fn++;
        }
        double denom = 2.0 * (double)tp + (double)fp + (double)fn;
        c->oob_f1_out[k] = denom > 0.0 ? (2.0 * (double)tp) / denom : 0.0;
    }

    free(y_bin); free(boot_w); free(goes_right); free(sample_ids); free(tmp_part);
    free(feat_perm); free(slab_tot); free(slab_pos);
    free(oob_sum); free(oob_cnt); free(nodes); free(cell_leaf);
}

static PyObject *py_sparse_hist_rf_ovr(PyObject *self, PyObject *args) {
    (void)self;
    int N, M, K, n_trees, max_depth, eval_oob, n_threads;
    unsigned long long seed_ull;
    PyObject *o_ip, *o_idx, *o_dat, *o_cl, *o_gini, *o_f1;
    if (!PyArg_ParseTuple(args, "iiiOOOOiiKiiOO",
                          &N, &M, &K, &o_ip, &o_idx, &o_dat, &o_cl,
                          &n_trees, &max_depth, &seed_ull, &eval_oob, &n_threads,
                          &o_gini, &o_f1)) {
        return NULL;
    }

    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_cl = {0}, b_gini = {0}, b_f1 = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[N];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(double), "data") < 0) goto fail;
    if (get_ro_buf(o_cl, &b_cl, (Py_ssize_t)N * (Py_ssize_t)sizeof(int32_t), "clusters") < 0) goto fail;
    if (get_rw_buf(o_gini, &b_gini, (Py_ssize_t)K * M * (Py_ssize_t)sizeof(double), "gini_out") < 0) goto fail;
    if (get_rw_buf(o_f1, &b_f1, (Py_ssize_t)K * (Py_ssize_t)sizeof(double), "oob_f1_out") < 0) goto fail;

    uint8_t *bin_val = (uint8_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint8_t));
    int64_t *col_ptr = (int64_t *)calloc((size_t)(M + 1), sizeof(int64_t));
    int32_t *csc_row = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    uint8_t *csc_bin = (uint8_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint8_t));
    double *c_min = (double *)malloc((size_t)(M > 0 ? M : 1) * sizeof(double));
    double *c_max = (double *)malloc((size_t)(M > 0 ? M : 1) * sizeof(double));
    int64_t *head = (int64_t *)malloc((size_t)(M + 1) * sizeof(int64_t));
    if (!bin_val || !col_ptr || !csc_row || !csc_bin || !c_min || !c_max || !head) {
        free(bin_val); free(col_ptr); free(csc_row); free(csc_bin); free(c_min); free(c_max); free(head);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    const int64_t *indptr = (const int64_t *)b_ip.buf;
    const int32_t *indices = (const int32_t *)b_idx.buf;
    const double *data = (const double *)b_dat.buf;

    for (int32_t g = 0; g < M; g++) {
        c_min[g] = 1e300;
        c_max[g] = -1e300;
    }
    for (int64_t p = 0; p < nnz; p++) {
        int32_t col = indices[p];
        double v = data[p];
        if (v < c_min[col]) c_min[col] = v;
        if (v > c_max[col]) c_max[col] = v;
        col_ptr[col + 1]++;
    }
    for (int32_t g = 0; g < M; g++) {
        col_ptr[g + 1] += col_ptr[g];
        double span = c_max[g] - c_min[g];
        /* Store scale in c_max[g] */
        c_max[g] = (span > 1e-12) ? (254.0 / span) : 0.0;
    }
    memcpy(head, col_ptr, (size_t)(M + 1) * sizeof(int64_t));
    for (int32_t r = 0; r < N; r++) {
        for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
            int32_t col = indices[p];
            double v = data[p];
            uint8_t b = 0;
            if (v > 0.0) {
                int bi = 1 + (int)((v - c_min[col]) * c_max[col]);
                if (bi < 1) bi = 1;
                if (bi > 255) bi = 255;
                b = (uint8_t)bi;
            }
            bin_val[p] = b;
            int64_t dst = head[col]++;
            csc_row[dst] = r;
            csc_bin[dst] = b;
        }
    }

    int32_t mtry = (int32_t)ceil(sqrt((double)(M > 0 ? M : 1)));
    if (mtry < 1) mtry = 1;
    sparse_rf_ctx ctx = {
        .N = N, .M = M, .K = K, .n_trees = n_trees, .max_depth = max_depth,
        .mtry = mtry, .eval_oob = eval_oob, .seed = (uint64_t)seed_ull,
        .indptr = indptr, .indices = indices, .bin_val = bin_val,
        .col_ptr = col_ptr, .csc_row = csc_row, .csc_bin = csc_bin,
        .clusters = (const int32_t *)b_cl.buf,
        .gini_out = (double *)b_gini.buf,
        .oob_f1_out = (double *)b_f1.buf
    };
    sm_parallel_for(K, n_threads, 1, sparse_rf_cluster_worker, &ctx);

    free(bin_val); free(col_ptr); free(csc_row); free(csc_bin); free(c_min); free(c_max); free(head);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_cl); PyBuffer_Release(&b_gini); PyBuffer_Release(&b_f1);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_cl.buf) PyBuffer_Release(&b_cl);
    if (b_gini.buf) PyBuffer_Release(&b_gini);
    if (b_f1.buf) PyBuffer_Release(&b_f1);
    return NULL;
}

/* =========================================================================================
 * NS-Forest Step 3: Combinatorial Shallow F_beta CART Decision-Tree Barcode Evaluator
 * Evaluates all 1 .. (2^M_eval - 1) feature combinations on pre-quantized uint8[N, M_eval]
 * ========================================================================================= */

typedef struct {
    int32_t tp;
    int32_t fp;
    double prec;
} leaf_stat;

static void eval_cart_subset_rec(
    const uint8_t *X_q,
    const uint8_t *y_bin,
    int32_t M_eval,
    uint32_t feat_mask,
    int32_t *rows,
    int32_t *tmp_r,
    int32_t s0,
    int32_t s1,
    int32_t depth,
    int32_t max_depth,
    int32_t min_leaf,
    double pos_w,
    leaf_stat *leaves,
    int32_t *n_leaves
) {
    int32_t n = s1 - s0;
    int32_t n_pos = 0;
    for (int32_t i = s0; i < s1; i++) n_pos += y_bin[rows[i]];
    int32_t n_neg = n - n_pos;

    if (depth >= max_depth || n_pos == 0 || n_neg == 0 || n < 2 * min_leaf) {
        int32_t idx = (*n_leaves)++;
        leaves[idx].tp = n_pos;
        leaves[idx].fp = n_neg;
        leaves[idx].prec = n > 0 ? (double)n_pos / (double)n : 0.0;
        return;
    }

    double wp = pos_w * (double)n_pos;
    double wn = (double)n_neg + wp;
    double base = (wp * wp) / wn;

    int best_g = -1;
    uint8_t best_b = 0;
    double best_gain = 1e-12;

    int32_t ht[256];
    int32_t hp[256];
    uint32_t fm = feat_mask;
    while (fm) {
        int g = sm_ctz64((uint64_t)fm);
        fm &= fm - 1;
        memset(ht, 0, sizeof(ht));
        memset(hp, 0, sizeof(hp));
        for (int32_t i = s0; i < s1; i++) {
            int32_t r = rows[i];
            uint8_t b = X_q[(int64_t)r * M_eval + g];
            ht[b]++;
            hp[b] += y_bin[r];
        }
        if (ht[0] == n) continue;
        int32_t ct = 0, cp = 0;
        for (int b = 0; b < 255; b++) {
            ct += ht[b];
            cp += hp[b];
            if (ct < min_leaf) continue;
            if (n - ct < min_leaf) break;
            double lp = pos_w * (double)cp;
            double lw = (double)(ct - cp) + lp;
            double rp = wp - lp;
            double rw = wn - lw;
            double gain = (lp * lp) / lw + (rp * rp) / rw - base;
            if (gain > best_gain) {
                best_gain = gain;
                best_g = g;
                best_b = (uint8_t)b;
            }
        }
    }

    if (best_g < 0) {
        int32_t idx = (*n_leaves)++;
        leaves[idx].tp = n_pos;
        leaves[idx].fp = n_neg;
        leaves[idx].prec = n > 0 ? (double)n_pos / (double)n : 0.0;
        return;
    }

    int32_t nl = 0, nr = 0;
    for (int32_t i = s0; i < s1; i++) {
        int32_t r = rows[i];
        if (X_q[(int64_t)r * M_eval + best_g] <= best_b) {
            rows[s0 + nl++] = r;
        } else {
            tmp_r[nr++] = r;
        }
    }
    memcpy(rows + s0 + nl, tmp_r, (size_t)nr * sizeof(int32_t));
    int32_t mid = s0 + nl;
    eval_cart_subset_rec(X_q, y_bin, M_eval, feat_mask, rows, tmp_r, s0, mid,
                         depth + 1, max_depth, min_leaf, pos_w, leaves, n_leaves);
    eval_cart_subset_rec(X_q, y_bin, M_eval, feat_mask, rows, tmp_r, mid, s1,
                         depth + 1, max_depth, min_leaf, pos_w, leaves, n_leaves);
}

static PyObject *py_eval_fbeta_barcodes(PyObject *self, PyObject *args) {
    (void)self;
    int N, M_eval, max_depth, min_leaf;
    double beta;
    PyObject *o_X, *o_y, *o_fb, *o_ppv, *o_rec, *o_tp, *o_fp;
    if (!PyArg_ParseTuple(args, "iiOOdiiOOOOO",
                          &N, &M_eval, &o_X, &o_y, &beta, &max_depth, &min_leaf,
                          &o_fb, &o_ppv, &o_rec, &o_tp, &o_fp)) {
        return NULL;
    }
    if (M_eval < 1 || M_eval > 12) {
        PyErr_SetString(PyExc_ValueError, "M_eval must be in [1, 12]");
        return NULL;
    }
    int32_t n_masks = 1 << M_eval;
    Py_buffer b_X = {0}, b_y = {0}, b_fb = {0}, b_ppv = {0}, b_rec = {0}, b_tp = {0}, b_fp = {0};
    if (get_ro_buf(o_X, &b_X, (Py_ssize_t)N * M_eval * (Py_ssize_t)sizeof(double), "X_dense") < 0) return NULL;
    if (get_ro_buf(o_y, &b_y, (Py_ssize_t)N * (Py_ssize_t)sizeof(uint8_t), "y_bin") < 0) goto fail;
    if (get_rw_buf(o_fb, &b_fb, (Py_ssize_t)n_masks * (Py_ssize_t)sizeof(double), "out_fbeta") < 0) goto fail;
    if (get_rw_buf(o_ppv, &b_ppv, (Py_ssize_t)n_masks * (Py_ssize_t)sizeof(double), "out_ppv") < 0) goto fail;
    if (get_rw_buf(o_rec, &b_rec, (Py_ssize_t)n_masks * (Py_ssize_t)sizeof(double), "out_rec") < 0) goto fail;
    if (get_rw_buf(o_tp, &b_tp, (Py_ssize_t)n_masks * (Py_ssize_t)sizeof(int32_t), "out_tp") < 0) goto fail;
    if (get_rw_buf(o_fp, &b_fp, (Py_ssize_t)n_masks * (Py_ssize_t)sizeof(int32_t), "out_fp") < 0) goto fail;

    uint8_t *X_q = (uint8_t *)malloc((size_t)(N * M_eval > 0 ? N * M_eval : 1) * sizeof(uint8_t));
    int32_t *rows = (int32_t *)malloc((size_t)(N > 0 ? N : 1) * sizeof(int32_t));
    int32_t *tmp_r = (int32_t *)malloc((size_t)(N > 0 ? N : 1) * sizeof(int32_t));
    if (!X_q || !rows || !tmp_r) {
        free(X_q); free(rows); free(tmp_r);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    const double *X = (const double *)b_X.buf;
    const uint8_t *y_bin = (const uint8_t *)b_y.buf;
    double *out_fb = (double *)b_fb.buf;
    double *out_ppv = (double *)b_ppv.buf;
    double *out_rec = (double *)b_rec.buf;
    int32_t *out_tp = (int32_t *)b_tp.buf;
    int32_t *out_fp = (int32_t *)b_fp.buf;

    for (int g = 0; g < M_eval; g++) {
        double cmin = 1e300, cmax = -1e300;
        for (int32_t i = 0; i < N; i++) {
            double v = X[(int64_t)i * M_eval + g];
            if (v > 0.0) {
                if (v < cmin) cmin = v;
                if (v > cmax) cmax = v;
            }
        }
        double sc = (cmax > cmin + 1e-12) ? (254.0 / (cmax - cmin)) : 0.0;
        for (int32_t i = 0; i < N; i++) {
            double v = X[(int64_t)i * M_eval + g];
            if (v <= 0.0) {
                X_q[(int64_t)i * M_eval + g] = 0;
            } else {
                int bi = 1 + (int)((v - cmin) * sc);
                if (bi < 1) bi = 1;
                if (bi > 255) bi = 255;
                X_q[(int64_t)i * M_eval + g] = (uint8_t)bi;
            }
        }
    }

    int32_t n_pos_tot = 0;
    for (int32_t i = 0; i < N; i++) n_pos_tot += y_bin[i];
    double pos_w = n_pos_tot > 0 ? (double)(N - n_pos_tot) / (double)n_pos_tot : 1.0;
    if (pos_w < 1.0) pos_w = 1.0;
    if (pos_w > 16.0) pos_w = 16.0;
    double b2 = beta * beta;

    out_fb[0] = 0.0; out_ppv[0] = 0.0; out_rec[0] = 0.0; out_tp[0] = 0; out_fp[0] = 0;

    leaf_stat leaves[256];
    for (int32_t mask = 1; mask < n_masks; mask++) {
        int n_sub = sm_popcnt64((uint64_t)mask);
        int eff_d = n_sub;
        if (eff_d > max_depth) eff_d = max_depth;
        if (eff_d > 7) eff_d = 7;

        /* Fit on full sample with min_leaf regularization & select precision-ordered POSITIVE leaf prefix maximizing F_beta.
         * In left-first DFS (X_q <= thr goes left), leaves[0] (when n_leaves >= 2) is the all-low rejection leaf
         * where EVERY marker gene is <= threshold; NS-Forest v4 strictly selects positive-expression markers!
         */
        for (int32_t i = 0; i < N; i++) rows[i] = i;
        int32_t n_leaves = 0;
        eval_cart_subset_rec(X_q, y_bin, M_eval, (uint32_t)mask, rows, tmp_r, 0, N,
                             0, eff_d, min_leaf, pos_w, leaves, &n_leaves);

        int32_t start_lf = (n_leaves >= 2) ? 1 : 0;
        leaf_stat *pos_leaves = leaves + start_lf;
        int32_t n_pos_lf = n_leaves - start_lf;

        /* Sort positive-branch leaves descending by precision */
        for (int32_t i = 1; i < n_pos_lf; i++) {
            leaf_stat key = pos_leaves[i];
            int32_t j = i - 1;
            while (j >= 0 && pos_leaves[j].prec < key.prec) {
                pos_leaves[j + 1] = pos_leaves[j];
                j--;
            }
            pos_leaves[j + 1] = key;
        }

        double best_f = 0.0, best_p = 0.0, best_r = 0.0;
        int32_t best_tp = 0, best_fp = 0;
        int32_t cum_tp = 0, cum_fp = 0;
        for (int32_t i = 0; i < n_pos_lf; i++) {
            if (pos_leaves[i].tp == 0) break;
            cum_tp += pos_leaves[i].tp;
            cum_fp += pos_leaves[i].fp;
            double ppv = (double)cum_tp / (double)(cum_tp + cum_fp);
            double rec = n_pos_tot > 0 ? (double)cum_tp / (double)n_pos_tot : 0.0;
            double denom = b2 * ppv + rec;
            double fb = denom > 0.0 ? (1.0 + b2) * ppv * rec / denom : 0.0;
            if (fb > best_f) {
                best_f = fb;
                best_p = ppv;
                best_r = rec;
                best_tp = cum_tp;
                best_fp = cum_fp;
            }
        }
        out_fb[mask] = best_f;
        out_ppv[mask] = best_p;
        out_rec[mask] = best_r;
        out_tp[mask] = best_tp;
        out_fp[mask] = best_fp;
    }

    free(X_q); free(rows); free(tmp_r);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_X); PyBuffer_Release(&b_y); PyBuffer_Release(&b_fb);
    PyBuffer_Release(&b_ppv); PyBuffer_Release(&b_rec); PyBuffer_Release(&b_tp); PyBuffer_Release(&b_fp);
    Py_RETURN_NONE;

fail:
    if (b_X.buf) PyBuffer_Release(&b_X);
    if (b_y.buf) PyBuffer_Release(&b_y);
    if (b_fb.buf) PyBuffer_Release(&b_fb);
    if (b_ppv.buf) PyBuffer_Release(&b_ppv);
    if (b_rec.buf) PyBuffer_Release(&b_rec);
    if (b_tp.buf) PyBuffer_Release(&b_tp);
    if (b_fp.buf) PyBuffer_Release(&b_fp);
    return NULL;
}

/* =========================================================================================
 * 3. ClusterDE Kernels: NB Marginal MLE (64-LUT Digamma) + cblas_ssyrk Copula + cblas_sgemm Sim
 * ========================================================================================= */

typedef struct {
    int32_t N;
    int32_t M;
    const int64_t *col_ptr;
    const int32_t *csc_row;
    const int32_t *csc_val;
    const double *lib_sizes;
    double sum_lib;
    double *beta_out;
    double *r_out;
} nb_fit_ctx;

static void nb_fit_worker(void *vctx, int64_t g64, int tid) {
    (void)tid;
    nb_fit_ctx *c = (nb_fit_ctx *)vctx;
    int32_t g = (int32_t)g64;
    int32_t N = c->N;
    int64_t p0 = c->col_ptr[g];
    int64_t p1 = c->col_ptr[g + 1];

    double sum_x = 0.0;
    for (int64_t p = p0; p < p1; p++) sum_x += (double)c->csc_val[p];
    if (sum_x <= 0.0 || c->sum_lib <= 0.0) {
        c->beta_out[g] = 0.0;
        c->r_out[g] = 100.0;
        return;
    }

    double beta = sum_x / c->sum_lib;
    /* Method-of-moments initial dispersion r = 1 / alpha */
    double num_v = 0.0;
    double den_v = 0.0;
    int64_t ptr = p0;
    for (int32_t i = 0; i < N; i++) {
        double mu = c->lib_sizes[i] * beta;
        double x = 0.0;
        if (ptr < p1 && c->csc_row[ptr] == i) {
            x = (double)c->csc_val[ptr++];
        }
        double diff = x - mu;
        num_v += diff * diff - mu;
        den_v += mu * mu;
    }
    double r = (num_v > 1e-8 && den_v > 0.0) ? (den_v / num_v) : 100.0;
    if (r < 0.02) r = 0.02;
    if (r > 1000.0) r = 1000.0;

    /* Up to 12 damped Newton + IRLS iterations in (beta, theta = ln(r)) using 64-entry digamma/trigamma LUT */
    double theta = log(r);
    double psi_lut[64];
    double tri_lut[64];

    for (int iter = 0; iter < 12; iter++) {
        r = exp(theta);
        psi_lut[0] = 0.0;
        tri_lut[0] = 0.0;
        for (int m = 1; m < 64; m++) {
            double inv = 1.0 / (r + (double)(m - 1));
            psi_lut[m] = psi_lut[m - 1] + inv;
            tri_lut[m] = tri_lut[m - 1] - inv * inv;
        }
        double psi_r = sm_digamma(r);
        double tri_r = sm_trigamma(r);

        /* Sparse nonzero digamma/trigamma contributions (X == 0 contributes 0!) */
        double grad_r = 0.0;
        double hess_rr = 0.0;
        for (int64_t p = p0; p < p1; p++) {
            int32_t x = c->csc_val[p];
            if (x <= 0) continue;
            if (x < 64) {
                grad_r += psi_lut[x];
                hess_rr += tri_lut[x];
            } else {
                grad_r += sm_digamma((double)x + r) - psi_r;
                hess_rr += sm_trigamma((double)x + r) - tri_r;
            }
        }

        /* Smooth library-size terms across cells + IRLS fixed-point update on beta */
        double w_num = 0.0;
        double w_den = 0.0;
        int64_t p_cur = p0;
        for (int32_t i = 0; i < N; i++) {
            double li = c->lib_sizes[i];
            double mu = li * beta;
            double x = 0.0;
            if (p_cur < p1 && c->csc_row[p_cur] == i) {
                x = (double)c->csc_val[p_cur++];
            }
            double denom = r + mu;
            double inv_d = 1.0 / denom;
            grad_r += log(r * inv_d) + (mu - x) * inv_d;
            hess_rr += (1.0 / r) - inv_d - (mu - x) * inv_d * inv_d;
            double wi = r * inv_d;
            w_num += wi * x;
            w_den += wi * li;
        }
        if (w_den > 1e-15 && w_num > 0.0) {
            beta = w_num / w_den;
        }

        /* Transform to unconstrained theta = ln(r): dL/dtheta = r * grad_r, d2L/dtheta2 = r^2 * hess_rr + r * grad_r */
        double g_th = r * grad_r;
        double h_th = r * r * hess_rr + g_th;
        if (fabs(g_th) < 1e-7 * (double)N && iter >= 2) break;
        double step = (h_th < -1e-9) ? (-g_th / h_th) : (0.25 * (g_th > 0.0 ? 1.0 : -1.0));
        if (step > 1.5) step = 1.5;
        if (step < -1.5) step = -1.5;
        theta += step;
        if (theta < -4.6) theta = -4.6; /* r >= 0.01 */
        if (theta > 8.5) theta = 8.5;   /* r <= ~4900 */
    }

    c->beta_out[g] = beta;
    c->r_out[g] = exp(theta);
}

static PyObject *py_nb_fit_marginals_csr(PyObject *self, PyObject *args) {
    (void)self;
    int N, M, n_threads;
    PyObject *o_ip, *o_idx, *o_dat, *o_lib, *o_beta, *o_r;
    if (!PyArg_ParseTuple(args, "iiOOOOiOO", &N, &M, &o_ip, &o_idx, &o_dat, &o_lib, &n_threads, &o_beta, &o_r)) {
        return NULL;
    }
    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_lib = {0}, b_beta = {0}, b_r = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[N];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "data_i32") < 0) goto fail;
    if (get_ro_buf(o_lib, &b_lib, (Py_ssize_t)N * (Py_ssize_t)sizeof(double), "lib_sizes") < 0) goto fail;
    if (get_rw_buf(o_beta, &b_beta, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "beta_out") < 0) goto fail;
    if (get_rw_buf(o_r, &b_r, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "r_out") < 0) goto fail;

    int64_t *col_ptr = (int64_t *)calloc((size_t)(M + 1), sizeof(int64_t));
    int32_t *csc_row = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    int32_t *csc_val = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    int64_t *head = (int64_t *)malloc((size_t)(M + 1) * sizeof(int64_t));
    if (!col_ptr || !csc_row || !csc_val || !head) {
        free(col_ptr); free(csc_row); free(csc_val); free(head);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    const int64_t *indptr = (const int64_t *)b_ip.buf;
    const int32_t *indices = (const int32_t *)b_idx.buf;
    const int32_t *data = (const int32_t *)b_dat.buf;
    const double *lib_sizes = (const double *)b_lib.buf;

    double sum_lib = 0.0;
    for (int32_t i = 0; i < N; i++) sum_lib += lib_sizes[i];
    for (int64_t p = 0; p < nnz; p++) col_ptr[indices[p] + 1]++;
    for (int32_t g = 0; g < M; g++) col_ptr[g + 1] += col_ptr[g];
    memcpy(head, col_ptr, (size_t)(M + 1) * sizeof(int64_t));
    for (int32_t r = 0; r < N; r++) {
        for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
            int32_t col = indices[p];
            int64_t dst = head[col]++;
            csc_row[dst] = r;
            csc_val[dst] = data[p];
        }
    }

    nb_fit_ctx ctx = {
        .N = N, .M = M, .col_ptr = col_ptr, .csc_row = csc_row, .csc_val = csc_val,
        .lib_sizes = lib_sizes, .sum_lib = sum_lib,
        .beta_out = (double *)b_beta.buf, .r_out = (double *)b_r.buf
    };
    sm_parallel_for(M, n_threads, 8, nb_fit_worker, &ctx);

    free(col_ptr); free(csc_row); free(csc_val); free(head);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_lib); PyBuffer_Release(&b_beta); PyBuffer_Release(&b_r);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_lib.buf) PyBuffer_Release(&b_lib);
    if (b_beta.buf) PyBuffer_Release(&b_beta);
    if (b_r.buf) PyBuffer_Release(&b_r);
    return NULL;
}

/* Exact / overflow-safe NB CDF(x - 1) and CDF(x) for x >= 1 */
static inline void nb_cdf_pair(int32_t x, double mu, double r, double *cdf_prev, double *cdf_cur) {
    if (mu <= 1e-15) {
        *cdf_prev = 1.0;
        *cdf_cur = 1.0;
        return;
    }
    double p = r / (r + mu);
    double q = 1.0 - p;
    double log_p0 = r * log(p);

    if (x <= 256 && log_p0 > -650.0) {
        double pmf = exp(log_p0);
        double cdf = pmf;
        for (int32_t k = 1; k < x; k++) {
            pmf *= ((double)(k - 1) + r) * q / (double)k;
            cdf += pmf;
            if (cdf >= 1.0 - 1e-15) {
                *cdf_prev = 1.0 - 1e-15;
                *cdf_cur = 1.0 - 1e-16;
                return;
            }
        }
        double c_prev = cdf;
        pmf *= ((double)(x - 1) + r) * q / (double)x;
        double c_cur = c_prev + pmf;
        if (c_prev > 1.0 - 1e-15) c_prev = 1.0 - 1e-15;
        if (c_cur > 1.0 - 1e-16) c_cur = 1.0 - 1e-16;
        *cdf_prev = c_prev;
        *cdf_cur = c_cur;
        return;
    }

    /* Normal-variance-stabilized fallback for very large counts x > 256 */
    double var = mu + (mu * mu) / r;
    double sd = sqrt(var > 1e-12 ? var : 1e-12);
    double c1 = sm_norm_cdf(((double)x - 0.5 - mu) / sd);
    double c2 = sm_norm_cdf(((double)x + 0.5 - mu) / sd);
    if (c2 < c1 + 1e-15) c2 = c1 + 1e-15;
    if (c2 > 1.0 - 1e-16) c2 = 1.0 - 1e-16;
    if (c1 > c2) c1 = c2 * 0.999999;
    *cdf_prev = c1;
    *cdf_cur = c2;
}

/* Invert NB CDF for surviving nonzero U > p0 */
static inline int32_t nb_quantile_nonzero(double u, double mu, double r, double p0) {
    if (u <= p0 || mu <= 1e-15) return 0;
    if (u >= 1.0 - 1e-15) u = 1.0 - 1e-15;
    double p = r / (r + mu);
    double q = 1.0 - p;

    if (mu <= 80.0 && p0 > 1e-280) {
        double pmf = p0;
        double cdf = p0;
        int32_t x = 0;
        while (cdf < u && x < 32768) {
            x++;
            pmf *= ((double)(x - 1) + r) * q / (double)x;
            cdf += pmf;
            if (pmf < 1e-16 * cdf && x > mu) break;
        }
        if (cdf >= u || x < 32768) {
            return x < 1 ? 1 : x;
        }
    }

    /* Large-mean normal/Cornish-Fisher inversion */
    double var = mu + (mu * mu) / r;
    double sd = sqrt(var);
    double z = sm_ndtri(u);
    double skew = (1.0 + 2.0 * mu / r) / sd;
    double x_est = mu + sd * (z + (skew / 6.0) * (z * z - 1.0));
    int32_t xi = (int32_t)llround(x_est);
    if (xi < 1) xi = 1;
    return xi;
}

typedef struct {
    int32_t cur_B;
    int32_t M;
    int64_t row_offset;
    uint64_t seed;
    const int64_t *indptr;
    const int32_t *indices;
    const int32_t *data;
    const double *lib_blk;
    const double *beta;
    const double *r_disp;
    float *Z_blk;       /* [cur_B, M] */
    double *tls_zsum;   /* [nt, M] */
    double *tls_zsq;    /* [nt, M] */
} copula_chunk_ctx;

static inline double norm_pdf_at_ndtri(double p) {
    if (p <= 1e-15 || p >= 1.0 - 1e-15) return 0.0;
    double z = sm_ndtri(p);
    return 0.39894228040143267794 * exp(-0.5 * z * z);
}

static void copula_row_worker(void *vctx, int64_t i64, int tid) {
    (void)tid;
    copula_chunk_ctx *c = (copula_chunk_ctx *)vctx;
    int32_t i = (int32_t)i64;
    int32_t M = c->M;
    double li = c->lib_blk[i];
    float *z_row = c->Z_blk + (int64_t)i * M;

    int64_t ptr = c->indptr[i];
    int64_t p_end = c->indptr[i + 1];

    /* Exact conditional expectation E[Z | F(x-1) < Phi(Z) <= F(x)] = (phi(a) - phi(b)) / (F(x) - F(x-1)):
     * eliminates independent uniform tie-jitter attenuation on zero/sparse discrete counts!
     */
    for (int32_t g = 0; g < M; g++) {
        double mu = li * c->beta[g];
        double r = c->r_disp[g];
        double c_prev = 0.0;
        double c_cur;

        if (ptr < p_end && c->indices[ptr] == g) {
            int32_t x = c->data[ptr++];
            if (x > 0) {
                nb_cdf_pair(x, mu, r, &c_prev, &c_cur);
            } else {
                c_cur = (mu <= 1e-15) ? 1.0 : exp(r * log(r / (r + mu)));
            }
        } else {
            c_cur = (mu <= 1e-15) ? 1.0 : exp(r * log(r / (r + mu)));
        }

        double mass = c_cur - c_prev;
        double z_bar;
        if (mass > 1e-13) {
            double phi_a = norm_pdf_at_ndtri(c_prev);
            double phi_b = norm_pdf_at_ndtri(c_cur);
            z_bar = (phi_a - phi_b) / mass;
        } else {
            double u_mid = 0.5 * (c_prev + c_cur);
            z_bar = sm_ndtri(u_mid);
        }
        if (z_bar < -8.0) z_bar = -8.0;
        if (z_bar > 8.0) z_bar = 8.0;
        z_row[g] = (float)z_bar;
    }
}

static PyObject *py_copula_accum_chunk_ssyrk(PyObject *self, PyObject *args) {
    (void)self;
    int cur_B, M, n_threads;
    long long row_offset;
    unsigned long long seed_ull;
    PyObject *o_ip, *o_idx, *o_dat, *o_lib, *o_beta, *o_r, *o_gram, *o_zsum, *o_zsq;
    if (!PyArg_ParseTuple(args, "iiOOOOOOLKiOOO",
                          &cur_B, &M, &o_ip, &o_idx, &o_dat, &o_lib, &o_beta, &o_r,
                          &row_offset, &seed_ull, &n_threads, &o_gram, &o_zsum, &o_zsq)) {
        return NULL;
    }

    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_lib = {0}, b_beta = {0}, b_r = {0};
    Py_buffer b_gram = {0}, b_zsum = {0}, b_zsq = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(cur_B + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[cur_B];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "data_i32") < 0) goto fail;
    if (get_ro_buf(o_lib, &b_lib, (Py_ssize_t)cur_B * (Py_ssize_t)sizeof(double), "lib_blk") < 0) goto fail;
    if (get_ro_buf(o_beta, &b_beta, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "beta") < 0) goto fail;
    if (get_ro_buf(o_r, &b_r, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "r_disp") < 0) goto fail;
    if (get_rw_buf(o_gram, &b_gram, (Py_ssize_t)M * M * (Py_ssize_t)sizeof(float), "gram_f32") < 0) goto fail;
    if (get_rw_buf(o_zsum, &b_zsum, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "z_sum") < 0) goto fail;
    if (get_rw_buf(o_zsq, &b_zsq, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "z_sumsq") < 0) goto fail;

    int nt = n_threads < 1 ? 1 : (n_threads > 32 ? 32 : n_threads);
    size_t bm_sz = (size_t)(cur_B > 0 ? cur_B : 1) * (size_t)(M > 0 ? M : 1);
    float *Z_blk = (float *)malloc(bm_sz * sizeof(float));
    double *tls_zsum = (double *)calloc((size_t)nt * (size_t)(M > 0 ? M : 1), sizeof(double));
    double *tls_zsq = (double *)calloc((size_t)nt * (size_t)(M > 0 ? M : 1), sizeof(double));
    if (!Z_blk || !tls_zsum || !tls_zsq) {
        free(Z_blk); free(tls_zsum); free(tls_zsq);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    copula_chunk_ctx ctx = {
        .cur_B = cur_B, .M = M, .row_offset = (int64_t)row_offset, .seed = (uint64_t)seed_ull,
        .indptr = (const int64_t *)b_ip.buf, .indices = (const int32_t *)b_idx.buf,
        .data = (const int32_t *)b_dat.buf, .lib_blk = (const double *)b_lib.buf,
        .beta = (const double *)b_beta.buf, .r_disp = (const double *)b_r.buf,
        .Z_blk = Z_blk, .tls_zsum = tls_zsum, .tls_zsq = tls_zsq
    };
    sm_parallel_for(cur_B, nt, 16, copula_row_worker, &ctx);

    /* Accumulate z_sum and z_sq in deterministic row order from Z_blk so n_threads=1 vs 8 are bit-identical
     * and exact moments match gram_f32 (Z_blk^T Z_blk).
     */
    double *z_sum = (double *)b_zsum.buf;
    double *z_sq = (double *)b_zsq.buf;
    for (int32_t r = 0; r < cur_B; r++) {
        const float *zr = Z_blk + (int64_t)r * M;
        for (int32_t g = 0; g < M; g++) {
            double vz = (double)zr[g];
            z_sum[g] += vz;
            z_sq[g] += vz * vz;
        }
    }

    float *gram_f32 = (float *)b_gram.buf;
    if (cur_B > 0 && M > 0) {
#if defined(SM_HAS_CBLAS)
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, M, cur_B, 1.0f, Z_blk, M, 1.0f, gram_f32, M);
#else
        for (int32_t r = 0; r < cur_B; r++) {
            const float *zr = Z_blk + (int64_t)r * M;
            for (int32_t g = 0; g < M; g++) {
                float vg = zr[g];
                float *gr = gram_f32 + (int64_t)g * M;
                for (int32_t h = g; h < M; h++) gr[h] += vg * zr[h];
            }
        }
#endif
    }

    free(Z_blk); free(tls_zsum); free(tls_zsq);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_lib); PyBuffer_Release(&b_beta); PyBuffer_Release(&b_r);
    PyBuffer_Release(&b_gram); PyBuffer_Release(&b_zsum); PyBuffer_Release(&b_zsq);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_lib.buf) PyBuffer_Release(&b_lib);
    if (b_beta.buf) PyBuffer_Release(&b_beta);
    if (b_r.buf) PyBuffer_Release(&b_r);
    if (b_gram.buf) PyBuffer_Release(&b_gram);
    if (b_zsum.buf) PyBuffer_Release(&b_zsum);
    if (b_zsq.buf) PyBuffer_Release(&b_zsq);
    return NULL;
}

/* Cholesky Null Chunk Simulation with Zero-Threshold Short-Circuiting -> CSR Bytes */
typedef struct {
    int32_t cur_B;
    int32_t M;
    int64_t row_offset;
    uint64_t seed;
    float *E_blk;
    float *Z_tilde;
    const double *lib_blk;
    const double *beta;
    const double *r_disp;
    int32_t *row_nnz;
    int32_t **row_cols;
    int32_t **row_vals;
} sim_chunk_ctx;

static void sim_fill_norm_worker(void *vctx, int64_t i64, int tid) {
    (void)tid;
    sim_chunk_ctx *c = (sim_chunk_ctx *)vctx;
    int32_t i = (int32_t)i64;
    int32_t M = c->M;
    float *e_row = c->E_blk + (int64_t)i * M;
    sm_rng rng;
    sm_rng_seed(&rng, c->seed ^ ((uint64_t)(c->row_offset + i) * 0xbf58476d1ce4e5b9ULL + 0x94d049bb133111ebULL));
    for (int32_t g = 0; g < M; g++) {
        e_row[g] = (float)sm_ndtri(sm_rng_u01_open(&rng));
    }
}

static void sim_invert_nb_worker(void *vctx, int64_t i64, int tid) {
    (void)tid;
    sim_chunk_ctx *c = (sim_chunk_ctx *)vctx;
    int32_t i = (int32_t)i64;
    int32_t M = c->M;
    double li = c->lib_blk[i];
    const float *zt = c->Z_tilde + (int64_t)i * M;

    int32_t cap = 64;
    int32_t *cols = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *vals = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t cnt = 0;
    if (!cols || !vals) {
        free(cols); free(vals);
        c->row_nnz[i] = 0;
        c->row_cols[i] = NULL;
        c->row_vals[i] = NULL;
        return;
    }

    for (int32_t g = 0; g < M; g++) {
        double mu = li * c->beta[g];
        if (mu <= 1e-15) continue;
        double r = c->r_disp[g];
        double u = sm_norm_cdf((double)zt[g]);
        double p0 = exp(r * log(r / (r + mu)));
        /* Zero-threshold short-circuit: skips qnbinom on >90% zero entries! */
        if (u <= p0) continue;

        int32_t x = nb_quantile_nonzero(u, mu, r, p0);
        if (x > 0) {
            if (cnt == cap) {
                int32_t new_cap = cap * 2;
                int32_t *nc = (int32_t *)realloc(cols, (size_t)new_cap * sizeof(int32_t));
                int32_t *nv = (int32_t *)realloc(vals, (size_t)new_cap * sizeof(int32_t));
                if (!nc || !nv) {
                    if (nc) cols = nc;
                    if (nv) vals = nv;
                    break;
                }
                cols = nc;
                vals = nv;
                cap = new_cap;
            }
            cols[cnt] = g;
            vals[cnt] = x;
            cnt++;
        }
    }
    c->row_nnz[i] = cnt;
    c->row_cols[i] = cols;
    c->row_vals[i] = vals;
}

static PyObject *py_copula_sim_chunk_csr(PyObject *self, PyObject *args) {
    (void)self;
    int cur_B, M, n_threads;
    long long row_offset;
    unsigned long long seed_ull;
    PyObject *o_L, *o_lib, *o_beta, *o_r, *o_ip_out;
    if (!PyArg_ParseTuple(args, "iiOOOO" "LKiO",
                          &cur_B, &M, &o_L, &o_lib, &o_beta, &o_r,
                          &row_offset, &seed_ull, &n_threads, &o_ip_out)) {
        return NULL;
    }

    Py_buffer b_L = {0}, b_lib = {0}, b_beta = {0}, b_r = {0}, b_ip = {0};
    if (get_ro_buf(o_L, &b_L, (Py_ssize_t)M * M * (Py_ssize_t)sizeof(float), "L_f32") < 0) return NULL;
    if (get_ro_buf(o_lib, &b_lib, (Py_ssize_t)cur_B * (Py_ssize_t)sizeof(double), "lib_blk") < 0) goto fail;
    if (get_ro_buf(o_beta, &b_beta, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "beta") < 0) goto fail;
    if (get_ro_buf(o_r, &b_r, (Py_ssize_t)M * (Py_ssize_t)sizeof(double), "r_disp") < 0) goto fail;
    if (get_rw_buf(o_ip_out, &b_ip, (Py_ssize_t)(cur_B + 1) * (Py_ssize_t)sizeof(int64_t), "indptr_out") < 0) goto fail;

    size_t bm = (size_t)cur_B * (size_t)M;
    float *E_blk = (float *)malloc((bm > 0 ? bm : 1) * sizeof(float));
    float *Z_tilde = (float *)malloc((bm > 0 ? bm : 1) * sizeof(float));
    int32_t *row_nnz = (int32_t *)calloc((size_t)(cur_B > 0 ? cur_B : 1), sizeof(int32_t));
    int32_t **row_cols = (int32_t **)calloc((size_t)(cur_B > 0 ? cur_B : 1), sizeof(int32_t *));
    int32_t **row_vals = (int32_t **)calloc((size_t)(cur_B > 0 ? cur_B : 1), sizeof(int32_t *));
    if (!E_blk || !Z_tilde || !row_nnz || !row_cols || !row_vals) {
        free(E_blk); free(Z_tilde); free(row_nnz); free(row_cols); free(row_vals);
        PyErr_NoMemory();
        goto fail;
    }

    int64_t total_nnz = 0;
    int32_t *flat_idx = NULL;
    int32_t *flat_val = NULL;
    int mem_err = 0;

    Py_BEGIN_ALLOW_THREADS
    sim_chunk_ctx ctx = {
        .cur_B = cur_B, .M = M, .row_offset = (int64_t)row_offset, .seed = (uint64_t)seed_ull,
        .E_blk = E_blk, .Z_tilde = Z_tilde,
        .lib_blk = (const double *)b_lib.buf,
        .beta = (const double *)b_beta.buf,
        .r_disp = (const double *)b_r.buf,
        .row_nnz = row_nnz, .row_cols = row_cols, .row_vals = row_vals
    };
    sm_parallel_for(cur_B, n_threads, 16, sim_fill_norm_worker, &ctx);

    const float *L_f32 = (const float *)b_L.buf;
    if (cur_B > 0 && M > 0) {
#if defined(SM_HAS_CBLAS)
        /* Z_tilde = E_blk @ L_f32.T */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, cur_B, M, M,
                    1.0f, E_blk, M, L_f32, M, 0.0f, Z_tilde, M);
#else
        for (int32_t i = 0; i < cur_B; i++) {
            const float *er = E_blk + (int64_t)i * M;
            float *zr = Z_tilde + (int64_t)i * M;
            for (int32_t g = 0; g < M; g++) {
                const float *lg = L_f32 + (int64_t)g * M;
                float s = 0.0f;
                for (int32_t h = 0; h <= g; h++) s += er[h] * lg[h];
                zr[g] = s;
            }
        }
#endif
    }

    sm_parallel_for(cur_B, n_threads, 16, sim_invert_nb_worker, &ctx);

    int64_t *ip_out = (int64_t *)b_ip.buf;
    ip_out[0] = 0;
    for (int32_t i = 0; i < cur_B; i++) {
        total_nnz += row_nnz[i];
        ip_out[i + 1] = total_nnz;
    }

    flat_idx = (int32_t *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int32_t));
    flat_val = (int32_t *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int32_t));
    if (!flat_idx || !flat_val) {
        mem_err = 1;
    } else {
        for (int32_t i = 0; i < cur_B; i++) {
            int32_t cnt = row_nnz[i];
            if (cnt > 0 && row_cols[i] && row_vals[i]) {
                memcpy(flat_idx + ip_out[i], row_cols[i], (size_t)cnt * sizeof(int32_t));
                memcpy(flat_val + ip_out[i], row_vals[i], (size_t)cnt * sizeof(int32_t));
            }
        }
    }

    for (int32_t i = 0; i < cur_B; i++) {
        free(row_cols[i]);
        free(row_vals[i]);
    }
    free(E_blk); free(Z_tilde); free(row_nnz); free(row_cols); free(row_vals);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_L); PyBuffer_Release(&b_lib); PyBuffer_Release(&b_beta);
    PyBuffer_Release(&b_r); PyBuffer_Release(&b_ip);

    if (mem_err) {
        free(flat_idx); free(flat_val);
        return PyErr_NoMemory();
    }

    PyObject *py_idx = PyBytes_FromStringAndSize((const char *)flat_idx, (Py_ssize_t)(total_nnz * (int64_t)sizeof(int32_t)));
    PyObject *py_val = PyBytes_FromStringAndSize((const char *)flat_val, (Py_ssize_t)(total_nnz * (int64_t)sizeof(int32_t)));
    free(flat_idx);
    free(flat_val);
    if (!py_idx || !py_val) {
        Py_XDECREF(py_idx);
        Py_XDECREF(py_val);
        return NULL;
    }
    PyObject *ret = Py_BuildValue("(NNL)", py_idx, py_val, (long long)total_nnz);
    return ret;

fail:
    if (b_L.buf) PyBuffer_Release(&b_L);
    if (b_lib.buf) PyBuffer_Release(&b_lib);
    if (b_beta.buf) PyBuffer_Release(&b_beta);
    if (b_r.buf) PyBuffer_Release(&b_r);
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    return NULL;
}

/* =========================================================================================
 * 4. CHOIR Phase 2 Kernel: 1-Decode L2-Resident uint8 + 128-Bit Multi-Permutation Histogram RF
 * ========================================================================================= */

typedef struct {
    int32_t N_sub;
    int32_t M_hvg;
    int32_t n_words;
    int32_t n_trees;
    int32_t max_depth;
    int32_t mtry;
    uint64_t seed;
    const uint8_t *X_q;      /* [N_sub * M_hvg] L2-resident quantized matrix */
    const uint64_t *y_bits;  /* [N_sub * n_words] 128-bit packed true + permuted labels */
    double *acc_out;         /* [1 + n_perms] */
} choir_rf_ctx;

typedef struct {
    int32_t feat;
    uint8_t thr;
    int32_t left;
    int32_t right;
    double prob1;
} dense_tree_node;

static int32_t build_dense_hist_tree_rec(
    const uint8_t *X_q_col, /* column-major [M_hvg * N_sub] for contiguous L1 reads! */
    const uint8_t *y,
    int32_t N_sub,
    int32_t M_hvg,
    int32_t mtry,
    int32_t *rows,
    int32_t *tmp_r,
    int32_t *feat_perm,
    int32_t s0,
    int32_t s1,
    int32_t depth,
    int32_t max_depth,
    sm_rng *rng,
    dense_tree_node *nodes,
    int32_t *n_nodes
) {
    int32_t nid = (*n_nodes)++;
    int32_t n = s1 - s0;
    int32_t n_pos = 0;
    for (int32_t i = s0; i < s1; i++) n_pos += y[rows[i]];
    nodes[nid] = (dense_tree_node){
        .feat = -1, .thr = 0, .left = -1, .right = -1,
        .prob1 = n > 0 ? (double)n_pos / (double)n : 0.5
    };

    if (depth >= max_depth || n_pos == 0 || n_pos == n || n < 6) {
        return nid;
    }

    int32_t k_try = mtry < M_hvg ? mtry : M_hvg;
    for (int32_t j = 0; j < k_try; j++) {
        int32_t pick = j + (int32_t)(sm_rng_u64(rng) % (uint64_t)(M_hvg - j));
        int32_t t = feat_perm[j]; feat_perm[j] = feat_perm[pick]; feat_perm[pick] = t;
    }

    double base = ((double)n_pos * (double)n_pos) / (double)n;
    double best_gain = 1e-12;
    int32_t best_f = -1;
    uint8_t best_b = 0;

    int32_t ht[256];
    int32_t hp[256];
    for (int32_t j = 0; j < k_try; j++) {
        int32_t f = feat_perm[j];
        const uint8_t *col_f = X_q_col + (int64_t)f * N_sub;
        memset(ht, 0, sizeof(ht));
        memset(hp, 0, sizeof(hp));
        for (int32_t i = s0; i < s1; i++) {
            int32_t r = rows[i];
            uint8_t b = col_f[r];
            ht[b]++;
            hp[b] += y[r];
        }
        if (ht[0] == n) continue;
        int32_t ct = 0, cp = 0;
        for (int b = 0; b < 255; b++) {
            ct += ht[b];
            cp += hp[b];
            if (ct < 2) continue;
            if (n - ct < 2) break;
            double rp = (double)(n_pos - cp);
            double gain = ((double)cp * (double)cp) / (double)ct + (rp * rp) / (double)(n - ct) - base;
            if (gain > best_gain) {
                best_gain = gain;
                best_f = f;
                best_b = (uint8_t)b;
            }
        }
    }

    if (best_f < 0) return nid;

    const uint8_t *best_col = X_q_col + (int64_t)best_f * N_sub;
    int32_t nl = 0, nr = 0;
    for (int32_t i = s0; i < s1; i++) {
        int32_t r = rows[i];
        if (best_col[r] <= best_b) {
            rows[s0 + nl++] = r;
        } else {
            tmp_r[nr++] = r;
        }
    }
    memcpy(rows + s0 + nl, tmp_r, (size_t)nr * sizeof(int32_t));
    int32_t mid = s0 + nl;

    int32_t lid = build_dense_hist_tree_rec(X_q_col, y, N_sub, M_hvg, mtry, rows, tmp_r, feat_perm,
                                            s0, mid, depth + 1, max_depth, rng, nodes, n_nodes);
    int32_t rid = build_dense_hist_tree_rec(X_q_col, y, N_sub, M_hvg, mtry, rows, tmp_r, feat_perm,
                                            mid, s1, depth + 1, max_depth, rng, nodes, n_nodes);
    nodes[nid].feat = best_f;
    nodes[nid].thr = best_b;
    nodes[nid].left = lid;
    nodes[nid].right = rid;
    return nid;
}

static void choir_perm_worker(void *vctx, int64_t p64, int tid) {
    (void)tid;
    choir_rf_ctx *c = (choir_rf_ctx *)vctx;
    int32_t p_idx = (int32_t)p64;
    int32_t N = c->N_sub;
    int32_t M = c->M_hvg;
    int32_t w_idx = p_idx >> 6;
    uint64_t bit_mask = 1ULL << (p_idx & 63);

    uint8_t *y = (uint8_t *)malloc((size_t)N * sizeof(uint8_t));
    int32_t *train_ids = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *test_ids = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *boot_rows = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *tmp_r = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *feat_perm = (int32_t *)malloc((size_t)(M > 0 ? M : 1) * sizeof(int32_t));
    double *vote_sum = (double *)calloc((size_t)N, sizeof(double));
    int32_t max_nodes = (1 << ((c->max_depth > 10 ? 10 : c->max_depth) + 1)) + 8;
    dense_tree_node *nodes = (dense_tree_node *)malloc((size_t)max_nodes * sizeof(dense_tree_node));

    if (!y || !train_ids || !test_ids || !boot_rows || !tmp_r || !feat_perm || !vote_sum || !nodes) {
        c->acc_out[p_idx] = 0.5;
        free(y); free(train_ids); free(test_ids); free(boot_rows);
        free(tmp_r); free(feat_perm); free(vote_sum); free(nodes);
        return;
    }

    for (int32_t i = 0; i < N; i++) {
        y[i] = (c->y_bits[(int64_t)i * c->n_words + w_idx] & bit_mask) ? 1 : 0;
    }
    for (int32_t g = 0; g < M; g++) feat_perm[g] = g;

    /* Stratified 50/50 split-half (randomized per permutation via sm_rng) */
    sm_rng rng;
    sm_rng_seed(&rng, c->seed ^ ((uint64_t)(p_idx + 1) * 0x9e3779b97f4a7c15ULL));

    /* Shuffle indices within class 0 and class 1 for clean stratified split-half */
    int32_t n0 = 0, n1 = 0;
    for (int32_t i = 0; i < N; i++) {
        if (y[i] == 0) train_ids[n0++] = i;
        else test_ids[n1++] = i;
    }
    for (int32_t i = n0 - 1; i > 0; i--) {
        int32_t j = (int32_t)(sm_rng_u64(&rng) % (uint64_t)(i + 1));
        int32_t t = train_ids[i]; train_ids[i] = train_ids[j]; train_ids[j] = t;
    }
    for (int32_t i = n1 - 1; i > 0; i--) {
        int32_t j = (int32_t)(sm_rng_u64(&rng) % (uint64_t)(i + 1));
        int32_t t = test_ids[i]; test_ids[i] = test_ids[j]; test_ids[j] = t;
    }

    /* Repack stratified half into train_ids[0..n_tr) and test_ids[0..n_te) */
    int32_t h0 = n0 / 2;
    int32_t h1 = n1 / 2;
    for (int32_t i = 0; i < n0; i++) tmp_r[i] = train_ids[i];
    for (int32_t i = 0; i < n1; i++) boot_rows[i] = test_ids[i];

    int32_t n_tr = 0, n_te = 0;
    for (int32_t i = 0; i < h0; i++) train_ids[n_tr++] = tmp_r[i];
    for (int32_t i = h0; i < n0; i++) test_ids[n_te++] = tmp_r[i];
    for (int32_t i = 0; i < h1; i++) train_ids[n_tr++] = boot_rows[i];
    for (int32_t i = h1; i < n1; i++) test_ids[n_te++] = boot_rows[i];

    if (n_tr < 4 || n_te < 2 || M == 0) {
        c->acc_out[p_idx] = 0.5;
        free(y); free(train_ids); free(test_ids); free(boot_rows);
        free(tmp_r); free(feat_perm); free(vote_sum); free(nodes);
        return;
    }

    int32_t max_d = c->max_depth > 10 ? 10 : c->max_depth;
    for (int32_t t = 0; t < c->n_trees; t++) {
        for (int32_t i = 0; i < n_tr; i++) {
            boot_rows[i] = train_ids[sm_rng_u64(&rng) % (uint64_t)n_tr];
        }
        int32_t n_nodes = 0;
        build_dense_hist_tree_rec(c->X_q, y, N, M, c->mtry, boot_rows, tmp_r, feat_perm,
                                  0, n_tr, 0, max_d, &rng, nodes, &n_nodes);
        for (int32_t ti = 0; ti < n_te; ti++) {
            int32_t r = test_ids[ti];
            int32_t cur = 0;
            while (nodes[cur].feat >= 0) {
                uint8_t b = c->X_q[(int64_t)nodes[cur].feat * N + r];
                cur = (b <= nodes[cur].thr) ? nodes[cur].left : nodes[cur].right;
            }
            vote_sum[ti] += nodes[cur].prob1;
        }
    }

    int32_t correct = 0;
    double half_trees = 0.5 * (double)c->n_trees;
    for (int32_t ti = 0; ti < n_te; ti++) {
        int pred = (vote_sum[ti] > half_trees) ? 1 : 0;
        if (pred == (int)y[test_ids[ti]]) correct++;
    }
    c->acc_out[p_idx] = (double)correct / (double)n_te;

    free(y); free(train_ids); free(test_ids); free(boot_rows);
    free(tmp_r); free(feat_perm); free(vote_sum); free(nodes);
}

static PyObject *py_choir_multi_perm_rf(PyObject *self, PyObject *args) {
    (void)self;
    int N_sub, M_hvg, n_perms, n_trees, max_depth, n_dd, n_threads;
    double target_sum;
    unsigned long long seed_ull;
    PyObject *o_ip, *o_idx, *o_dat, *o_y, *o_lib, *o_acc, *o_dd;
    if (!PyArg_ParseTuple(args, "iiOOOOOdiiiKiiOO",
                          &N_sub, &M_hvg, &o_ip, &o_idx, &o_dat, &o_y, &o_lib,
                          &target_sum, &n_perms, &n_trees, &max_depth, &seed_ull, &n_dd, &n_threads,
                          &o_acc, &o_dd)) {
        return NULL;
    }

    int P = 1 + n_perms;
    int n_words = (P + 63) / 64;
    if (n_words < 2) n_words = 2; /* 128-bit minimum slot per cell */

    Py_buffer b_ip = {0}, b_idx = {0}, b_dat = {0}, b_y = {0}, b_lib = {0}, b_acc = {0}, b_dd = {0};
    if (get_ro_buf(o_ip, &b_ip, (Py_ssize_t)(N_sub + 1) * (Py_ssize_t)sizeof(int64_t), "indptr") < 0) return NULL;
    int64_t nnz = ((const int64_t *)b_ip.buf)[N_sub];
    if (get_ro_buf(o_idx, &b_idx, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "indices") < 0) goto fail;
    if (get_ro_buf(o_dat, &b_dat, (Py_ssize_t)nnz * (Py_ssize_t)sizeof(int32_t), "raw_data_i32") < 0) goto fail;
    if (get_ro_buf(o_y, &b_y, (Py_ssize_t)N_sub * (Py_ssize_t)sizeof(int32_t), "y_true") < 0) goto fail;
    if (get_ro_buf(o_lib, &b_lib, (Py_ssize_t)N_sub * (Py_ssize_t)sizeof(double), "lib_sub") < 0) goto fail;
    if (get_rw_buf(o_acc, &b_acc, (Py_ssize_t)P * (Py_ssize_t)sizeof(double), "acc_out") < 0) goto fail;
    if (get_rw_buf(o_dd, &b_dd, (Py_ssize_t)(n_dd > 0 ? n_dd : 1) * (Py_ssize_t)sizeof(double), "dd_out") < 0) goto fail;

    size_t xq_sz = (size_t)N_sub * (size_t)M_hvg;
    uint8_t *X_q = (uint8_t *)calloc(xq_sz > 0 ? xq_sz : 1, sizeof(uint8_t));
    uint64_t *y_bits = (uint64_t *)calloc((size_t)(N_sub > 0 ? N_sub : 1) * (size_t)n_words, sizeof(uint64_t));
    double *c_min = (double *)malloc((size_t)(M_hvg > 0 ? M_hvg : 1) * sizeof(double));
    double *c_max = (double *)malloc((size_t)(M_hvg > 0 ? M_hvg : 1) * sizeof(double));
    int32_t *perm_buf = (int32_t *)malloc((size_t)(N_sub > 0 ? N_sub : 1) * sizeof(int32_t));
    if (!X_q || !y_bits || !c_min || !c_max || !perm_buf) {
        free(X_q); free(y_bits); free(c_min); free(c_max); free(perm_buf);
        PyErr_NoMemory();
        goto fail;
    }

    Py_BEGIN_ALLOW_THREADS
    const int64_t *indptr = (const int64_t *)b_ip.buf;
    const int32_t *indices = (const int32_t *)b_idx.buf;
    const int32_t *raw_data = (const int32_t *)b_dat.buf;
    const int32_t *y_true = (const int32_t *)b_y.buf;
    const double *lib_sub = (const double *)b_lib.buf;
    double *dd_out = (double *)b_dd.buf;

    /* 1. Single-pass lazy log1p evaluation + 256-bin quantization into L2-resident uint8 X_q */
    for (int32_t g = 0; g < M_hvg; g++) {
        c_min[g] = 1e300;
        c_max[g] = -1e300;
    }
    for (int32_t r = 0; r < N_sub; r++) {
        double inv_sf = lib_sub[r] > 0.0 ? (target_sum / lib_sub[r]) : 1.0;
        for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
            int32_t col = indices[p];
            int32_t x = raw_data[p];
            if (x > 0) {
                double v = log1p((double)x * inv_sf);
                if (v < c_min[col]) c_min[col] = v;
                if (v > c_max[col]) c_max[col] = v;
            }
        }
    }
    for (int32_t g = 0; g < M_hvg; g++) {
        double span = c_max[g] - c_min[g];
        c_max[g] = (span > 1e-12) ? (254.0 / span) : 0.0;
    }
    for (int32_t r = 0; r < N_sub; r++) {
        double inv_sf = lib_sub[r] > 0.0 ? (target_sum / lib_sub[r]) : 1.0;
        for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
            int32_t col = indices[p];
            int32_t x = raw_data[p];
            if (x > 0) {
                double v = log1p((double)x * inv_sf);
                int bi = 1 + (int)((v - c_min[col]) * c_max[col]);
                if (bi < 1) bi = 1;
                if (bi > 255) bi = 255;
                X_q[(int64_t)col * N_sub + r] = (uint8_t)bi;
            }
        }
    }

    /* 2. Pack 1 true label + n_perms permuted labels into 128-bit (uint64_t[n_words]) bitvectors per cell */
    for (int32_t i = 0; i < N_sub; i++) {
        perm_buf[i] = y_true[i] ? 1 : 0;
        if (perm_buf[i]) y_bits[(int64_t)i * n_words + 0] |= 1ULL;
    }
    sm_rng prng;
    sm_rng_seed(&prng, (uint64_t)seed_ull ^ 0x2545f4914f6cdd1dULL);
    for (int32_t p = 1; p < P; p++) {
        for (int32_t i = N_sub - 1; i > 0; i--) {
            int32_t j = (int32_t)(sm_rng_u64(&prng) % (uint64_t)(i + 1));
            int32_t t = perm_buf[i]; perm_buf[i] = perm_buf[j]; perm_buf[j] = t;
        }
        int32_t w_idx = p >> 6;
        uint64_t bmask = 1ULL << (p & 63);
        for (int32_t i = 0; i < N_sub; i++) {
            if (perm_buf[i]) y_bits[(int64_t)i * n_words + w_idx] |= bmask;
        }
    }

    /* 3. Evaluate all 1 + n_perms histogram Random Forests in parallel over L2-resident X_q */
    int32_t mtry = (int32_t)ceil(sqrt((double)(M_hvg > 0 ? M_hvg : 1)));
    if (mtry < 1) mtry = 1;
    choir_rf_ctx ctx = {
        .N_sub = N_sub, .M_hvg = M_hvg, .n_words = n_words,
        .n_trees = n_trees, .max_depth = max_depth, .mtry = mtry,
        .seed = (uint64_t)seed_ull, .X_q = X_q, .y_bits = y_bits,
        .acc_out = (double *)b_acc.buf
    };
    sm_parallel_for(P, n_threads, 1, choir_perm_worker, &ctx);

    /* 4. Fast raw-count stratified-permutation null calibration preserving BOTH exact 1/lib_size log1p
     *    marginals AND pooled within-cluster correlated gene modules (half-normal variance recovery)!
     */
    if (n_dd > 0 && N_sub >= 8 && M_hvg > 0) {
        int32_t *X_raw_base = (int32_t *)calloc(xq_sz, sizeof(int32_t));
        int32_t *X_raw_dd = (int32_t *)malloc(xq_sz * sizeof(int32_t));
        float *X_norm_dd = (float *)malloc(xq_sz * sizeof(float));
        float *W_res = (float *)malloc(xq_sz * sizeof(float));
        uint8_t *X_dd_q = (uint8_t *)malloc(xq_sz * sizeof(uint8_t));
        double *non_hvg_lib = (double *)malloc((size_t)N_sub * sizeof(double));
        double *dd_lib = (double *)malloc((size_t)N_sub * sizeof(double));
        nz_entry *lib_ord = (nz_entry *)malloc((size_t)N_sub * sizeof(nz_entry));
        nz_entry *proj_ord = (nz_entry *)malloc((size_t)N_sub * sizeof(nz_entry));
        double *col_mu = (double *)malloc((size_t)M_hvg * sizeof(double));
        double *w_fac0 = (double *)calloc((size_t)M_hvg, sizeof(double));
        double *w_fac1 = (double *)calloc((size_t)M_hvg, sizeof(double));
        double *v_vec = (double *)malloc((size_t)M_hvg * sizeof(double));
        double *v_nxt = (double *)malloc((size_t)M_hvg * sizeof(double));
        double *u_vec = (double *)malloc((size_t)N_sub * sizeof(double));
        uint64_t *dd_ybits = (uint64_t *)calloc((size_t)N_sub * 2, sizeof(uint64_t));

        if (X_raw_base && X_raw_dd && X_norm_dd && W_res && X_dd_q && non_hvg_lib && dd_lib && lib_ord && proj_ord &&
            col_mu && w_fac0 && w_fac1 && v_vec && v_nxt && u_vec && dd_ybits) {
            /* Store X_raw_base column-major [M_hvg, N_sub] so column shuffling is sequential! */
            int32_t cnt_y0 = 0, cnt_y1 = 0;
            for (int32_t r = 0; r < N_sub; r++) {
                if (y_true[r] == 0) cnt_y0++;
                else cnt_y1++;
                int64_t hvg_sum = 0;
                for (int64_t p = indptr[r]; p < indptr[r + 1]; p++) {
                    int32_t x = raw_data[p];
                    X_raw_base[(int64_t)indices[p] * N_sub + r] = x;
                    hvg_sum += x;
                }
                double rem = lib_sub[r] - (double)hvg_sum;
                non_hvg_lib[r] = rem > 0.0 ? rem : 0.0;
                lib_ord[r].val = lib_sub[r];
                lib_ord[r].row = r;
            }
            sort_nz_desc(lib_ord, N_sub);

            /* Build pooled within-cluster residual matrix W_res [M_hvg, N_sub] (canceling between-cluster jumps!) */
            for (int32_t g = 0; g < M_hvg; g++) {
                const int32_t *col_raw = X_raw_base + (int64_t)g * N_sub;
                float *w_col = W_res + (int64_t)g * N_sub;
                double s0 = 0.0, s1 = 0.0;
                for (int32_t r = 0; r < N_sub; r++) {
                    int32_t x = col_raw[r];
                    double inv_sf = lib_sub[r] > 0.0 ? (target_sum / lib_sub[r]) : 1.0;
                    double v = x > 0 ? log1p((double)x * inv_sf) : 0.0;
                    w_col[r] = (float)v;
                    if (y_true[r] == 0) s0 += v;
                    else s1 += v;
                }
                double m0 = cnt_y0 > 0 ? (s0 / (double)cnt_y0) : 0.0;
                double m1 = cnt_y1 > 0 ? (s1 / (double)cnt_y1) : 0.0;
                for (int32_t r = 0; r < N_sub; r++) {
                    w_col[r] -= (float)(y_true[r] == 0 ? m0 : m1);
                }
            }

            /* Extract top 2 pooled within-cluster correlated-module axes (w_fac0, w_fac1) via power iteration */
            double *w_ptrs[2] = { w_fac0, w_fac1 };
            double v_within[2] = { 0.0, 0.0 };
            sm_rng wrng;
            sm_rng_seed(&wrng, (uint64_t)seed_ull ^ 0x6a09e667f3bcc908ULL);
            double dof_w = (double)(N_sub > 2 ? (N_sub - 2) : 1);

            for (int f = 0; f < 2; f++) {
                double *wf = w_ptrs[f];
                double nw = 0.0;
                for (int32_t g = 0; g < M_hvg; g++) {
                    wf[g] = sm_rng_u01_open(&wrng) - 0.5;
                    nw += wf[g] * wf[g];
                }
                nw = 1.0 / sqrt(nw > 1e-12 ? nw : 1.0);
                for (int32_t g = 0; g < M_hvg; g++) wf[g] *= nw;

                for (int it = 0; it < 6; it++) {
                    memset(u_vec, 0, (size_t)N_sub * sizeof(double));
                    for (int32_t g = 0; g < M_hvg; g++) {
                        double wg = wf[g];
                        const float *w_col = W_res + (int64_t)g * N_sub;
                        for (int32_t r = 0; r < N_sub; r++) u_vec[r] += (double)w_col[r] * wg;
                    }
                    double nv = 0.0;
                    for (int32_t g = 0; g < M_hvg; g++) {
                        const float *w_col = W_res + (int64_t)g * N_sub;
                        double acc = 0.0;
                        for (int32_t r = 0; r < N_sub; r++) acc += (double)w_col[r] * u_vec[r];
                        v_nxt[g] = acc;
                        nv += acc * acc;
                    }
                    if (nv <= 1e-20) break;
                    nv = 1.0 / sqrt(nv);
                    for (int32_t g = 0; g < M_hvg; g++) wf[g] = v_nxt[g] * nv;
                }
                memset(u_vec, 0, (size_t)N_sub * sizeof(double));
                for (int32_t g = 0; g < M_hvg; g++) {
                    double wg = wf[g];
                    const float *w_col = W_res + (int64_t)g * N_sub;
                    for (int32_t r = 0; r < N_sub; r++) u_vec[r] += (double)w_col[r] * wg;
                }
                double ss_u = 0.0;
                for (int32_t r = 0; r < N_sub; r++) ss_u += u_vec[r] * u_vec[r];
                v_within[f] = ss_u / dof_w;
                if (f == 0 && ss_u > 1e-12) {
                    /* Deflate rank-1 within-cluster component before extracting second orthogonal module */
                    for (int32_t g = 0; g < M_hvg; g++) {
                        float wg = (float)wf[g];
                        float *w_col = W_res + (int64_t)g * N_sub;
                        for (int32_t r = 0; r < N_sub; r++) w_col[r] -= (float)u_vec[r] * wg;
                    }
                }
            }

            int32_t n_strata = N_sub >= 128 ? 8 : (N_sub >= 32 ? 4 : 1);

            for (int r_dd = 0; r_dd < n_dd; r_dd++) {
                memcpy(X_raw_dd, X_raw_base, xq_sz * sizeof(int32_t));
                sm_rng drng;
                sm_rng_seed(&drng, (uint64_t)seed_ull ^ ((uint64_t)(r_dd + 101) * 0x94d049bb133111ebULL));

                /* Permute RAW integer counts per gene within library-size strata */
                for (int32_t g = 0; g < M_hvg; g++) {
                    int32_t *col_raw = X_raw_dd + (int64_t)g * N_sub;
                    for (int st = 0; st < n_strata; st++) {
                        int32_t s0 = (st * N_sub) / n_strata;
                        int32_t s1 = ((st + 1) * N_sub) / n_strata;
                        int32_t slen = s1 - s0;
                        if (slen <= 1) continue;
                        for (int32_t k = slen - 1; k > 0; k--) {
                            int32_t j = (int32_t)(sm_rng_u64(&drng) % (uint64_t)(k + 1));
                            int32_t ra = lib_ord[s0 + k].row;
                            int32_t rb = lib_ord[s0 + j].row;
                            int32_t tmp = col_raw[ra];
                            col_raw[ra] = col_raw[rb];
                            col_raw[rb] = tmp;
                        }
                    }
                }

                /* Recompute null cell library sizes & initial permuted log1p float matrix X_norm_dd */
                for (int32_t r = 0; r < N_sub; r++) dd_lib[r] = non_hvg_lib[r];
                for (int32_t g = 0; g < M_hvg; g++) {
                    const int32_t *col_raw = X_raw_dd + (int64_t)g * N_sub;
                    for (int32_t r = 0; r < N_sub; r++) dd_lib[r] += (double)col_raw[r];
                }
                for (int32_t r = 0; r < N_sub; r++) {
                    if (dd_lib[r] < 1.0) dd_lib[r] = 1.0;
                    dd_lib[r] = target_sum / dd_lib[r]; /* store inv_sf directly */
                }

                for (int32_t g = 0; g < M_hvg; g++) {
                    const int32_t *col_raw = X_raw_dd + (int64_t)g * N_sub;
                    float *col_f = X_norm_dd + (int64_t)g * N_sub;
                    double csum = 0.0;
                    for (int32_t r = 0; r < N_sub; r++) {
                        int32_t x = col_raw[r];
                        if (x > 0) {
                            double v = log1p((double)x * dd_lib[r]);
                            col_f[r] = (float)v;
                            csum += v;
                        } else {
                            col_f[r] = 0.0f;
                        }
                    }
                    col_mu[g] = csum / (double)N_sub;
                }

                /* 6 power iterations on UNSCALED log1p floats X_norm_dd to find MP noise edge lam_mp_dd */
                double norm_v = 0.0;
                for (int32_t g = 0; g < M_hvg; g++) {
                    v_vec[g] = sm_rng_u01_open(&drng) - 0.5;
                    norm_v += v_vec[g] * v_vec[g];
                }
                norm_v = 1.0 / sqrt(norm_v > 1e-12 ? norm_v : 1.0);
                for (int32_t g = 0; g < M_hvg; g++) v_vec[g] *= norm_v;

                for (int it = 0; it < 6; it++) {
                    double dot_mv = 0.0;
                    for (int32_t g = 0; g < M_hvg; g++) dot_mv += col_mu[g] * v_vec[g];
                    for (int32_t i = 0; i < N_sub; i++) u_vec[i] = -dot_mv;
                    for (int32_t g = 0; g < M_hvg; g++) {
                        double vg = v_vec[g];
                        const float *col_f = X_norm_dd + (int64_t)g * N_sub;
                        for (int32_t i = 0; i < N_sub; i++) u_vec[i] += (double)col_f[i] * vg;
                    }
                    double sum_u = 0.0;
                    for (int32_t i = 0; i < N_sub; i++) sum_u += u_vec[i];

                    double nv = 0.0;
                    for (int32_t g = 0; g < M_hvg; g++) {
                        const float *col_f = X_norm_dd + (int64_t)g * N_sub;
                        double acc = 0.0;
                        for (int32_t i = 0; i < N_sub; i++) acc += (double)col_f[i] * u_vec[i];
                        v_nxt[g] = acc - col_mu[g] * sum_u;
                        nv += v_nxt[g] * v_nxt[g];
                    }
                    nv = 1.0 / sqrt(nv > 1e-12 ? nv : 1.0);
                    for (int32_t g = 0; g < M_hvg; g++) v_vec[g] = v_nxt[g] * nv;
                }

                /* Compute top Marchenko-Pastur eigenvalue lam_mp_dd of permuted uncorrelated X_norm_dd */
                double dot_mv0 = 0.0;
                for (int32_t g = 0; g < M_hvg; g++) dot_mv0 += col_mu[g] * v_vec[g];
                for (int32_t i = 0; i < N_sub; i++) u_vec[i] = -dot_mv0;
                for (int32_t g = 0; g < M_hvg; g++) {
                    double vg = v_vec[g];
                    const float *col_f = X_norm_dd + (int64_t)g * N_sub;
                    for (int32_t i = 0; i < N_sub; i++) u_vec[i] += (double)col_f[i] * vg;
                }
                double ss_mp = 0.0;
                for (int32_t i = 0; i < N_sub; i++) ss_mp += u_vec[i] * u_vec[i];
                double lam_mp_dd = ss_mp / (double)(N_sub > 1 ? (N_sub - 1) : 1);

                /* ONLY when pooled within-cluster variance strictly exceeds 1.25 * lam_mp_dd (indicating a true
                 * continuous correlated gene module rather than MP noise or discrete cluster separation!),
                 * inject unimodal Gaussian factor restoring full variance (1 / (1 - 2/pi) = 2.751938393884108).
                 */
                int injected = 0;
                sm_rng frng;
                sm_rng_seed(&frng, (uint64_t)seed_ull ^ ((uint64_t)(r_dd + 503) * 0xbf58476d1ce4e5b9ULL));
                for (int f = 0; f < 2; f++) {
                    if (v_within[f] > 1.25 * lam_mp_dd && v_within[f] > 1e-5) {
                        injected = 1;
                        const double *wf = w_ptrs[f];
                        double extra_var = (v_within[f] - lam_mp_dd) * 2.751938393884108;
                        double z_mean = 0.0;
                        for (int32_t r = 0; r < N_sub; r++) {
                            double z = sm_ndtri(sm_rng_u01_open(&frng));
                            u_vec[r] = z;
                            z_mean += z;
                        }
                        z_mean /= (double)N_sub;
                        double z_ss = 0.0;
                        for (int32_t r = 0; r < N_sub; r++) {
                            u_vec[r] -= z_mean;
                            z_ss += u_vec[r] * u_vec[r];
                        }
                        double amp = sqrt(extra_var * (double)N_sub / (z_ss > 1e-12 ? z_ss : 1.0));
                        for (int32_t g = 0; g < M_hvg; g++) {
                            double wg_amp = amp * wf[g];
                            if (fabs(wg_amp) < 1e-9) continue;
                            float *col_f = X_norm_dd + (int64_t)g * N_sub;
                            for (int32_t r = 0; r < N_sub; r++) {
                                double vn = (double)col_f[r] + wg_amp * u_vec[r];
                                col_f[r] = vn > 0.0 ? (float)vn : 0.0f;
                            }
                        }
                    }
                }

                /* Quantize X_norm_dd into column-major X_dd_q (& recompute PC1 u_vec if correlated module injected) */
                memset(X_dd_q, 0, xq_sz * sizeof(uint8_t));
                for (int32_t g = 0; g < M_hvg; g++) {
                    const float *col_f = X_norm_dd + (int64_t)g * N_sub;
                    uint8_t *col_q = X_dd_q + (int64_t)g * N_sub;
                    double cmin = 1e300, cmax = -1e300, csum = 0.0;
                    for (int32_t r = 0; r < N_sub; r++) {
                        double vf = (double)col_f[r];
                        if (vf > 0.0) {
                            csum += vf;
                            if (vf < cmin) cmin = vf;
                            if (vf > cmax) cmax = vf;
                        }
                    }
                    col_mu[g] = csum / (double)N_sub;
                    double sc = (cmax > cmin + 1e-12) ? (254.0 / (cmax - cmin)) : 0.0;
                    for (int32_t r = 0; r < N_sub; r++) {
                        double vf = (double)col_f[r];
                        if (vf > 0.0) {
                            int bi = 1 + (int)((vf - cmin) * sc);
                            if (bi < 1) bi = 1;
                            if (bi > 255) bi = 255;
                            col_q[r] = (uint8_t)bi;
                        }
                    }
                }

                if (injected) {
                    double nv2 = 0.0;
                    for (int32_t g = 0; g < M_hvg; g++) {
                        v_vec[g] = w_ptrs[0][g];
                        nv2 += v_vec[g] * v_vec[g];
                    }
                    nv2 = 1.0 / sqrt(nv2 > 1e-12 ? nv2 : 1.0);
                    for (int32_t g = 0; g < M_hvg; g++) v_vec[g] *= nv2;
                    for (int it = 0; it < 6; it++) {
                        double dot_mv = 0.0;
                        for (int32_t g = 0; g < M_hvg; g++) dot_mv += col_mu[g] * v_vec[g];
                        for (int32_t i = 0; i < N_sub; i++) u_vec[i] = -dot_mv;
                        for (int32_t g = 0; g < M_hvg; g++) {
                            double vg = v_vec[g];
                            const float *col_f = X_norm_dd + (int64_t)g * N_sub;
                            for (int32_t i = 0; i < N_sub; i++) u_vec[i] += (double)col_f[i] * vg;
                        }
                        double sum_u = 0.0;
                        for (int32_t i = 0; i < N_sub; i++) sum_u += u_vec[i];
                        double nv = 0.0;
                        for (int32_t g = 0; g < M_hvg; g++) {
                            const float *col_f = X_norm_dd + (int64_t)g * N_sub;
                            double acc = 0.0;
                            for (int32_t i = 0; i < N_sub; i++) acc += (double)col_f[i] * u_vec[i];
                            v_nxt[g] = acc - col_mu[g] * sum_u;
                            nv += v_nxt[g] * v_nxt[g];
                        }
                        nv = 1.0 / sqrt(nv > 1e-12 ? nv : 1.0);
                        for (int32_t g = 0; g < M_hvg; g++) v_vec[g] = v_nxt[g] * nv;
                    }
                }

                for (int32_t i = 0; i < N_sub; i++) {
                    proj_ord[i].val = u_vec[i];
                    proj_ord[i].row = i;
                }
                sort_nz_desc(proj_ord, N_sub);
                memset(dd_ybits, 0, (size_t)N_sub * 2 * sizeof(uint64_t));
                int32_t half = N_sub / 2;
                for (int32_t i = 0; i < half; i++) {
                    dd_ybits[(int64_t)proj_ord[i].row * 2 + 0] = 1ULL;
                }

                double single_acc = 0.5;
                choir_rf_ctx dd_ctx = {
                    .N_sub = N_sub, .M_hvg = M_hvg, .n_words = 2,
                    .n_trees = n_trees, .max_depth = max_depth, .mtry = mtry,
                    .seed = (uint64_t)seed_ull ^ (uint64_t)(r_dd * 7919 + 17),
                    .X_q = X_dd_q, .y_bits = dd_ybits, .acc_out = &single_acc
                };
                choir_perm_worker(&dd_ctx, 0, 0);
                dd_out[r_dd] = single_acc;
            }
        }
        free(X_raw_base); free(X_raw_dd); free(X_norm_dd); free(W_res); free(X_dd_q);
        free(non_hvg_lib); free(dd_lib); free(lib_ord); free(proj_ord);
        free(col_mu); free(w_fac0); free(w_fac1); free(v_vec); free(v_nxt); free(u_vec); free(dd_ybits);
    }

    free(X_q); free(y_bits); free(c_min); free(c_max); free(perm_buf);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&b_ip); PyBuffer_Release(&b_idx); PyBuffer_Release(&b_dat);
    PyBuffer_Release(&b_y); PyBuffer_Release(&b_lib); PyBuffer_Release(&b_acc); PyBuffer_Release(&b_dd);
    Py_RETURN_NONE;

fail:
    if (b_ip.buf) PyBuffer_Release(&b_ip);
    if (b_idx.buf) PyBuffer_Release(&b_idx);
    if (b_dat.buf) PyBuffer_Release(&b_dat);
    if (b_y.buf) PyBuffer_Release(&b_y);
    if (b_lib.buf) PyBuffer_Release(&b_lib);
    if (b_acc.buf) PyBuffer_Release(&b_acc);
    if (b_dd.buf) PyBuffer_Release(&b_dd);
    return NULL;
}

/* =========================================================================================
 * Module Registration (Py_LIMITED_API=0x030B0000)
 * ========================================================================================= */

static PyMethodDef CombinatorialMethods[] = {
    {"comet_singleton_xlmhg", py_comet_singleton_xlmhg, METH_VARARGS, "Multi-threaded XL-mHG singleton thresholding."},
    {"comet_xlmhg_exact_pval", py_comet_xlmhg_exact_pval, METH_VARARGS, "Exact Wagner (2015) XL-mHG dynamic programming p-value."},
    {"comet_pack_bitmasks_csr", py_comet_pack_bitmasks_csr, METH_VARARGS, "Pack thresholded CSR columns into uint64 bitmasks."},
    {"comet_pairwise_all_counts", py_comet_pairwise_all_counts, METH_VARARGS, "Exact 4-gate pairwise contingency counts."},
    {"comet_scan_cluster_gates", py_comet_scan_cluster_gates, METH_VARARGS, "Branch-and-bound 1/2/3-gene COMET boolean gate scanner."},
    {"csr_cluster_medians", py_csr_cluster_medians, METH_VARARGS, "Exact sparse cluster medians via quickselect."},
    {"csr_col_quantiles", py_csr_col_quantiles, METH_VARARGS, "Exact sparse column upper quantiles via quickselect."},
    {"sparse_hist_rf_ovr", py_sparse_hist_rf_ovr, METH_VARARGS, "256-bin sparse-nonzero histogram Random Forest (1-vs-rest)."},
    {"eval_fbeta_barcodes", py_eval_fbeta_barcodes, METH_VARARGS, "Combinatorial shallow CART F_beta barcode evaluator."},
    {"nb_fit_marginals_csr", py_nb_fit_marginals_csr, METH_VARARGS, "Sparse NB marginal MLE with 64-entry digamma LUT."},
    {"copula_accum_chunk_ssyrk", py_copula_accum_chunk_ssyrk, METH_VARARGS, "Bounded-RAM randomized quantile normal score ssyrk chunk."},
    {"copula_sim_chunk_csr", py_copula_sim_chunk_csr, METH_VARARGS, "Cholesky sgemm + zero-short-circuited NB inverse chunk."},
    {"choir_multi_perm_rf", py_choir_multi_perm_rf, METH_VARARGS, "128-bit multi-permutation L2-resident uint8 histogram RF."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef combinatorial_module = {
    PyModuleDef_HEAD_INIT,
    "sscm_methods._core._c_combinatorial",
    "C11 combinatorial & post-clustering kernels for sscm_methods.",
    -1,
    CombinatorialMethods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__c_combinatorial(void) {
    return PyModule_Create(&combinatorial_module);
}
