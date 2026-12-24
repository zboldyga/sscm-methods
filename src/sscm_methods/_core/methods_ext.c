/* methods_ext.c: Portable ISO C11 Stable ABI (`Py_LIMITED_API = 0x030B0000`) extension for `sscm_methods._ext`.
 *
 * Thin `<Python.h>` wrapper delegating directly to the `<Python.h>`-free kernels in `methods_core.h`:
 *   1. `wilcoxon_slab` -> `sscm_wilcoxon_slab_core`
 *   2. `morans_i_sparse` -> `sscm_morans_i_sparse_core`
 *   3. `csr_morans_slab` -> `sscm_csr_morans_slab_core`
 */

#include <Python.h>
#include "methods_core.h"

#ifdef _WIN32
#define EXPORT
#else
#define EXPORT __attribute__((visibility("default")))
#endif

/* ---------------------------------------------------------------- Capsule, Error & Buffer Helpers */

static const sscm_c_api_v1 *unwrap_c_api(PyObject *cap) {
    if (!PyCapsule_IsValid(cap, SSCM_C_API_CAPSULE_NAME)) {
        PyErr_SetString(PyExc_TypeError, "Expected valid 'sscm._C_API' PyCapsule");
        return NULL;
    }
    const sscm_c_api_v1 *api = (const sscm_c_api_v1 *)PyCapsule_GetPointer(cap, SSCM_C_API_CAPSULE_NAME);
    if (!api) return NULL;
    if (api->api_version != SSCM_C_API_VERSION) {
        PyErr_Format(
            PyExc_RuntimeError,
            "sscm._C_API version mismatch (got %u, expected %u)",
            (unsigned)api->api_version,
            (unsigned)SSCM_C_API_VERSION
        );
        return NULL;
    }
    return api;
}

static PyObject *raise_rc(int rc, const char *detail) {
    if (rc == METHODS_EINTR) {
        if (!PyErr_Occurred()) PyErr_SetInterrupt();
        PyErr_CheckSignals();
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_KeyboardInterrupt, "interrupted");
        return NULL;
    }
    if (rc == METHODS_ENOMEM) {
        return PyErr_NoMemory();
    }
    if (rc == METHODS_ECORRUPT) {
        PyObject *sscm_mod = PyImport_ImportModule("sscm");
        PyObject *exc_type = NULL;
        if (sscm_mod) {
            exc_type = PyObject_GetAttrString(sscm_mod, "CorruptFormatError");
            Py_DECREF(sscm_mod);
        }
        if (!exc_type) {
            PyErr_Clear();
            PyErr_SetString(PyExc_ValueError, detail ? detail : "Corrupt or invalid SSCM stream");
            return NULL;
        }
        PyErr_SetString(exc_type, detail ? detail : "Corrupt or invalid SSCM stream");
        Py_DECREF(exc_type);
        return NULL;
    }
    PyErr_SetString(PyExc_ValueError, detail ? detail : "Invalid argument to sscm_methods kernel");
    return NULL;
}

static int get_opt_ro_buf(PyObject *obj, Py_buffer *view, int *has_out, size_t expected_bytes, const char *name) {
    memset(view, 0, sizeof(*view));
    if (obj == NULL || obj == Py_None) {
        *has_out = 0;
        return 0;
    }
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) != 0) return -1;
    if ((size_t)view->len != expected_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(
            PyExc_ValueError,
            "Buffer '%s' byte length (%zd) != expected (%zu)",
            name,
            view->len,
            expected_bytes
        );
        return -1;
    }
    *has_out = 1;
    return 0;
}

static int get_opt_rw_buf(PyObject *obj, Py_buffer *view, int *has_out, size_t expected_bytes, const char *name) {
    memset(view, 0, sizeof(*view));
    if (obj == NULL || obj == Py_None) {
        *has_out = 0;
        return 0;
    }
    if (PyObject_GetBuffer(obj, view, PyBUF_WRITABLE) != 0) return -1;
    if ((size_t)view->len != expected_bytes) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
        PyErr_Format(
            PyExc_ValueError,
            "Writable buffer '%s' byte length (%zd) != expected (%zu)",
            name,
            view->len,
            expected_bytes
        );
        return -1;
    }
    *has_out = 1;
    return 0;
}

static void rel_buf(Py_buffer *view, int has) {
    if (has) {
        PyBuffer_Release(view);
        memset(view, 0, sizeof(*view));
    }
}

/* ---------------------------------------------------------------- Python Bindings */

static PyObject *py_wilcoxon_slab(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap_obj = NULL;
    PyObject *view_obj = NULL;
    PyObject *o_gid = NULL;
    PyObject *o_z = NULL;
    int K = 0;
    int ref_group = -1;
    int tie_correct = 1;
    int nthreads = 1;

    if (!PyArg_ParseTuple(args, "OOOiipiO", &cap_obj, &view_obj, &o_gid, &K, &ref_group, &tie_correct, &nthreads, &o_z)) {
        return NULL;
    }
    const sscm_c_api_v1 *api = unwrap_c_api(cap_obj);
    if (!api) return NULL;

    const sscm_view_handle *handle = NULL;
    int64_t n_rows = 0;
    int64_t n_cols = 0;
    int max_slots = 0;
    int has_dup_cols = 0;
    if (api->unwrap_view(view_obj, &handle, &n_rows, &n_cols, &max_slots, &has_dup_cols) != 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "Expected an sscm CoreView object");
        return NULL;
    }
    if (K <= 0 || ref_group >= K || ref_group < -1) {
        PyErr_SetString(PyExc_ValueError, "Invalid K or ref_group in wilcoxon_slab");
        return NULL;
    }

    Py_buffer b_gid;
    Py_buffer b_z;
    memset(&b_gid, 0, sizeof(b_gid));
    memset(&b_z, 0, sizeof(b_z));
    int h_gid = 0;
    int h_z = 0;
    int rc = METHODS_OK;

    if (get_opt_ro_buf(o_gid, &b_gid, &h_gid, (size_t)n_rows * 4u, "group_id") != 0 ||
        get_opt_rw_buf(o_z, &b_z, &h_z, (size_t)K * (size_t)n_cols * 8u, "out_z") != 0) {
        goto done;
    }
    if (n_rows > 0 && !h_gid) {
        PyErr_SetString(PyExc_ValueError, "group_id buffer required when n_out_rows > 0");
        goto done;
    }
    if (n_cols > 0 && !h_z) {
        PyErr_SetString(PyExc_ValueError, "out_z buffer required when n_out_cols > 0");
        goto done;
    }

    rc = sscm_wilcoxon_slab_core(
        api,
        handle,
        n_rows,
        n_cols,
        max_slots,
        h_gid ? (const int32_t *)b_gid.buf : NULL,
        (int32_t)K,
        (int32_t)ref_group,
        tie_correct ? 1 : 0,
        nthreads,
        h_z ? (double *)b_z.buf : NULL
    );

done:
    rel_buf(&b_gid, h_gid);
    rel_buf(&b_z, h_z);
    if (PyErr_Occurred()) return NULL;
    if (rc != METHODS_OK) return raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_morans_i_sparse(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap_obj = NULL;
    PyObject *view_obj = NULL;
    PyObject *o_ip = NULL;
    PyObject *o_idx = NULL;
    PyObject *o_dat = NULL;
    PyObject *o_rc = NULL;
    PyObject *o_num = NULL;
    PyObject *o_den = NULL;
    long long w_nnz_ll = 0;
    double s0 = 0.0;
    int is_f32 = 0;
    int nthreads = 1;
    int w_checked = 0;

    if (!PyArg_ParseTuple(
            args,
            "OOOOOLOdpiOO|p",
            &cap_obj,
            &view_obj,
            &o_ip,
            &o_idx,
            &o_dat,
            &w_nnz_ll,
            &o_rc,
            &s0,
            &is_f32,
            &nthreads,
            &o_num,
            &o_den,
            &w_checked)) {
        return NULL;
    }
    const sscm_c_api_v1 *api = unwrap_c_api(cap_obj);
    if (!api) return NULL;

    const sscm_view_handle *handle = NULL;
    int64_t N = 0;
    int64_t B = 0;
    int max_slots = 0;
    int has_dup_cols = 0;
    if (api->unwrap_view(view_obj, &handle, &N, &B, &max_slots, &has_dup_cols) != 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "Expected an sscm CoreView object");
        return NULL;
    }
    if (w_nnz_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid w_nnz in morans_i_sparse");
        return NULL;
    }

    Py_buffer b_ip, b_idx, b_dat, b_rc, b_num, b_den;
    memset(&b_ip, 0, sizeof(b_ip));
    memset(&b_idx, 0, sizeof(b_idx));
    memset(&b_dat, 0, sizeof(b_dat));
    memset(&b_rc, 0, sizeof(b_rc));
    memset(&b_num, 0, sizeof(b_num));
    memset(&b_den, 0, sizeof(b_den));
    int h_ip = 0, h_idx = 0, h_dat = 0, h_rc = 0, h_num = 0, h_den = 0;
    int rc = METHODS_OK;

    if (get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(N + 1) * sizeof(int64_t), "w_indptr") != 0 ||
        get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)w_nnz_ll * sizeof(int32_t), "w_indices") != 0 ||
        get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)w_nnz_ll * sizeof(double), "w_data") != 0 ||
        get_opt_ro_buf(o_rc, &b_rc, &h_rc, (size_t)N * sizeof(double), "rc_sum") != 0 ||
        get_opt_rw_buf(o_num, &b_num, &h_num, (size_t)B * sizeof(double), "out_num") != 0 ||
        get_opt_rw_buf(o_den, &b_den, &h_den, (size_t)B * sizeof(double), "out_den") != 0) {
        goto done;
    }
    if (!h_ip || (w_nnz_ll > 0 && (!h_idx || !h_dat)) || (N > 0 && !h_rc) || (B > 0 && (!h_num || !h_den))) {
        PyErr_SetString(PyExc_ValueError, "Required buffer argument is None in morans_i_sparse");
        goto done;
    }

    rc = sscm_morans_i_sparse_core(
        api,
        handle,
        N,
        B,
        max_slots,
        has_dup_cols,
        (const int64_t *)b_ip.buf,
        w_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
        w_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
        (int64_t)w_nnz_ll,
        N > 0 ? (const double *)b_rc.buf : NULL,
        s0,
        is_f32 ? 1 : 0,
        w_checked ? 1 : 0,
        nthreads,
        B > 0 ? (double *)b_num.buf : NULL,
        B > 0 ? (double *)b_den.buf : NULL
    );

done:
    rel_buf(&b_den, h_den);
    rel_buf(&b_num, h_num);
    rel_buf(&b_rc, h_rc);
    rel_buf(&b_dat, h_dat);
    rel_buf(&b_idx, h_idx);
    rel_buf(&b_ip, h_ip);
    if (PyErr_Occurred()) return NULL;
    if (rc == MORAN_FALLBACK_DENSE) Py_RETURN_FALSE;
    if (rc != METHODS_OK) return raise_rc(rc, NULL);
    Py_RETURN_TRUE;
}

static PyObject *py_csr_morans_slab(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *cap_obj = NULL;
    PyObject *o_ip = NULL;
    PyObject *o_idx = NULL;
    PyObject *o_dat = NULL;
    PyObject *o_slab = NULL;
    PyObject *o_num = NULL;
    PyObject *o_den = NULL;
    long long n_ll = 0;
    long long w_nnz_ll = 0;
    int b_cols = 0;
    int is_f32 = 0;
    int nthreads = 1;

    if (!PyArg_ParseTuple(
            args,
            "OLiOOOLOpiOO",
            &cap_obj,
            &n_ll,
            &b_cols,
            &o_ip,
            &o_idx,
            &o_dat,
            &w_nnz_ll,
            &o_slab,
            &is_f32,
            &nthreads,
            &o_num,
            &o_den)) {
        return NULL;
    }
    const sscm_c_api_v1 *api = unwrap_c_api(cap_obj);
    if (!api) return NULL;

    if (n_ll < 0 || b_cols < 0 || w_nnz_ll < 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid dimensions in csr_morans_slab");
        return NULL;
    }
    size_t esz = is_f32 ? 4u : 8u;
    Py_buffer b_ip, b_idx, b_dat, b_slab, b_num, b_den;
    memset(&b_ip, 0, sizeof(b_ip));
    memset(&b_idx, 0, sizeof(b_idx));
    memset(&b_dat, 0, sizeof(b_dat));
    memset(&b_slab, 0, sizeof(b_slab));
    memset(&b_num, 0, sizeof(b_num));
    memset(&b_den, 0, sizeof(b_den));
    int h_ip = 0, h_idx = 0, h_dat = 0, h_slab = 0, h_num = 0, h_den = 0;
    int rc = METHODS_OK;

    if (get_opt_ro_buf(o_ip, &b_ip, &h_ip, (size_t)(n_ll + 1) * sizeof(int64_t), "w_indptr") != 0 ||
        get_opt_ro_buf(o_idx, &b_idx, &h_idx, (size_t)w_nnz_ll * sizeof(int32_t), "w_indices") != 0 ||
        get_opt_ro_buf(o_dat, &b_dat, &h_dat, (size_t)w_nnz_ll * sizeof(double), "w_data") != 0 ||
        get_opt_rw_buf(o_slab, &b_slab, &h_slab, (size_t)n_ll * (size_t)b_cols * esz, "slab") != 0 ||
        get_opt_rw_buf(o_num, &b_num, &h_num, (size_t)b_cols * sizeof(double), "out_num") != 0 ||
        get_opt_rw_buf(o_den, &b_den, &h_den, (size_t)b_cols * sizeof(double), "out_den") != 0) {
        goto done;
    }
    if (!h_ip || (w_nnz_ll > 0 && (!h_idx || !h_dat)) ||
        (n_ll > 0 && b_cols > 0 && !h_slab) || (b_cols > 0 && (!h_num || !h_den))) {
        PyErr_SetString(PyExc_ValueError, "Required buffer argument is None in csr_morans_slab");
        goto done;
    }

    rc = sscm_csr_morans_slab_core(
        api,
        (int64_t)n_ll,
        (int32_t)b_cols,
        (const int64_t *)b_ip.buf,
        w_nnz_ll > 0 ? (const int32_t *)b_idx.buf : NULL,
        w_nnz_ll > 0 ? (const double *)b_dat.buf : NULL,
        (int64_t)w_nnz_ll,
        h_slab ? b_slab.buf : NULL,
        is_f32 ? 1 : 0,
        nthreads,
        h_num ? (double *)b_num.buf : NULL,
        h_den ? (double *)b_den.buf : NULL
    );

done:
    rel_buf(&b_den, h_den);
    rel_buf(&b_num, h_num);
    rel_buf(&b_slab, h_slab);
    rel_buf(&b_dat, h_dat);
    rel_buf(&b_idx, h_idx);
    rel_buf(&b_ip, h_ip);
    if (PyErr_Occurred()) return NULL;
    if (rc != METHODS_OK) return raise_rc(rc, NULL);
    Py_RETURN_NONE;
}

static PyMethodDef methods_ext_methods[] = {
    {"wilcoxon_slab", py_wilcoxon_slab, METH_VARARGS, "Exact tie-corrected Mann-Whitney-Wilcoxon z-scores over an sscm CoreView slab."},
    {"morans_i_sparse", py_morans_i_sparse, METH_VARARGS, "Multi-threaded sparse tile-grid Moran's I slab kernel via sscm._C_API."},
    {"csr_morans_slab", py_csr_morans_slab, METH_VARARGS, "Multi-threaded centered dense-slab spatial Moran's I kernel via sscm._C_API."},
    {NULL, NULL, 0, NULL}
};

static int methods_ext_exec(PyObject *m) {
    if (PyModule_AddIntConstant(m, "C_API_VERSION", (long)SSCM_C_API_VERSION) < 0) return -1;
    return 0;
}

static PyModuleDef_Slot methods_ext_slots[] = {
    {Py_mod_exec, (void *)methods_ext_exec},
#if !defined(Py_LIMITED_API) && defined(Py_GIL_DISABLED)
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}
};

static struct PyModuleDef methods_ext_def = {
    PyModuleDef_HEAD_INIT,
    .m_name = "sscm_methods._ext",
    .m_doc = "Portable C11 Stable ABI domain kernels for sscm-methods consuming sscm._C_API.",
    .m_size = 0,
    .m_methods = methods_ext_methods,
    .m_slots = methods_ext_slots,
};

EXPORT PyMODINIT_FUNC PyInit__ext(void) {
    return PyModuleDef_Init(&methods_ext_def);
}
