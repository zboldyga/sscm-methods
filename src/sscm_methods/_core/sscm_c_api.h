#ifndef SSCM_C_API_H
#define SSCM_C_API_H

#ifndef Py_PYTHON_H
struct _object;
typedef struct _object PyObject;
#endif
#include <stddef.h>
#include <stdint.h>

#define SSCM_C_API_CAPSULE_NAME "sscm._C_API"
#define SSCM_C_API_VERSION      1u

typedef struct sscm_view_handle sscm_view_handle;
typedef struct sscm_row_cursor  sscm_row_cursor;

typedef void (*sscm_ext_item_fn)(
    void *ctx,
    int64_t item,
    int slot,
    sscm_row_cursor *cursor,
    void *extra_scratch
);
typedef sscm_ext_item_fn sscm_c_api_item_fn;

typedef struct {
    uint32_t api_version; /* SSCM_C_API_VERSION == 1 */

    int (*unwrap_view)(
        PyObject *view_obj,
        const sscm_view_handle **out_handle,
        int64_t *out_n_rows,
        int64_t *out_n_cols,
        int *out_max_slots,
        int *out_has_dup_cols
    );

    int (*parallel_for)(
        const sscm_view_handle *handle,
        int64_t n_items,
        int nthreads,
        size_t extra_scratch_bytes,
        sscm_ext_item_fn fn,
        void *ctx
    );

    int (*should_stop)(sscm_row_cursor *cursor);

    void (*set_error)(sscm_row_cursor *cursor, int err_code);

    size_t (*decode_row_f64)(
        sscm_row_cursor *cursor,
        int64_t ro,
        int32_t *out_cols,
        double *out_vals
    );

    size_t (*row_buf_cap)(const sscm_view_handle *handle);
} sscm_c_api_v1;

#endif /* SSCM_C_API_H */
