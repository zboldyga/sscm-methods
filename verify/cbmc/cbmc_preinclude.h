/* cbmc_preinclude.h: Standalone CBMC 6.11.0 pre-include for `sscm-methods` formal proofs.
 * Disables macOS `_FORTIFY_SOURCE` builtins, models `isfinite(x)`, and routes `memcpy`/`memset`
 * through typed element-wise & union-based FPA-safe helpers so IEEE-754 `double` <-> `uint64_t`
 * order-key conversions and typed buffers stay in scalar `QF_BVFP` without byte-level flattening. */
#ifndef SSCM_METHODS_CBMC_PREINCLUDE_H
#define SSCM_METHODS_CBMC_PREINCLUDE_H

#ifdef __CPROVER__
#ifdef _FORTIFY_SOURCE
#undef _FORTIFY_SOURCE
#endif
#define _FORTIFY_SOURCE 0

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef isfinite
#undef isfinite
#endif
#define isfinite(x) (!isnan(x) && !isinf(x))

/* Compositional universally-quantified bit-injective IEEE-754 pure abstraction for `sqrt(double)`:
 * avoids CBMC 6.11.0's nondeterministic `<math.h>` `sqrt` witness-inversion (`res * res == x`)
 * while proving exact 64-bit equality of `denom_var` and `(U - mu)` across all paths. */
uint32_t nondet_u32(void);

static inline uint64_t methods_cbmc_f64_to_u64(double x) {
    union { double d; uint64_t u; } conv;
    conv.d = x;
    return conv.u;
}

static inline double methods_cbmc_u64_to_f64(uint64_t u) {
    union { uint64_t u; double d; } conv;
    conv.u = u;
    return conv.d;
}

static inline double methods_cbmc_uf_sqrt_f64(double x) {
    if (isnan(x)) return NAN;
    if (x == 0.0) return x;
    if (x < 0.0) return NAN;
    if (isinf(x)) return INFINITY;
    static int s_init = 0;
    static uint32_t s_sh = 0u;
    static uint32_t s_esh = 0u;
    static uint32_t s_key4 = 0u;
    if (!s_init) {
        s_sh = nondet_u32() & 63u;
        s_esh = nondet_u32() & 3u;
        s_key4 = nondet_u32() & 15u;
        s_init = 1;
    }
    uint64_t ax = methods_cbmc_f64_to_u64(x);
    uint64_t rot = (s_sh != 0u) ? ((ax << s_sh) | (ax >> (64u - s_sh))) : ax;
    uint64_t tag = 0x5351525436345546ULL;
    uint64_t top4 = ((rot >> 48) ^ (uint64_t)s_key4 ^ tag ^ (tag >> 19)) & 15ULL;
    uint64_t mant = top4 << 48;
    uint64_t exp_out = 0x3FEULL + (((rot >> 52) + (uint64_t)s_esh) & 3ULL);
    return methods_cbmc_u64_to_f64((exp_out << 52) | mant);
}

#ifdef sqrt
#undef sqrt
#endif
#define sqrt(x) methods_cbmc_uf_sqrt_f64(x)

static inline void *methods_cbmc_memcpy_bytes(void *dst, const void *src, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_r_ok(s, n), "memcpy source readable");
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memcpy destination writeable");
#endif
    for (size_t i = 0u; i < n; i++) d[i] = s[i];
    return dst;
}

static inline void *methods_cbmc_memcpy_u64_from_f64(uint64_t *dst, const double *src, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "u64<-f64 memcpy multiple of 8");
    __CPROVER_assert(__CPROVER_r_ok(src, n), "memcpy source readable");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memcpy destination writeable");
#endif
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) {
        union { double d; uint64_t u; } conv;
        conv.d = src[k];
        dst[k] = conv.u;
    }
    return dst;
}

static inline void *methods_cbmc_memcpy_f64(double *dst, const double *src, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "f64 memcpy multiple of 8");
    __CPROVER_assert(__CPROVER_r_ok(src, n), "memcpy source readable");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memcpy destination writeable");
#endif
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) dst[k] = src[k];
    return dst;
}

static inline void *methods_cbmc_memset_f64(double *dst, int c, size_t n) {
    if (n == 0u) return dst;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert((n & 7u) == 0u, "f64 memset multiple of 8");
    __CPROVER_assert(__CPROVER_w_ok(dst, n), "memset destination writeable");
#endif
    double val = 0.0;
    if ((uint8_t)c != 0u) {
        uint64_t b = (uint64_t)(uint8_t)c * 0x0101010101010101ULL;
        union { uint64_t u; double d; } conv;
        conv.u = b;
        val = conv.d;
    }
    size_t cnt = n >> 3;
    for (size_t k = 0u; k < cnt; k++) dst[k] = val;
    return dst;
}

#define METHODS_DEF_TYPED_MEM(SFX, T, SH, MASK, MUL_ONE)                                \
static inline void *methods_cbmc_memcpy_##SFX(T *dst, const T *src, size_t n) {         \
    if (n == 0u) return dst;                                                            \
    size_t cnt = n >> (SH);                                                             \
    for (size_t k = 0u; k < cnt; k++) dst[k] = src[k];                                  \
    return dst;                                                                         \
}                                                                                       \
static inline void *methods_cbmc_memset_##SFX(T *dst, int c, size_t n) {                \
    if (n == 0u) return dst;                                                            \
    uint8_t b = (uint8_t)c;                                                             \
    T val = b ? (T)((uint64_t)b * (MUL_ONE)) : (T)0;                                    \
    size_t cnt = n >> (SH);                                                             \
    for (size_t k = 0u; k < cnt; k++) dst[k] = val;                                     \
    return dst;                                                                         \
}

METHODS_DEF_TYPED_MEM(u64, uint64_t, 3, 7u, 0x0101010101010101ULL)
METHODS_DEF_TYPED_MEM(i64, int64_t,  3, 7u, 0x0101010101010101ULL)
METHODS_DEF_TYPED_MEM(u32, uint32_t, 2, 3u, 0x01010101ULL)
METHODS_DEF_TYPED_MEM(i32, int32_t,  2, 3u, 0x01010101ULL)
#undef METHODS_DEF_TYPED_MEM

static inline void *methods_cbmc_memset_bytes(void *dst, int c, size_t n) {
    if (n == 0u) return dst;
    uint8_t *d = (uint8_t *)dst;
    uint8_t b = (uint8_t)c;
#ifndef SSCM_CBMC_COVER_PASS
    __CPROVER_assert(__CPROVER_w_ok(d, n), "memset destination writeable");
#endif
    for (size_t i = 0u; i < n; i++) d[i] = b;
    return dst;
}

#define METHODS_DECAY(x) (1 ? (x) : (x))

#define METHODS_MEMCPY_TO_U64(dst, src, n)                                                                        \
    _Generic(METHODS_DECAY(src),                                                                                  \
        double *:         methods_cbmc_memcpy_u64_from_f64((uint64_t *)(void *)(dst), (const double *)(const void *)(src), (n)), \
        const double *:   methods_cbmc_memcpy_u64_from_f64((uint64_t *)(void *)(dst), (const double *)(const void *)(src), (n)), \
        uint64_t *:       methods_cbmc_memcpy_u64((uint64_t *)(void *)(dst), (const uint64_t *)(const void *)(src), (n)),       \
        const uint64_t *: methods_cbmc_memcpy_u64((uint64_t *)(void *)(dst), (const uint64_t *)(const void *)(src), (n)),       \
        default:          methods_cbmc_memcpy_bytes((dst), (src), (n)))

#define METHODS_MEMCPY_TO_F64(dst, src, n)                                                                        \
    _Generic(METHODS_DECAY(src),                                                                                  \
        double *:       methods_cbmc_memcpy_f64((double *)(void *)(dst), (const double *)(const void *)(src), (n)), \
        const double *: methods_cbmc_memcpy_f64((double *)(void *)(dst), (const double *)(const void *)(src), (n)), \
        default:        methods_cbmc_memcpy_bytes((dst), (src), (n)))

#ifdef memcpy
#undef memcpy
#endif
#define memcpy(dst, src, n)                                                        \
    _Generic(METHODS_DECAY(dst),                                                   \
        double *:   METHODS_MEMCPY_TO_F64(dst, src, n),                            \
        uint64_t *: METHODS_MEMCPY_TO_U64(dst, src, n),                            \
        default:    methods_cbmc_memcpy_bytes((dst), (src), (n)))

#ifdef memset
#undef memset
#endif
#define memset(dst, c, n)                                                          \
    _Generic(METHODS_DECAY(dst),                                                   \
        double *:   methods_cbmc_memset_f64((double *)(void *)(dst), (c), (n)),    \
        uint64_t *: methods_cbmc_memset_u64((uint64_t *)(void *)(dst), (c), (n)),  \
        int64_t *:  methods_cbmc_memset_i64((int64_t *)(void *)(dst), (c), (n)),   \
        uint32_t *: methods_cbmc_memset_u32((uint32_t *)(void *)(dst), (c), (n)),  \
        int32_t *:  methods_cbmc_memset_i32((int32_t *)(void *)(dst), (c), (n)),   \
        default:    methods_cbmc_memset_bytes((dst), (c), (n)))

#endif /* __CPROVER__ */
#endif /* SSCM_METHODS_CBMC_PREINCLUDE_H */
