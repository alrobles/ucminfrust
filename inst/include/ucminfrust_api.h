#ifndef UCMINFRUST_API_H
#define UCMINFRUST_API_H

#include <R_ext/Rdynload.h>
#include <stddef.h>

#define UCMINFRUST_API_VERSION 1

typedef void (*ucminf_xptr_cb)(int n, const double *x, double *f, double *g, void *ctx);

/* Binary-compatible with "ucminfrust_xptr_v1" externalptr wrapper. */
typedef struct {
    ucminf_xptr_cb cb;
    void *ctx;
    void (*free_ctx)(void *);
    int kind;
    size_t expected_n;
} UcminfXptrWrap;

typedef size_t (*ucminfrust_work_len_fn)(size_t n);
typedef void (*ucminfrust_xptr_run_c_fn)(
    size_t n, double *work, size_t work_len,
    double grtol, double xtol, double stepmax, int maxeval, int has_invh,
    ucminf_xptr_cb cb, void *ctx,
    double *out_f, int *out_neval, double *out_maxgrad,
    double *out_laststep, int *out_status);

typedef struct {
    ucminfrust_work_len_fn work_len;
    ucminfrust_xptr_run_c_fn xptr_run_c;
} UcminfApi;

/* Resolve C callables ONCE on the main R thread prior to any OpenMP region. */
static inline void ucminfrust_load_api(UcminfApi *api) {
    api->work_len = (ucminfrust_work_len_fn)
        R_GetCCallable("ucminfrust", "ucminfrust_work_len");
    api->xptr_run_c = (ucminfrust_xptr_run_c_fn)
        R_GetCCallable("ucminfrust", "ucminfrust_xptr_run_c");
}

#endif
