#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../inst/include/ucminfrust_api.h"

typedef struct {
    size_t n;
    size_t nn;
    double grtol;
    double xtol;
    double stepmax;
    int maxeval;
    int has_invh;

    size_t eval_x_offset;
    size_t eval_g_offset;
    double eval_f;

    double fx;
    int neval;
    double nmh;
    double nmx;
    double nmg;
    double dx;
    int usedel;
    int redu;
    int status;
    int phase;

    double sl0;
    double slthr;
    double fi0;
    double slps0;
    double slps1;
    double lo_a;
    double lo_f;
    double lo_dp;
    double b_a;
    double b_f;
    double b_dp;
    double alpha;
    double fxn;
    double gamma;
    int nev;
    int ls_ok;
} UcminfRevState;

typedef struct {
    double *env_ptr;
    double *y_ptr;
    size_t n_sites;
    size_t p;
    double l2_reg;
} EcoDemoCtxC;

extern size_t ucminfrust_work_len(size_t n);
extern int ucminfrust_rev_init_c(
    UcminfRevState *st, size_t n, double grtol, double xtol, double stepmax,
    int maxeval, int has_invh, double *work, size_t work_len);
extern int ucminfrust_rev_step_c(UcminfRevState *st, double *work, size_t work_len);
extern void ucminfrust_xptr_run_c(
    size_t n, double *work, size_t work_len,
    double grtol, double xtol, double stepmax, int maxeval, int has_invh,
    ucminf_xptr_cb cb, void *ctx,
    double *out_f, int *out_neval, double *out_maxgrad, double *out_laststep, int *out_status);
extern void ucminfrust_run_rosenbrock_c(
    size_t n, double *work, size_t work_len,
    double grtol, double xtol, double stepmax, int maxeval, int has_invh,
    double *out_f, int *out_neval, double *out_maxgrad, double *out_laststep, int *out_status);
extern void ucminfrust_run_ecodemo_rowmajor_c(
    size_t n, double *work, size_t work_len,
    double grtol, double xtol, double stepmax, int maxeval, int has_invh,
    const EcoDemoCtxC *ctx,
    double *out_f, int *out_neval, double *out_maxgrad, double *out_laststep, int *out_status);
extern void ucminfrust_eval_rosenbrock_nd(int n, const double *x, double *f, double *g, void *ctx);
extern void ucminfrust_eval_ecodemo_sdm(int n, const double *x, double *f, double *g, void *ctx);

void rust_eh_personality(void) {}

static SEXP get_list_elem(SEXP list, const char *name) {
    SEXP names = Rf_getAttrib(list, R_NamesSymbol);
    if (names == R_NilValue) return R_NilValue;
    R_len_t len = Rf_length(list);
    for (R_len_t i = 0; i < len; ++i) {
        if (strcmp(CHAR(STRING_ELT(names, i)), name) == 0) {
            return VECTOR_ELT(list, i);
        }
    }
    return R_NilValue;
}

static SEXP pack_result_sexp(int n, int nn, const double *work,
                             double fval, int status, int neval,
                             double maxgrad, double laststep, double stepmax) {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 8));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 8));
    SEXP par_out = PROTECT(Rf_allocVector(REALSXP, n));
    SEXP invh_out = PROTECT(Rf_allocVector(REALSXP, nn));

    memcpy(REAL(par_out), work, (size_t)n * sizeof(double));
    memcpy(REAL(invh_out), work + 7 * (size_t)n, (size_t)nn * sizeof(double));

    SET_STRING_ELT(nms, 0, Rf_mkChar("par"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("value"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("convergence"));
    SET_STRING_ELT(nms, 3, Rf_mkChar("neval"));
    SET_STRING_ELT(nms, 4, Rf_mkChar("maxgradient"));
    SET_STRING_ELT(nms, 5, Rf_mkChar("laststep"));
    SET_STRING_ELT(nms, 6, Rf_mkChar("stepmax"));
    SET_STRING_ELT(nms, 7, Rf_mkChar("invhessian_lt"));

    SET_VECTOR_ELT(out, 0, par_out);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(fval));
    SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(status));
    SET_VECTOR_ELT(out, 3, Rf_ScalarInteger(neval));
    SET_VECTOR_ELT(out, 4, Rf_ScalarReal(maxgrad));
    SET_VECTOR_ELT(out, 5, Rf_ScalarReal(laststep));
    SET_VECTOR_ELT(out, 6, Rf_ScalarReal(stepmax));
    SET_VECTOR_ELT(out, 7, invh_out);
    Rf_setAttrib(out, R_NamesSymbol, nms);

    UNPROTECT(4);
    return out;
}

static void extract_ctrl_common(SEXP control, int n, int nn, double *grtol, double *xtol,
                                double *stepmax, int *maxeval, int *has_invh, double *d_dest) {
    *grtol = Rf_asReal(get_list_elem(control, "grtol"));
    *xtol = Rf_asReal(get_list_elem(control, "xtol"));
    *stepmax = Rf_asReal(get_list_elem(control, "stepmax"));
    *maxeval = Rf_asInteger(get_list_elem(control, "maxeval"));
    SEXP invh_sexp = get_list_elem(control, "invhessian_lt");
    if (invh_sexp != R_NilValue) {
        if (Rf_length(invh_sexp) != nn) {
            Rf_error("invhessian_lt must have length n*(n+1)/2 = %d", nn);
        }
        SEXP invh_dbl = PROTECT(Rf_coerceVector(invh_sexp, REALSXP));
        memcpy(d_dest, REAL(invh_dbl), (size_t)nn * sizeof(double));
        UNPROTECT(1);
        *has_invh = 1;
    } else {
        *has_invh = 0;
    }
}

static size_t checked_ucminf_workspace(int n, int *out_nn) {
    if (n <= 0 || n > 32768) {
        Rf_error("par length must be between 1 and 32768 (got %d)", n);
    }
    int nn = n * (n + 1) / 2;
    size_t work_len = ucminfrust_work_len((size_t)n);
    size_t min_req = 7 * (size_t)n + 2 * (size_t)nn;
    if (work_len < min_req) {
        Rf_error("invalid ucminfrust workspace length (%zu < %zu)", work_len, min_req);
    }
    *out_nn = nn;
    return work_len;
}

SEXP C_ucminfrust_fn(SEXP par_sexp, SEXP fn_sexp, SEXP gr_sexp,
                     SEXP has_gr_sexp, SEXP control_sexp, SEXP rho_sexp) {
    int n = Rf_length(par_sexp);
    int nn = 0;
    size_t work_len = checked_ucminf_workspace(n, &nn);

    SEXP par_dbl = PROTECT(Rf_coerceVector(par_sexp, REALSXP));
    int has_gr = Rf_asLogical(has_gr_sexp);
    int grad_type = Rf_asInteger(get_list_elem(control_sexp, "grad_type"));
    SEXP gradstep_sexp = get_list_elem(control_sexp, "gradstep");
    if (Rf_length(gradstep_sexp) < 2) Rf_error("gradstep must have length 2");
    SEXP gs_dbl = PROTECT(Rf_coerceVector(gradstep_sexp, REALSXP));
    double gradstep_rel = REAL(gs_dbl)[0];
    double gradstep_abs = REAL(gs_dbl)[1];

    double *work = (double *)R_alloc(work_len, sizeof(double));
    memset(work, 0, work_len * sizeof(double));
    memcpy(work, REAL(par_dbl), (size_t)n * sizeof(double));

    double grtol, xtol, stepmax;
    int maxeval, has_invh;
    extract_ctrl_common(control_sexp, n, nn, &grtol, &xtol, &stepmax, &maxeval,
                        &has_invh, work + 7 * (size_t)n);

    UcminfRevState st;
    memset(&st, 0, sizeof(st));
    int need_eval = ucminfrust_rev_init_c(&st, (size_t)n, grtol, xtol, stepmax,
                                          maxeval, has_invh, work, work_len);

    PROTECT_INDEX x_idx, xm_idx;
    SEXP x_sexp = R_NilValue, x_mut = R_NilValue;
    PROTECT_WITH_INDEX(x_sexp = Rf_allocVector(REALSXP, n), &x_idx);
    PROTECT_WITH_INDEX(x_mut = Rf_allocVector(REALSXP, n), &xm_idx);
    SEXP call_fn = PROTECT(Rf_lang2(fn_sexp, x_sexp));
    SEXP call_mut = PROTECT(Rf_lang2(fn_sexp, x_mut));
    SEXP call_gr = PROTECT(has_gr ? Rf_lang2(gr_sexp, x_sexp) : R_NilValue);

    while (need_eval) {
        if (MAYBE_REFERENCED(x_sexp)) {
            REPROTECT(x_sexp = Rf_allocVector(REALSXP, n), x_idx);
            SETCADR(call_fn, x_sexp);
            if (has_gr) SETCADR(call_gr, x_sexp);
        }
        const double *xv = work + st.eval_x_offset;
        double *gv = work + st.eval_g_offset;
        memcpy(REAL(x_sexp), xv, (size_t)n * sizeof(double));

        SEXP f_res = PROTECT(Rf_eval(call_fn, rho_sexp));
        double fval = Rf_asReal(f_res);
        UNPROTECT(1);

        if (has_gr) {
            SEXP g_res = PROTECT(Rf_eval(call_gr, rho_sexp));
            if (Rf_length(g_res) != n) {
                Rf_error("gradient function must return a numeric vector of length %d", n);
            }
            SEXP g_dbl = PROTECT(Rf_coerceVector(g_res, REALSXP));
            memcpy(gv, REAL(g_dbl), (size_t)n * sizeof(double));
            UNPROTECT(2);
        } else {
            if (MAYBE_REFERENCED(x_mut)) {
                REPROTECT(x_mut = Rf_allocVector(REALSXP, n), xm_idx);
                SETCADR(call_mut, x_mut);
            }
            double *xm = REAL(x_mut);
            memcpy(xm, xv, (size_t)n * sizeof(double));
            for (int i = 0; i < n; ++i) {
                if (MAYBE_REFERENCED(x_mut)) {
                    REPROTECT(x_mut = Rf_allocVector(REALSXP, n), xm_idx);
                    SETCADR(call_mut, x_mut);
                    xm = REAL(x_mut);
                    memcpy(xm, xv, (size_t)n * sizeof(double));
                }
                double xi = xm[i];
                double dx = fabs(xi) * gradstep_rel + gradstep_abs;
                xm[i] = xi + dx;
                SEXP r1 = PROTECT(Rf_eval(call_mut, rho_sexp));
                double f1 = Rf_asReal(r1);
                UNPROTECT(1);
                if (grad_type == 1) {
                    gv[i] = (f1 - fval) / dx;
                } else {
                    if (MAYBE_REFERENCED(x_mut)) {
                        REPROTECT(x_mut = Rf_allocVector(REALSXP, n), xm_idx);
                        SETCADR(call_mut, x_mut);
                        xm = REAL(x_mut);
                        memcpy(xm, xv, (size_t)n * sizeof(double));
                    }
                    xm[i] = xi - dx;
                    SEXP r2 = PROTECT(Rf_eval(call_mut, rho_sexp));
                    double f2 = Rf_asReal(r2);
                    UNPROTECT(1);
                    gv[i] = (f1 - f2) / (2.0 * dx);
                }
                xm[i] = xi;
            }
        }

        st.eval_f = fval;
        need_eval = ucminfrust_rev_step_c(&st, work, work_len);
    }

    SEXP out = pack_result_sexp(n, nn, work, st.fx, st.status, st.neval,
                                st.nmg, st.nmh, stepmax);
    UNPROTECT(7);
    return out;
}

SEXP C_ucminfrust_fdf(SEXP par_sexp, SEXP fdfun_sexp, SEXP control_sexp, SEXP rho_sexp) {
    int n = Rf_length(par_sexp);
    int nn = 0;
    size_t work_len = checked_ucminf_workspace(n, &nn);

    SEXP par_dbl = PROTECT(Rf_coerceVector(par_sexp, REALSXP));
    double *work = (double *)R_alloc(work_len, sizeof(double));
    memset(work, 0, work_len * sizeof(double));
    memcpy(work, REAL(par_dbl), (size_t)n * sizeof(double));

    double grtol, xtol, stepmax;
    int maxeval, has_invh;
    extract_ctrl_common(control_sexp, n, nn, &grtol, &xtol, &stepmax, &maxeval,
                        &has_invh, work + 7 * (size_t)n);

    UcminfRevState st;
    memset(&st, 0, sizeof(st));
    int need_eval = ucminfrust_rev_init_c(&st, (size_t)n, grtol, xtol, stepmax,
                                          maxeval, has_invh, work, work_len);

    PROTECT_INDEX x_idx;
    SEXP x_sexp = R_NilValue;
    PROTECT_WITH_INDEX(x_sexp = Rf_allocVector(REALSXP, n), &x_idx);
    SEXP call_fdf = PROTECT(Rf_lang2(fdfun_sexp, x_sexp));

    while (need_eval) {
        if (MAYBE_REFERENCED(x_sexp)) {
            REPROTECT(x_sexp = Rf_allocVector(REALSXP, n), x_idx);
            SETCADR(call_fdf, x_sexp);
        }
        memcpy(REAL(x_sexp), work + st.eval_x_offset, (size_t)n * sizeof(double));
        SEXP ret = PROTECT(Rf_eval(call_fdf, rho_sexp));
        if (TYPEOF(ret) != VECSXP) Rf_error("fdfun must return a list(f=..., g=...)");
        double fval = Rf_asReal(get_list_elem(ret, "f"));
        SEXP g_sexp = get_list_elem(ret, "g");
        if (Rf_length(g_sexp) != n) Rf_error("fdfun must return g of length %d", n);
        SEXP g_dbl = PROTECT(Rf_coerceVector(g_sexp, REALSXP));
        memcpy(work + st.eval_g_offset, REAL(g_dbl), (size_t)n * sizeof(double));
        UNPROTECT(2);

        st.eval_f = fval;
        need_eval = ucminfrust_rev_step_c(&st, work, work_len);
    }

    SEXP out = pack_result_sexp(n, nn, work, st.fx, st.status, st.neval,
                                st.nmg, st.nmh, stepmax);
    UNPROTECT(3);
    return out;
}

static SEXP xptr_tag(void) {
    static SEXP tag = NULL;
    if (tag == NULL) {
        tag = Rf_install("ucminfrust_xptr_v1");
    }
    return tag;
}

static void finalize_xptr_wrap(SEXP ptr) {
    UcminfXptrWrap *w = (UcminfXptrWrap *)R_ExternalPtrAddr(ptr);
    if (w != NULL) {
        if (w->free_ctx != NULL && w->ctx != NULL) {
            w->free_ctx(w->ctx);
        }
        free(w);
        R_ClearExternalPtr(ptr);
    }
}

static void free_ecodemo_ctx(void *p) {
    EcoDemoCtxC *c = (EcoDemoCtxC *)p;
    if (c != NULL) {
        free(c->env_ptr);
        free(c->y_ptr);
        free(c);
    }
}

SEXP C_make_rosenbrock_nd_xptr(SEXP n_sexp) {
    int n = Rf_asInteger(n_sexp);
    if (n < 2) Rf_error("n must be >= 2");
    UcminfXptrWrap *w = (UcminfXptrWrap *)calloc(1, sizeof(UcminfXptrWrap));
    if (!w) Rf_error("out of memory");
    w->cb = ucminfrust_eval_rosenbrock_nd;
    w->ctx = NULL;
    w->free_ctx = NULL;
    w->kind = 1;
    w->expected_n = (size_t)n;
    SEXP ptr = PROTECT(R_MakeExternalPtr(w, xptr_tag(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, finalize_xptr_wrap, TRUE);
    UNPROTECT(1);
    return ptr;
}

SEXP C_make_ecodemo_sdm_xptr(SEXP env_sexp, SEXP y_sexp, SEXP l2_sexp) {
    SEXP dim = Rf_getAttrib(env_sexp, R_DimSymbol);
    if (dim == R_NilValue || Rf_length(dim) != 2) Rf_error("X must be a numeric matrix");
    int n_sites = INTEGER(dim)[0];
    int p = INTEGER(dim)[1];
    if (n_sites <= 0 || p <= 0) Rf_error("X must have positive dimensions");
    if ((size_t)n_sites > SIZE_MAX / ((size_t)p * sizeof(double))) {
        Rf_error("X dimensions overflow allocation size");
    }
    if (Rf_length(y_sexp) != n_sites) Rf_error("length(y) must match nrow(X)");

    SEXP env_dbl = PROTECT(Rf_coerceVector(env_sexp, REALSXP));
    SEXP y_dbl = PROTECT(Rf_coerceVector(y_sexp, REALSXP));
    double l2_reg = Rf_asReal(l2_sexp);

    EcoDemoCtxC *c = (EcoDemoCtxC *)calloc(1, sizeof(EcoDemoCtxC));
    UcminfXptrWrap *w = (UcminfXptrWrap *)calloc(1, sizeof(UcminfXptrWrap));
    if (!c || !w) {
        free(c);
        free(w);
        Rf_error("out of memory");
    }
    c->n_sites = (size_t)n_sites;
    c->p = (size_t)p;
    c->l2_reg = l2_reg;
    c->env_ptr = (double *)malloc((size_t)n_sites * (size_t)p * sizeof(double));
    c->y_ptr = (double *)malloc((size_t)n_sites * sizeof(double));
    if (!c->env_ptr || !c->y_ptr) {
        free_ecodemo_ctx(c);
        free(w);
        Rf_error("out of memory");
    }
    const double *src = REAL(env_dbl);
    for (int i = 0; i < n_sites; ++i) {
        for (int j = 0; j < p; ++j) {
            c->env_ptr[(size_t)i * (size_t)p + (size_t)j] =
                src[(size_t)j * (size_t)n_sites + (size_t)i];
        }
    }
    memcpy(c->y_ptr, REAL(y_dbl), (size_t)n_sites * sizeof(double));

    w->cb = ucminfrust_eval_ecodemo_sdm;
    w->ctx = c;
    w->free_ctx = free_ecodemo_ctx;
    w->kind = 2;
    w->expected_n = 1 + 2 * (size_t)p + ((size_t)p * ((size_t)p - 1)) / 2;

    SEXP ptr = PROTECT(R_MakeExternalPtr(w, xptr_tag(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, finalize_xptr_wrap, TRUE);
    UNPROTECT(3);
    return ptr;
}

SEXP C_ucminfrust_xptr(SEXP par_sexp, SEXP xptr_sexp, SEXP control_sexp) {
    if (TYPEOF(xptr_sexp) != EXTPTRSXP || R_ExternalPtrTag(xptr_sexp) != xptr_tag()) {
        Rf_error("invalid ucminfrust externalptr");
    }
    UcminfXptrWrap *w = (UcminfXptrWrap *)R_ExternalPtrAddr(xptr_sexp);
    if (!w || !w->cb) Rf_error("null ucminfrust externalptr");

    int n = Rf_length(par_sexp);
    if (w->expected_n > 0 && (size_t)n != w->expected_n) {
        Rf_error("par length (%d) does not match externalptr dimension (%zu)", n, w->expected_n);
    }
    int nn = 0;
    size_t work_len = checked_ucminf_workspace(n, &nn);

    SEXP par_dbl = PROTECT(Rf_coerceVector(par_sexp, REALSXP));
    double *work = (double *)R_alloc(work_len, sizeof(double));
    memset(work, 0, work_len * sizeof(double));
    memcpy(work, REAL(par_dbl), (size_t)n * sizeof(double));

    double grtol, xtol, stepmax;
    int maxeval, has_invh;
    extract_ctrl_common(control_sexp, n, nn, &grtol, &xtol, &stepmax, &maxeval,
                        &has_invh, work + 7 * (size_t)n);

    double fval = 0.0, maxgrad = 0.0, laststep = 0.0;
    int neval = 0, status = 0;
    if (w->kind == 1) {
        ucminfrust_run_rosenbrock_c((size_t)n, work, work_len,
                                    grtol, xtol, stepmax, maxeval, has_invh,
                                    &fval, &neval, &maxgrad, &laststep, &status);
    } else if (w->kind == 2) {
        ucminfrust_run_ecodemo_rowmajor_c((size_t)n, work, work_len,
                                          grtol, xtol, stepmax, maxeval, has_invh,
                                          (const EcoDemoCtxC *)w->ctx,
                                          &fval, &neval, &maxgrad, &laststep, &status);
    } else {
        ucminfrust_xptr_run_c((size_t)n, work, work_len,
                              grtol, xtol, stepmax, maxeval, has_invh,
                              w->cb, w->ctx,
                              &fval, &neval, &maxgrad, &laststep, &status);
    }

    SEXP out = pack_result_sexp(n, nn, work, fval, status, neval,
                                maxgrad, laststep, stepmax);
    UNPROTECT(1);
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"C_ucminfrust_fn", (DL_FUNC)&C_ucminfrust_fn, 6},
    {"C_ucminfrust_fdf", (DL_FUNC)&C_ucminfrust_fdf, 4},
    {"C_ucminfrust_xptr", (DL_FUNC)&C_ucminfrust_xptr, 3},
    {"C_make_rosenbrock_nd_xptr", (DL_FUNC)&C_make_rosenbrock_nd_xptr, 1},
    {"C_make_ecodemo_sdm_xptr", (DL_FUNC)&C_make_ecodemo_sdm_xptr, 3},
    {NULL, NULL, 0}
};

void attribute_visible R_init_ucminfrust(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
    R_RegisterCCallable("ucminfrust", "ucminfrust_work_len", (DL_FUNC)&ucminfrust_work_len);
    R_RegisterCCallable("ucminfrust", "ucminfrust_xptr_run_c", (DL_FUNC)&ucminfrust_xptr_run_c);
}
