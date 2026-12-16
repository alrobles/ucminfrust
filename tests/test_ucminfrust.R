library(ucminfrust)

fR <- function(x) (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
gR <- function(x) c(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]),
                    200 * (x[2] - x[1]^2))

res_an <- ucminf(c(-1.2, 1.0), fR, gR, hessian = 3)
stopifnot(res_an$convergence %in% c(1L, 2L), abs(res_an$value) < 1e-12)
stopifnot(max(abs(res_an$par - c(1, 1))) < 1e-6)
stopifnot(is.matrix(res_an$hessian), is.matrix(res_an$invhessian))

res_fd <- ucminf(c(-1.2, 1.0), fR, control = list(grad = "central"))
stopifnot(res_fd$convergence %in% c(1L, 2L), abs(res_fd$value) < 1e-10)

res_fdf <- ucminf(c(-1.2, 1.0), fdfun = function(x) list(f = fR(x), g = gR(x)))
stopifnot(res_fdf$convergence %in% c(1L, 2L), abs(res_fdf$value) < 1e-12)

xp <- make_rosenbrock_nd_xptr(10L)
res_xp <- ucminf_xptr(rep(-1.2, 10), xp)
stopifnot(res_xp$convergence %in% c(1L, 2L), res_xp$value < 1e-11)

# Callback aliasing / MAYBE_REFERENCED check
saved_inputs <- list()
f_alias <- function(x) {
    saved_inputs[[length(saved_inputs) + 1L]] <<- x
    sum((x - 2)^2)
}
res_al <- ucminf(c(0, 0, 0), f_alias)
stopifnot(max(abs(res_al$par - 2)) < 1e-6)
stopifnot(!identical(saved_inputs[[1L]], saved_inputs[[length(saved_inputs)]]))

# FFI bounds guards (Sprint E1)
err_empty <- tryCatch(ucminf(numeric(0), fR), error = function(e) conditionMessage(e))
stopifnot(grepl("between 1 and 32768", err_empty))
err_big <- tryCatch(ucminf(numeric(32769L), fR), error = function(e) conditionMessage(e))
stopifnot(grepl("between 1 and 32768", err_big))

# invhessian.lt warm-start PD, non-PD, and NA/NaN checks (Sprint E6)
pd_lt <- c(0.5, 0.0, 0.25)
res_pd_fn <- ucminf(c(-1.2, 1.0), fR, gR, control = list(invhessian.lt = pd_lt))
res_pd_xp <- ucminf_xptr(c(-1.2, 1.0), make_rosenbrock_nd_xptr(2L),
                         control = list(invhessian.lt = pd_lt))
stopifnot(res_pd_fn$convergence %in% c(1L, 2L),
          res_pd_xp$convergence == res_pd_fn$convergence,
          identical(res_pd_fn$info[["neval"]], res_pd_xp$info[["neval"]]),
          max(abs(res_pd_fn$par - res_pd_xp$par)) < 1e-12)

res_nonpd_fn <- ucminf(c(-1.2, 1.0), fR, gR,
                       control = list(invhessian.lt = c(1.0, 2.0, 1.0)))
stopifnot(res_nonpd_fn$convergence == -7L)
res_nonpd_xp <- ucminf_xptr(c(-1.2, 1.0), make_rosenbrock_nd_xptr(2L),
                            control = list(invhessian.lt = c(1.0, 2.0, 1.0)))
stopifnot(res_nonpd_xp$convergence == -7L)

res_na_fn <- ucminf(c(-1.2, 1.0), fR, gR,
                    control = list(invhessian.lt = c(NA_real_, 0.0, 1.0)))
stopifnot(res_na_fn$convergence == -7L)
res_nan_xp <- ucminf_xptr(c(-1.2, 1.0), make_rosenbrock_nd_xptr(2L),
                           control = list(invhessian.lt = c(NaN, 0.0, 1.0)))
stopifnot(res_nan_xp$convergence == -7L)

# XPtr dimension mismatch guards (Sprint E6)
err_rosen <- tryCatch(ucminf_xptr(rep(0, 3), make_rosenbrock_nd_xptr(4L)),
                      error = function(e) conditionMessage(e))
stopifnot(grepl("does not match externalptr dimension", err_rosen))

X_eco <- matrix(c(0.1, -0.2, 0.3, 0.4, -0.5, 0.6), nrow = 3, ncol = 2)
y_eco <- c(1, 0, 1)
xp_eco <- make_ecodemo_sdm_xptr(X_eco, y_eco)
err_eco <- tryCatch(ucminf_xptr(rep(0, 3), xp_eco),
                    error = function(e) conditionMessage(e))
stopifnot(grepl("does not match externalptr dimension", err_eco))

cat("ucminfrust tests OK\n")
