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

cat("ucminfrust tests OK\n")
