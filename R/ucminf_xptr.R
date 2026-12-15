ucminf_xptr <- function(par, xptr, control = list(), hessian = 0) {
    con <- if (inherits(control, "ucminf_control")) {
        control
    } else {
        do.call(ucminf_control, control)
    }

    ctrl <- list(
        grtol         = con$grtol,
        xtol          = con$xtol,
        stepmax       = con$stepmax,
        maxeval       = as.integer(con$maxeval),
        invhessian_lt = con$invhessian.lt
    )

    res <- .Call(C_ucminfrust_xptr, as.double(par), xptr, ctrl)
    nm <- names(par)
    .ucminf_postprocess(res, par, nm, hessian, trace = 0L)
}

make_rosenbrock_nd_xptr <- function(n) {
    .Call(C_make_rosenbrock_nd_xptr, as.integer(n))
}

make_ecodemo_sdm_xptr <- function(X, y, l2 = 1e-3) {
    .Call(C_make_ecodemo_sdm_xptr, X, as.double(y), as.double(l2))
}
