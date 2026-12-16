# ucminfrust

Pure zero-dependency `#![no_std]` Rust implementation of the UCMINF unconstrained nonlinear optimization algorithm for R, with `R_alloc` reverse-communication `.Call` callbacks (`ucminf`) and compiled external-pointer objectives (`ucminf_xptr`).

## Algorithm Scope Freeze

`ucminfrust` is frozen to a **single-algorithm unconstrained BFGS scope**:

- Quasi-Newton BFGS inverse-Hessian updating with Wolfe soft line search and trust-region step-length control (`ucminf` / `ucminf_xptr`).
- No additional optimizer algorithms (such as L-BFGS-B, Nelder-Mead, CG, or constrained solvers) are planned or included in this package.
