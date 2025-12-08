# dlkqr

**Efficient and Robust Variable Selection in Large-Scale Data via L<sup>k</sup>-Quantile Regression with Distributed Computation and Inference**

**Authors:** Abdellah Atanane, Abdallah Mkhadri, Karim Oualkacha  
**Corresponding:** atanane.abdellah@courrier.uqam.ca

---

## 📄 Abstract

Large-scale data analysis poses substantial challenges, including storage constraints, skewed distributions, heteroskedastic variance, and complex relationships between outcomes and high-dimensional covariates. Distributed storage is often the only feasible solution, but it introduces additional obstacles: **limited bandwidth**, **restricted compute sharing**, and **privacy or governance constraints** that prevent pooling raw data.

The **L<sup>k</sup>-quantile regression** framework extends classical quantile and expectile regression and is well suited for robust modeling, especially when \(1 < k \le 2\).  
This package investigates penalized L<sup>k</sup>-quantile regression under high-dimensional distributed settings using:

- **SCAD penalty**,  
- **Adaptive LASSO penalty**,  
- **Communication-efficient optimization**,  
- **Parallel ADMM**,  
- **Surrogate likelihoods for distributed computation**.

To reduce communication and protect privacy, we introduce a **communication-efficient surrogate likelihood**, named **CSLk**, for L<sup>k</sup>-quantile regression.  
Raw data remain strictly local: each machine computes local gradients or surrogate parameters and communicates only small summaries. This ensures:

- **Drastic reduction in communication cost**,  
- **Near-centralized statistical performance**,  
- **No sharing of sensitive raw data across sites**,  
- **Scalability to very large V and high-dimensional p**.

Comprehensive simulation studies demonstrate the accuracy and scalability of the method, and a real-data application shows its practical relevance.

---

# 📘 Overview of the Package

`dlkqr` provides a unified interface for fitting **penalized L<sup>k</sup>-quantile regression** using four approaches:

| Method | Description |
|--------|-------------|
| **cen** | Centralized L<sup>k</sup>-quantile regression on full data |
| **csl** | Communication-efficient surrogate likelihood (privacy-preserving) |
| **sub** | Distributed subsampling estimator |
| **ave** | Averaged local estimators |

The package is designed for **distributed computing environments**, where storing all data in a single machine is infeasible.  
It supports **communication-efficient learning** and **privacy preservation**, key requirements in:

- Healthcare networks  
- Finance  
- Government agencies  
- Federated learning systems  
- Multi-site scientific collaborations  

---

# 🔑 Meaning of Key Arguments

| Argument | Meaning |
|---------|---------|
| **V** | Number of machines holding data |
| **U** | Number of communication rounds (central concept in CSL) |
| **tau** | Quantile level |
| **k** | Power in the L<sup>k</sup> quantile loss |
| **penalty** | `"scad"` or `"alasso"` |
| **lambda_seq** | Regularization path |
| **X_list, Y_list** | Distributed data lists (X,Y per machine) |
| **max_iter** | Max number of ADMM iterations |

---

# 📥 Installation and Minimal Examples

```r
# install.packages("remotes")
remotes::install_github("abdellah-atanane/dlkqr")

# install.packages("remotes")
#remotes::install_github("abdellah-atanane/dlkqr")

library(dlkqr)
set.seed(1)

## ============================================================
## Synthetic distributed dataset
## ============================================================
V <- 15     # number of machines
n <- 100    # sample size per machine
p <- 200    # predictors

# Distributed design matrices: data stored separately on V machines
X_list <- replicate(V, matrix(rnorm(n * p), n, p), simplify = FALSE)

# True sparse coefficients
beta_true <- c(1, -1, rep(0, p - 2))

# Distributed responses
Y_list <- lapply(X_list, function(X) as.numeric(X %*% beta_true + rnorm(n)))

# Global (stacked) data, used only for the centralized benchmark
X <- do.call(rbind, X_list)
Y <- unlist(Y_list)

# Regularization path for penalized L^k-QR
lambda_seq <- exp(seq(log(1), log(0.05), length.out = 100))


## ============================================================
## a) CEN — Centralized benchmark (full data)
## ============================================================
## CEN fits penalized L^k-quantile regression on the full data (X, Y).
## Here V_in is only a *technical* argument used internally to split
## X and Y; conceptually, CEN is the centralized “oracle” that has
## access to all observations on one machine.

fit_cen <- DLkQR(
  method     = "cen",
  X          = X,              # full stacked design matrix
  Y          = Y,              # full stacked response
  lambda_seq = lambda_seq,
  X_list_in  = NULL,           # not needed if V_in is provided
  Y_list_in  = NULL,
  U          = 1L,             # ignored for "cen"
  max_iter   = 50L,
  tau        = 0.5,
  k          = 1.5,
  penalty    = "scad",
  V_in       = V               # <-- avoids "Provide X_list/Y_list or specify V"
)


## ============================================================
## b) AVE — Averaging estimator (distributed, one-shot)
## ============================================================
## AVE is fully distributed:
##   - Each machine j = 1,...,V fits a local penalized L^k-QR using
##     *only* its own data (X_list[[j]], Y_list[[j]]).
##   - The central server never receives the raw data; it only receives
##     the local coefficient vectors β̂_j.
##   - The final estimator is the simple average:
##         β̂_ave = (1/V) Σ_j β̂_j.
##
## Conceptually, AVE works *only* with (X_list, Y_list) and does not
## require centralizing the full dataset.

fit_ave <- DLkQR(
  method     = "ave",
  X          = X,              # not used by the "ave" backend
  Y          = Y,              # provided only to match the interface
  lambda_seq = lambda_seq,
  X_list_in  = X_list,         # distributed design matrices
  Y_list_in  = Y_list,         # distributed responses
  U          = 5L,             # not relevant for "ave"
  max_iter   = 50L,
  tau        = 0.5,
  k          = 1.5,
  penalty    = "scad",
  V_in       = NULL
)


## ============================================================
## c) SUB — Local subsampling on a single machine
## ============================================================
## SUB deliberately uses ONLY the data on *one* chosen machine:
##   - pick an index j0 ∈ {1,...,V};
##   - fit penalized L^k-QR using (X_list[[j0]], Y_list[[j0]]) only;
##   - no communication and no access to the other machines.
##
## This mimics a “quick and dirty” strategy: very cheap (zero
## communication), but it throws away most of the data.

#j0 <- 1  # index of the selected machine

fit_sub <- DLkQR(
  method     = "sub",
  X          = X,                    # not used by "sub" in the C++ backend
  Y          = Y,
  lambda_seq = lambda_seq,
  X_list_in  = X_list,           # only local data from machine j0
  Y_list_in  = Y_list,
  U          = 5L,                   
  max_iter   = 50L,
  tau        = 0.5,
  k          = 1.5,
  penalty    = "scad",
  V_in       = NULL
)


## ============================================================
## d) CSL — Communication-efficient surrogate likelihood
## ============================================================
## CSL is a communication-efficient distributed estimator:
##   - The raw data stay on each machine as (X_list[[j]], Y_list[[j]]).
##   - At each communication round (U):
##       * the central server broadcasts the current β;
##       * each machine computes summaries (gradients / Hessian info)
##         using *only* its own local data;
##       * these low-dimensional summaries are sent back to the center,
##         which updates β.
##
## Conceptually, CSL uses only the distributed lists (X_list, Y_list);
## the full (X, Y) need not be centralized or stored on a single node.

fit_csl <- DLkQR(
  method     = "csl",
  X          = X,              # not used by "csl" in the C++ backend
  Y          = Y,
  lambda_seq = lambda_seq,
  X_list_in  = X_list,         # distributed design matrices
  Y_list_in  = Y_list,         # distributed responses
  U          = 5L,             # number of communication rounds
  max_iter   = 50L,
  tau        = 0.5,
  k          = 1.5,
  penalty    = "scad",
  V_in       = NULL
)


## ============================================================
## ER vs Communication Rounds (U) for CSL
## ============================================================
## For each U, we refit DLkQR(method = "csl") using only (X_list, Y_list)
## and compute the estimation error:
##         ER(U) = || β̂_csl(U) − β_true ||^2.
## The ER(U) curve shows how quickly a few communication rounds already
## reach near-centralized (CEN) performance, illustrating that
## communication is the main resource driving accuracy in large-scale
## distributed L^k-QR.

U_vals  <- 1:10 # grid of candidate communication rounds U (from 1 to 10)

ER_vals <- numeric(length(U_vals))

for (i in seq_along(U_vals)) {
  csl_fit_U <- DLkQR(
    method     = "csl",
    X          = X,
    Y          = Y,
    lambda_seq = lambda_seq,
    X_list_in  = X_list,
    Y_list_in  = Y_list,
    U          = U_vals[i],
    max_iter   = 50L,
    tau        = 0.5,
    k          = 1.5,
    penalty    = "scad",
    V_in       = NULL
  )
  ER_vals[i] <- sum((csl_fit_U$beta_est - beta_true)^2)
}

plot(
  U_vals, ER_vals,
  type = "b", pch = 19,
  xlab = "Communication rounds (U)",
  ylab = "Estimation Error ER(U)",
  main = "CSL: Estimation Error vs Communication Rounds",
  col  = "steelblue"
)


@misc{atanane2025dlkqr,
  title        = {dlkqr: Efficient and Robust Variable Selection in Large-Scale Data via L\textsuperscript{k}-Quantile Regression with Distributed Computation and Inference},
  author       = {Abdellah Atanane and Abdallah Mkhadri and Karim Oualkacha},
  year         = {2025},
  howpublished = {\url{https://github.com/abdellah-atanane/dlkqr}},
  note         = {R package}
}










