# dlkqr

**Efficient and Robust Variable Selection in Large-Scale Data  
via L<sup>k</sup>-Quantile Regression with Distributed Computation and Inference**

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

# 📥 Installation

```r
# install.packages("remotes")
remotes::install_github("abdellah-atanane/dlkqr")

library(dlkqr)

library(dlkqr)
set.seed(1)

## ============================================================
## Synthetic distributed dataset
## ============================================================
V <- 15     # number of machines
n <- 100    # sample size per machine
p <- 200    # predictors

# Distributed design matrices
X_list <- replicate(V, matrix(rnorm(n * p), n, p), simplify = FALSE)

# True sparse coefficients
beta_true <- c(1, -1, rep(0, p - 2))

# Distributed responses
Y_list <- lapply(X_list, function(X) as.numeric(X %*% beta_true + rnorm(n)))

# Global data (used only for centralized method)
X <- do.call(rbind, X_list)
Y <- unlist(Y_list)

# Regularization path
lambda_seq <- exp(seq(log(1), log(0.05), length.out = 50))


## ============================================================
## a) AVE — Averaging estimator
## ============================================================
fit_ave <- DLkQR(
  method      = "ave",
  X           = X,
  Y           = Y,
  lambda_seq  = lambda_seq,
  X_list_in   = X_list,
  Y_list_in   = Y_list,
  max_iter    = 50,
  tau         = 0.5,
  k           = 1.5,
  penalty     = "scad",
  V_in        = V
)


## ============================================================
## b) CSL — Communication-efficient surrogate likelihood
## ============================================================
# Fit a communication-efficient distributed L^k-quantile regression model via CSL. 
# Local machines keep the raw data; they only exchange compact gradient/parameter
# summaries with the central server. With just a few communication rounds (U),
# we recover nearly the same estimator as a full-data L^k-QR fit, but at a
# fraction of the communication cost.

fit_csl <- DLkQR(
  method      = "csl",
  X           = X,
  Y           = Y,
  lambda_seq  = lambda_seq,
  X_list_in   = X_list,
  Y_list_in   = Y_list,
  U           = 5,     # communication rounds
  max_iter    = 50,
  tau         = 0.5,
  k           = 1.5,
  penalty     = "scad",
  V_in        = V
)


## ============================================================
## c) SUB — Distributed subsampling
## ============================================================
fit_sub <- DLkQR(
  method      = "sub",
  X           = X,
  Y           = Y,
  lambda_seq  = lambda_seq,
  X_list_in   = X_list,
  Y_list_in   = Y_list,
  U           = 5,
  max_iter    = 50,
  tau         = 0.5,
  k           = 1.5,
  penalty     = "scad",
  V_in        = V
)


## ============================================================
## d) CEN — Centralized benchmark
## ============================================================
fit_cen <- DLkQR(
  method      = "cen",
  X           = X,
  Y           = Y,
  lambda_seq  = lambda_seq,
  U           = 1,     # ignored
  max_iter    = 50,
  tau         = 0.5,
  k           = 1.5,
  penalty     = "scad",
  V_in        = 1
)


## ============================================================
## ER vs Communication Rounds (U)
## ============================================================
## This experiment illustrates the central trade-off of CSL: more communication
## rounds U improve the statistical accuracy of the distributed estimator.
## For each U, we refit DLkQR(method="csl") and record the estimation error:
##          ER(U) = || β̂(U) − β_true ||².
##
## The resulting ER(U) curve shows how quickly a small number of rounds
## is enough to reach near-centralized performance. This highlights that
## communication is the key resource driving accuracy in large-scale
## distributed L^k-QR.

U_vals  <- 1:10
ER_vals <- numeric(length(U_vals))

for (i in seq_along(U_vals)) {
  csl_fit_U <- DLkQR(
    method      = "csl",
    X           = X,
    Y           = Y,
    lambda_seq  = lambda_seq,
    X_list_in   = X_list,
    Y_list_in   = Y_list,
    U           = U_vals[i],
    max_iter    = 50,
    tau         = 0.5,
    k           = 1.5,
    penalty     = "scad",
    V_in        = V
  )
  ER_vals[i] <- sum((csl_fit_U$beta_est - beta_true)^2)
}

plot(
  U_vals, ER_vals, type = "b", pch = 19,
  xlab = "Communication rounds (U)",
  ylab = "Estimation Error (ER)",
  main = "ER vs U using CSL — Communication-Efficient L^k-QR"
)

@misc{atanane2025dlkqr,
  title        = {dlkqr: Efficient and Robust Variable Selection in Large-Scale Data via L\textsuperscript{k}-Quantile Regression with Distributed Computation and Inference},
  author       = {Abdellah Atanane and Abdallah Mkhadri and Karim Oualkacha},
  year         = {2025},
  howpublished = {\url{https://github.com/abdellah-atanane/dlkqr}},
  note         = {R package}
}










