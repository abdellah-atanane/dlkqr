# dlkqr

**Efficient and Robust Variable Selection in Large-Scale Data  
via L^k-Quantile Regression with Distributed Computation and Inference**

**Authors:** Abdellah Atanane, Abdallah Mkhadri, Karim Oualkacha  
**Corresponding:** atanane.abdellah@courrier.uqam.ca

---

## Abstract

Large-scale data analysis poses substantial challenges, including storage constraints, the presence of skewed distributions, heteroskedastic variance structures, and intricate dependencies between outcomes and high-dimensional covariates. Distributed storage offers an effective solution by alleviating the burden on any single system. The L^k-quantile regression framework, which extends the concepts of both quantile and expectile regression, has gained popularity due to its robustness and effectiveness, especially for \(1 < k \le 2\). In the context of large-scale distributed data, this work investigates penalized L^k-quantile regression incorporating the smoothly clipped absolute deviation (SCAD) and adaptive LASSO (aLASSO) penalties, both of which are effective for variable selection and achieving sparse solutions in high-dimensional settings.

To address the distributed nature of the data, a communication-efficient surrogate likelihood—termed **CSLk** (Communication-efficient Surrogate for L^k-quantile regression)—is proposed as a proxy for the global loss function. A distributed optimization algorithm, based on the parallel alternating direction method of multipliers (ADMM), is developed to minimize the proposed penalized CSLk objective function. Oracle properties of the resulting estimators are established under suitable choices of tuning parameters. The finite-sample performance of the method is evaluated through comprehensive simulation studies, and its practical utility is demonstrated through an application to a real dataset.

---



# 📘 Overview

`dlkqr` implements **distributed Lᵏ-quantile regression** for large-scale and high-dimensional data.  
It supports communication-efficient learning across multiple machines and offers sparse estimation through:

- **SCAD penalty**
- **Adaptive LASSO penalty**

The package is designed for modern distributed computing environments where data are partitioned across V machines and central aggregation is costly or undesirable. In many applications, sending all raw observations to a central server is limited by bandwidth, storage, or strict privacy and governance constraints. The proposed L^k-quantile CSL framework avoids full data pooling: each worker processes its local data and communicates only low-dimensional gradient or parameter summaries to a central node. This communication-efficient strategy substantially reduces network traffic while ensuring that raw data never leave their original locations, thereby preserving privacy and allowing the global estimator to closely approximate a centralized L^k-quantile regression fit.

---

# 🔑 Meaning of the Main Arguments

| Argument | Meaning |
|---------|---------|
| **V** | Number of machines / sites holding data |
| **U** | Number of **communication rounds** between machines and the central server |
| **τ (tau)** | **Quantile level** (e.g., τ = 0.5 = median) |
| **k** | Power in the **Lᵏ quantile loss** |
| **penalty** | `"scad"` or `"alasso"` |
| **lambda_seq** | Regularization path chosen by the user |
| **X_list, Y_list** | Distributed data lists (one pair per machine) |
| **max_iter** | Max number of iterations per machine |

---

# 📥 Installation

```r
# install.packages("remotes")
remotes::install_github("abdellah-atanane/dlkqr")


##Minimal example
library(dlkqr)

set.seed(1)

V <- 15     # number of machines
n <- 100    # samples per machine
p <- 200    # predictors

# Synthetic distributed data
X_list <- replicate(V, matrix(rnorm(n * p), n, p), simplify = FALSE)
beta   <- c(1, -1, rep(0, p - 2))
Y_list <- lapply(X_list, function(X) as.numeric(X %*% beta + rnorm(n)))

# Small lambda path (user may choose any)
lambda_seq <- exp(seq(log(1), log(0.05), length.out = 100))

# Fit a communication-efficient distributed L^k-quantile regression model via CSL.
# Local machines keep the raw data; they only exchange compact gradient/parameter
# summaries with the central server. With just a few communication rounds (U),
# we recover nearly the same estimator as a full-data L^k-QR fit, but at a
# fraction of the communication cost.

csl_fit <- dlkq_csl(
  X_list     = X_list,
  Y_list     = Y_list,
  lambda_seq = lambda_seq,
  U          = 5,        # rounds of communication
  max_iter   = 100,
  tau        = 0.5,      # quantile level
  k          = 1.5,      # L^k power
  penalty    = "scad"    # or "alasso"
)

str(csl_fit)

## ER vs Communication Rounds (U)
## This experiment illustrates the central trade-off of CSL: more communication
## rounds U improve the statistical accuracy of the distributed estimator.
## For each U, we refit dlkq_csl and record the estimation error ER = ||β̂(U) − β||².
## The resulting curve ER(U) shows how quickly a small number of rounds is enough
## to reach near-centralized performance, highlighting that communication is the
## key resource that drives accuracy in large-scale distributed L^k-QR.


U_vals  <- 1:10
ER_vals <- numeric(length(U_vals))

for (i in seq_along(U_vals)) {
  csl_fit <- dlkq_csl(
    X_list     = X_list,
    Y_list     = Y_list,
    lambda_seq = lambda_seq,
    U          = U_vals[i],
    max_iter   = 50,
    tau        = 0.5,
    k          = 1.5,
    penalty    = "scad"
  )
  ER_vals[i] <- sum((csl_fit$beta_est - beta)^2)   # estimation error
}

plot(U_vals, ER_vals, type = "b", pch = 19,
     xlab = "Communication rounds (U)",
     ylab = "Estimation Error (ER)",
     main = "ER vs U using CSL")


@misc{atanane2025dlkqr,
  title        = {dlkqr: Efficient and Robust Variable Selection in Large-Scale Data via L\textsuperscript{k}-Quantile Regression with Distributed Computation and Inference},
  author       = {Abdellah Atanane and Abdallah Mkhadri and Karim Oualkacha},
  year         = {2025},
  howpublished = {\url{https://github.com/abdellah-atanane/dlkqr}},
  note         = {R package}
}
