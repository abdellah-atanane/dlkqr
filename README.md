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
