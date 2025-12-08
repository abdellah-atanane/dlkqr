#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;
using namespace arma;

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]

/*** =========================================================
 * Utilities
 *  ======================================================= **/
// Soft-threshold (elementwise)
arma::vec Shrink(const arma::vec& u, const arma::vec& alpha) {
  return arma::sign(u) % arma::max(arma::abs(u) - alpha, arma::zeros(u.n_elem));
}

// loss ell_{tau,k}(m) (scalar)
inline double ell_tau_k(double m, double tau, double k) {
  return (m >= 0.0) ? tau * std::pow(m, k) : (1.0 - tau) * std::pow(-m, k);
}

/*** =========================================================
 * ℓ' and ℓ'' for ell_{tau,k}  — scalar + vectorized
 * ======================================================= **/
// scalar first derivative
inline double ell_prime_s(double z, double tau, double k) {
  if (z > 0.0)  return k * tau * std::pow(z, k - 1.0);
  if (z < 0.0)  return -k * (1.0 - tau) * std::pow(-z, k - 1.0);
  return 0.0; // sub-gradient at 0
}

// scalar second derivative (stabilized near 0 with eps)
inline double ell_dblprime_s(double z, double tau, double k, double eps = 1e-12) {
  double ae = std::max(std::abs(z), eps);
  if (z > 0.0)  return k * (k - 1.0) * tau * std::pow(ae, k - 2.0);
  if (z < 0.0)  return k * (k - 1.0) * (1.0 - tau) * std::pow(ae, k - 2.0);
  // if z==0 we pick the larger side as a conservative curvature
  return k * (k - 1.0) * std::max(tau, 1.0 - tau) * std::pow(ae, k - 2.0);
}

// vector first derivative (componentwise)
inline arma::vec ell_prime_v(const arma::vec& z, double tau, double k) {
  arma::vec out(z.n_elem, arma::fill::zeros);
  arma::uvec pos = arma::find(z > 0);
  arma::uvec neg = arma::find(z < 0);
  if (!pos.empty()) out(pos) = k * tau * arma::pow(z(pos),  k - 1.0);
  if (!neg.empty()) out(neg) = -k * (1.0 - tau) * arma::pow(-z(neg), k - 1.0);
  return out;
}

// vector second derivative (componentwise, stabilized)
inline arma::vec ell_dblprime_v(const arma::vec& z, double tau, double k, double eps = 1e-12) {
  arma::vec out(z.n_elem, arma::fill::zeros);
  arma::vec ae = arma::max(arma::abs(z), arma::vec(z.n_elem).fill(eps));
  arma::uvec pos = arma::find(z > 0);
  arma::uvec neg = arma::find(z < 0);
  if (!pos.empty()) out(pos) = k * (k - 1.0) * tau * arma::pow(ae(pos),  k - 2.0);
  if (!neg.empty()) out(neg) = k * (k - 1.0) * (1.0 - tau) * arma::pow(ae(neg), k - 2.0);
  return out;
}

/*** =========================================================
 * SCAD P' (lambda folded in)
 * ======================================================= **/
double P_prime_lambda(double beta, double lambda, double a = 3.7) {
  const double ab = std::abs(beta);
  if (ab <= lambda) return lambda * std::copysign(1.0, beta);
  if (ab <= a * lambda) return (a * lambda - ab) / (a - 1.0) * std::copysign(1.0, beta);
  return 0.0;
}

/*** =========================================================
 * Prox for ℓ_{τ,k}(m) + (ξ/2)(m - α)^2
 *   - k = 1.5 → closed form
 *   - k = 2   → closed form
 *   - else    → vectorized Newton
 * ======================================================= **/
// closed-form prox for k = 1.5
inline double prox_k15_scalar(double alpha, double xi, double tau) {
  const double k = 1.5;
  const double kt = k * tau;
  const double k1 = k * (1.0 - tau);
  const double xi2 = xi * xi;

  if (alpha >= 0.0) {
    double rad = std::sqrt(kt * kt + 4.0 * xi2 * alpha);
    double num = (kt - rad);
    return (num * num) / (4.0 * xi2);
  } else {
    double rad = std::sqrt(k1 * k1 - 4.0 * xi2 * alpha);
    double num = (k1 - rad);
    return -(num * num) / (4.0 * xi2);
  }
}

// closed-form prox for k = 2
inline double prox_k2_scalar(double alpha, double xi, double tau) {
  if (alpha >= 0.0)  return (xi * alpha) / (xi + 2.0 * tau);
  else               return (xi * alpha) / (xi + 2.0 * (1.0 - tau));
}

// vectorized Newton prox for general k
arma::vec prox_newton_vec(const arma::vec& alpha,
                          double xi, double tau, double k,
                          int maxit = 50, double tol = 1e-10,
                          double eps_h = 1e-12) {
  arma::vec m = alpha; // natural init
  const double c1 = 1e-4;
  for (int it = 0; it < maxit; ++it) {
    arma::vec g = ell_prime_v(m, tau, k) + xi * (m - alpha);
    if (arma::norm(g, "inf") <= tol) break;

    arma::vec H = ell_dblprime_v(m, tau, k, eps_h) + xi;
    H = arma::max(H, arma::vec(H.n_elem).fill(1e-12));

    arma::vec step = -g / H; // diag solve

    // Armijo backtracking (shared step)
    double t = 1.0;
    int bt = 0, btmax = 20;

    auto phi_val = [&](const arma::vec& z)->double{
      double s=0.0;
      for (arma::uword i=0;i<z.n_elem;++i) s += ell_tau_k(z[i], tau, k);
      s += 0.5*xi*arma::dot(z - alpha, z - alpha);
      return s;
    };
    double f0 = phi_val(m);
    double gstep = arma::dot(g, step);

    while (bt < btmax) {
      arma::vec m_try = m + t * step;
      double f_try = phi_val(m_try);
      if (f_try <= f0 + c1 * t * gstep) { m = m_try; break; }
      t *= 0.5; ++bt;
    }
    if (bt == btmax) m += 1e-3 * step; // tiny fallback step
  }
  return m;
}

// vectorized dispatcher for Z-step prox
inline void prox_map_vectorized(arma::vec& z, const arma::vec& residuals,
                                double xiN, double tau, double k) {
  const arma::uword n = residuals.n_elem;
  if (std::abs(k - 1.5) < 1e-12) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (arma::uword i = 0; i < n; ++i) z[i] = prox_k15_scalar(residuals[i], xiN, tau);
  } else if (std::abs(k - 2.0) < 1e-12) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (arma::uword i = 0; i < n; ++i) z[i] = prox_k2_scalar(residuals[i], xiN, tau);
  } else {
    z = prox_newton_vec(residuals, xiN, tau, k);
  }
}

/*** =========================================================
 * Local loss gradient
 * ======================================================= **/
arma::vec grad_local_loss(const arma::vec& beta, const arma::mat& X,
                          const arma::vec& Y, double tau, double k) {
  arma::vec u = Y - X * beta;
  arma::vec elp = ell_prime_v(u, tau, k);
  return -X.t() * elp / X.n_rows;
}

/*** =========================================================
 * Parallel helpers
 * ======================================================= **/
// Parallel grad average over machines
inline arma::vec parallel_grad_avg(const arma::vec& beta,
                                   const std::vector<arma::mat>& X_list,
                                   const std::vector<arma::vec>& Y_list,
                                   double tau, double k) {
  const int V = static_cast<int>(X_list.size());
  const arma::uword p = X_list[0].n_cols;
  arma::mat G(p, V, arma::fill::zeros);

#ifdef _OPENMP
#pragma omp parallel for
#endif
  for (int nu = 0; nu < V; ++nu) {
    G.col(nu) = grad_local_loss(beta, X_list[nu], Y_list[nu], tau, k);
  }
  return arma::sum(G, 1) / static_cast<double>(V);
}

// Parallel average of vectors across machines
inline void parallel_average_triplets(std::vector<arma::vec>& betas,
                                      std::vector<arma::vec>& zs,
                                      std::vector<arma::vec>& hs,
                                      arma::vec& beta, arma::vec& z, arma::vec& h) {
  const int V = static_cast<int>(betas.size());
  const arma::uword p = beta.n_elem;
  const arma::uword n = z.n_elem;

  arma::mat B(p, V, arma::fill::zeros);
  arma::mat Z(n, V, arma::fill::zeros);
  arma::mat H(n, V, arma::fill::zeros);

#ifdef _OPENMP
#pragma omp parallel for
#endif
  for (int v = 0; v < V; ++v) {
    B.col(v) = betas[v];
    Z.col(v) = zs[v];
    H.col(v) = hs[v];
  }

  beta = arma::sum(B, 1) / static_cast<double>(V);
  z    = arma::sum(Z, 1) / static_cast<double>(V);
  h    = arma::sum(H, 1) / static_cast<double>(V);
}

/*** =========================================================
 * LASSO warm-start (serial)
 * ======================================================= **/
// [[Rcpp::export]]
arma::vec lasso_estimate_glmnet(const arma::mat& X, const arma::vec& Y,
                                double tau, double k, double lambda, int max_iter) {
  int N = X.n_rows, p = X.n_cols;
  double mu = 1.0 / N;
  arma::vec beta(p, arma::fill::zeros), z(N, arma::fill::zeros), h(N, arma::fill::zeros);
  double eta = arma::max(arma::eig_sym(X * X.t()));
  double mu_eta = mu * eta;
  arma::vec w(p, arma::fill::ones);

  for (int iter = 0; iter < max_iter; ++iter) {
    arma::vec grad_step = X.t() * (mu * Y - mu * X * beta - mu * z + h) / mu_eta;
    arma::vec beta_new = Shrink(beta + grad_step, lambda * w / mu_eta);

    arma::vec x_beta = X * beta_new;
    arma::vec residuals = Y - x_beta + (1.0 / mu) * h;

    prox_map_vectorized(z, residuals, N * mu, tau, k);
    h -= mu * (x_beta + z - Y);

    beta = beta_new;
  }
  return beta;
}

/*** =========================================================
 * Centralized fit
 * ======================================================= **/
// [[Rcpp::export]]
arma::vec cen(const arma::mat& X, const arma::vec& Y,
              double tau, double k, double lambda,
              int max_iter,
              std::string penalty = "scad") {

  int N = X.n_rows, p = X.n_cols;
  double mu = 1.0 / N, lambda_inv = 1.0 / lambda;

  arma::vec beta(p, arma::fill::zeros), z(N, arma::fill::zeros), h(N, arma::fill::zeros);
  double eta = arma::max(arma::eig_sym(X * X.t()));
  double mu_eta = mu * eta;

  arma::vec w(p, arma::fill::ones);
  if (penalty == "alasso") {
    arma::vec beta_L = lasso_estimate_glmnet(X, Y, tau, k, lambda, max_iter);
    w = arma::pow(arma::abs(beta_L) + 1.0 / N, -1.0);
  } else if (penalty != "scad") {
    stop("Unknown penalty type. Use 'scad' or 'alasso'.");
  }

  for (int iter = 0; iter < max_iter; ++iter) {
    if (penalty == "scad") {
      arma::vec ab = arma::abs(beta);
      w = lambda_inv * ab.transform([&](double x){ return P_prime_lambda(x, lambda); });
    }

    arma::vec grad_step = X.t() * (mu * Y - mu * X * beta - mu * z + h) / mu_eta;
    arma::vec beta_new = Shrink(beta + grad_step, lambda * w / mu_eta);

    arma::vec x_beta = X * beta_new;
    arma::vec residuals = Y - x_beta + (1.0 / mu) * h;

    prox_map_vectorized(z, residuals, N * mu, tau, k);
    h -= mu * (x_beta + z - Y);

    beta = beta_new;
  }
  return beta;
}

/*** =========================================================
 * SUB (single-site inner loops)
 * ======================================================= **/
// [[Rcpp::export]]
arma::vec sub(const std::vector<arma::mat>& X_list, const std::vector<arma::vec>& Y_list,
              double tau, double k, double lambda, int U, int max_iter,
              std::string penalty = "scad") {

  int p = X_list[0].n_cols;
  int n = X_list[0].n_rows;

  arma::vec beta(p, arma::fill::zeros), z(n, arma::fill::zeros), h(n, arma::fill::zeros);
  double mu = 1.0 / n, lambda_inv = 1.0 / lambda;

  // use first site for inner ADMM steps
  const arma::mat& Xs = X_list[0];
  const arma::vec& Ys = Y_list[0];
  double eta = arma::max(arma::eig_sym(Xs * Xs.t()));
  double mu_eta = mu * eta;

  arma::vec w(p, arma::fill::ones);
  if (penalty == "alasso") {
    arma::vec beta_L = lasso_estimate_glmnet(Xs, Ys, tau, k, lambda, max_iter);
    w = arma::pow(arma::abs(beta_L) + 1.0 / n, -1.0);
  }

  for (int m = 0; m < U; ++m) {
    arma::vec grad_avg = parallel_grad_avg(beta, X_list, Y_list, tau, k);
    arma::vec grad_adj = grad_avg - grad_local_loss(beta, Xs, Ys, tau, k);

    for (int iter = 0; iter < max_iter; ++iter) {
      if (penalty == "scad") {
        arma::vec ab = arma::abs(beta);
        w = lambda_inv * ab.transform([&](double x){ return P_prime_lambda(x, lambda); });
      }

      arma::vec grad_step = (grad_adj - Xs.t() * (mu * Ys - mu * Xs * beta - mu * z + h)) / mu_eta;
      arma::vec beta_new  = Shrink(beta - grad_step, lambda * w / mu_eta);

      arma::vec x_beta = Xs * beta_new;
      arma::vec residuals = Ys - x_beta + (1.0 / mu) * h;

      prox_map_vectorized(z, residuals, n * mu, tau, k);
      h -= mu * (x_beta + z - Ys);

      beta = beta_new;
    }
  }
  return beta;
}

/*** =========================================================
 * CSL (all sites update, then average)
 * ======================================================= **/
// [[Rcpp::export]]
arma::vec csl(const std::vector<arma::mat>& X_list, const std::vector<arma::vec>& Y_list,
              double tau, double k, double lambda, int U, int max_iter,
              std::string penalty = "scad") {

  int V = X_list.size();
  int p = X_list[0].n_cols;
  int n = X_list[0].n_rows;

  std::vector<arma::vec> beta_list(V, arma::zeros(p));
  std::vector<arma::vec> z_list(V, arma::zeros(n));
  std::vector<arma::vec> h_list(V, arma::zeros(n));

  arma::vec beta(p, arma::fill::zeros), z(n, arma::fill::zeros), h(n, arma::fill::zeros);

  double mu = 1.0 / n;

  // precompute per-site eta, take global max
  arma::vec eta_list(V);
#ifdef _OPENMP
#pragma omp parallel for
#endif
  for (int i = 0; i < V; ++i) {
    eta_list[i] = arma::max(arma::eig_sym(X_list[i] * X_list[i].t()));
  }
  double eta = eta_list.max();
  double mu_eta = mu * eta;

  arma::vec w(p, arma::fill::ones);
  if (penalty == "alasso") {
    arma::vec beta_L = lasso_estimate_glmnet(X_list[0], Y_list[0], tau, k, lambda, max_iter);
    w = arma::pow(arma::abs(beta_L) + 1.0 / n, -1.0);
  }

  for (int m = 0; m < U; ++m) {
    arma::vec grad_avg = parallel_grad_avg(beta, X_list, Y_list, tau, k);

    // site-wise updates in parallel (fill per-site containers)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int nu = 0; nu < V; ++nu) {
      const arma::mat& Xs = X_list[nu];
      const arma::vec& Ys = Y_list[nu];

      arma::vec beta_loc = beta;
      arma::vec z_loc = z;
      arma::vec h_loc = h;

      arma::vec grad_adj = grad_avg - grad_local_loss(beta_loc, Xs, Ys, tau, k);

      for (int iter = 0; iter < max_iter; ++iter) {
        arma::vec w_loc = w; // snapshot
        if (penalty == "scad") {
          arma::vec ab = arma::abs(beta_loc);
          w_loc = (1.0 / lambda) * ab.transform([&](double x){ return P_prime_lambda(x, lambda); });
        }

        arma::vec grad_step = (grad_adj - Xs.t() * (mu * Ys - mu * Xs * beta_loc - mu * z_loc + h_loc)) / mu_eta;
        arma::vec beta_new  = Shrink(beta_loc - grad_step, lambda * w_loc / mu_eta);

        arma::vec x_beta = Xs * beta_new;
        arma::vec residuals = Ys - x_beta + (1.0 / mu) * h_loc;

        // Z-step for this site
        prox_map_vectorized(z_loc, residuals, n * mu, tau, k);

        h_loc -= mu * (x_beta + z_loc - Ys);
        beta_loc = beta_new;
      }

      beta_list[nu] = beta_loc;
      z_list[nu]    = z_loc;
      h_list[nu]    = h_loc;
    }

    // average across machines
    parallel_average_triplets(beta_list, z_list, h_list, beta, z, h);
  }
  return beta;
}

/*** =========================================================
 * AVE (fit sequentially per site, then average)
 * ======================================================= **/
// [[Rcpp::export]]
arma::vec ave(const std::vector<arma::mat>& X_list, const std::vector<arma::vec>& Y_list,
              double tau, double k, double lambda, int max_iter,
              std::string penalty = "scad") {

  int V = X_list.size();
  int p = X_list[0].n_cols;
  int n = X_list[0].n_rows;

  std::vector<arma::vec> beta_list(V, arma::zeros(p));
  std::vector<arma::vec> z_list(V, arma::zeros(n));
  std::vector<arma::vec> h_list(V, arma::zeros(n));

  arma::vec beta(p, arma::fill::zeros), z(n, arma::fill::zeros), h(n, arma::fill::zeros);

  double mu = 1.0 / n, lambda_inv = 1.0 / lambda;

  // global Lipschitz proxy
  arma::vec eta_list(V);
#ifdef _OPENMP
#pragma omp parallel for
#endif
  for (int i = 0; i < V; ++i) {
    eta_list[i] = arma::max(arma::eig_sym(X_list[i] * X_list[i].t()));
  }
  double eta = eta_list.max();
  double mu_eta = mu * eta;

  arma::vec w(p, arma::fill::ones);
  if (penalty == "alasso") {
    arma::vec beta_L = lasso_estimate_glmnet(X_list[0], Y_list[0], tau, k, lambda, max_iter);
    w = arma::pow(arma::abs(beta_L) + 1.0 / n, -1.0);
  }

  for (int nu = 0; nu < V; ++nu) {
    const arma::mat& Xs = X_list[nu];
    const arma::vec& Ys = Y_list[nu];

    for (int iter = 0; iter < max_iter; ++iter) {
      if (penalty == "scad") {
        arma::vec ab = arma::abs(beta);
        w = lambda_inv * ab.transform([&](double x){ return P_prime_lambda(x, lambda); });
      }

      arma::vec grad_step = Xs.t() * (mu * Ys - mu * Xs * beta - mu * z + h) / mu_eta;
      arma::vec beta_new  = Shrink(beta + grad_step, lambda * w / mu_eta);

      arma::vec x_beta = Xs * beta_new;
      arma::vec residuals = Ys - x_beta + (1.0 / mu) * h;

      prox_map_vectorized(z, residuals, n * mu, tau, k);
      h -= mu * (x_beta + z - Ys);

      beta = beta_new;
    }

    beta_list[nu] = beta;
    z_list[nu] = z;
    h_list[nu] = h;
  }

  // average
  parallel_average_triplets(beta_list, z_list, h_list, beta, z, h);
  return beta;
}

/*** =========================================================
 * Cross-Validation
 * ======================================================= **/
double cv_lambda_cen(const arma::mat& X, const arma::vec& Y, double tau, double k,
                     const arma::vec& lambda_seq, int folds, int max_iter,
                     std::string penalty = "scad") {

  int N = X.n_rows;
  arma::vec cv_errors(lambda_seq.n_elem, arma::fill::zeros);
  int fold_size = std::floor(static_cast<double>(N) / folds);

  for (arma::uword l = 0; l < lambda_seq.n_elem; ++l) {
    double lambda = lambda_seq[l];
    arma::vec errors(folds, arma::fill::zeros);

    for (int f = 0; f < folds; ++f) {
      arma::uvec val_idx = arma::regspace<arma::uvec>(f * fold_size,
                                                      std::min((f + 1) * fold_size - 1, N - 1));
      arma::uvec all_idx = arma::regspace<arma::uvec>(0, N - 1);
      arma::uvec train_idx = arma::uvec(all_idx.n_elem - val_idx.n_elem);
      {
        arma::uword ti = 0;
        for (arma::uword i = 0; i < all_idx.n_elem; ++i) {
          if (!arma::any(val_idx == all_idx[i])) {
            train_idx[ti++] = all_idx[i];
          }
        }
      }

      arma::mat Xtr = X.rows(train_idx);
      arma::vec Ytr = Y.elem(train_idx);
      arma::mat Xva = X.rows(val_idx);
      arma::vec Yva = Y.elem(val_idx);

      arma::vec beta_hat = cen(Xtr, Ytr, tau, k, lambda, max_iter, penalty);
      arma::vec r = Yva - Xva * beta_hat;

      errors[f] = arma::accu(r.transform([&](double res){ return ell_tau_k(res, tau, k); })) / r.n_elem;
    }
    cv_errors[l] = arma::accu(errors) / errors.n_elem;
  }
  arma::uword idx = cv_errors.index_min();
  return lambda_seq[idx];
}

double cv_lambda(std::string method, const arma::mat& X, const arma::vec& Y,
                 const std::vector<arma::mat>& X_list, const std::vector<arma::vec>& Y_list,
                 double tau, double k, int U, const arma::vec& lambda_seq,
                 int V, int max_iter,
                 std::string penalty = "scad") {

  if (method == "cen") return cv_lambda_cen(X, Y, tau, k, lambda_seq, 5, max_iter, penalty);

  arma::vec cv_errors(lambda_seq.n_elem, arma::fill::zeros);

  for (arma::uword l = 0; l < lambda_seq.n_elem; ++l) {
    double lambda = lambda_seq[l];
    arma::vec errors(V, arma::fill::zeros);

    for (int j = 0; j < V; ++j) {
      const arma::mat& X_val = X_list[j];
      const arma::vec& Y_val = Y_list[j];

      std::vector<arma::mat> Xtr; Xtr.reserve(V - 1);
      std::vector<arma::vec> Ytr; Ytr.reserve(V - 1);
      for (int v = 0; v < V; ++v) if (v != j) { Xtr.push_back(X_list[v]); Ytr.push_back(Y_list[v]); }

      arma::vec beta_hat;
      if (method == "ave")      beta_hat = ave(Xtr, Ytr, tau, k, lambda, max_iter, penalty);
      else if (method == "sub") beta_hat = sub(Xtr, Ytr, tau, k, lambda, U, max_iter, penalty);
      else if (method == "csl") beta_hat = csl(Xtr, Ytr, tau, k, lambda, U, max_iter, penalty);
      else stop("Invalid method specified.");

      arma::vec r = Y_val - X_val * beta_hat;
      errors[j] = arma::accu(r.transform([&](double res){ return ell_tau_k(res, tau, k); })) / r.n_elem;
    }
    cv_errors[l] = arma::accu(errors) / errors.n_elem;
  }
  arma::uword idx = cv_errors.index_min();
  return lambda_seq[idx];
}

/*** =========================================================
 * Small helpers
 * ======================================================= **/
static inline std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), ::tolower); return s;
}
static inline void check_lambda_seq(const arma::vec& lambda_seq) {
  if (lambda_seq.n_elem == 0) stop("lambda_seq must be a non-empty numeric vector.");
  if (!lambda_seq.is_finite()) stop("lambda_seq must contain only finite values.");
  if (lambda_seq.min() <= 0.0) stop("All lambda values in lambda_seq must be > 0.");
}
static inline std::vector<arma::mat> list_to_mat_vec(const List& L) {
  std::vector<arma::mat> out; out.reserve(L.size());
  for (int i = 0; i < L.size(); ++i) out.emplace_back(as<arma::mat>(L[i]));
  return out;
}
static inline std::vector<arma::vec> list_to_vec_vec(const List& L) {
  std::vector<arma::vec> out; out.reserve(L.size());
  for (int i = 0; i < L.size(); ++i) out.emplace_back(as<arma::vec>(L[i]));
  return out;
}

/*** =========================================================
 * Public entry point
 * ======================================================= **/
// [[Rcpp::export]]
Rcpp::List DLkQR(std::string method,
                 const arma::mat& X,
                 const arma::vec& Y,
                 const arma::vec& lambda_seq,
                 Rcpp::Nullable<Rcpp::List> X_list_in = R_NilValue,
                 Rcpp::Nullable<Rcpp::List> Y_list_in = R_NilValue,
                 int U = 2,
                 int max_iter = 100,
                 double tau = 0.5,
                 double k = 1.5,
                 std::string penalty = "scad",
                 Rcpp::Nullable<int> V_in = R_NilValue) {

  const std::size_t N = X.n_rows;
  if (Y.n_elem != N) stop("length(Y) must equal nrow(X).");
  check_lambda_seq(lambda_seq);

  method = to_lower(method);
  if (method != "cen" && method != "ave" && method != "sub" && method != "csl")
    stop("Invalid method. Use: 'cen', 'ave', 'sub', or 'csl'.");

  // Build X_list/Y_list if missing (even split)
  std::vector<arma::mat> X_list;
  std::vector<arma::vec> Y_list;
  int V = NA_INTEGER;

  if (X_list_in.isNull() || Y_list_in.isNull()) {
    if (V_in.isNull()) stop("Provide X_list/Y_list or specify V to split the data.");
    V = as<int>(V_in);
    if (V <= 0) stop("V must be positive.");
    if (N % static_cast<std::size_t>(V) != 0u) stop("N must be divisible by V.");
    const std::size_t n = N / static_cast<std::size_t>(V);
    X_list.reserve(V); Y_list.reserve(V);
    for (int v = 0; v < V; ++v) {
      std::size_t s = static_cast<std::size_t>(v) * n;
      std::size_t e = s + n - 1;
      X_list.emplace_back(X.rows(s, e));
      Y_list.emplace_back(Y.subvec(s, e));
    }
  } else {
    List XL = X_list_in.get(), YL = Y_list_in.get();
    if (XL.size() == 0 || YL.size() == 0) stop("X_list and Y_list must be non-empty.");
    if (XL.size() != YL.size())           stop("length(X_list) must equal length(Y_list).");
    V = XL.size();
    X_list = list_to_mat_vec(XL);
    Y_list = list_to_vec_vec(YL);
  }

  // CV on provided lambda_seq
  const double lambda_opt = cv_lambda(method, X, Y, X_list, Y_list,
                                      tau, k, U, lambda_seq, V, max_iter, penalty);

  arma::vec beta_est;
  if (method == "cen")      beta_est = cen(X, Y, tau, k, lambda_opt, max_iter, penalty);
  else if (method == "ave") beta_est = ave(X_list, Y_list, tau, k, lambda_opt, max_iter, penalty);
  else if (method == "sub") beta_est = sub(X_list, Y_list, tau, k, lambda_opt, U, max_iter, penalty);
  else                      beta_est = csl(X_list, Y_list, tau, k, lambda_opt, U, max_iter, penalty);

  return Rcpp::List::create(
    _["beta_est"]       = Rcpp::as<Rcpp::NumericVector>(wrap(beta_est)),
    _["lambda_optimal"] = lambda_opt,
    _["lambda_seq"]     = Rcpp::as<Rcpp::NumericVector>(wrap(lambda_seq)),
    _["method"]         = method,
    _["penalty"]        = penalty,
    _["U"]              = U,
    _["V"]              = V,
    _["tau"]            = tau,
    _["k"]              = k,
    _["iters"]          = max_iter
  );
}
