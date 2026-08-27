// Adapter satisfying the slice of the stan model concept the mcmc samplers
// use. The samplers reach the model through stan::model::gradient, which
// instantiates log_prob<propto, jacobian, var>; we answer that with a single
// precomputed_gradients node wrapping the executor's double gradient, so the
// sampler-side var tape holds exactly one vari per gradient evaluation.
//
// propto and jacobian template flags are ignored: the graph is fixed at
// compile time, Jacobian terms included and each density's propto choice
// baked into its variant bits.
#ifndef STANLI_MODEL_ADAPTER_HPP
#define STANLI_MODEL_ADAPTER_HPP

#include <stanli/graph.hpp>

#include <stan/math.hpp>

#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {

// The CSV side of the model concept, supplied by whoever built the
// write_array graph (or its interpreter fallback). The samplers never
// need this; the optimizers and Pathfinder do, because they report a
// point rather than a stream of draws and have to name and constrain it.
//
// Kept as a callback rather than a second Executor inside the adapter so
// that the two write_array paths -- compiled graph and per-draw
// interpreter -- stay where they already are, in compile.hpp and capi.
struct WriteArray {
  std::vector<std::string> names;  // flattened, CmdStan's column order
  // q holds num_params_r() unconstrained values; out receives
  // names.size() doubles.
  std::function<void(const double* q, double* out)> row;
};

class ExecutorModel {
 public:
  explicit ExecutorModel(Executor& ex, const WriteArray* wa = nullptr)
      : ex_(&ex),
        grad_(static_cast<size_t>(ex.n_params())),
        theta_(static_cast<size_t>(ex.n_params()), 0.0),
        cache_theta_(static_cast<size_t>(ex.n_params()), 0.0),
        wa_(wa) {
    const char* off = std::getenv("STANLI_ENDPOINT_CACHE");
    cache_on_ = off == nullptr || std::strcmp(off, "0") != 0;
  }

  size_t num_params_r() const { return static_cast<size_t>(ex_->n_params()); }

  template <bool propto, bool jacobian, typename T>
  T log_prob(Eigen::Matrix<T, -1, 1>& q, std::ostream* /*msgs*/) const {
    const int64_t n = ex_->n_params();
    if constexpr (std::is_same_v<T, double>) {
      for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = q(i);
      try {
        return ex_->forward();
      } catch (const std::exception&) {
        return -std::numeric_limits<double>::infinity();
      }
    } else {
      static_assert(std::is_same_v<T, stan::math::var>,
                    "adapter supports double and var");
      // fortk F-10 (W-20): 1-entry cache keyed on theta byte-identity.
      // A sampler transition that re-asks for the position its previous
      // transition already evaluated gets the SAME cached value and
      // gradient doubles -- the executor is deterministic, so those are
      // bit-for-bit what the skipped call would have produced, and the
      // downstream arithmetic cannot tell the difference. Hits skip
      // ex_->gradient() (dropping n_grad_evals) and are counted on the
      // executor. STANLI_ENDPOINT_CACHE=0 restores the uncached path.
      for (int64_t i = 0; i < n; ++i)
        theta_[(size_t)i] = q(i).val();
      if (cache_on_ && cache_valid_
          && std::memcmp(theta_.data(), cache_theta_.data(),
                         sizeof(double) * (size_t)n)
                 == 0) {
        ex_->note_endpoint_cache_hit();
        std::vector<stan::math::var> ops(q.data(), q.data() + n);
        return stan::math::precomputed_gradients(cache_value_, ops, grad_);
      }
      for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = theta_[(size_t)i];
      double value;
      try {
        value = ex_->gradient(grad_.data());
      } catch (const std::exception&) {
        // Rejected point (domain error in a kernel): -inf with no gradient,
        // which the sampler treats as a divergence. Not cached: the
        // deterministic executor makes re-asking the same throwing theta
        // throw again, so serving it from the cache would need a gradient
        // this path deliberately does not have.
        return T(-std::numeric_limits<double>::infinity());
      }
      cache_valid_ = true;
      cache_value_ = value;
      std::memcpy(cache_theta_.data(), theta_.data(),
                  sizeof(double) * (size_t)n);
      std::vector<stan::math::var> ops(q.data(), q.data() + n);
      return stan::math::precomputed_gradients(value, ops, grad_);
    }
  }

  // fortk F-17 (C.5 direct-double seam): the double-path twin of the var
  // path above, for samplers that bypass the var tape entirely
  // (stanli::diag_e_metric_direct calls this). Semantics are pinned to the
  // var path it replaces so the doubles are bitwise what
  // stan::model::gradient would have produced: same theta copy, same
  // endpoint cache (STANLI_ENDPOINT_CACHE governs both; hits serve the
  // identical cached value/grad and count on the executor), same throw
  // behavior (executor exception => value -inf with a zeros gradient --
  // exactly what x_var.adj() holds when the var path returns a plain
  // -inf var with no precomputed node, which the hamiltonian negation
  // then turns into V=+inf / g=-0.0 on both paths).
  double log_prob_grad_direct(const Eigen::VectorXd& q,
                              Eigen::VectorXd& g) const {
    const int64_t n = ex_->n_params();
    for (int64_t i = 0; i < n; ++i) theta_[(size_t)i] = q(i);
    if (cache_on_ && cache_valid_
        && std::memcmp(theta_.data(), cache_theta_.data(),
                       sizeof(double) * (size_t)n)
               == 0) {
      ex_->note_endpoint_cache_hit();
      for (int64_t i = 0; i < n; ++i) g(i) = grad_[(size_t)i];
      return cache_value_;
    }
    for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = theta_[(size_t)i];
    double value;
    try {
      value = ex_->gradient(grad_.data());
    } catch (const std::exception&) {
      for (int64_t i = 0; i < n; ++i) g(i) = 0.0;
      return -std::numeric_limits<double>::infinity();
    }
    cache_valid_ = true;
    cache_value_ = value;
    std::memcpy(cache_theta_.data(), theta_.data(),
                sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; ++i) g(i) = grad_[(size_t)i];
    return value;
  }

  // The std::vector form of the same call. stan::model::log_prob_grad and
  // log_prob_propto each have two overloads and the optimizers reach for
  // this one; forwarding keeps a single definition of what log_prob means.
  template <bool propto, bool jacobian, typename T>
  T log_prob(std::vector<T>& params_r, std::vector<int>& /*params_i*/,
             std::ostream* msgs) const {
    Eigen::Matrix<T, -1, 1> q = Eigen::Map<Eigen::Matrix<T, -1, 1>>(
        params_r.data(), (Eigen::Index)params_r.size());
    return log_prob<propto, jacobian, T>(q, msgs);
  }

  // ---- the CSV side, for the point-estimate services -------------------
  // include_tp / include_gq are ignored: the write_array graph is built
  // once, whole, and there is no cheaper prefix of it to serve. That
  // matches what these callers want (both pass true, true) and it is
  // stated rather than silently assumed.
  // APPENDS. Pathfinder pushes lp_approx__ and lp__ first and then calls
  // this to add the model's own columns, so assigning here would wipe
  // them and leave every row two values wider than its header.
  void constrained_param_names(std::vector<std::string>& names,
                               bool /*include_tp*/ = true,
                               bool /*include_gq*/ = true) const {
    if (wa_ != nullptr) {
      names.insert(names.end(), wa_->names.begin(), wa_->names.end());
      return;
    }
    // No write_array graph: the unconstrained parameters are all there is
    // to name, and they are what write_array returns in that case too.
    std::vector<std::string> q;
    unconstrained_param_names(q);
    names.insert(names.end(), q.begin(), q.end());
  }
  void unconstrained_param_names(std::vector<std::string>& names,
                                 bool /*include_tp*/ = true,
                                 bool /*include_gq*/ = true) const {
    for (int64_t i = 0; i < ex_->n_params(); ++i)
      names.push_back("q." + std::to_string(i + 1));
  }

  template <typename RNG>
  void write_array(RNG& /*rng*/, std::vector<double>& params_r,
                   std::vector<int>& /*params_i*/, std::vector<double>& values,
                   bool /*include_tp*/ = true, bool /*include_gq*/ = true,
                   std::ostream* /*msgs*/ = nullptr) const {
    if (wa_ == nullptr) {
      values.assign(params_r.begin(), params_r.end());
      return;
    }
    values.assign(wa_->names.size(), 0.0);
    wa_->row(params_r.data(), values.data());
  }

  // Pathfinder's Eigen form of the same call.
  template <typename RNG>
  void write_array(RNG& /*rng*/, Eigen::Matrix<double, -1, 1>& params_r,
                   Eigen::Matrix<double, -1, 1>& values,
                   bool /*include_tp*/ = true, bool /*include_gq*/ = true,
                   std::ostream* /*msgs*/ = nullptr) const {
    if (wa_ == nullptr) {
      values = params_r;
      return;
    }
    values.setZero((Eigen::Index)wa_->names.size());
    wa_->row(params_r.data(), values.data());
  }

  // Every unconstrained parameter is a scalar as far as a random init is
  // concerned, so each gets an empty dimension list.
  void get_dims(std::vector<std::vector<size_t>>& dims,
                bool /*include_tp*/ = true, bool /*include_gq*/ = true) const {
    dims.assign((size_t)ex_->n_params(), std::vector<size_t>{});
  }

  // stan::services::util::initialize wants these. get_param_names names
  // the parameters in an initialization failure message.
  void get_param_names(std::vector<std::string>& names,
                       bool /*include_tp*/ = true,
                       bool /*include_gq*/ = true) const {
    unconstrained_param_names(names);
  }

  // Constrained-scale inits, which stanli cannot express: unconstraining
  // a user's starting values needs the INVERSE parameter transforms, and
  // only the forward ones exist. Callers here always pass an empty
  // context (initialize then draws at random and never reaches this), so
  // throwing is the honest way to say the one case that is missing --
  // quietly returning zeros would start the run somewhere the user did
  // not ask for.
  template <typename Context>
  void transform_inits(const Context& /*context*/,
                       std::vector<int>& /*params_i*/,
                       std::vector<double>& /*params_r*/,
                       std::ostream* /*msgs*/ = nullptr) const {
    throw std::runtime_error(
        "stanli cannot take inits on the constrained scale: it has the "
        "forward parameter transforms but not their inverses. Pass an "
        "unconstrained init instead.");
  }

 private:
  Executor* ex_;
  mutable std::vector<double> grad_;
  // fortk F-10 (W-20) endpoint cache: theta_ is the per-call scratch the
  // key comparison copies into; cache_theta_/cache_value_ hold the last
  // successful evaluation (grad_ itself is its gradient half -- it is
  // only ever written by gradient() and read by precomputed_gradients).
  mutable std::vector<double> theta_;
  mutable std::vector<double> cache_theta_;
  mutable double cache_value_ = 0.0;
  mutable bool cache_valid_ = false;
  bool cache_on_ = true;
  const WriteArray* wa_ = nullptr;
};

}  // namespace stanli

#endif
