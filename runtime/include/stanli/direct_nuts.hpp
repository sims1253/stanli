// fortk F-17 (C.5 direct-double gradient seam): a diagonal-metric NUTS
// whose potential-gradient calls go straight to the executor's double
// gradient, with no var tape, no precomputed_gradients node and no
// per-eval std::stringstream. Phase 1 measured that wrapper at 40.7% of
// the fused esnc transition (2.0 of 4.9 us; logs/fortk-f17.md).
//
// How this stays byte-identical to stan::mcmc::adapt_diag_e_nuts over the
// same model: base_hamiltonian::update_potential_gradient and ::init are
// NON-virtual, and every mcmc caller (base_nuts::transition, the leapfrog
// integrator, base_hmc::init_stepsize) reaches them through the concrete
// Hamiltonian template parameter. A derived class that SHADOWS both with
// the same signatures therefore intercepts every call statically. The
// shadowed body mirrors base_hamiltonian's exactly — same try/catch
// shape, same negations, same V=+inf on the error path — with
// stan::model::gradient replaced by ExecutorModel::log_prob_grad_direct,
// which returns the identical logp/grad doubles the var path's
// precomputed_gradients node would have carried (and the identical
// -inf/zeros pair when the executor throws). No RNG is consumed on
// either path, no deps/stan source changes, and the sampler class is a
// verbatim copy of adapt_diag_e_nuts over base_nuts with only the
// Hamiltonian argument swapped.
#ifndef STANLI_DIRECT_NUTS_HPP
#define STANLI_DIRECT_NUTS_HPP

#include <stan/callbacks/logger.hpp>
#include <stan/mcmc/hmc/hamiltonians/diag_e_metric.hpp>
#include <stan/mcmc/hmc/hamiltonians/diag_e_point.hpp>
#include <stan/mcmc/hmc/integrators/expl_leapfrog.hpp>
#include <stan/mcmc/hmc/nuts/base_nuts.hpp>
#include <stan/mcmc/stepsize_var_adapter.hpp>
#include <cmath>
#include <limits>

namespace stanli {

// stan::mcmc::diag_e_metric with the potential-gradient seam swapped to
// raw doubles. Everything else (T, tau, phi, dtau_dq, dtau_dp, dphi_dq,
// sample_p and the metric state) is inherited unchanged, so the sampler
// arithmetic is untouched.
template <class Model, class BaseRNG>
class diag_e_metric_direct
    : public stan::mcmc::diag_e_metric<Model, BaseRNG> {
 public:
  explicit diag_e_metric_direct(const Model& model)
      : stan::mcmc::diag_e_metric<Model, BaseRNG>(model) {}

  // Shadow of base_hamiltonian::init (non-virtual, statically dispatched
  // through the Hamiltonian template parameter). Shadowing this too is
  // required: the base init() would call the BASE
  // update_potential_gradient from inside base_hamiltonian, restoring the
  // var-tape path at the transition-start evaluation.
  void init(stan::mcmc::diag_e_point& z, stan::callbacks::logger& logger) {
    this->update_potential_gradient(z, logger);
  }

  // Shadow of base_hamiltonian::update_potential_gradient. Body mirrors
  // the base (deps/stan base_hamiltonian.hpp) statement for statement;
  // only the model call differs.
  void update_potential_gradient(stan::mcmc::diag_e_point& z,
                                 stan::callbacks::logger& logger) {
    try {
      z.V = this->model_.log_prob_grad_direct(z.q, z.g);
      z.V = -z.V;
    } catch (const std::domain_error& e) {
      this->write_error_msg_(e, logger);
      z.V = std::numeric_limits<double>::infinity();
    }
    z.g = -z.g;
  }
};

// Verbatim copy of stan::mcmc::adapt_diag_e_nuts (deps/stan
// adapt_diag_e_nuts.hpp) over base_nuts instantiated with
// diag_e_metric_direct instead of diag_e_metric. The expl_leapfrog
// integrator is unchanged: its hamiltonian.update_potential_gradient
// call resolves to the shadow above at compile time.
template <class Model, class BaseRNG>
class adapt_diag_e_nuts_direct
    : public stan::mcmc::base_nuts<Model, stanli::diag_e_metric_direct,
                                   stan::mcmc::expl_leapfrog, BaseRNG>,
      public stan::mcmc::stepsize_var_adapter {
 public:
  adapt_diag_e_nuts_direct(const Model& model, BaseRNG& rng)
      : stan::mcmc::base_nuts<Model, stanli::diag_e_metric_direct,
                              stan::mcmc::expl_leapfrog, BaseRNG>(model, rng),
        stan::mcmc::stepsize_var_adapter(model.num_params_r()) {}

  ~adapt_diag_e_nuts_direct() {}

  stan::mcmc::sample transition(stan::mcmc::sample& init_sample,
                                stan::callbacks::logger& logger) {
    stan::mcmc::sample s =
        stan::mcmc::base_nuts<Model, stanli::diag_e_metric_direct,
                              stan::mcmc::expl_leapfrog,
                              BaseRNG>::transition(init_sample, logger);

    if (this->adapt_flag_) {
      this->stepsize_adaptation_.learn_stepsize(this->nom_epsilon_,
                                                s.accept_stat());

      bool update = this->var_adaptation_.learn_variance(
          this->z_.inv_e_metric_, this->z_.q);

      if (update) {
        this->init_stepsize(logger);

        this->stepsize_adaptation_.set_mu(
            std::log(10 * this->nom_epsilon_));
        this->stepsize_adaptation_.restart();
      }
    }
    return s;
  }

  void disengage_adaptation() noexcept {
    stan::mcmc::base_adapter::disengage_adaptation();
    this->stepsize_adaptation_.complete_adaptation(this->nom_epsilon_);
  }
};

}  // namespace stanli

#endif
