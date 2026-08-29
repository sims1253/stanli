#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "walnutpie/adam.hpp"
#include "walnutpie/concepts.hpp"
#include "walnutpie/config.hpp"
#include "walnutpie/online_moments.hpp"
#include "walnutpie/util.hpp"
#include "walnutpie/walnuts.hpp"

namespace walnutpie::detail {

/**
 * @brief A mass matrix estimator based on discounted (or chopped)
 * draws and scores (gradients of log densities).
 *
 * The base rule is the Fisher-divergence-optimal diagonal of
 * Seyboldt, Carlson & Carpenter (arXiv 2603.18845, Theorem 2.2):
 * ```
 * inv_mass = sqrt(Var_draw / Var_score).
 * ```
 * The optional upgrades (all off by default, each individually
 * evidenced in the walnutpie adaptation record) are window chopping,
 * score Winsorization, a variance floor, kappa shrinkage toward the
 * re-seed variances, and additive smoothing; see `WarmupConfig`.
 */
class MassEstimator {
 public:
  /**
   * @brief Construct a mass matrix estimator with the specified configuration,
   * at the specified initial position and gradient of the log density at the
   * position.
   *
   * The estimator observes positions and their gradients at given iterations
   * with the function `observe()`. At each step, the discount factor for
   * discounting past draws the online moment estimators is set to
   * ```
   * discount_factor = 1 - 1 / (iter_offset + iter)
   * ```
   * where `iter_offset` is the offset specified in the configuration and `iter`
   * is the iteration number for the observation. With a positive
   * `mass_window`, the estimators are instead re-seeded at their current
   * estimate every window, so the discounting only ever applies within a
   * window.
   *
   * The final estimate for the inverse mass matrix is given by the
   * geometric mean of the variance of the scores (the inverse
   * variance estimator) and the inverse variance of the draws (the
   * variance estimator).
   *
   * @param[in] warmup_cfg The warmup configuration.
   * @param[in] init_cfg The initialization configuration.
   * @throw std::invalid_argument If the position and gradient are not the same
   * size.
   */
  MassEstimator(const WarmupConfig& warmup_cfg, const InitChainConfig& init_cfg)
      : warmup_cfg_(warmup_cfg),
        score_seed_var_(init_cfg.mass()),
        draw_seed_var_(init_cfg.mass().array().inverse().matrix()) {
    Eigen::VectorXd zero = Eigen::VectorXd::Zero(init_cfg.position().size());
    score_var_estimator_ =
        OnlineMoments(warmup_cfg.mass_init_count(), zero, init_cfg.mass());
    draw_var_estimator_ =
        OnlineMoments(warmup_cfg.mass_init_count(), zero,
                      init_cfg.mass().array().inverse().matrix());
  }

  /**
   * @brief Update the estimate for the specified iteration with the
   * observation and gradient.
   *
   * @param[in] theta The position observed.
   * @param[in] grad The gradient of the log density at the position.
   * @param[in] iteration The iteration number.
   * @pre theta.size() = grad.size()
   * @pre iteration >= 0
   */
  void observe(const Eigen::VectorXd& theta, const Eigen::VectorXd& grad,
               std::size_t iteration) {
    double discount_factor = 1.0 - 1.0 / (warmup_cfg_.mass_init_count() +
                                          static_cast<double>(iteration));
    draw_var_estimator_.discount_observe(discount_factor, theta);
    if (warmup_cfg_.mass_score_clip_k() > 0) {
      // Winsorize the score at the running mean plus or minus k
      // running standard deviations (computed from already-clipped
      // observations, hence bounded influence): rare giant scores
      // must not dominate Var_score.
      const double k = warmup_cfg_.mass_score_clip_k();
      const Eigen::VectorXd sd = score_var_estimator_.variance().cwiseSqrt();
      Eigen::VectorXd clipped = grad;
      clipped = clipped.cwiseMin(score_var_estimator_.mean() + k * sd)
                    .cwiseMax(score_var_estimator_.mean() - k * sd);
      score_var_estimator_.discount_observe(discount_factor, clipped);
    } else {
      score_var_estimator_.discount_observe(discount_factor, grad);
    }
    // Window chopping (Fisher-HMC discipline): at each window
    // boundary, re-seed both estimators at their CURRENT estimate
    // with weight mass_init_count, rather than carrying discounted
    // history forever. Stale early draws are bias, not signal. The
    // final window is never chopped: the estimate is unchanged by a
    // re-seed, but the shrunk effective weight would be.
    const std::size_t window = warmup_cfg_.mass_window();
    if (window > 0 && iteration > 0 && (iteration + 1) % window == 0 &&
        iteration + 1 < warmup_cfg_.max_iter()) {
      restart_windows();
    }
  }

  /**
   * @brief Re-seed both moment estimators at their current estimate.
   *
   * The variances are preserved; only the accumulated weight resets
   * to `mass_init_count` and the shrinkage targets move to the
   * current variances.
   */
  void restart_windows() {
    draw_seed_var_ = draw_var_estimator_.variance();
    score_seed_var_ = score_var_estimator_.variance();
    draw_var_estimator_ = OnlineMoments(warmup_cfg_.mass_init_count(),
                                        draw_var_estimator_.mean(),
                                        draw_seed_var_);
    score_var_estimator_ = OnlineMoments(warmup_cfg_.mass_init_count(),
                                         score_var_estimator_.mean(),
                                         score_seed_var_);
  }

  /**
   * @brief Return an estimate of the inverse mass matrix. The result
   * is the geometric average of the variance of the draws and the
   * inverse variance of the scores.
   *
   * @return The inverse mass matrix estimate.
   */
  Eigen::VectorXd inv_mass_estimate() const {
    Eigen::VectorXd draw_var = draw_var_estimator_.variance();
    Eigen::VectorXd score_var = score_var_estimator_.variance();
    // Shrinkage toward the re-seed variances with the estimator's own
    // effective weight -- the diagonal analogue of Stan's regularized
    // window variance (var_adaptation.hpp: var <- (n/(n+5)) var + ...).
    const double kappa = warmup_cfg_.mass_shrink_kappa();
    if (kappa > 0) {
      const double n_draw = draw_var_estimator_.weight();
      const double n_score = score_var_estimator_.weight();
      const double w_draw = n_draw / (n_draw + kappa);
      const double w_score = n_score / (n_score + kappa);
      draw_var = (w_draw * draw_var.array() +
                  (1 - w_draw) * draw_seed_var_.array())
                     .matrix();
      score_var = (w_score * score_var.array() +
                   (1 - w_score) * score_seed_var_.array())
                      .matrix();
    }
    // Floor both variances: the ratio must not collapse through a
    // degenerate (near-zero) numerator or denominator.
    const double floor_v = warmup_cfg_.mass_var_floor();
    if (floor_v > 0) {
      draw_var = draw_var.cwiseMax(
          Eigen::VectorXd::Constant(draw_var.size(), floor_v));
      score_var = score_var.cwiseMax(
          Eigen::VectorXd::Constant(score_var.size(), floor_v));
    }
    // Additive smoothing, as documented for the (previously
    // unconsumed) mass_additive_smoothing configuration: var <-
    // (1 - s) var + s.
    const double smooth = warmup_cfg_.mass_additive_smoothing();
    if (smooth > 0) {
      draw_var = ((1 - smooth) * draw_var.array() + smooth).matrix();
      score_var = ((1 - smooth) * score_var.array() + smooth).matrix();
    }
    // Mean shrinkage (F-29): shrink both variance estimates toward
    // their own means, trace-preserving per vector -- the Stan-side
    // late-window shrinkage formula applied to this estimator. L = 0
    // (the default) skips the block so stock arithmetic is untouched.
    const double shrink = warmup_cfg_.mass_mean_shrink();
    if (shrink > 0) {
      draw_var = ((1 - shrink) * draw_var.array() +
                  shrink * draw_var.mean())
                     .matrix();
      score_var = ((1 - shrink) * score_var.array() +
                   shrink * score_var.mean())
                      .matrix();
    }
    return (draw_var.array() / score_var.array()).sqrt().matrix();
  }

 private:
  /** The warmup configuration for adaptive Walnutpie. */
  WarmupConfig warmup_cfg_;

  /** The online variance estimator for draws. */
  OnlineMoments draw_var_estimator_;

  /** The online inverse variance estimator for scores. */
  OnlineMoments score_var_estimator_;

  /** Shrinkage target for the score variance (last re-seed value). */
  Eigen::VectorXd score_seed_var_;

  /** Shrinkage target for the draw variance (last re-seed value). */
  Eigen::VectorXd draw_seed_var_;
};

/**
 * @brief The adaptation handler for the minimum number of micro steps
 * per macro step.
 *
 * After being constructed with a target number of macro steps, this
 * class is given observations of the number of micro steps taken and
 * adjusts the minimum number of micro steps per macro step in order
 * to achieve the target expected number of macro steps historically.
 * There is slight regularization of a single observation at depth 2,
 * but otherwise it just uses the floor of an average and thus rounds
 * down.
 */
class MinMicroStepsAdaptHandler {
 public:
  /**
   * Construct a minimum number of micro steps per macro step handler.
   *
   * @param[in] target_macro_steps Target number of expected macro steps.
   * @param[in] min_micro_steps The minimum number of micro steps to return.
   */
  MinMicroStepsAdaptHandler(double target_macro_steps,
                            std::size_t min_micro_steps)
      : target_macro_steps_(target_macro_steps),
        min_micro_steps_(min_micro_steps),
        total_macro_steps_(2.0),
        count_(1.0) {}

  /**
   * @brief Observe the specified number of macro steps in a Nuts trajectory.
   *
   * @param[in] macro_steps The number of macro steps used in a trajectory.
   */
  void observe(std::size_t macro_steps) {
    total_macro_steps_ += static_cast<double>(macro_steps);
    ++count_;
  }

  /**
   * @brief Return the estimated minimum number of micro steps.
   *
   * This estimate is designed to achieve the expected number of macro steps
   * per iteration.
   *
   * @return The minimum number of micro steps to use per macro step.
   */
  std::size_t min_micro_steps() const noexcept {
    double mean_micro = total_macro_steps_ / count_;
    double min_micro_steps = mean_micro / target_macro_steps_;
    return std::max(min_micro_steps_,
                    static_cast<std::size_t>(std::lround(min_micro_steps)));
  }

 private:
  const double target_macro_steps_;
  const std::size_t min_micro_steps_;
  double total_macro_steps_;
  double count_;
};

}  // namespace walnutpie::detail

namespace walnutpie {

/**
 * @brief The adaptive Walnuts sampler.
 *
 * The adaptive Walnuts sampler is configured in the constructor, then
 * provides a functor method `operator()()` for returning the next
 * state in warmup. Warmup re-estimates step size and mass matrix
 * each iteration, exponentially discounting the past.
 *
 * @tparam F Type of log density/gradient function.
 * @tparam RNG Type of base random number generator.
 * @tparam Handler Type of adaptation and sampling event handler.
 */
template <LogpGrad F, std::uniform_random_bit_generator RNG, ChainHandler H>
class AdaptiveWalnuts {
 public:
  /**
   * @brief Construct an adaptive Walnuts sampler.
   *
   * The configuration objects, the base random number generator, and
   * the log density/gradient function are held by reference. The RNG
   * changes state every time a random number is generated. The
   * target depth specifies the expected Nuts tree depth, which is
   * controlled through the minimum number of micro steps per macro
   * step and adjusted with a mean estimator to achieve this average.
   *
   * @param[in] rng The base random number generator, stored by reference and
   * modifed.
   * @param[in,out] handler Event handler for adaptation and sampling, stored by
   * reference and called back.
   * @param[in] logp_grad The target log density and gradient function.
   * @param[in] init_chain_cfg The initialization configuration for a single
   * chain.
   * @param[in] warmup_cfg The warmup configuration.
   * @param[in] sampling_cfg The sampling configuration.
   */
  AdaptiveWalnuts(RNG& rng, H& handler, const F& logp_grad,
                  const InitChainConfig& init_chain_cfg,
                  const WarmupConfig& warmup_cfg,
                  const SamplingConfig& sampling_cfg)
      : warmup_cfg_(std::cref(warmup_cfg)),
        sampling_cfg_(std::cref(sampling_cfg)),
        rand_(rng),
        handler_(handler),
        logp_grad_(logp_grad, handler),
        theta_(init_chain_cfg.position()),
        iteration_(0),
        adam_(init_chain_cfg.step_size(), warmup_cfg.step_accept_rate_target(),
              warmup_cfg.step_learning_rate(), warmup_cfg.step_gradient_decay(),
              warmup_cfg.step_sq_gradient_decay(),
              warmup_cfg.step_stabilization(),
              warmup_cfg.step_learn_rate_decay(),
              warmup_cfg.step_batch_stride()),
        mass_estimator_(warmup_cfg, init_chain_cfg),
        min_micro_estimator_(warmup_cfg.max_macro_steps_target(),
                             sampling_cfg.min_micro_steps()) {
    // F-29: the late-warmup window for the adaptive freeze multiplier:
    // the final quarter of warmup (floor(max_iter/4) iterations, at
    // least 1; an empty window, only possible at max_iter < 2, records
    // nothing and the rule falls back to K = 1).
    recording_depths_ = warmup_cfg.adaptive_step_multiplier();
    if (recording_depths_) {
      const std::size_t n = warmup_cfg.max_iter();
      late_window_start_ = n - std::max<std::size_t>(1, n / 4);
      late_depths_.reserve(n / 4 + 1);
    }
  }

  /**
   * @brief Generate the next state for adaptation and the handler.
   *
   * This method should be called a number of time equal to the number
   * of warmup iterations desired. These warmup draws are *not* drawn
   * from a Markov chain and are not valid for inference. After
   * warmup, call `sampler()` to return a sampler that fixes the
   * tuning parameters and provides a proper Markov chain.
   */
  void operator()() {
    Eigen::VectorXd inv_mass = mass_estimator_.inv_mass_estimate();
    Eigen::VectorXd chol_mass = inv_mass.array().inverse().sqrt().matrix();
    Eigen::VectorXd grad_select;
    double logp_select;
    std::size_t depth;
    theta_ =
        transition_w(rand_, logp_grad_, inv_mass, chol_mass, adam_.step_size(),
                     sampling_cfg_.get().max_trajectory_doublings(),
                     sampling_cfg_.get().max_step_halvings(),
                     min_micro_estimator_.min_micro_steps(),
                     sampling_cfg_.get().max_hamiltonian_error(),
                     std::move(theta_), depth, grad_select, logp_select, adam_);
    mass_estimator_.observe(theta_, grad_select, iteration_);
    min_micro_estimator_.observe(1 << depth);
    // F-29: record the trajectory length in macro steps (2^depth) for
    // the adaptive freeze multiplier. Pure observation -- nothing here
    // feeds back into warmup, so auto mode leaves the warmup draw
    // sequence bit-identical (property-tested).
    if (recording_depths_ && iteration_ >= late_window_start_) {
      late_depths_.push_back(std::size_t{1} << depth);
    }
    handler_.get().on_warmup(theta_, logp_select, step_size(), inv_mass);
    ++iteration_;
  }

  /**
   * @brief Return a Walnuts sampler with the current tuning parameter
   * estimates.
   *
   * The returned sampler forms a proper Markov chain. The method passes
   * along the compound random number generator and log density function and
   * is hence not marked `const`.
   *
   * The frozen step size is scaled by the configuration's freeze
   * multiplier (default 1 = as-is). The scale deliberately applies only
   * here, post-freeze: during warmup the optimizer's error signal is
   * generated by the trajectories the step size itself steers, so a
   * during-warmup scale would be absorbed by the optimizer rather than
   * passed through (the coupled target/step calibration). Post-freeze
   * sampling runs the no-op adapter, so the scaled step sticks. The
   * guard keeps the default path byte-identical (no new arithmetic).
   *
   * In adaptive mode (`WarmupConfig::adaptive_step_multiplier`, F-29)
   * the multiplier is chosen per chain instead, by the pre-stated
   * rule: K = the largest grid value in {1, 2, 4, 8} whose projected
   * sampling-phase trajectory M / K stays at or above 2 macro steps,
   * where M is the median trajectory length (macro steps) over the
   * final quarter of warmup. Scaling the frozen macro time by K
   * divides the trajectory length by K (the physical U-turn time is
   * fixed), so M / K < 2 is the immediate-U-turn regime (F-21's esnc
   * at K = 8); M < 4 or an empty window select K = 1. The explicit
   * `step_freeze_multiplier` is ignored in adaptive mode. Adaptive
   * mode touches no warmup arithmetic, so warmup draws stay
   * bit-identical either way.
   *
   * @return The Walnuts sampler with current tuning parameter estimates.
   */
  WalnutsSampler<F, RNG, H> sampler() {
    double frozen_step = step_size();
    const double mult = warmup_cfg_.get().step_freeze_multiplier();
    if (warmup_cfg_.get().adaptive_step_multiplier()) {
      const double m = late_depth_median();
      if (m >= 4.0) {
        const double k = std::exp2(std::floor(std::log2(m / 2.0)));
        chosen_multiplier_ = std::min(8.0, k);
      } else {
        chosen_multiplier_ = 1.0;
      }
      frozen_step *= chosen_multiplier_;
    } else if (mult != 1.0) {
      frozen_step *= mult;
    }
    handler_.get().on_warmup_complete(frozen_step, inv_mass());
    return WalnutsSampler<F, RNG, H>(
        rand_.rng(), handler_, logp_grad_.logp_grad_, theta_, inv_mass(),
        frozen_step, sampling_cfg_.get().max_trajectory_doublings(),
        sampling_cfg_.get().max_step_halvings(),
        min_micro_estimator_.min_micro_steps(),
        sampling_cfg_.get().max_hamiltonian_error());
  }

  /**
   * @brief Return the diagonal of the diagonal inverse mass matrix.
   *
   * @return The diagonal of the inverse mass matrix.
   */
  Eigen::VectorXd inv_mass() const {
    return mass_estimator_.inv_mass_estimate();
  }

  /**
   * @brief Return the step size.
   *
   * @return The step size.
   */
  double step_size() const { return adam_.step_size(); }

  /**
   * @brief Return the multiplier chosen by the adaptive rule.
   *
   * Meaningful only in adaptive mode after `sampler()` has run (1.0
   * before, and always 1.0 in explicit-multiplier mode).
   *
   * @return The chosen freeze multiplier.
   */
  double chosen_step_multiplier() const noexcept { return chosen_multiplier_; }

  /**
   * @brief Return the median late-warmup trajectory length in macro
   * steps (the adaptive rule's discriminator).
   *
   * Zero when no depths were recorded (adaptive mode off, or an empty
   * window). Even counts take the mean of the two central order
   * statistics.
   *
   * @return The median of 2^depth over the late-warmup window.
   */
  double late_depth_median() const {
    if (late_depths_.empty()) return 0.0;
    std::vector<std::size_t> s(late_depths_);
    std::sort(s.begin(), s.end());
    const std::size_t n = s.size();
    return n % 2 == 1 ? static_cast<double>(s[n / 2])
                      : 0.5 * static_cast<double>(s[n / 2 - 1] + s[n / 2]);
  }

  /**
   * @brief Return the mean late-warmup trajectory length in macro
   * steps (diagnostic companion to the median discriminator).
   *
   * @return The mean of 2^depth over the late-warmup window.
   */
  double late_depth_mean() const {
    if (late_depths_.empty()) return 0.0;
    double sum = 0.0;
    for (std::size_t v : late_depths_) sum += static_cast<double>(v);
    return sum / static_cast<double>(late_depths_.size());
  }

  /**
   * @brief Return the number of recorded late-warmup depths.
   *
   * @return The late-window observation count.
   */
  std::size_t late_depth_count() const noexcept {
    return late_depths_.size();
  }

  /**
   * @brief Return the minimum number of micro steps per macro step.
   *
   * @return The minimum number of micro steps per macro step.
   */
  std::size_t min_micro_steps() const {
    return min_micro_estimator_.min_micro_steps();
  }

  /**
   * @brief Return the number of dimensions of the position.
   *
   * @return The number of dimensions.
   */
  std::size_t dim() const noexcept {
    return static_cast<std::size_t>(theta_.size());
  }

  /**
   * @brief Return the natural logarithm of the step size.
   *
   * @return The log of the step size.
   */
  double log_step_size() const noexcept { return std::log(step_size()); }

  /**
   * @brief Return the natural logarithm of the diagonal of the
   * diagonal mass matirx.
   *
   * @return The log of the diagonal of the mass matrix.
   */
  Eigen::VectorXd log_mass() const {
    // equiv. inv_mass().array().inverse().log().matrix();
    return -inv_mass().array().log().matrix();
  }

  /**
   * @brief Return the current iteration.
   *
   * @return The iteration.
   */
  std::size_t iter() const noexcept { return iteration_; }

 private:
  /** The warmup configuration. */
  std::reference_wrapper<const WarmupConfig> warmup_cfg_;

  /** The Walnuts sampler configuration. */
  std::reference_wrapper<const SamplingConfig> sampling_cfg_;

  /** The random number generator required for Nuts. */
  detail::Random<RNG> rand_;

  /** The adaptation and sampling event handler. */
  std::reference_wrapper<H> handler_;

  /** The target log density/gradient function. */
  const detail::NoExceptLogpGrad<F, H> logp_grad_;

  /** The current state. */
  Eigen::VectorXd theta_;

  /** The current iteration. */
  std::size_t iteration_;

  /** The Adam optimizer for step size adaptation.
   */
  detail::Adam adam_;

  /** The estimator for the mass matrix. */
  detail::MassEstimator mass_estimator_;

  /** The estimator for the minimum number of micro steps per macro step. */
  detail::MinMicroStepsAdaptHandler min_micro_estimator_;

  /** F-29: whether late-warmup trajectory depths are being recorded. */
  bool recording_depths_ = false;

  /** F-29: first iteration of the late-warmup diagnostic window. */
  std::size_t late_window_start_ =
      std::numeric_limits<std::size_t>::max();

  /** F-29: trajectory lengths (macro steps) in the late window. */
  std::vector<std::size_t> late_depths_;

  /** F-29: the multiplier the adaptive rule chose (1.0 until then). */
  double chosen_multiplier_ = 1.0;
};

}  // namespace walnutpie
