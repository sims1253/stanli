#ifndef STANLI_WALNUTS_HPP
#define STANLI_WALNUTS_HPP

#include <stanli/graph.hpp>
#include <stanli/nuts.hpp>  // DrawObserver, shared with NUTS on purpose

#include <cstdint>
#include <vector>

namespace stanli {

// WALNUTS: within-orbit adaptive step-length NUTS (arXiv:2506.18746),
// via the vendored walnutpie implementation. Where NUTS picks one step
// size per chain and lives with it, WALNUTS halves the step within a
// trajectory wherever the local error demands it, which is what makes
// funnel-like geometry tractable without cranking delta.
struct WalnutsConfig {
  uint32_t seed = 0;
  int chain_id = 1;
  int warmup = 1000;
  int samples = 1000;
  // Trajectory doublings cap, the analogue of NUTS max_depth.
  int max_depth = 10;
  // Within-trajectory step control: a macro step may be cut in half up
  // to this many times, and the joint density may drift at most
  // max_error nats across a macro step before halving kicks in.
  int max_step_halvings = 5;
  double max_error = 0.5;
  // Initial macro step size; warmup's Adam optimizer adapts it.
  double init_step_size = 1.0;
  // Initialization on the unconstrained scale, same contract as
  // NutsConfig: uniform(-init_radius, init_radius) with finite lp and
  // gradient required, or an explicit point.
  double init_radius = 2.0;
  const double* init = nullptr;

  // ---- F-11.2 adaptation knobs (all default to stock behavior) ----
  // Each maps 1:1 onto a vendored-walnutpie WarmupConfig field; the
  // defaults below are exactly the vendored defaults, so a config
  // that touches none of them drives the sampler bit-identically to
  // the pre-F-11.2 build. See runtime/third_party/walnutpie/
  // adaptive_walnuts.hpp for the semantics and evidence citations.
  // Mass estimator: window chopping (0 = discounted forever), score
  // Winsorization multiplier (0 = off), variance floor (0 = off),
  // shrinkage toward the re-seed variances (0 = off), and the wired
  // additive smoothing (0 = off; upstream's 1e-5 default was dead
  // config, never consumed).
  int mass_window = 0;
  double mass_score_clip_k = 0.0;
  double mass_var_floor = 0.0;
  double mass_shrink_kappa = 0.0;
  double mass_additive_smoothing = 0.0;
  // Step-size Adam: mean-batch the acceptance statistic over this many
  // observations per update (1 = every observation, the original
  // behavior; W-1: the single biggest adaptation fix in the walnutpie
  // lane, 17 -> 9 rhat-bad on the 21-model core set).
  int step_batch_stride = 1;
  // Step-size Adam learning-rate decay exponent (stock 0.5; higher
  // values freeze the step harder against late warmup noise -- the
  // research_sota two-phase recommendation, exposed as one knob).
  double step_learn_rate_decay = 0.5;
  // Step-size accept-rate target (stock 0.8). With mean-batching the
  // adapter actually reaches this target, so it becomes a live knob
  // for the frozen step's scale (research_sota: the target statistic
  // itself is a design choice).
  double step_accept_rate_target = 0.8;
  // F-21: multiplier on the step size at freeze (1.0 = off, the
  // original as-is behavior). Warmup's Adam still converges on the
  // honest target; the scale is applied post-freeze only, where the
  // optimizer can no longer absorb it. The joint (target, step-scale)
  // re-tune lever: the target and the statistic's noise level are a
  // coupled calibration, so repairing one without re-tuning the other
  // lands the frozen step at a scale the target was never calibrated
  // for (F-11.2: denoised 0.057 vs stock 0.22, ESS/draw up at 1.5-3.5x
  // wall).
  double step_freeze_multiplier = 1.0;
  // F-29: choose that freeze multiplier per chain instead of the
  // global constant -- K from the pre-stated rule on the late-warmup
  // trajectory-depth distribution (median macro steps M over the last
  // quarter of warmup; largest grid K in {1,2,4,8} with M/K >= 2).
  // Motivation: F-21's grid found no GLOBAL K (esnc peaks K=4 and
  // collapses at K=8 -- trajectories U-turn immediately; logmesq and
  // kidscore need K=8); the discriminator is exactly the projected
  // trajectory depth. false (default) = explicit multiplier, stock.
  bool step_mult_auto = false;
  // F-29: shrink both MassEstimator variance estimates toward their
  // own means at every estimate, trace-preserving per vector
  // (var <- (1-L) var + L mean(var); 0 = off, the original
  // behavior). Tests F-28's recorded hypothesis: shrinkage pays on a
  // sampler whose step size does not collapse under isotropy (F-28:
  // NUTS' dual-averaging eps collapsed 6-32x; walnuts' within-orbit
  // step adaptation is hypothesized not to).
  double mass_mean_shrink = 0.0;
};

// Runs adaptive-walnuts warmup then fixed-parameter WALNUTS sampling.
// Returns one unconstrained parameter vector per stored draw. `stats`,
// when non-null, receives per-draw rows shaped like SamplerStats but
// with WALNUTS's own diagnostics (see walnuts.cpp for the columns).
std::vector<std::vector<double>> run_walnuts(Executor& ex,
                                             const WalnutsConfig& cfg,
                                             SamplerStats* stats = nullptr,
                                             const DrawObserver& observe = {});

}  // namespace stanli

#endif
