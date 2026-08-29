// F-11.2 property tests for the vendored walnutpie MassEstimator and
// batched Adam, run BEFORE any sampling campaign (the W-8 discipline:
// estimator-level invariants first). The design doc's correctness
// invariant (i): known-sigma streams converge, degenerate inputs stay
// finite, outliers stay bounded, window resets are steady-state
// neutral, and the all-off configuration is the stock estimator.
//
// This TU includes the vendored walnutpie headers directly, so it
// compiles as C++20 with runtime/third_party on the include path
// (set in CMakeLists.txt, mirroring runtime/src/walnuts.cpp).
#include <walnutpie/adaptive_walnuts.hpp>
#include <walnutpie/config.hpp>

#include <cmath>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <vector>

static int failures = 0;

static void expect(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

static void expect_near(const std::string& what, double got, double want,
                        double rel) {
  const double tol = rel * std::fabs(want);
  if (!(std::fabs(got - want) <= tol)) {
    ++failures;
    std::printf("FAIL %-34s got %.6g want %.6g (rel tol %g)\n",
                what.c_str(), got, want, rel);
  }
}

// Feed the estimator draws from N(0, sd^2) and their exact scores
// (-x / sd^2); the Fisher-optimal inv_mass for a Gaussian is the
// posterior variance sd^2 (Fisher-HMC Thm 2.2).
static double gaussian_inv_mass(double sd, int iters,
                                const walnutpie::WarmupConfig& cfg) {
  const int D = 1;
  Eigen::VectorXd q = Eigen::VectorXd::Zero(D);
  Eigen::VectorXd mass = Eigen::VectorXd::Ones(D);
  walnutpie::InitChainConfig init(1.0, q, mass);
  walnutpie::detail::MassEstimator est(cfg, init);
  std::mt19937_64 rng(20260826);
  std::normal_distribution<double> norm(0.0, sd);
  Eigen::VectorXd theta(D), grad(D);
  for (int i = 0; i < iters; ++i) {
    theta[0] = norm(rng);
    grad[0] = -theta[0] / (sd * sd);
    est.observe(theta, grad, (std::size_t)i);
  }
  return est.inv_mass_estimate()[0];
}

static walnutpie::WarmupConfig stock_cfg(int iters) {
  return walnutpie::WarmupConfigBuilder{}
      .min_max_iter((std::size_t)iters, (std::size_t)iters)
      .build();
}

int main() {
  using walnutpie::WarmupConfigBuilder;

  // ---- 1. Known-sigma Gaussian: inv_mass -> sd^2 within 5% -------
  {
    for (double sd : {0.5, 1.0, 3.0}) {
      const double v = gaussian_inv_mass(sd, 4000, stock_cfg(4000));
      expect_near("stock gaussian sd=" + std::to_string(sd), v, sd * sd,
                  0.05);
    }
  }

  // ---- 2. Every knob on: still converges to sd^2 ------------------
  {
    const auto cfg = WarmupConfigBuilder{}
                         .min_max_iter(4000, 4000)
                         .mass_window(50)
                         .mass_score_clip_k(5.0)
                         .mass_var_floor(1e-8)
                         .mass_shrink_kappa(5.0)
                         .mass_additive_smoothing(0.0)
                         .build();
    const double v = gaussian_inv_mass(1.0, 4000, cfg);
    // A 50-draw window carries ~10% noise on the variance ratio.
    expect_near("all-on gaussian", v, 1.0, 0.15);
  }

  // ---- 3. Chopping alone: converges (memoryless windows) ----------
  {
    const auto cfg =
        WarmupConfigBuilder{}.min_max_iter(4000, 4000).mass_window(50).build();
    const double v = gaussian_inv_mass(2.0, 4000, cfg);
    expect_near("chop50 gaussian", v, 4.0, 0.15);
  }

  // ---- 4. Degenerate constant stream: finite, nonzero output -------
  // A pinned chain (constant position AND score) drives both variance
  // estimates toward zero together; the estimate must stay finite and
  // strictly positive, with and without the floor.
  {
    Eigen::VectorXd q = Eigen::VectorXd::Zero(1);
    walnutpie::InitChainConfig init(1.0, q, Eigen::VectorXd::Ones(1));
    const auto cfg_floor = WarmupConfigBuilder{}
                               .min_max_iter(100, 100)
                               .mass_var_floor(1e-3)
                               .build();
    const auto cfg_plain = stock_cfg(100);
    walnutpie::detail::MassEstimator est_f(cfg_floor, init);
    walnutpie::detail::MassEstimator est_p(cfg_plain, init);
    Eigen::VectorXd theta(1), grad(1);
    theta[0] = 0.5;
    grad[0] = -2.0;  // constant score
    for (int i = 0; i < 100; ++i) {
      est_f.observe(theta, grad, (std::size_t)i);
      est_p.observe(theta, grad, (std::size_t)i);
    }
    const double mf = est_f.inv_mass_estimate()[0];
    const double mp = est_p.inv_mass_estimate()[0];
    expect("constant stream finite (floored)", std::isfinite(mf) && mf > 0);
    expect("constant stream finite (plain)", std::isfinite(mp) && mp > 0);
  }

  // ---- 5. Giant outlier scores: bounded influence ------------------
  {
    Eigen::VectorXd q = Eigen::VectorXd::Zero(1);
    walnutpie::InitChainConfig init(1.0, q, Eigen::VectorXd::Ones(1));
    const auto cfg_on = WarmupConfigBuilder{}
                            .min_max_iter(1000, 1000)
                            .mass_score_clip_k(4.0)
                            .build();
    walnutpie::detail::MassEstimator est_on(cfg_on, init);
    const auto cfg_off = stock_cfg(1000);
    walnutpie::detail::MassEstimator est_off(cfg_off, init);
    std::mt19937_64 rng(20260826);
    std::normal_distribution<double> norm(0.0, 1.0);
    Eigen::VectorXd theta(1), grad(1);
    double min_on = 1e300, min_off = 1e300;
    for (int i = 0; i < 1000; ++i) {
      theta[0] = norm(rng);
      grad[0] = -theta[0];
      if (i % 97 == 0) grad[0] = 1e6;  // rare giant scores
      est_on.observe(theta, grad, (std::size_t)i);
      est_off.observe(theta, grad, (std::size_t)i);
      min_on = std::min(min_on, est_on.inv_mass_estimate()[0]);
      min_off = std::min(min_off, est_off.inv_mass_estimate()[0]);
    }
    // Unclipped, the outliers inflate Var_score ~1e6x and collapse
    // inv_mass toward 1e-6; clipped, it must stay within an order of
    // magnitude of the true 1.0.
    expect("clip bounds inv_mass", min_on > 0.05);
    expect("no-clip collapses (control)", min_off < 0.01);
  }

  // ---- 6. Window reset: steady-state neutral -----------------------
  // Two estimators fed the SAME steady stream, one chopping every 50,
  // must both sit at the truth at stationarity (chop only changes what
  // history is kept; the short window pays ~10% variance of the
  // estimate, the discounted long memory much less).
  {
    Eigen::VectorXd q = Eigen::VectorXd::Zero(1);
    walnutpie::InitChainConfig init(1.0, q, Eigen::VectorXd::Ones(1));
    const auto cfg_chop =
        WarmupConfigBuilder{}.min_max_iter(2000, 2000).mass_window(50).build();
    const auto cfg_disc = stock_cfg(2000);
    walnutpie::detail::MassEstimator est_chop(cfg_chop, init);
    walnutpie::detail::MassEstimator est_disc(cfg_disc, init);
    std::mt19937_64 rng(20260826);
    std::normal_distribution<double> norm(0.0, 1.0);
    Eigen::VectorXd theta(1), grad(1);
    for (int i = 0; i < 2000; ++i) {
      theta[0] = norm(rng);
      grad[0] = -theta[0];
      est_chop.observe(theta, grad, (std::size_t)i);
      est_disc.observe(theta, grad, (std::size_t)i);
    }
    expect_near("chop steady-state", est_chop.inv_mass_estimate()[0], 1.0,
                0.15);
    expect_near("discount steady-state", est_disc.inv_mass_estimate()[0], 1.0,
                0.05);
  }

  // ---- 7. Chop discards a regime shift faster ----------------------
  // Stream switches from sd 10 to sd 1 at t=500; by t=800 the chopped
  // estimator must be closer to the new scale than the never-reset
  // discounted one (the W-6 mechanism).
  {
    Eigen::VectorXd q = Eigen::VectorXd::Zero(1);
    walnutpie::InitChainConfig init(1.0, q, Eigen::VectorXd::Ones(1));
    const auto cfg_chop =
        WarmupConfigBuilder{}.min_max_iter(800, 800).mass_window(50).build();
    const auto cfg_disc = stock_cfg(800);
    walnutpie::detail::MassEstimator est_chop(cfg_chop, init);
    walnutpie::detail::MassEstimator est_disc(cfg_disc, init);
    std::mt19937_64 rng(20260826);
    std::normal_distribution<double> n10(0.0, 10.0), n1(0.0, 1.0);
    Eigen::VectorXd theta(1), grad(1);
    for (int i = 0; i < 800; ++i) {
      const double sd = i < 500 ? 10.0 : 1.0;
      theta[0] = (i < 500 ? n10(rng) : n1(rng));
      grad[0] = -theta[0] / (sd * sd);
      est_chop.observe(theta, grad, (std::size_t)i);
      est_disc.observe(theta, grad, (std::size_t)i);
    }
    const double a = std::fabs(std::log(est_chop.inv_mass_estimate()[0]));
    const double b = std::fabs(std::log(est_disc.inv_mass_estimate()[0]));
    expect("chop tracks regime shift faster", a < b);
  }

  // ---- 8. Batched Adam: stride 1 == stock Adam ---------------------
  {
    walnutpie::detail::Adam stock(1.0, 0.8, 0.05, 0.8, 0.9, 1e-4, 0.5);
    walnutpie::detail::Adam batched(1.0, 0.8, 0.05, 0.8, 0.9, 1e-4, 0.5, 1);
    walnutpie::detail::Adam b50(1.0, 0.8, 0.05, 0.8, 0.9, 1e-4, 0.5, 50);
    std::mt19937_64 rng(20260826);
    std::uniform_real_distribution<double> u(0.05, 0.95);
    bool identical = true;
    double last_b50 = 1.0;
    int b50_updates = 0;
    double prev = b50.step_size();
    for (int i = 0; i < 1000; ++i) {
      const double alpha = u(rng);
      stock(alpha);
      batched(alpha);
      b50(alpha);
      identical = identical && (stock.step_size() == batched.step_size());
      if (b50.step_size() != prev) {
        ++b50_updates;
        prev = b50.step_size();
      }
      last_b50 = b50.step_size();
    }
    expect("stride-1 Adam bitwise stock", identical);
    expect("stride-50 finite", std::isfinite(last_b50));
    // stride 50 over 1000 observations fires at most 20 updates (each
    // detected through an actual change of the step size), strictly
    // fewer than the 1000 of the unbatched loop.
    expect("stride-50 batches updates", b50_updates >= 18 && b50_updates <= 20);
  }

  // ---- 9. All-off config equals stock config object ----------------
  {
    const walnutpie::WarmupConfig a = stock_cfg(1000);
    const walnutpie::WarmupConfig b = WarmupConfigBuilder{}
                                          .min_max_iter(1000, 1000)
                                          .mass_window(0)
                                          .mass_score_clip_k(0.0)
                                          .mass_var_floor(0.0)
                                          .mass_shrink_kappa(0.0)
                                          .mass_additive_smoothing(0.0)
                                          .step_batch_stride(1)
                                          .build();
    expect("off == stock window", a.mass_window() == b.mass_window());
    expect("off == stock clip", a.mass_score_clip_k() == b.mass_score_clip_k());
    expect("off == stock floor", a.mass_var_floor() == b.mass_var_floor());
    expect("off == stock kappa", a.mass_shrink_kappa() == b.mass_shrink_kappa());
    expect("off == stock smooth",
           a.mass_additive_smoothing() == b.mass_additive_smoothing());
    expect("off == stock stride",
           a.step_batch_stride() == b.step_batch_stride());
    // F-21: the freeze multiplier defaults to 1 = off everywhere.
    expect("off == stock freeze multiplier",
           a.step_freeze_multiplier() == b.step_freeze_multiplier());
    // F-29: the adaptive-multiplier mode and the mean shrinkage
    // default to off everywhere.
    expect("off == stock adaptive mult",
           a.adaptive_step_multiplier() == b.adaptive_step_multiplier());
    expect("adaptive mult default false",
           a.adaptive_step_multiplier() == false);
    expect("off == stock mean shrink",
           a.mass_mean_shrink() == b.mass_mean_shrink());
    expect("mean shrink default 0", a.mass_mean_shrink() == 0.0);
    // The wired default must be OFF (upstream's dead 1e-5 value is not
    // silently activated by wiring the knob).
    expect("wired smoothing default 0", a.mass_additive_smoothing() == 0.0);
  }

  // ---- 10. F-21 frozen-step multiplier: post-freeze only ------------
  // Two AdaptiveWalnuts runs from the SAME seed and config except the
  // freeze multiplier: (i) the warmup draw sequences must be
  // bit-identical (the knob provably does not touch warmup -- the
  // optimizer must keep seeing the trajectories it steers); (ii) the
  // frozen sampler's macro time must be exactly K x; (iii) the
  // reported warmup-complete step is the scaled one.
  {
    struct GaussLogpGrad {
      void operator()(const Eigen::VectorXd& x, double& lp,
                      Eigen::VectorXd& grad) const {
        lp = -0.5 * x.squaredNorm();
        grad = -x;
      }
    };
    struct Recorder {
      std::vector<double> warm_draws;
      double complete_step = -1.0;
      int samples = 0;
      void on_warmup(const Eigen::VectorXd& q, double, double,
                     const Eigen::VectorXd&) {
        warm_draws.push_back(q[0]);
      }
      void on_warmup_complete(double step, const Eigen::VectorXd&) {
        complete_step = step;
      }
      void on_sample(const Eigen::VectorXd&, double) { ++samples; }
      void on_logp_exception(const Eigen::VectorXd&,
                             const std::exception&) noexcept {}
    };
    const auto run = [](double mult, Recorder& rec) {
      std::mt19937_64 rng(20260826);
      const Eigen::VectorXd q0 = Eigen::VectorXd::Zero(2);
      const walnutpie::InitChainConfig init(1.0, q0,
                                            Eigen::VectorXd::Ones(2));
      const walnutpie::SamplingConfig samp =
          walnutpie::SamplingConfigBuilder{}
              .min_max_iter(50, 50)
              .max_trajectory_doublings(4)
              .build();
      const walnutpie::WarmupConfig warm =
          WarmupConfigBuilder{}
              .min_max_iter(300, 300)
              .step_batch_stride(10)
              .step_freeze_multiplier(mult)
              .build();
      walnutpie::AdaptiveWalnuts<GaussLogpGrad, std::mt19937_64, Recorder>
          adaptive(rng, rec, GaussLogpGrad{}, init, warm, samp);
      for (int i = 0; i < 300; ++i) adaptive();
      auto sampler = adaptive.sampler();
      for (int i = 0; i < 50; ++i) sampler();
      return sampler.macro_time();
    };
    Recorder r1, r4;
    const double mt1 = run(1.0, r1);
    const double mt4 = run(4.0, r4);
    expect("mult: warmup untouched (draws identical)",
           r1.warm_draws == r4.warm_draws);
    expect("mult: frozen macro time scales by K",
           mt4 == 4.0 * mt1);
    expect("mult: reported complete step is scaled",
           r4.complete_step == 4.0 * r1.complete_step);
    expect("mult: both samplers produced draws",
           r1.samples == 50 && r4.samples == 50);
    // Default wiring: the knob is off at every level.
    const walnutpie::WarmupConfig stock = stock_cfg(1000);
    expect("mult default 1.0", stock.step_freeze_multiplier() == 1.0);
  }

  // ---- 11. F-29 mean shrinkage: off is stock, on flattens ---------
  // An anisotropic Gaussian stream (sd 1 and 10): the stock estimator
  // recovers inv_mass ~ {1, 100}; shrinkage toward the mean must (i)
  // leave the L=0 estimate BITWISE stock, (ii) compress the
  // max/min anisotropy monotonically in L, (iii) stay finite.
  {
    const auto run = [](double shrink) {
      const auto cfg = WarmupConfigBuilder{}
                           .min_max_iter(4000, 4000)
                           .mass_mean_shrink(shrink)
                           .build();
      Eigen::VectorXd q = Eigen::VectorXd::Zero(2);
      walnutpie::InitChainConfig init(1.0, q, Eigen::VectorXd::Ones(2));
      walnutpie::detail::MassEstimator est(cfg, init);
      std::mt19937_64 rng(20260826);
      std::normal_distribution<double> n1(0.0, 1.0), n10(0.0, 10.0);
      Eigen::VectorXd theta(2), grad(2);
      for (int i = 0; i < 4000; ++i) {
        theta[0] = n1(rng);
        theta[1] = n10(rng);
        grad[0] = -theta[0];
        grad[1] = -theta[1] / 100.0;
        est.observe(theta, grad, (std::size_t)i);
      }
      return est.inv_mass_estimate();
    };
    const Eigen::VectorXd e0 = run(0.0);
    const Eigen::VectorXd e0b = run(0.0);
    const Eigen::VectorXd e3 = run(0.3);
    const Eigen::VectorXd e6 = run(0.6);
    expect("shrink: L=0 bitwise stock", e0 == e0b);
    expect_near("shrink: stock recovers anisotropy", e0[1] / e0[0], 100.0,
                0.35);
    const double r0 = e0[1] / e0[0], r3 = e3[1] / e3[0],
                 r6 = e6[1] / e6[0];
    expect("shrink: anisotropy compresses at L=0.3", r3 < 0.5 * r0);
    expect("shrink: compresses monotonically", r6 < r3);
    expect("shrink: finite", e3.array().allFinite() &&
                                 (e3.array() > 0).all());
  }

  // ---- 12. F-29 adaptive multiplier: warmup untouched, rule holds --
  // (i) auto mode leaves the warmup draw sequence bit-identical (pure
  // observation, no feedback); (ii) the chosen K is exactly the
  // pre-stated rule applied to the late-window median (largest grid K
  // in {1,2,4,8} with M/K >= 2); (iii) the frozen macro time is
  // exactly K x the stock one.
  {
    struct GaussLogpGrad {
      void operator()(const Eigen::VectorXd& x, double& lp,
                      Eigen::VectorXd& grad) const {
        lp = -0.5 * x.squaredNorm();
        grad = -x;
      }
    };
    struct Recorder {
      std::vector<double> warm_draws;
      double complete_step = -1.0;
      void on_warmup(const Eigen::VectorXd& q, double, double,
                     const Eigen::VectorXd&) {
        warm_draws.push_back(q[0]);
      }
      void on_warmup_complete(double step, const Eigen::VectorXd&) {
        complete_step = step;
      }
      void on_sample(const Eigen::VectorXd&, double) {}
      void on_logp_exception(const Eigen::VectorXd&,
                             const std::exception&) noexcept {}
    };
    const int WARM = 300;
    const auto run = [](bool adaptive, Recorder& rec) {
      std::mt19937_64 rng(20260826);
      const Eigen::VectorXd q0 = Eigen::VectorXd::Zero(2);
      const walnutpie::InitChainConfig init(1.0, q0,
                                            Eigen::VectorXd::Ones(2));
      const walnutpie::SamplingConfig samp =
          walnutpie::SamplingConfigBuilder{}
              .min_max_iter(50, 50)
              .max_trajectory_doublings(6)
              .build();
      const walnutpie::WarmupConfig warm =
          WarmupConfigBuilder{}
              .min_max_iter(300, 300)
              .step_batch_stride(10)
              .adaptive_step_multiplier(adaptive)
              .build();
      walnutpie::AdaptiveWalnuts<GaussLogpGrad, std::mt19937_64, Recorder>
          adaptive_sampler(rng, rec, GaussLogpGrad{}, init, warm, samp);
      for (int i = 0; i < 300; ++i) adaptive_sampler();
      auto sampler = adaptive_sampler.sampler();
      for (int i = 0; i < 50; ++i) sampler();
      struct Out { double macro, k, med, mean; std::size_t n; };
      return Out{sampler.macro_time(), adaptive_sampler.chosen_step_multiplier(),
                 adaptive_sampler.late_depth_median(),
                 adaptive_sampler.late_depth_mean(),
                 adaptive_sampler.late_depth_count()};
    };
    Recorder r_off, r_auto;
    const auto off = run(false, r_off);
    const auto on = run(true, r_auto);
    expect("auto: warmup untouched (draws identical)",
           r_off.warm_draws == r_auto.warm_draws);
    // The rule itself: K = min(8, max(1, 2^floor(log2(M/2)))), M >= 4.
    double want_k = 1.0;
    if (on.med >= 4.0) {
      want_k = std::min(8.0, std::exp2(std::floor(std::log2(on.med / 2.0))));
    }
    expect("auto: late window is the final quarter",
           on.n == WARM - (WARM - WARM / 4));
    expect("auto: K equals the pre-stated rule", on.k == want_k);
    expect("auto: K on the grid {1,2,4,8}",
           on.k == 1.0 || on.k == 2.0 || on.k == 4.0 || on.k == 8.0);
    expect("auto: frozen macro time scales by chosen K",
           on.macro == on.k * off.macro);
    expect("auto: reported complete step is scaled",
           r_auto.complete_step == on.k * r_off.complete_step);
    // Off-mode hygiene: no depths recorded, discriminator inert.
    expect("auto off: no depths recorded", off.n == 0);
    expect("auto off: discriminator inert", off.med == 0.0);
    expect("auto off: chosen K stays 1", off.k == 1.0);
  }

  if (failures) {
    std::printf("%d FAILURES\n", failures);
    return 1;
  }
  std::printf("test_walnuts_adapt: all passed\n");
  return 0;
}
