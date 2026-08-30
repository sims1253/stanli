// fortk T1-regions — F-4 (pre-registered in apin WORKLOG.md).
//
// Turns the F-3 whole-graph emitter into a system inside stanli: carves
// MAXIMAL runs of emitter-supported ops out of the post-pass Graph, emits
// one fused forward+reverse C99 pair per region, compiles with clang
// (content-keyed on-disk cache), rewrites each region into a single
// OP_FORTK_REGION op whose kernel (registered at tool load through the
// existing register_kernel mechanism) calls the emitted pair through the
// executor's own arenas, and builds the Executor from the rewritten Graph
// so every existing consumer (gradient, profiling, NUTS) runs fused with
// zero executor changes.
//
// Boundary contract (see logs/fortk-f4.md design section):
//   * the rewritten Graph keeps the slots vector untouched, so bind_'s
//     value-arena layout is identical to the unmodified graph's;
//   * region ops carry n_in == 0 and keep ALL boundary I/O in the udata
//     RegionArtifact (value-arena offsets, adjoint-arena offsets, lens),
//     which respects Graph's 6-input ceiling for regions of any width;
//   * the kernel reconstructs the arena bases from ctx (arena = ctx.out
//     .data - out0_val_off, adj = ctx.out_adj_vec.data - out0_adj_off);
//   * live-outs beyond op.out/op.out2 are marked by marker ops (same
//     opcode, artifact->marker) whose only job is to make bind_ give the
//     slot an adjoint cell so external consumers can accumulate into it;
//   * region-internal values/adjoints + per-op temporaries live in the
//     op's scratch window (the island's snapshot doctrine); boundary
//     inputs written by surviving ops are snapshotted in the forward.
//
// Semantics are transcribed from the ACTUAL kernels (elementwise.cpp,
// eltwise_expr.cpp, constrain.cpp, matrix_fns.cpp, densities_lpmf.cpp)
// and the vendored stan-math prim sources -- raw reads only (F-3 lesson).
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/estimate.hpp>
#include <stanli/graph.hpp>
#include <stanli/nuts.hpp>
#include <stanli/optable.hpp>
#include <stanli/walnuts.hpp>

// fortk F-22 (ii): the lean NUTS sampling loop (default-off --lean).
// fortk F-23: the lean WARMUP drives the vendored stan adaptation objects
// (stepsize_adaptation dual averaging + var_adaptation windowed Welford)
// at stock's exact decision points, with the lean traversal underneath.
#include <stanli/direct_nuts.hpp>
#include <stanli/model_adapter.hpp>
#include <stan/callbacks/logger.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <stan/services/util/create_rng.hpp>
#include <stan/mcmc/sample.hpp>
#include <stan/mcmc/stepsize_var_adapter.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <malloc.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

[[noreturn]] void reject(const std::string& what) {
  std::fprintf(stderr, "fortk_t1r: REJECT: %s\n", what.c_str());
  std::exit(3);
}

std::string slurp(const char* p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The per-chain draw pick for --init pf: a deterministic uniform over the
// PSIS-resampled pool keyed by (pf seed, sampler seed, chain id). The
// protocol's reference (harness/run_pathfinder.py) seeds Python's
// random.Random(f'{seed}-{c}') for the same purpose; Python's Mersenne
// Twister from a string seed is not portable to C++, so splitmix64 over a
// positional key is the stated substitute — same contract, different bits.
uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// Region artifact: the udata payload of an OP_FORTK_REGION op.
// ---------------------------------------------------------------------------
struct RegionArtifact {
  bool marker = false;  // marker ops: forward no-op, backward no-op
  void (*fwd)(double* arena, double* scratch) = nullptr;
  void (*bwd)(double* arena, double* adj, double* scratch) = nullptr;
  // Boundary inputs, in a stable order (all of them; op.in stays empty).
  std::vector<int64_t> in_val_off;
  std::vector<int64_t> in_len;
  std::vector<int64_t> in_adj_off;  // -1: data input, no cell
  // Live-outs (op.out = [0], op.out2 = [1], markers for the rest).
  std::vector<int64_t> out_val_off;
  std::vector<int64_t> out_len;
  std::vector<int64_t> out_adj_off;
  // Anchors for reconstructing arena bases from the KernelCtx.
  int64_t out0_val_off = 0;
  int64_t out0_adj_off = 0;
  int64_t scratch_len = 0;
  // Adjoint cells the region reads or writes (kernel-only bench loop).
  int64_t adj_span_begin = 0, adj_span_len = 0;
  // Provenance / cache.
  std::string key;
  std::string so_path;
  void* so_handle = nullptr;
};

// The registered kernel. Installed through the existing register_kernel
// mechanism; nothing about the runtime changes when this is not called.
void region_fwd(stanli::KernelCtx& ctx) {
  const auto* a = static_cast<const RegionArtifact*>(ctx.udata);
  if (a->marker || a->fwd == nullptr) return;
  double* arena = ctx.out.data - a->out0_val_off;
  a->fwd(arena, ctx.scratch);
}
void region_bwd(stanli::KernelCtx& ctx) {
  const auto* a = static_cast<const RegionArtifact*>(ctx.udata);
  if (a->marker || a->bwd == nullptr) return;
  double* arena = ctx.out.data - a->out0_val_off;
  double* adj = ctx.out_adj_vec.data - a->out0_adj_off;
  a->bwd(arena, adj, ctx.scratch);
}
int64_t region_scratch(const stanli::Op& op, const stanli::Slot*) {
  return static_cast<const RegionArtifact*>(op.udata)->scratch_len;
}

}  // namespace

namespace stanli {

// Public so future hosts can install the tier; the tool calls it in main().
// Nothing about the runtime changes when this is not called: the opcode
// stays unregistered and no lowering ever produces it.
void register_fortk_region_kernel() {
  register_kernel(OP_FORTK_REGION,
                  Kernel{region_fwd, region_bwd, region_scratch});
}

}  // namespace stanli

namespace {

// ---------------------------------------------------------------------------
// Layout: byte-for-byte mirror of Executor::bind_ (executor.cpp) over the
// REWRITTEN graph. Value offsets equal the unmodified graph's because the
// slots vector is untouched; the adjoint layout is computed from the
// rewritten op list (region interiors lose their cells).
// ---------------------------------------------------------------------------
struct Layout {
  std::vector<int64_t> off;
  int64_t n_values = 0;
  int64_t n_params = 0;
  std::vector<char> written;
  std::vector<int64_t> adj_off;
  int64_t adj_size = 0;
  int64_t result_adj = -1;

  void build(const stanli::Graph& g) {
    const size_t ns = g.slots.size();
    off.assign(ns, 0);
    int64_t o = 0;
    for (size_t i = 0; i < ns; ++i)
      if (g.slots[i].is_param) {
        off[i] = o;
        o += g.slots[i].len;
      }
    n_params = o;
    for (size_t i = 0; i < ns; ++i)
      if (!g.slots[i].is_param) {
        off[i] = o;
        o += g.slots[i].len;
      }
    n_values = o;

    written.assign(ns, 0);
    for (const auto& op : g.ops) {
      written[op.out] = 1;
      if (op.out2 >= 0) written[op.out2] = 1;
    }
    if (g.result_slot >= 0) written[g.result_slot] = 1;

    adj_off.assign(ns, -1);
    int64_t a = 0;
    for (size_t i = 0; i < ns; ++i)
      if (g.slots[i].is_param) {
        adj_off[i] = a;
        a += g.slots[i].len;
      }
    for (size_t i = 0; i < ns; ++i)
      if (!g.slots[i].is_param && written[i]) {
        adj_off[i] = a;
        a += g.slots[i].len;
      }
    adj_size = a;
    result_adj = g.result_slot >= 0 ? adj_off[g.result_slot] : -1;
  }

  bool has_adj(int slot) const { return adj_off[slot] >= 0; }
};

// ---------------------------------------------------------------------------
// Opcode whitelist + per-op structural constraints.
// ---------------------------------------------------------------------------
int64_t slot_len(const stanli::Graph& g, int s) { return g.slots[s].len; }

// Mirror of inplace.cpp valid_store_contract for the four stores the emitter
// transcribes (F-7). The runtime rewrite pass only ever emits ops that pass
// this; re-checking here keeps a hand-built graph from acquiring legitimacy.
bool valid_store_contract(const stanli::Graph& g, const stanli::Op& op,
                          bool inplace) {
  if (op.n_in != 2 || op.out2 >= 0 || op.variant != 0) return false;
  if (op.in[0] < 0 || op.in[1] < 0 || op.out < 0) return false;
  if (inplace) {
    if (op.out != op.in[0] || op.in[1] == op.in[0] ||
        g.slots[op.out].is_param)
      return false;
  } else if (op.out == op.in[0] || op.out == op.in[1] ||
             g.slots[op.out].is_param ||
             g.slots[op.out].len != g.slots[op.in[0]].len) {
    return false;
  }
  const int64_t base_len = g.slots[op.in[0]].len;
  const int64_t rhs_len = g.slots[op.in[1]].len;
  if (op.idata == nullptr) return false;
  if (op.opcode == stanli::OP_SET_INDEX ||
      op.opcode == stanli::OP_SET_INDEX_INPLACE)
    return op.n_idata == 1 && rhs_len == 1 && op.idata[0] >= 0 &&
           (int64_t)op.idata[0] < base_len;
  // SET_SLICE(_INPLACE)
  if (op.n_idata != 1 || op.idata[0] < 0) return false;
  const int64_t start = op.idata[0];
  return start <= base_len && rhs_len <= base_len - start;
}

bool op_supported(const stanli::Graph& g, const stanli::Op& op) {
  using namespace stanli;
  if (op.variant & 0x40u) return false;  // elementwise-lp variant: v1 scope
  switch (op.opcode) {
    case OP_CONSTRAIN_LOWER:
    case OP_FMA:
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_ADD_N:
    case OP_SLICE:
    case OP_INDEX:
    case OP_GATHER:
    case OP_DIAG_MATRIX:
    case OP_NORMAL_LPDF:
    case OP_CAUCHY_LPDF:
    case OP_EXPONENTIAL_LPDF:
    case OP_NORMAL_ID_GLM_LPDF:
      return true;
    case OP_SET_INDEX:
      return valid_store_contract(g, op, false);
    case OP_SET_INDEX_INPLACE:
      return valid_store_contract(g, op, true);
    case OP_SET_SLICE:
      return valid_store_contract(g, op, false);
    case OP_SET_SLICE_INPLACE:
      return valid_store_contract(g, op, true);
    case OP_CONSTRAIN_LU:
      return op.n_in == 3 && op.out2 >= 0;  // jac lives in out2
    case OP_BERNOULLI_LPMF:
      return op.n_in == 1;  // theta; y rides in idata
    case OP_BERNOULLI_LOGIT_GLM_LPMF:
      // alpha scalar only (kernel contract), y + rows/cols in idata.
      return op.n_in == 3 && op.n_idata >= 2 &&
             g.slots[op.in[1]].len == 1;
    case OP_STUDENT_T_LPDF: {
      const unsigned mask =
          op.variant == 0 ? (1u << op.n_in) - 1u : (op.variant & 0x3fu);
      return ((mask >> 1) & 1u) == 0;  // active nu needs digamma: v1 scope
    }
    case OP_GEMM:
      return op.n_idata == 3 && op.idata[0] <= 8 && op.idata[1] <= 8 &&
             op.idata[2] <= 8;  // hand-rolled small-dims loops
    case OP_MULTI_NORMAL_CHOL_LPDF:
      return op.n_idata == 2 && op.idata[1] == 1;  // single y vector
    case OP_LKJ_CORR_CHOL_LPDF:
      return op.n_idata == 1;
    case OP_CONSTRAIN_CHOL_CORR:
      return op.n_idata == 4 && op.idata[2] == 2 && op.idata[3] == 2;
    case OP_BERNOULLI_LOGIT_LPMF:
      return op.n_in == 1;
    default:
      return false;
  }
}

bool is_inplace_store(uint16_t opcode) {
  return opcode == stanli::OP_SET_INDEX_INPLACE ||
         opcode == stanli::OP_SET_SLICE_INPLACE;
}

// Ops allowed to form a single-op region (F-7: wells' graph is ONE GLM op —
// the >=2-op rule would reject the whole model). Restricted to transcendental
// densities so isolated cheap ops never sprout their own clang invocation.
bool dense_alone(uint16_t opcode) {
  switch (opcode) {
    case stanli::OP_BERNOULLI_LOGIT_GLM_LPMF:
    case stanli::OP_BERNOULLI_LPMF:
    case stanli::OP_BERNOULLI_LOGIT_LPMF:
    case stanli::OP_NORMAL_ID_GLM_LPDF:
      return true;
    default:
      return false;
  }
}

// ---------------------------------------------------------------------------
// Carve plan.
// ---------------------------------------------------------------------------
// F-7 obs-chain (see detect_obs_chain below): the five producer ops fused
// into a bernoulli_logit vector loop.
struct ObsChain {
  int mul = -1, sub = -1, ga = -1, gm0 = -1, gm1 = -1;  // op indices
};

struct RegionPlan {
  int op_begin = 0, op_end = 0;  // [begin, end) into ORIGINAL ops
  std::vector<int> internal;     // defined in, consumed only in
  std::vector<int> live_out;     // defined in, consumed outside or result
  std::vector<int> live_in;      // consumed in, defined outside
  std::vector<int> snap;         // live_in subset needing an fwd snapshot
  // scratch assignment:
  std::map<int, int64_t> val_off;   // internal slot -> scratch offset
  std::map<int, int64_t> iadj_off;  // internal slot -> adjoint offset
  std::map<int, int64_t> snap_off;  // live_in slot -> snapshot offset
  std::map<std::string, int64_t> temp_off;
  std::map<std::string, int64_t> temp_len;
  // Internal slots whose VALUES the backward references (MUL/FMA/GEMM
  // operand slots): the forward keeps internal values as C locals and
  // spills exactly these to scratch for the separate backward fn.
  std::set<int> bwd_val_snap;
  std::map<int, int64_t> ivsnap_off;
  int64_t scratch_len = 0;
  int64_t iadj_base = 0, iadj_len = 0;
  std::string key;
  // F-7 obs-chain fusion (hier_2pl class): BERN_LOGIT(th) where
  // th = MUL(GATHER(a), SUB(GATHER(m0), GATHER(m1))) with every
  // intermediate internal + single-consumer fuses the five ops into the
  // bernoulli vector loop (F-5's hier_2pl_vec structure).
  std::map<int, ObsChain> obs_chains;  // bern_oi -> chain
  std::set<int> fused_away;            // the 5 producer op indices
  // F-34: the chain intermediates' OUT slots (ga/gm0/gm1/sub/mul outs).
  // Their adjoint cells are never materialized — the producers are
  // fused_away and the fused bwd writes only the three SOURCE slots and
  // the head's out — yet the iadj assignment (any internal slot with a
  // consumer) gave each a full la range, so the bwd la array carried
  // 5 x len dead cells zeroed by the la memset every eval (hier_2pl:
  // 96,000 of 96,251 cells = the F-32 31.2% memset attribution).
  // detect_obs_chain guarantees each intermediate exactly one consumer
  // (inside the chain), so nothing else's bwd can need them: skipping
  // them shrinks la/memset to the live set, exact by construction.
  std::set<int> obs_dead_slots;
};

// Detect the pattern for the bernoulli op at bern_oi. Fails closed on any
// deviation (extra consumers, non-internal intermediates, wrong opcodes).
bool detect_obs_chain(const stanli::Graph& g, const RegionPlan& p, int bern_oi,
                      ObsChain& c) {
  using namespace stanli;
  const auto& bern = g.ops[bern_oi];
  if (bern.opcode != OP_BERNOULLI_LOGIT_LPMF || bern.n_in != 1) return false;
  if (bern.n_idata < 8) return false;  // vector path only
  const int th = bern.in[0];
  if (!p.val_off.count(th)) return false;  // theta internal
  // Producer of th must be a MUL inside the region.
  int mul_oi = -1;
  for (int i = p.op_begin; i < p.op_end; ++i)
    if (g.ops[i].opcode == OP_MUL && g.ops[i].out == th) {
      if (mul_oi >= 0) return false;
      mul_oi = i;
    }
  if (mul_oi < 0) return false;
  const auto& mop = g.ops[mul_oi];
  // Single-consumer check for a slot (within the region).
  auto single_consumer = [&](int s, int want) -> bool {
    int cnt = 0, cons = -1;
    for (int i = p.op_begin; i < p.op_end; ++i)
      for (int k = 0; k < g.ops[i].n_in; ++k)
        if (g.ops[i].in[k] == s) {
          ++cnt;
          cons = i;
        }
    return cnt == 1 && cons == want;
  };
  if (!single_consumer(th, bern_oi)) return false;
  // Identify the MUL operands: one GATHER out, one SUB out (either order).
  auto producer = [&](int s, uint16_t code) -> int {
    int w = -1;
    for (int i = p.op_begin; i < p.op_end; ++i)
      if (g.ops[i].opcode == code && g.ops[i].out == s) {
        if (w >= 0) return -2;
        w = i;
      }
    return w;
  };
  int ga = -1, sub_oi = -1, a_slot = -1, d_slot = -1;
  for (int k = 0; k < 2; ++k) {
    const int s = mop.in[k];
    if (!p.val_off.count(s)) return false;
    const int gw = producer(s, OP_GATHER);
    const int sw = producer(s, OP_SUB);
    if (gw >= 0 && sw < 0) {
      if (ga >= 0) return false;
      ga = gw;
      a_slot = s;
    } else if (sw >= 0 && gw < 0) {
      if (sub_oi >= 0) return false;
      sub_oi = sw;
      d_slot = s;
    } else {
      return false;
    }
  }
  if (ga < 0 || sub_oi < 0) return false;
  const auto& sop = g.ops[sub_oi];
  const int gm0 = producer(sop.in[0], OP_GATHER);
  const int gm1 = producer(sop.in[1], OP_GATHER);
  if (gm0 < 0 || gm1 < 0) return false;
  if (!single_consumer(a_slot, mul_oi) || !single_consumer(d_slot, mul_oi))
    return false;
  if (!single_consumer(sop.in[0], sub_oi) || !single_consumer(sop.in[1], sub_oi))
    return false;
  if (!p.val_off.count(sop.in[0]) || !p.val_off.count(sop.in[1]))
    return false;
  // Sources must be distinct from the intermediates.
  const int sA = g.ops[ga].in[0], sM0 = g.ops[gm0].in[0],
            sM1 = g.ops[gm1].in[0];
  for (int s : {sA, sM0, sM1})
    if (s == th || s == a_slot || s == d_slot || s == sop.in[0] ||
        s == sop.in[1])
      return false;
  c.mul = mul_oi;
  c.sub = sub_oi;
  c.ga = ga;
  c.gm0 = gm0;
  c.gm1 = gm1;
  return true;
}

std::vector<RegionPlan> carve(const stanli::Graph& g,
                              const std::set<int>& fill_slots) {
  const int n = (int)g.ops.size();
  std::vector<std::vector<int>> consumers(g.slots.size());
  std::vector<std::vector<int>> writers(g.slots.size());
  for (int i = 0; i < n; ++i) {
    const auto& op = g.ops[i];
    writers[op.out].push_back(i);
    if (op.out2 >= 0) writers[op.out2].push_back(i);
    for (int k = 0; k < op.n_in; ++k) consumers[op.in[k]].push_back(i);
  }
  // Legality guard: params and fills must never be op-written anywhere.
  for (size_t s = 0; s < g.slots.size(); ++s)
    if ((g.slots[s].is_param || fill_slots.count((int)s)) && !writers[s].empty())
      reject("param/fill slot written by an op — carving unsafe");

  // Classify [begin,end) and return whether it is a legal region.
  auto classify = [&](int begin, int end, RegionPlan& p) -> bool {
    std::set<int> defs;
    for (int i = begin; i < end; ++i) {
      const auto& op = g.ops[i];
      // A destructive store re-pokes a slot its own chain keeps defining
      // (arma11: 1 copying SET_INDEX + 199 SET_INDEX_INPLACE on one vector).
      // That is legal inside a region: the poke writes whatever storage the
      // slot has (region-local array when defined inside, the arena buffer
      // when it is a live_in) and the backward's aliased clear works on the
      // same cell either way. Any OTHER double definition stays illegal
      // (the value-local model is single-assignment).
      const bool repoke =
          is_inplace_store(op.opcode) && defs.count(op.out) != 0;
      if ((defs.count(op.out) && !repoke) ||
          (op.out2 >= 0 && defs.count(op.out2)))
        return false;  // redefinition inside the run
      defs.insert(op.out);
      if (op.out2 >= 0) defs.insert(op.out2);
    }
    for (int i = begin; i < end; ++i) {
      const auto& op = g.ops[i];
      for (int k = 0; k < op.n_in; ++k) {
        const int s = op.in[k];
        if (!defs.count(s) &&
            std::find(p.live_in.begin(), p.live_in.end(), s) == p.live_in.end())
          p.live_in.push_back(s);
      }
      for (int s : {op.out, op.out2}) {
        if (s < 0) continue;
        if (is_inplace_store(op.opcode)) continue;  // classified by its
        // defining op (internal local) or stays live_in (arena-resident);
        // never pushed to internal from the poke itself.
        const bool inside = std::all_of(
            consumers[s].begin(), consumers[s].end(),
            [&](int c) { return c >= begin && c < end; });
        if (inside && s != g.result_slot)
          p.internal.push_back(s);
        else
          p.live_out.push_back(s);
      }
    }
    if (p.live_out.empty()) return false;
    for (int s : p.live_in)
      for (int w : writers[s])
        if (w < begin || w >= end) {
          p.snap.push_back(s);
          break;
        }
    // A destructive store must NOT target a snapshotted live_in: later
    // region ops read the snapshot (the island overwrite doctrine), which
    // would hide the poke's own mutation from them. Fail closed — the run
    // shrinks until the poke is excluded.
    for (int i = begin; i < end; ++i)
      if (is_inplace_store(g.ops[i].opcode) &&
          std::find(p.snap.begin(), p.snap.end(), g.ops[i].out) != p.snap.end())
        return false;
    return true;
  };

  // Debug lever: cap region width (FORTK_MAX_REGION_OPS).
  const int max_ops_env = std::getenv("FORTK_MAX_REGION_OPS")
                              ? std::atoi(std::getenv("FORTK_MAX_REGION_OPS"))
                              : 1 << 30;
  std::vector<RegionPlan> out;
  int i = 0;
  while (i < n) {
    if (!op_supported(g, g.ops[i])) {
      ++i;
      continue;
    }
    int j = i;
    while (j < n && op_supported(g, g.ops[j]) && j - i < max_ops_env) ++j;
    // [i, j) is a maximal supported run; shrink from the end until legal.
    while (j - i >= 2) {
      RegionPlan p;
      p.op_begin = i;
      p.op_end = j;
      if (classify(i, j, p)) {
        out.push_back(std::move(p));
        break;
      }
      --j;
    }
    // F-7: a length-1 run still forms a region when the op is a
    // transcendental density on its own (wells: the entire graph is one
    // BERNOULLI_LOGIT_GLM_LPMF). Cheap ops keep needing >= 2 so isolated
    // arithmetic never sprouts its own clang invocation.
    if (j - i == 1 && dense_alone(g.ops[i].opcode)) {
      RegionPlan p;
      p.op_begin = i;
      p.op_end = j;
      if (classify(i, j, p)) out.push_back(std::move(p));
    }
    i = j;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Emitter. Storage classes:
//   internal  -> S[val_off] values, S[iadj_off] adjoints
//   live_out  -> arena[Layout::off] values, adj[Layout::adj_off] adjoints
//   live_in   -> arena (or snapshot S[snap_off]); adjoints in arena cells
// ---------------------------------------------------------------------------
struct Emitter {
  const stanli::Graph& g;
  const Layout& L;
  const RegionPlan& p;
  const std::set<int>& fill_slots;
  std::string body;
  // fwd: internal slot values are C locals (SSA, no stores). bwd: they
  // are read back from the scratch spill span. Adjoint accessors are
  // bwd-only (internal adjoints live in a bwd-local array `la`).
  bool fwd_mode = true;
  // F-4b direct path: when the carved graph is EXACTLY one region covering
  // all ops, the same per-op emitters also produce ONE self-contained fn
  // `fortk_grad_direct(params, nparams, grad_out, logp_out)`. Only the
  // storage accessors change: params read from the `params` argument (they
  // are the arena prefix), fills from per-fill static arrays `D{off}`
  // installed at load, the result from a local `res`, and adjoints from a
  // local `ga[np]` array (params) / the literal 1.0 (the result cell the
  // executor seeds). Everything stays in one function scope so the fwd->bwd
  // scratch round-trip can be forwarded through registers (SROA), which the
  // two-call region ABI structurally forbids.
  bool direct = false;
  // F-7 (T2): set by any emitter that emits calls into the vendored vecmath
  // kernels; the file assembler then includes vecmath.h and the compile line
  // gains the kernel TU. Baked into the region key's version/flags.
  bool uses_vecmath = false;

  bool is_internal(int s) const { return p.val_off.count(s) != 0; }
  bool is_snap(int s) const {
    return std::find(p.snap.begin(), p.snap.end(), s) != p.snap.end();
  }
  int64_t len(int s) const { return g.slots[s].len; }

  // Value element reference.
  std::string vref(int s, const std::string& i) {
    if (is_internal(s)) {
      // Direct mode: one function scope, so the backward reads the
      // forward's value locals directly — no scratch spill round-trip
      // (F-3's single-function style; the spill exists only to carry
      // values across the region ABI's two calls).
      if (fwd_mode || direct) {
        const int64_t o = p.val_off.at(s);
        return len(s) == 1 ? "v" + std::to_string(o)
                           : "v" + std::to_string(o) + "[" + i + "]";
      }
      if (!p.ivsnap_off.count(s))
        reject("bwd references unsnapshotted internal slot");
      const int64_t o = p.ivsnap_off.at(s);
      return len(s) == 1 ? "S[" + std::to_string(o) + "]"
                         : "S[" + std::to_string(o) + "+" + i + "]";
    }
    if (is_snap(s)) {
      const int64_t o = p.snap_off.at(s);
      return len(s) == 1 ? "S[" + std::to_string(o) + "]"
                         : "S[" + std::to_string(o) + "+" + i + "]";
    }
    if (direct) {
      // Params are the arena prefix (bind_), so arena[off] == params[off].
      if (g.slots[s].is_param) {
        const int64_t o = L.off[s];
        return len(s) == 1 ? "params[" + std::to_string(o) + "]"
                           : "params[" + std::to_string(o) + "+" + i + "]";
      }
      if (s == g.result_slot) return "res";
      const int64_t o = L.off[s];
      return len(s) == 1 ? "fortk_D" + std::to_string(o) + "[0]"
                         : "fortk_D" + std::to_string(o) + "[" + i + "]";
    }
    const int64_t o = L.off[s];
    return len(s) == 1 ? "arena[" + std::to_string(o) + "]"
                       : "arena[" + std::to_string(o) + "+" + i + "]";
  }
  std::string sv(int s) { return vref(s, "0"); }

  // Pointer to a slot's storage (element 0).
  std::string vptr(int s) {
    if (is_internal(s)) {
      // Direct mode keeps internal values in locals, not in S.
      if (direct) reject("direct: pointer to region-internal slot");
      return "S + " + std::to_string(p.val_off.at(s));
    }
    if (is_snap(s)) return "S + " + std::to_string(p.snap_off.at(s));
    if (direct) {
      if (g.slots[s].is_param)
        return "params + " + std::to_string(L.off[s]);
      return "fortk_D" + std::to_string(L.off[s]);
    }
    return "arena + " + std::to_string(L.off[s]);
  }
  // Forward-only pointer: internal slots live in the fn-scope local arrays
  // v{off} during the forward (both region and direct modes), so their name
  // decays to a pointer. Used by the vectorized kernels (vexp_arr etc.).
  std::string vptr_fwd(int s) {
    if (is_internal(s)) return "v" + std::to_string(p.val_off.at(s));
    if (direct && !g.slots[s].is_param && s != g.result_slot)
      return "fortk_D" + std::to_string(L.off[s]);
    return vptr(s);
  }

  // Adjoint element (accumulate with +=). Empty string: no cell.
  // Internal adjoints live in the bwd fn's local array la[].
  std::string aref_adj(int s, const std::string& i) {
    if (is_internal(s)) {
      if (!p.iadj_off.count(s)) return "";
      const int64_t o = p.iadj_off.at(s);
      return len(s) == 1 ? "la[" + std::to_string(o) + "]"
                         : "la[" + std::to_string(o) + "+" + i + "]";
    }
    if (direct) {
      if (g.slots[s].is_param) {
        const int64_t a = L.adj_off[s];
        return len(s) == 1 ? "ga[" + std::to_string(a) + "]"
                           : "ga[" + std::to_string(a) + "+" + i + "]";
      }
      if (s == g.result_slot) return "1.0";  // executor seeds exactly 1.0
      return "";                             // fills carry no adjoint cell
    }
    const int64_t a = L.adj_off[s];
    if (a < 0) return "";
    return len(s) == 1 ? "adj[" + std::to_string(a) + "]"
                       : "adj[" + std::to_string(a) + "+" + i + "]";
  }
  std::string out_adj(int s, const std::string& i) { return aref_adj(s, i); }

  std::string temp(const std::string& name) {
    if (fwd_mode || direct)
      return "t" + std::to_string(p.temp_off.at(name)) + "[0]";
    return "S[" + std::to_string(p.temp_off.at(name)) + "]";
  }
  std::string temp(const std::string& name, const std::string& i) {
    if (fwd_mode || direct)
      return "t" + std::to_string(p.temp_off.at(name)) + "[" + i + "]";
    return "S[" + std::to_string(p.temp_off.at(name)) + "+" + i + "]";
  }

  void emit(const std::string& line) { body += "  " + line + "\n"; }

  bool arg_active(const stanli::Op& op, int k) const {
    const unsigned mask =
        op.variant == 0 ? (1u << op.n_in) - 1u : (op.variant & 0x3fu);
    return (mask >> k) & 1u;
  }
  bool arg_needs_partial(const stanli::Op& op, int k) const {
    if (!arg_active(op, k)) return false;
    const int s = op.in[k];
    return is_internal(s) ? p.iadj_off.count(s) != 0 : L.has_adj(s);
  }
  bool arg_has_cell(const stanli::Op& op, int k) const {
    const int s = op.in[k];
    return is_internal(s) ? p.iadj_off.count(s) != 0 : L.has_adj(s);
  }

  // F-25: la zero-init elimination. The bwd's local-adjoint array is
  // memset to zero today; a backward write onto those zeros is
  // arithmetically a plain store, so the FIRST write of a slot's cells
  // (full-range elementwise loop, single statement, or a block-of-4 final
  // combine — each cell written exactly once) can take "=" and the array
  // memset is dropped when every internal-adjoint slot got such a first
  // write. Sites that write a cell more than once before it is read
  // (loop-accumulated scalar cells in the pre-block-4 form) or that write
  // sub-ranges/scattered cells (slice, gather, set_*, uninstrumented
  // emitters) call la_zero_needed() instead, which keeps the memset.
  // Exact by construction in BOTH memset outcomes (with the memset the
  // first "=" still stores onto zeros).
  std::set<int64_t> la_zero;  // iadj bases whose cells still need zeroing
  std::set<int64_t> la_lock;  // bases never convertible (pre-marked)
  void la_seed_all() {
    la_zero.clear();
    la_lock.clear();
    for (const auto& kv : p.iadj_off) la_zero.insert(kv.second);
  }
  std::string la_assign(int slot) {  // "=" on the slot's first write
    if (fwd_mode) return "+=";
    if (!is_internal(slot)) return "+=";
    const auto it = p.iadj_off.find(slot);
    if (it == p.iadj_off.end()) return "+=";
    if (la_lock.count(it->second)) return "+=";
    if (la_zero.erase(it->second) > 0) return "=";
    return "+=";
  }
  // Per-element write into a possibly-vector slot (e.g. a GLM beta column):
  // only a len-1 slot's single cell can take "="; a vector slot written
  // element-at-a-time across separate statements keeps zeroed cells.
  std::string la_assign_elem(int slot, int64_t elem) {
    if (fwd_mode) return "+=";
    if (!is_internal(slot)) return "+=";
    const auto it = p.iadj_off.find(slot);
    if (it == p.iadj_off.end()) return "+=";
    if (len(slot) == 1 && elem == 0) return la_assign(slot);
    la_zero.insert(it->second);
    la_lock.insert(it->second);
    return "+=";
  }
  void la_zero_needed(int slot) {  // conservative: keep the memset
    if (fwd_mode) return;
    if (!is_internal(slot)) return;
    const auto it = p.iadj_off.find(slot);
    if (it != p.iadj_off.end()) {
      la_zero.insert(it->second);
      la_lock.insert(it->second);
    }
  }
  bool la_must_zero() const { return !la_zero.empty(); }
};

// ---------------------------------------------------------------------------
// Per-op emitters.
// ---------------------------------------------------------------------------

// OP_CONSTRAIN_LOWER (constrain.cpp clower_fwd/clower_bwd). F-7: the exp
// loop rides the vendored vexp kernel when the vector is wide enough for
// vectorization to pay (n >= 16); small blocks stay on scalar libm.
void emit_constrain_lower(Emitter& em, const stanli::Op& op, int oi) {
  const int x = op.in[0], lb = op.in[1];
  const int64_t n = em.len(x);
  const bool lb_varies = em.len(lb) > 1;
  const std::string en = "e" + std::to_string(oi);
  auto e = [&](const std::string& i) { return em.temp(en, i); };
  em.emit("{ /* op " + std::to_string(oi) + " CONSTRAIN_LOWER */");
  if (n >= 16) {
    em.uses_vecmath = true;
    em.emit("  vexp_arr(" + em.vptr_fwd(x) + ", " +
            ("t" + std::to_string(em.p.temp_off.at(en))) + ", " +
            std::to_string(n) + ");");
  } else {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) {");
    em.emit("    " + e("i") + " = exp(" + em.vref(x, "i") + ");");
    em.emit("  }");
  }
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) {");
  em.emit("    " + em.vref(op.out, "i") + " = " + e("i") + " + " +
          em.vref(lb, lb_varies ? "i" : "0") + ";");
  em.emit("  }");
  em.emit("  { double s = 0.0;");
  em.emit("    for (int i = 0; i < " + std::to_string(n) +
          "; i++) s += " + em.vref(x, "i") + ";");
  em.emit("    " + em.vref(op.out2, "0") + " = s; }");
  em.emit("}");
}

void emit_constrain_lower_bwd(Emitter& em, const stanli::Op& op, int oi) {
  const int x = op.in[0], lb = op.in[1];
  const int64_t n = em.len(x);
  const bool lb_varies = em.len(lb) > 1;
  const std::string en = "e" + std::to_string(oi);
  auto e = [&](const std::string& i) { return em.temp(en, i); };
  const std::string ax = em.aref_adj(x, "i");
  const std::string alb = em.aref_adj(lb, lb_varies ? "i" : "0");
  em.emit("{ /* CONSTRAIN_LOWER bwd */");
  const std::string j2 = em.aref_adj(op.out2, "0");
  em.emit("  const double j = " + (j2.empty() ? "0.0" : j2 + " + 0.0") + ";");
  if (!ax.empty()) {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    em.emit("    " + ax + " " + em.la_assign(x) + " " + em.out_adj(op.out, "i") +
            " * " + e("i") + " + j;");
  }
  if (!alb.empty()) {
    if (lb_varies) {
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      em.emit("    " + alb + " " + em.la_assign(lb) + " " +
              em.out_adj(op.out, "i") + ";");
    } else {
      em.emit("  { double s = 0.0;");
      em.emit("    for (int i = 0; i < " + std::to_string(n) +
              "; i++) s += " + em.out_adj(op.out, "i") + ";");
      em.emit("    " + alb + " " + em.la_assign(lb) + " s; }");
    }
  }
  em.emit("}");
}

// OP_FMA (eltwise_expr.cpp fma_fwd/fma_bwd).
void emit_fma(Emitter& em, const stanli::Op& op) {
  const int64_t n = em.len(op.out);
  em.emit("{ /* FMA */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.vref(op.out, "i") + " = fma(" +
          em.vref(op.in[0], "i") + ", " + em.vref(op.in[1], "i") + ", " +
          em.vref(op.in[2], "i") + ");");
  em.emit("}");
}

void emit_fma_bwd(Emitter& em, const stanli::Op& op) {
  const int64_t n = em.len(op.out);
  em.emit("{ /* FMA bwd */");
  for (int k = 0; k < 3; ++k) {
    if (!em.arg_has_cell(op, k)) continue;
    const int s = op.in[k];
    const std::string idx = em.len(s) == 1 ? "0" : "i";
    if (em.len(s) > 1) {
      // Elementwise full-range write (each cell exactly once): the first
      // write stores (F-25 la conversion); auto-vectorizes as before.
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      const std::string d = n == 1 ? em.out_adj(op.out, "0")
                                   : em.out_adj(op.out, "i");
      if (k < 2)
        em.emit("    " + em.aref_adj(s, "i") + " " + em.la_assign(s) + " " +
                d + " * " + em.vref(op.in[1 - k], "i") + ";");
      else
        em.emit("    " + em.aref_adj(s, "i") + " " + em.la_assign(s) + " " +
                d + ";");
      continue;
    }
    if (n >= 32) {
      // F-25: block-of-4 scalar-cell reduction — the GLM-bwd dot shape
      // (per-element products identical; the 4 lane sums combine
      // ((s0+s1)+s2)+s3; scalar tail keeps the old order). The final
      // combine writes the cell once, so the first write can store.
      em.emit("  { double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int i = 0;");
      em.emit("    for (; i + 3 < " + std::to_string(n) + "; i += 4) {");
      for (int j = 0; j < 4; ++j) {
        const std::string dj =
            n == 1 ? em.out_adj(op.out, "0") : em.out_adj(op.out, "i+" + std::to_string(j));
        if (k < 2)
          em.emit("      s" + std::to_string(j) + " += " + dj + " * " +
                  em.vref(op.in[1 - k], "i+" + std::to_string(j)) + ";");
        else
          em.emit("      s" + std::to_string(j) + " += " + dj + ";");
      }
      em.emit("    }");
      em.emit("    " + em.aref_adj(s, "0") + " " + em.la_assign(s) +
              " ((s0 + s1) + s2) + s3;");
      {
        const std::string dj = n == 1 ? em.out_adj(op.out, "0")
                                      : em.out_adj(op.out, "i");
        if (k < 2)
          em.emit("    for (; i < " + std::to_string(n) + "; i++) " +
                  em.aref_adj(s, "0") + " += " + dj + " * " +
                  em.vref(op.in[1 - k], "i") + ";");
        else
          em.emit("    for (; i < " + std::to_string(n) + "; i++) " +
                  em.aref_adj(s, "0") + " += " + dj + ";");
      }
      em.emit("  }");
    } else {
      // Old form: the loop writes the scalar cell n times — the cell
      // must start at zero (or hold a prior first write).
      em.la_zero_needed(s);
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      const std::string d = n == 1 ? em.out_adj(op.out, "0")
                                   : em.out_adj(op.out, "i");
      if (k < 2)
        em.emit("    " + em.aref_adj(s, idx) + " += " + d + " * " +
                em.vref(op.in[1 - k], "i") + ";");
      else
        em.emit("    " + em.aref_adj(s, idx) + " += " + d + ";");
    }
  }
  em.emit("}");
}

// OP_ADD / OP_SUB / OP_MUL (eltwise_expr.cpp; scalar-arg backwards
// accumulate INTO the cell one element at a time, exactly like the kernels).
void emit_binop(Emitter& em, const stanli::Op& op, int oi, int kind) {
  const int64_t n = em.len(op.out);
  const char* nm = kind == 0 ? "ADD" : kind == 1 ? "SUB" : "MUL";
  const std::string expr =
      kind == 2 ? em.vref(op.in[0], "i") + " * " + em.vref(op.in[1], "i")
                : em.vref(op.in[0], "i") + (kind == 0 ? " + " : " - ") +
                      em.vref(op.in[1], "i");
  em.emit("{ /* op " + std::to_string(oi) + " " + nm + " */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.vref(op.out, "i") + " = " + expr + ";");
  em.emit("}");
}

void emit_binop_bwd(Emitter& em, const stanli::Op& op, int kind) {
  const int64_t n = em.len(op.out);
  const std::string d = n == 1 ? em.out_adj(op.out, "0")
                               : em.out_adj(op.out, "i");
  const char* nm = kind == 0 ? "ADD" : kind == 1 ? "SUB" : "MUL";
  em.emit("{ /* " + std::string(nm) + " bwd */");
  for (int k = 0; k < 2; ++k) {
    if (!em.arg_has_cell(op, k)) continue;
    const int o = op.in[k];
    const bool scalar_arg = em.len(o) == 1 && n > 1;
    const std::string sign = (kind == 1 && k == 1) ? "-" : "";
    std::string term;
    if (kind == 2)
      term = d + " * " + em.vref(op.in[1 - k], "i");
    else
      term = d;
    if (scalar_arg) {
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      em.emit("    " + em.aref_adj(o, "0") + " += " + sign + "(" + term +
              ");");
    } else {
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      em.emit("    " + em.aref_adj(o, "i") + " += " + sign + "(" + term +
              ");");
    }
  }
  em.emit("}");
}

// OP_ADD_N (elementwise.cpp add_n_fwd/add_n_bwd): scalar sum, input order.
void emit_add_n(Emitter& em, const stanli::Op& op, int oi) {
  em.emit("{ /* op " + std::to_string(oi) + " ADD_N */");
  em.emit("  double acc = 0.0;");
  for (int k = 0; k < op.n_in; ++k)
    em.emit("  acc += " + em.sv(op.in[k]) + ";");
  em.emit("  " + em.vref(op.out, "0") + " = acc;");
  em.emit("}");
}

void emit_add_n_bwd(Emitter& em, const stanli::Op& op) {
  em.emit("{ /* ADD_N bwd */");
  const std::string dcell = em.aref_adj(op.out, "0");
  if (dcell.empty()) {
    em.emit("}");
    return;
  }
  em.emit("  const double d = " + dcell + " + 0.0;");
  for (int k = 0; k < op.n_in; ++k) {
    const std::string a = em.aref_adj(op.in[k], "0");
    if (!a.empty()) em.emit("  " + a + " " + em.la_assign(op.in[k]) + " d;");
  }
  em.emit("}");
}

// OP_SLICE / OP_INDEX / OP_GATHER (elementwise.cpp).
void emit_slice(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t n = em.len(op.out);
  const std::string st = std::to_string(op.idata[0]);
  em.emit("{ /* op " + std::to_string(oi) + " SLICE */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.vref(op.out, "i") + " = " + em.vref(op.in[0], st + " + i") +
          ";");
  em.emit("}");
}
void emit_slice_bwd(Emitter& em, const stanli::Op& op) {
  const int64_t n = em.len(op.out);
  const std::string st = std::to_string(op.idata[0]);
  const std::string a = em.aref_adj(op.in[0], st + " + i");
  if (a.empty()) return;
  em.emit("{ /* SLICE bwd */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + a + " += " + em.out_adj(op.out, "i") + ";");
  em.emit("}");
}
void emit_index(Emitter& em, const stanli::Op& op, int oi) {
  em.emit("{ /* op " + std::to_string(oi) + " INDEX */");
  em.emit("  " + em.vref(op.out, "0") + " = " +
          em.vref(op.in[0], std::to_string(op.idata[0])) + ";");
  em.emit("}");
}
void emit_index_bwd(Emitter& em, const stanli::Op& op) {
  const std::string a = em.aref_adj(op.in[0], std::to_string(op.idata[0]));
  if (a.empty()) return;
  em.emit("{ /* INDEX bwd */");
  em.emit("  " + a + " " + em.la_assign(op.in[0]) + " " +
          em.out_adj(op.out, "0") + ";");
  em.emit("}");
}
void emit_gather(Emitter& em, const stanli::Op& op, int oi,
                 const std::string& id) {
  const int64_t n = em.len(op.out);
  em.emit("{ /* op " + std::to_string(oi) + " GATHER */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.vref(op.out, "i") + " = " + em.vref(op.in[0], id + "[i]") +
          ";");
  em.emit("}");
}
void emit_gather_bwd(Emitter& em, const stanli::Op& op, const std::string& id) {
  const int64_t n = em.len(op.out);
  if (em.aref_adj(op.in[0], "0").empty()) return;
  em.emit("{ /* GATHER bwd */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.aref_adj(op.in[0], id + "[i]") + " += " +
          em.out_adj(op.out, "i") + ";");
  em.emit("}");
}

// OP_DIAG_MATRIX (matrix_fns.cpp diag_fwd/diag_bwd).
void emit_diag_matrix(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t n = em.len(op.in[0]);
  em.emit("{ /* op " + std::to_string(oi) + " DIAG_MATRIX */");
  em.emit("  for (int i = 0; i < " + std::to_string(n * n) + "; i++) " +
          em.vref(op.out, "i") + " = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) " +
          em.vref(op.out, std::to_string(n) + "*i+i") + " = " +
          em.vref(op.in[0], "i") + ";");
  em.emit("}");
}
void emit_diag_matrix_bwd(Emitter& em, const stanli::Op& op) {
  const int64_t n = em.len(op.in[0]);
  if (em.aref_adj(op.in[0], "i").empty()) return;
  em.emit("{ /* DIAG_MATRIX bwd */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.aref_adj(op.in[0], "i") + " += " +
          em.out_adj(op.out, std::to_string(n) + "*i+i") + ";");
  em.emit("}");
}

// OP_GEMM (matrix_fns.cpp gemm_fwd/gemm_bwd): out = A * B, col-major,
// idata = {ra, ca, cb}. A(i,k)=a[k*ra+i], B(k,j)=b[j*ca+k], O(i,j)=o[j*ra+i].
void emit_gemm(Emitter& em, const stanli::Op& op, int oi) {
  const int ra = op.idata[0], ca = op.idata[1], cb = op.idata[2];
  const std::string rs = std::to_string(ra), cs = std::to_string(ca),
                    bs = std::to_string(cb);
  em.emit("{ /* op " + std::to_string(oi) + " GEMM */");
  em.emit("  for (int i = 0; i < " + rs + "; i++)");
  em.emit("    for (int j = 0; j < " + bs + "; j++) {");
  em.emit("      double s = 0.0;");
  em.emit("      for (int k = 0; k < " + cs + "; k++)");
  em.emit("        s += " + em.vref(op.in[0], rs + "*k+i") + " * " +
          em.vref(op.in[1], cs + "*j+k") + ";");
  em.emit("      " + em.vref(op.out, rs + "*j+i") + " = s;");
  em.emit("    }");
  em.emit("}");
}
void emit_gemm_bwd(Emitter& em, const stanli::Op& op) {
  const int ra = op.idata[0], ca = op.idata[1], cb = op.idata[2];
  const std::string rs = std::to_string(ra), cs = std::to_string(ca),
                    bs = std::to_string(cb);
  const bool a0 = em.arg_has_cell(op, 0), a1 = em.arg_has_cell(op, 1);
  em.emit("{ /* GEMM bwd */");
  if (a0) {
    em.emit("  for (int k = 0; k < " + cs + "; k++)");
    em.emit("    for (int i = 0; i < " + rs + "; i++) {");
    em.emit("      double s = 0.0;");
    em.emit("      for (int j = 0; j < " + bs + "; j++)");
    em.emit("        s += " + em.out_adj(op.out, rs + "*j+i") + " * " +
            em.vref(op.in[1], cs + "*j+k") + ";");
    em.emit("      " + em.aref_adj(op.in[0], rs + "*k+i") + " += s;");
    em.emit("    }");
  }
  if (a1) {
    em.emit("  for (int k = 0; k < " + cs + "; k++)");
    em.emit("    for (int j = 0; j < " + bs + "; j++) {");
    em.emit("      double s = 0.0;");
    em.emit("      for (int i = 0; i < " + rs + "; i++)");
    em.emit("        s += " + em.vref(op.in[0], rs + "*k+i") + " * " +
            em.out_adj(op.out, rs + "*j+i") + ";");
    em.emit("      " + em.aref_adj(op.in[1], cs + "*j+k") + " += s;");
    em.emit("    }");
  }
  em.emit("}");
}

// ----------------------------- recorder densities --------------------------
struct DenArgs {
  bool propto;
  unsigned mask;
  int64_t N;
};
DenArgs den_setup(const stanli::Op& op) {
  DenArgs d;
  d.propto = (op.variant & 0x80u) != 0;
  d.mask = op.variant == 0 ? ((1u << op.n_in) - 1u) : (op.variant & 0x3fu);
  d.N = 1;
  return d;
}

void emit_log_scale_term(Emitter& em, const stanli::Op& op, int kSig,
                         DenArgs& d, const std::string& lp) {
  const bool include = !d.propto || ((d.mask >> kSig) & 1u);
  if (!include) return;
  const int s = op.in[kSig];
  const int64_t sl = em.len(s);
  em.emit("  { double s = 0.0;");
  em.emit("    for (int i = 0; i < " + std::to_string(sl) +
          "; i++) s += log(" + em.vref(s, "i") + ");");
  em.emit("    " + lp + " -= (s * (double)" + std::to_string(d.N) + ") / " +
          std::to_string((double)sl) + "; }");
}

void emit_density_bwd(Emitter& em, const stanli::Op& op, int oi, int nargs) {
  em.emit("{ /* op " + std::to_string(oi) + " density bwd */");
  const std::string dcell = em.aref_adj(op.out, "0");
  if (dcell.empty()) {
    em.emit("}");
    return;
  }
  em.emit("  const double d = " + dcell + " + 0.0;");
  for (int k = 0; k < nargs; ++k) {
    if (!em.arg_needs_partial(op, k)) continue;
    const int s = op.in[k];
    const std::string pt = "p" + std::to_string(oi) + "_" + std::to_string(k);
    if (em.len(s) == 1)
      em.emit("  " + em.aref_adj(s, "0") + " " + em.la_assign(s) + " d * " +
              em.temp(pt) + ";");
    else
      em.emit("  for (int i = 0; i < " + std::to_string(em.len(s)) +
              "; i++) " + em.aref_adj(s, "i") + " " + em.la_assign(s) +
              " d * " + em.temp(pt, "i") + ";");
  }
  em.emit("}");
}

// Scalar (len-1) density partials accumulate lane-wise; zero them at the
// start of the op's forward (scratch persists across evaluations).
void zero_scalar_partials(Emitter& em, const stanli::Op& op, int oi,
                          int nargs) {
  for (int k = 0; k < nargs; ++k) {
    if (!em.arg_needs_partial(op, k)) continue;
    if (em.len(op.in[k]) != 1) continue;
    em.emit("  " + em.temp("p" + std::to_string(oi) + "_" + std::to_string(k)) +
            " = 0.0;");
  }
}

void emit_normal_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  d.N = std::max({em.len(op.in[0]), em.len(op.in[1]), em.len(op.in[2])});
  const bool a0 = em.arg_needs_partial(op, 0), a1 = em.arg_needs_partial(op, 1),
             a2 = em.arg_needs_partial(op, 2);
  const std::string p0 = "p" + std::to_string(oi) + "_0";
  const std::string p1 = "p" + std::to_string(oi) + "_1";
  const std::string p2 = "p" + std::to_string(oi) + "_2";
  // F-25: wide scalar-sigma loops ride the F-7 multi-pass shape (the
  // bernoulli/G emitter pattern): pass A = elementwise y_scaled (+ vector
  // partials; auto-vectorizes), pass B = pure block-of-4 reductions over
  // the pass-A vector (few live values -> 4-wide SLP, the GLM-bwd shape).
  // Per-element arithmetic identical; only reduction structure
  // reassociates (lane sums combine ((s0+s1)+s2)+s3) - 1e-9 gate
  // arbitrates. The y_scaled vector is a block-local array: fwd-only, so
  // no S spill and no scratch growth. Non-scalar sigma / short loops keep
  // the original single-loop form.
  const bool lane4 = d.N >= 32 && em.len(op.in[2]) == 1;
  em.emit("{ /* op " + std::to_string(oi) + " NORMAL_LPDF */");
  zero_scalar_partials(em, op, oi, 3);
  em.emit("  double acc = 0.0;");
  if (lane4) {
    const std::string w = "w" + std::to_string(oi);
    const std::string ns = std::to_string(d.N);
    em.emit("  double " + w + "[" + ns + "];");
    em.emit("  const double isigc = 1.0 / " + em.vref(op.in[2], "0") + ";");
    em.emit("  for (int i = 0; i < " + ns + "; i++) {");
    em.emit("    const double ys = (" + em.vref(op.in[0], "i") + " - " +
            em.vref(op.in[1], "i") + ") * isigc;");
    em.emit("    " + w + "[i] = ys;");
    if (a0 && em.len(op.in[0]) > 1)
      em.emit("    " + em.temp(p0, "i") + " = -isigc * ys;");
    if (a1 && em.len(op.in[1]) > 1)
      em.emit("    " + em.temp(p1, "i") + " = isigc * ys;");
    em.emit("  }");
    em.emit("  double a0l = 0.0, a1l = 0.0, a2l = 0.0, a3l = 0.0; int i = 0;");
    if (a2)
      em.emit("  double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;");
    if (a0 && em.len(op.in[0]) == 1)
      em.emit("  double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;");
    if (a1 && em.len(op.in[1]) == 1)
      em.emit("  double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;");
    em.emit("  for (; i + 3 < " + ns + "; i += 4) {");
    for (int j = 0; j < 4; ++j) {
      const std::string k = std::to_string(j);
      const std::string wj = w + "[i+" + k + "]";
      em.emit("    a" + k + "l += " + wj + " * " + wj + ";");
      if (a2) em.emit("    g" + k + " += isigc * (" + wj + " * " + wj +
                      ") - isigc;");
      if (a0 && em.len(op.in[0]) == 1)
        em.emit("    q" + k + " -= isigc * " + wj + ";");
      if (a1 && em.len(op.in[1]) == 1)
        em.emit("    r" + k + " += isigc * " + wj + ";");
    }
    em.emit("  }");
    em.emit("  acc = ((a0l + a1l) + a2l) + a3l;");
    if (a2) em.emit("  " + em.temp(p2) + " += ((g0 + g1) + g2) + g3;");
    if (a0 && em.len(op.in[0]) == 1)
      em.emit("  " + em.temp(p0) + " -= ((q0 + q1) + q2) + q3;");
    if (a1 && em.len(op.in[1]) == 1)
      em.emit("  " + em.temp(p1) + " += ((r0 + r1) + r2) + r3;");
    em.emit("  for (; i < " + ns + "; i++) {");
    em.emit("    acc += " + w + "[i] * " + w + "[i];");
    if (a2) em.emit("    " + em.temp(p2) + " += isigc * (" + w + "[i] * " +
                    w + "[i]) - isigc;");
    if (a0 && em.len(op.in[0]) == 1)
      em.emit("    " + em.temp(p0) + " -= isigc * " + w + "[i];");
    if (a1 && em.len(op.in[1]) == 1)
      em.emit("    " + em.temp(p1) + " += isigc * " + w + "[i];");
    em.emit("  }");
  } else {
    em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
    em.emit("    const double isig = 1.0 / " + em.vref(op.in[2], "i") + ";");
    em.emit("    const double ys = (" + em.vref(op.in[0], "i") + " - " +
            em.vref(op.in[1], "i") + ") * isig;");
    em.emit("    acc += ys * ys;");
    em.emit("    const double sd = isig * ys;");
    if (a0) {
      if (em.len(op.in[0]) == 1) em.emit("    " + em.temp(p0) + " -= sd;");
      else em.emit("    " + em.temp(p0, "i") + " = -sd;");
    }
    if (a1) {
      if (em.len(op.in[1]) == 1) em.emit("    " + em.temp(p1) + " += sd;");
      else em.emit("    " + em.temp(p1, "i") + " = sd;");
    }
    if (a2) {
      if (em.len(op.in[2]) == 1)
        em.emit("    " + em.temp(p2) + " += isig * (ys * ys) - isig;");
      else
        em.emit("    " + em.temp(p2, "i") + " = isig * (ys * ys) - isig;");
    }
    em.emit("  }");
  }
  em.emit("  double lp = -0.5 * acc;");
  if (!d.propto)
    em.emit("  lp += NEG_LOG_SQRT_TWO_PI * (double)" + std::to_string(d.N) +
            ";");
  emit_log_scale_term(em, op, 2, d, "lp");
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  em.emit("}");
}

void emit_cauchy_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  d.N = std::max({em.len(op.in[0]), em.len(op.in[1]), em.len(op.in[2])});
  const bool a0 = em.arg_needs_partial(op, 0), a1 = em.arg_needs_partial(op, 1),
             a2 = em.arg_needs_partial(op, 2);
  const std::string p0 = "p" + std::to_string(oi) + "_0";
  const std::string p1 = "p" + std::to_string(oi) + "_1";
  const std::string p2 = "p" + std::to_string(oi) + "_2";
  em.emit("{ /* op " + std::to_string(oi) + " CAUCHY_LPDF */");
  zero_scalar_partials(em, op, oi, 3);
  em.emit("  double acc = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
  em.emit("    const double ymm = " + em.vref(op.in[0], "i") + " - " +
          em.vref(op.in[1], "i") + ";");
  em.emit("    const double isig = 1.0 / " + em.vref(op.in[2], "i") + ";");
  em.emit("    const double t = ymm * isig;");
  em.emit("    acc += log1p(t * t);");
  if (a0 || a1) {
    em.emit("    const double s2 = " + em.vref(op.in[2], "i") + " * " +
            em.vref(op.in[2], "i") + ";");
    em.emit("    const double u2 = ymm * ymm;");
    em.emit("    const double md = (2.0 * ymm) / (s2 + u2);");
    if (a0) {
      if (em.len(op.in[0]) == 1) em.emit("    " + em.temp(p0) + " -= md;");
      else em.emit("    " + em.temp(p0, "i") + " = -md;");
    }
    if (a1) {
      if (em.len(op.in[1]) == 1) em.emit("    " + em.temp(p1) + " += md;");
      else em.emit("    " + em.temp(p1, "i") + " = md;");
    }
  }
  if (a2) {
    em.emit("    const double s2b = " + em.vref(op.in[2], "i") + " * " +
            em.vref(op.in[2], "i") + ";");
    em.emit("    const double u2b = ymm * ymm;");
    if (em.len(op.in[2]) == 1)
      em.emit("    " + em.temp(p2) + " += ((u2b - s2b) * isig) / (s2b + u2b);");
    else
      em.emit("    " + em.temp(p2, "i") + " = ((u2b - s2b) * isig) / (s2b + u2b);");
  }
  em.emit("  }");
  em.emit("  double lp = -acc;");
  if (!d.propto)
    em.emit("  lp -= (double)" + std::to_string(d.N) + " * LOG_PI;");
  emit_log_scale_term(em, op, 2, d, "lp");
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  em.emit("}");
}

void emit_student_t_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  d.N = std::max({em.len(op.in[0]), em.len(op.in[1]), em.len(op.in[2]),
                  em.len(op.in[3])});
  const bool a0 = em.arg_needs_partial(op, 0), a2 = em.arg_needs_partial(op, 2),
             a3 = em.arg_needs_partial(op, 3);
  const int y = op.in[0], nu = op.in[1], mu = op.in[2], sg = op.in[3];
  const std::string p0 = "p" + std::to_string(oi) + "_0";
  const std::string p2 = "p" + std::to_string(oi) + "_2";
  const std::string p3 = "p" + std::to_string(oi) + "_3";
  em.emit("{ /* op " + std::to_string(oi) + " STUDENT_T_LPDF */");
  zero_scalar_partials(em, op, oi, 4);
  em.emit("  double acc = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
  em.emit("    const double hn = 0.5 * " + em.vref(nu, "i") + ";");
  em.emit("    const double z = (" + em.vref(y, "i") + " - " +
          em.vref(mu, "i") + ") / " + em.vref(sg, "i") + ";");
  em.emit("    const double sq = z * z;");
  em.emit("    const double sqn = sq / " + em.vref(nu, "i") + ";");
  em.emit("    const double l1 = log1p(sqn);");
  em.emit("    acc += (hn + 0.5) * l1;");
  if (a0 || a2) {
    em.emit("    const double s2 = " + em.vref(sg, "i") + " * " +
            em.vref(sg, "i") + ";");
    em.emit("    const double dv = ((" + em.vref(nu, "i") + " + 1.0) * (" +
            em.vref(y, "i") + " - " + em.vref(mu, "i") + ")) / (((1.0 + sqn) * s2) * " +
            em.vref(nu, "i") + ");");
    if (a0) {
      if (em.len(y) == 1) em.emit("    " + em.temp(p0) + " -= dv;");
      else em.emit("    " + em.temp(p0, "i") + " = -dv;");
    }
    if (a2) {
      if (em.len(mu) == 1) em.emit("    " + em.temp(p2) + " += dv;");
      else em.emit("    " + em.temp(p2, "i") + " = dv;");
    }
  }
  if (a3) {
    em.emit("    const double rep = ((" + em.vref(nu, "i") + " + 1.0) * sqn) / (1.0 + sqn) - 1.0;");
    if (em.len(sg) == 1)
      em.emit("    " + em.temp(p3) + " += rep / " + em.vref(sg, "i") + ";");
    else
      em.emit("    " + em.temp(p3, "i") + " = rep / " + em.vref(sg, "i") + ";");
  }
  em.emit("  }");
  em.emit("  double lp = -acc;");
  if (!d.propto)
    em.emit("  lp -= LOG_SQRT_PI * (double)" + std::to_string(d.N) + ";");
  if (!d.propto || ((d.mask >> 1) & 1u)) {
    const int64_t nl = em.len(nu);
    em.emit("  { double s1 = 0.0, s2 = 0.0, s3 = 0.0;");
    em.emit("    for (int i = 0; i < " + std::to_string(nl) + "; i++) {");
    em.emit("      const double hn = 0.5 * " + em.vref(nu, "i") + ";");
    em.emit("      s1 += lgamma(hn + 0.5);");
    em.emit("      s2 += lgamma(hn);");
    em.emit("      s3 += log(" + em.vref(nu, "i") + ");");
    em.emit("    }");
    em.emit("    lp += ((s1 - s2) - 0.5 * s3) * (double)" +
            std::to_string(d.N) + " / " + std::to_string((double)nl) + "; }");
  }
  emit_log_scale_term(em, op, 3, d, "lp");
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  em.emit("}");
}

// exponential_lpdf (prim/prob/exponential_lpdf.hpp).
void emit_exponential_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  d.N = std::max(em.len(op.in[0]), em.len(op.in[1]));
  const bool a0 = em.arg_needs_partial(op, 0), a1 = em.arg_needs_partial(op, 1);
  const std::string p0 = "p" + std::to_string(oi) + "_0";
  const std::string p1 = "p" + std::to_string(oi) + "_1";
  em.emit("{ /* op " + std::to_string(oi) + " EXPONENTIAL_LPDF */");
  zero_scalar_partials(em, op, oi, 2);
  em.emit("  double acc = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
  em.emit("    acc += " + em.vref(op.in[1], "i") + " * " +
          em.vref(op.in[0], "i") + ";");
  if (a0) {
    if (em.len(op.in[0]) == 1)
      em.emit("    " + em.temp(p0) + " += -" + em.vref(op.in[1], "i") + ";");
    else
      em.emit("    " + em.temp(p0, "i") + " = -" + em.vref(op.in[1], "i") + ";");
  }
  if (a1) {
    if (em.len(op.in[1]) == 1)
      em.emit("    " + em.temp(p1) + " += 1.0 / " + em.vref(op.in[1], "i") +
              " - " + em.vref(op.in[0], "i") + ";");
    else
      em.emit("    " + em.temp(p1, "i") + " = 1.0 / " + em.vref(op.in[1], "i") +
              " - " + em.vref(op.in[0], "i") + ";");
  }
  em.emit("  }");
  em.emit("  double lp = -acc;");
  if (!d.propto || ((d.mask >> 1) & 1u)) {
    const int s = op.in[1];
    const int64_t sl = em.len(s);
    em.emit("  { double s = 0.0;");
    em.emit("    for (int i = 0; i < " + std::to_string(sl) +
            "; i++) s += log(" + em.vref(s, "i") + ");");
    em.emit("    lp += (s * (double)" + std::to_string(d.N) + ") / " +
            std::to_string((double)sl) + "; }");
  }
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  em.emit("}");
}

// normal_id_glm (matrix_fns.cpp nid_glm kernel; kernel binds alpha/beta/
// sigma var UNCONDITIONALLY => -N*log(sigma) present even under propto).
void emit_normal_id_glm(Emitter& em, const stanli::Op& op, int oi) {
  if (op.n_idata != 2) reject("normal_id_glm idata != 2");
  if (em.is_internal(op.in[1]))
    reject("normal_id_glm with region-internal X (v1 scope)");
  const int64_t N = op.idata[0], D = op.idata[1];
  const int y = op.in[0], x = op.in[1], al = op.in[2], be = op.in[3],
            sg = op.in[4];
  const bool propto = (op.variant & 0x80u) != 0;
  const std::string yn = "y" + std::to_string(oi);
  auto ys = [&](const std::string& idx) { return em.temp(yn, idx); };
  const std::string qs = "q" + std::to_string(oi);
  em.emit("{ /* op " + std::to_string(oi) + " NORMAL_ID_GLM_LPDF N=" +
          std::to_string(N) + " D=" + std::to_string(D) + " */");
  em.emit("  const double isig = 1.0 / " + em.sv(sg) + ";");
  em.emit("  { double m[" + std::to_string(N) + "];");
  em.emit("    for (int n = 0; n < " + std::to_string(N) +
          "; n++) m[n] = 0.0;");
  em.emit("    for (int c = 0; c < " + std::to_string(D) + "; c++) {");
  em.emit("      const double b = " + em.vref(be, "c") + ";");
  em.emit("      const double* col = " + em.vptr(x) + " + ((size_t)c * " +
          std::to_string(N) + ");");
  em.emit("      for (int n = 0; n < " + std::to_string(N) +
          "; n++) m[n] += col[n] * b;");
  em.emit("    }");
  em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++)");
  em.emit("      " + ys("n") + " = ((" + em.vref(y, "n") + " - m[n]) - " +
          em.sv(al) + ") * isig;");
  em.emit("  }");
  em.emit("  { double s = 0.0;");
  if (N >= 32) {
    em.emit("    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int n = 0;");
    em.emit("    for (; n + 3 < " + std::to_string(N) + "; n += 4) {");
    em.emit("      s0 += " + ys("n") + " * " + ys("n") + ";");
    em.emit("      s1 += " + ys("n+1") + " * " + ys("n+1") + ";");
    em.emit("      s2 += " + ys("n+2") + " * " + ys("n+2") + ";");
    em.emit("      s3 += " + ys("n+3") + " * " + ys("n+3") + "; }");
    em.emit("    s = ((s0 + s1) + s2) + s3;");
    em.emit("    for (; n < " + std::to_string(N) + "; n++) s += " +
            ys("n") + " * " + ys("n") + ";");
  } else {
    em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++) s += " +
            ys("n") + " * " + ys("n") + ";");
  }
  em.emit("    " + em.temp(qs) + " = s; }");
  em.emit("  double lp = 0.0;");
  if (!propto)
    em.emit("  lp += NEG_LOG_SQRT_TWO_PI * (double)" + std::to_string(N) + ";");
  em.emit("  lp -= (double)" + std::to_string(N) + " * log(" + em.sv(sg) + ");");
  em.emit("  lp -= 0.5 * " + em.temp(qs) + ";");
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  em.emit("}");
}

void emit_normal_id_glm_bwd(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t N = op.idata[0], D = op.idata[1];
  const int y = op.in[0], x = op.in[1], al = op.in[2], be = op.in[3],
            sg = op.in[4];
  const bool ay = em.arg_needs_partial(op, 0), aa = em.arg_needs_partial(op, 2),
             ab = em.arg_needs_partial(op, 3), as = em.arg_needs_partial(op, 4);
  if (!(ay || aa || ab || as)) return;
  const std::string yn = "y" + std::to_string(oi);
  auto ys = [&](const std::string& idx) { return em.temp(yn, idx); };
  const std::string qs = em.temp("q" + std::to_string(oi));
  const std::string t = "t" + std::to_string(oi);
  em.emit("{ /* op " + std::to_string(oi) + " NORMAL_ID_GLM bwd */");
  em.emit("  const double d = " + em.aref_adj(op.out, "0") + " + 0.0;");
  em.emit("  const double isig = 1.0 / " + em.sv(sg) + ";");
  em.emit("  double " + t + "[" + std::to_string(N) + "];");
  em.emit("  for (int n = 0; n < " + std::to_string(N) + "; n++) " + t +
          "[n] = isig * " + ys("n") + ";");
  if (ay) {
    em.emit("  for (int n = 0; n < " + std::to_string(N) + "; n++)");
    em.emit("    " + em.aref_adj(y, "n") + " " + em.la_assign(y) +
            " d * (-" + t + "[n]);");
  }
  if (aa) {
    if (N >= 32) {
      em.emit("  { double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int n = 0;");
      em.emit("    for (; n + 3 < " + std::to_string(N) + "; n += 4) {");
      em.emit("      s0 += " + t + "[n]; s1 += " + t + "[n+1]; s2 += " + t +
              "[n+2]; s3 += " + t + "[n+3]; }");
      em.emit("    " + em.aref_adj(al, "0") + " " + em.la_assign(al) +
              " d * (((s0 + s1) + s2) + s3);");
      em.emit("    for (; n < " + std::to_string(N) + "; n++) " +
              em.aref_adj(al, "0") + " += d * " + t + "[n]; }");
    } else {
      em.emit("  { double s = 0.0;");
      em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++) s += " +
              t + "[n];");
      em.emit("    " + em.aref_adj(al, "0") + " " + em.la_assign(al) +
              " d * s; }");
    }
  }
  if (ab) {
    for (int c = 0; c < D; ++c) {
      em.emit("  { const double* xc = " + em.vptr(x) + " + ((size_t)" +
              std::to_string(c) + " * " + std::to_string(N) + ");");
      if (N >= 32) {
        em.emit("    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int n = 0;");
        em.emit("    for (; n + 3 < " + std::to_string(N) + "; n += 4) {");
        em.emit("      s0 += " + t + "[n] * xc[n];");
        em.emit("      s1 += " + t + "[n+1] * xc[n+1];");
        em.emit("      s2 += " + t + "[n+2] * xc[n+2];");
        em.emit("      s3 += " + t + "[n+3] * xc[n+3]; }");
        em.emit("    " + em.aref_adj(be, std::to_string(c)) + " " +
                em.la_assign_elem(be, c) +
                " d * (((s0 + s1) + s2) + s3);");
        em.emit("    for (; n < " + std::to_string(N) + "; n++) " +
                em.aref_adj(be, std::to_string(c)) + " += d * (" + t +
                "[n] * xc[n]); }");
      } else {
        em.emit("    double acc = 0.0;");
        em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++)");
        em.emit("      acc += " + t + "[n] * xc[n];");
        em.emit("    " + em.aref_adj(be, std::to_string(c)) + " " +
                em.la_assign_elem(be, c) + " d * acc; }");
      }
    }
  }
  if (as) {
    em.emit("  " + em.aref_adj(sg, "0") + " " + em.la_assign(sg) +
            " d * ((" + qs + " - (double)" + std::to_string(N) + ") * isig);");
  }
  em.emit("}");
}

// multi_normal_cholesky_lpdf, single-y overload, m=1 (prim source; the
// kernel binds an active L as var => L-var path). n from idata[0].
void emit_mvn_chol(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  const int n = op.idata[0];
  const int y = op.in[0], mu = op.in[1], L = op.in[2];
  const bool a0 = em.arg_needs_partial(op, 0), a1 = em.arg_needs_partial(op, 1),
             a2 = em.arg_needs_partial(op, 2);
  const std::string P = "m" + std::to_string(oi);
  const std::string dv = P + "_d", il = P + "_il", hf = P + "_h",
                    sd = P + "_s";
  const std::string ns = std::to_string(n);
  em.emit("{ /* op " + std::to_string(oi) + " MULTI_NORMAL_CHOL_LPDF n=" + ns +
          " */");
  em.emit("  double lp0 = 0.0;");
  em.emit("  for (int i = 0; i < " + ns + "; i++) " + em.temp(dv, "i") +
          " = " + em.vref(y, "i") + " - " + em.vref(mu, "i") + ";");
  if (a2) {
    // inv_L by forward substitution on the columns of I (lower tri).
    em.emit("  for (int c = 0; c < " + ns + "; c++) {");
    em.emit("    for (int r = 0; r < c; r++) " + em.temp(il, "r + " + ns +
            "*c") + " = 0.0;");
    em.emit("    for (int r = c; r < " + ns + "; r++) {");
    em.emit("      double s = (r == c) ? 1.0 : 0.0;");
    em.emit("      for (int k = c; k < r; k++) s -= " +
            em.vref(L, ns + "*k+r") + " * " + em.temp(il, "k + " + ns +
            "*c") + ";");
    em.emit("      " + em.temp(il, "r + " + ns + "*c") + " = s / " +
            em.vref(L, ns + "*r+r") + ";");
    em.emit("    }");
    em.emit("  }");
    // half = invL * d: half[j] = sum_{k<=j} invL(j,k) * d[k]
    em.emit("  for (int j = 0; j < " + ns + "; j++) {");
    em.emit("    double s = 0.0;");
    em.emit("    for (int k = 0; k <= j; k++) s += " +
            em.temp(il, "j + " + ns + "*k") + " * " + em.temp(dv, "k") + ";");
    em.emit("    " + em.temp(hf, "j") + " = s;");
    em.emit("  }");
    // scaled_diff = invL^T * half: sd[i] = sum_{j>=i} invL(j,i) * half[j]
    em.emit("  for (int i = 0; i < " + ns + "; i++) {");
    em.emit("    double s = 0.0;");
    em.emit("    for (int j = i; j < " + ns + "; j++) s += " +
            em.temp(il, "j + " + ns + "*i") + " * " + em.temp(hf, "j") + ";");
    em.emit("    " + em.temp(sd, "i") + " = s;");
    em.emit("  }");
    em.emit("  { double s = 0.0;");
    em.emit("    for (int i = 0; i < " + ns + "; i++) s += log(" +
            em.temp(il, "i + " + ns + "*i") + ");");
    em.emit("    lp0 += s; }");
  } else {
    // L data: half by forward substitution, scaled_diff by back
    // substitution; log-diag term only under !propto.
    em.emit("  for (int j = 0; j < " + ns + "; j++) {");
    em.emit("    double s = " + em.temp(dv, "j") + ";");
    em.emit("    for (int k = 0; k < j; k++) s -= " +
            em.vref(L, "j + " + ns + "*k") + " * " + em.temp(hf, "k") + ";");
    em.emit("    " + em.temp(hf, "j") + " = s / " + em.vref(L, ns + "*j+j") + ";");
    em.emit("  }");
    em.emit("  for (int i = " + ns + " - 1; i >= 0; i--) {");
    em.emit("    double s = " + em.temp(hf, "i") + ";");
    em.emit("    for (int j = i + 1; j < " + ns + "; j++) s -= " +
            em.vref(L, "j + " + ns + "*i") + " * " + em.temp(sd, "j") + ";");
    em.emit("    " + em.temp(sd, "i") + " = s / " + em.vref(L, ns + "*i+i") + ";");
    em.emit("  }");
    if (!d.propto) {
      em.emit("  { double s = 0.0;");
      em.emit("    for (int i = 0; i < " + ns + "; i++) s += log(" +
              em.vref(L, ns + "*i+i") + ");");
      em.emit("    lp0 -= s; }");
    }
  }
  em.emit("  { double s = 0.0;");
  em.emit("    for (int i = 0; i < " + ns + "; i++) s += " + em.temp(hf, "i") +
          " * " + em.temp(hf, "i") + ";");
  em.emit("    lp0 -= 0.5 * s; }");
  em.emit("  double lp = lp0;");
  if (!d.propto)
    em.emit("  lp += NEG_LOG_SQRT_TWO_PI * (double)" + ns + ";");
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  if (a0)
    em.emit("  for (int i = 0; i < " + ns + "; i++) " +
            em.temp(P + "_p0", "i") + " = -" + em.temp(sd, "i") + ";");
  if (a1)
    em.emit("  for (int i = 0; i < " + ns + "; i++) " +
            em.temp(P + "_p1", "i") + " = " + em.temp(sd, "i") + ";");
  if (a2) {
    em.emit("  for (int i = 0; i < " + ns + "; i++)");
    em.emit("    for (int j = 0; j < " + ns + "; j++)");
    em.emit("      " + em.temp(P + "_p2", "i + " + ns + "*j") + " = " +
            em.temp(sd, "i") + " * " + em.temp(hf, "j") + " - " +
            em.temp(il, "j + " + ns + "*i") + ";");
  }
  em.emit("}");
}

void emit_mvn_chol_bwd(Emitter& em, const stanli::Op& op, int oi) {
  const int n = op.idata[0];
  const std::string P = "m" + std::to_string(oi);
  em.emit("{ /* op " + std::to_string(oi) + " MVN_CHOL bwd */");
  em.emit("  const double d = " + em.aref_adj(op.out, "0") + " + 0.0;");
  if (em.arg_needs_partial(op, 0))
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) " +
            em.aref_adj(op.in[0], "i") + " += d * " + em.temp(P + "_p0", "i") +
            ";");
  if (em.arg_needs_partial(op, 1))
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) " +
            em.aref_adj(op.in[1], "i") + " += d * " + em.temp(P + "_p1", "i") +
            ";");
  if (em.arg_needs_partial(op, 2))
    em.emit("  for (int k = 0; k < " + std::to_string(n * n) + "; k++) " +
            em.aref_adj(op.in[2], "k") + " += d * " + em.temp(P + "_p2", "k") +
            ";");
  em.emit("}");
}

// lkj_corr_cholesky_lpdf (prim source; the kernel binds L as var always,
// eta data): lp = [!propto: do_lkj_constant(eta,K)]
//   + sum_{i=1..K-1} ((K-1-i) + (2eta-2)) * log(L[i,i]);
// diag-only partials (through the log vari chain).
void emit_lkj_chol(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  const int K = op.idata[0];
  const int L = op.in[0], eta = op.in[1];
  const bool aL = em.arg_needs_partial(op, 0);
  const std::string P = "k" + std::to_string(oi);
  const std::string Ks = std::to_string(K), Km1s = std::to_string(K - 1);
  em.emit("{ /* op " + std::to_string(oi) + " LKJ_CORR_CHOL_LPDF K=" + Ks +
          " */");
  em.emit("  double lp = 0.0;");
  if (!d.propto) {
    em.emit("  { const double eta = " + em.sv(eta) + ";");
    em.emit("    const int Km1 = " + Km1s + ";");
    em.emit("    double c = 0.0;");
    em.emit("    if (eta == 1.0) {");
    em.emit("      double ds = 0.0;");
    em.emit("      for (int k = 1; k <= Km1 / 2; k++) ds += lgamma(2.0 * (double)k);");
    em.emit("      c = -ds;");
    em.emit("      if ((" + Ks + " % 2) == 1)");
    em.emit("        c -= 0.25 * ((double)" + Ks + " * " + Ks +
            " - 1.0) * LOG_PI");
    em.emit("             - 0.25 * ((double)" + Km1s + " * " + Km1s +
            ") * LOG_TWO");
    em.emit("             - (double)Km1 * lgamma(0.5 * ((double)" + Ks +
            " + 1.0));");
    em.emit("      else");
    em.emit("        c -= 0.25 * ((double)" + Ks + " * " + Ks + " - 2.0 * " +
            Ks + ") * LOG_PI");
    em.emit("             + 0.25 * (3.0 * (double)" + Ks + " * " + Ks +
            " - 4.0 * " + Ks + ") * LOG_TWO");
    em.emit("             + (double)" + Ks + " * lgamma(0.5 * (double)" + Ks +
            ")");
    em.emit("             - (double)Km1 * lgamma((double)" + Ks + ");");
    em.emit("    } else {");
    em.emit("      c = (double)Km1 * lgamma(eta + 0.5 * (double)Km1);");
    em.emit("      for (int k = 1; k <= Km1; k++)");
    em.emit("        c -= 0.5 * (double)k * LOG_PI + lgamma(eta + 0.5 * (double)(Km1 - k));");
    em.emit("    }");
    em.emit("    lp += c; }");
  }
  em.emit("  { double acc = 0.0;");
  for (int i = 1; i < K; ++i)
    em.emit("  acc += ((double)(" + std::to_string(K - 1 - i) +
            ") + (2.0 * " + em.sv(eta) + " - 2.0)) * log(" +
            em.vref(L, std::to_string((int64_t)K * i + i)) + ");");
  em.emit("  lp += acc; }");
  em.emit("  " + em.vref(op.out, "0") + " = lp;");
  if (aL)
    for (int i = 1; i < K; ++i)
      em.emit("  " + em.temp(P + "_p", std::to_string(i)) +
              " = ((double)(" + std::to_string(K - 1 - i) + ") + (2.0 * " +
              em.sv(eta) + " - 2.0)) / " +
              em.vref(L, std::to_string((int64_t)K * i + i)) + ";");
  em.emit("}");
}

void emit_lkj_chol_bwd(Emitter& em, const stanli::Op& op, int oi) {
  if (!em.arg_needs_partial(op, 0)) return;
  const int K = op.idata[0];
  const std::string P = "k" + std::to_string(oi);
  em.emit("{ /* LKJ_CHOL bwd */");
  em.emit("  const double d = " + em.aref_adj(op.out, "0") + " + 0.0;");
  for (int i = 1; i < K; ++i)
    em.emit("  " + em.aref_adj(op.in[0], std::to_string((int64_t)K * i + i)) +
            " += d * " + em.temp(P + "_p", std::to_string(i)) + ";");
  em.emit("}");
}

// OP_CONSTRAIN_CHOL_CORR, K == 2 (prim cholesky_corr_constrain +
// corr_constrain, RAW transcription). z = tanh(y); lp += log1m(z^2);
// out = [1, z, 0, sqrt(1-z^2)] col-major per batch element. The pullback
// mirrors the tanh/square/log1m vari chain.
void emit_constrain_chol_corr(Emitter& em, const stanli::Op& op, int oi) {
  const int nb = op.idata[0];
  const int x = op.in[0];
  em.emit("{ /* op " + std::to_string(oi) + " CONSTRAIN_CHOL_CORR K=2 */");
  em.emit("  double lp = 0.0;");
  em.emit("  for (int b = 0; b < " + std::to_string(nb) + "; b++) {");
  em.emit("    const double yb = " + em.vref(x, "b") + ";");
  em.emit("    const double z = tanh(yb);");
  em.emit("    const double omz = 1.0 - z * z;");
  em.emit("    " + em.vref(op.out, "4*b+0") + " = 1.0;");
  em.emit("    " + em.vref(op.out, "4*b+1") + " = z;");
  em.emit("    " + em.vref(op.out, "4*b+2") + " = 0.0;");
  em.emit("    " + em.vref(op.out, "4*b+3") + " = sqrt(omz);");
  em.emit("    lp += log1p(-(z * z));  /* log1m */");
  em.emit("  }");
  em.emit("  " + em.vref(op.out2, "0") + " = lp;");
  em.emit("}");
}

void emit_constrain_chol_corr_bwd(Emitter& em, const stanli::Op& op, int oi) {
  (void)oi;
  const int nb = op.idata[0];
  const int x = op.in[0];
  const std::string ax = em.aref_adj(x, "b");
  em.emit("{ /* CONSTRAIN_CHOL_CORR bwd */");
  if (!ax.empty()) {
    em.emit("  const double j2 = " + em.aref_adj(op.out2, "0") + " + 0.0;");
    em.emit("  for (int b = 0; b < " + std::to_string(nb) + "; b++) {");
    em.emit("    const double yb = " + em.vref(x, "b") + ";");
    em.emit("    const double z = tanh(yb);");
    em.emit("    const double omz = 1.0 - z * z;  // tanh'(y)");
    em.emit("    const double s = sqrt(omz);");
    em.emit("    const double d1 = " + em.out_adj(op.out, "4*b+1") + ";");
    em.emit("    const double d3 = " + em.out_adj(op.out, "4*b+3") + ";");
    em.emit("    const double dlp = ((-2.0 * z) / (1.0 - z * z)) * (1.0 - z * z);");
    em.emit("    " + ax + " += d1 * omz + d3 * ((-z * omz) / s) + j2 * dlp;");
    em.emit("  }");
  }
  em.emit("}");
}

// bernoulli_logit_lpmf, theta-vector path (densities_lpmf.cpp
// bernoulli_logit_vector_fwd; prim source). F-7 (T2): the transcendental
// loop rides the vendored AVX2 kernels, block-of-4 with an aligned stack
// buffer for the tail lanes (they go through the SAME vector code, so every
// lane sees the kernel's exp/log1p — never scalar libm). Structure is
// hier_2pl_vec.c (F-5 reference): pass A gathers nth/sign, pass B does
// vexp/vlog1p + the cutoff-20 branch BLENDS, pass C accumulates lp and
// stores partials. The blends replicate Stan's saturated-tail semantics
// exactly, including the value/partial boundary asymmetry (value: mid on
// -20 <= nt <= 20 via strict < -20; partial: mid on nt >= -20):
//   nt >  20: lp += -emn, adj = -emn
//   nt < -20: lp +=  nt, adj = sg
//   else    : lp += -log1p(emn), adj = sg*emn/(emn+1)
// 4-lane partial sums keep the Eigen reduction's reassociation shape.
void emit_bernoulli_logit(Emitter& em, const stanli::Op& op, int oi,
                          const std::string& id) {
  const int64_t n = op.n_idata;
  const int th = op.in[0];
  const bool at = em.arg_needs_partial(op, 0);
  const std::string P = "b" + std::to_string(oi);
  const bool vec = n >= 8;
  em.emit("{ /* op " + std::to_string(oi) + " BERNOULLI_LOGIT_LPMF n=" +
          std::to_string(n) + (vec ? " VEC" : "") + " */");
  if (vec) {
    em.uses_vecmath = true;
    em.emit("  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int i = 0;");
    em.emit("  double nt4[4] __attribute__((aligned(32)));");
    em.emit("  double sg4[4] __attribute__((aligned(32)));");
    em.emit("  double lp4[4] __attribute__((aligned(32)));");
    em.emit("  double ad4[4] __attribute__((aligned(32)));");
    em.emit("  const __m256d vzero = _mm256_setzero_pd();");
    em.emit("  const __m256d vone = _mm256_set1_pd(1.0);");
    em.emit("  const __m256d vcut = _mm256_set1_pd(20.0);");
    em.emit("  const __m256d mcut = _mm256_set1_pd(-20.0);");
    em.emit("  for (; i + 3 < " + std::to_string(n) + "; i += 4) {");
    for (int lane = 0; lane < 4; ++lane) {
      const std::string li = "i+" + std::to_string(lane);
      em.emit("    nt4[" + std::to_string(lane) + "] = (double)(" + id +
              "[" + li + "] ? 1 : -1) * " + em.vref(th, li) + ";");
      em.emit("    sg4[" + std::to_string(lane) + "] = (double)(" + id +
              "[" + li + "] ? 1 : -1);");
    }
    em.emit("    {");
    em.emit("      const __m256d nth = _mm256_load_pd(nt4);");
    em.emit("      const __m256d sg = _mm256_load_pd(sg4);");
    em.emit("      const __m256d emn = vexp_pd(_mm256_sub_pd(vzero, nth));");
    em.emit("      const __m256d hi = _mm256_cmp_pd(nth, vcut, _CMP_GT_OQ);");
    em.emit("      const __m256d lo = _mm256_cmp_pd(nth, mcut, _CMP_LT_OQ);");
    em.emit("      const __m256d lpm = _mm256_sub_pd(vzero, vlog1p_pd(emn));");
    em.emit("      const __m256d adjm = _mm256_mul_pd(");
    em.emit("          sg, _mm256_div_pd(emn, _mm256_add_pd(emn, vone)));");
    em.emit("      const __m256d negemn = _mm256_sub_pd(vzero, emn);");
    em.emit("      __m256d lpv = _mm256_blendv_pd(lpm, nth, lo);");
    em.emit("      lpv = _mm256_blendv_pd(lpv, negemn, hi);");
    em.emit("      __m256d adjv = _mm256_blendv_pd(adjm, sg, lo);");
    em.emit("      adjv = _mm256_blendv_pd(adjv, negemn, hi);");
    em.emit("      _mm256_store_pd(lp4, lpv);");
    em.emit("      _mm256_store_pd(ad4, adjv);");
    em.emit("    }");
    em.emit("    s0 += lp4[0]; s1 += lp4[1]; s2 += lp4[2]; s3 += lp4[3];");
    if (at) {
      em.emit("    " + em.temp(P + "_p", "i+0") + " = ad4[0];");
      em.emit("    " + em.temp(P + "_p", "i+1") + " = ad4[1];");
      em.emit("    " + em.temp(P + "_p", "i+2") + " = ad4[2];");
      em.emit("    " + em.temp(P + "_p", "i+3") + " = ad4[3];");
    }
    em.emit("  }");
    // Tail (n % 4): same vector code through the aligned buffers, stores
    // limited to the live lanes — every element sees the kernels, never
    // scalar libm (lane-consistent with the full blocks).
    em.emit("  if (i < " + std::to_string(n) + ") {");
    em.emit("    const int rem = " + std::to_string(n) + " - i;");
    for (int lane = 0; lane < 4; ++lane) {
      const std::string li = "i+" + std::to_string(lane);
      em.emit("    nt4[" + std::to_string(lane) + "] = (" +
              std::to_string(lane) + " < rem) ? (double)(" + id + "[" + li +
              "] ? 1 : -1) * " + em.vref(th, li) + " : 0.0;");
      em.emit("    sg4[" + std::to_string(lane) + "] = (" +
              std::to_string(lane) + " < rem) ? (double)(" + id + "[" + li +
              "] ? 1 : -1) : 1.0;");
    }
    em.emit("    {");
    em.emit("      const __m256d nth = _mm256_load_pd(nt4);");
    em.emit("      const __m256d sg = _mm256_load_pd(sg4);");
    em.emit("      const __m256d emn = vexp_pd(_mm256_sub_pd(vzero, nth));");
    em.emit("      const __m256d hi = _mm256_cmp_pd(nth, vcut, _CMP_GT_OQ);");
    em.emit("      const __m256d lo = _mm256_cmp_pd(nth, mcut, _CMP_LT_OQ);");
    em.emit("      const __m256d lpm = _mm256_sub_pd(vzero, vlog1p_pd(emn));");
    em.emit("      const __m256d adjm = _mm256_mul_pd(");
    em.emit("          sg, _mm256_div_pd(emn, _mm256_add_pd(emn, vone)));");
    em.emit("      const __m256d negemn = _mm256_sub_pd(vzero, emn);");
    em.emit("      __m256d lpv = _mm256_blendv_pd(lpm, nth, lo);");
    em.emit("      lpv = _mm256_blendv_pd(lpv, negemn, hi);");
    em.emit("      __m256d adjv = _mm256_blendv_pd(adjm, sg, lo);");
    em.emit("      adjv = _mm256_blendv_pd(adjv, negemn, hi);");
    em.emit("      _mm256_store_pd(lp4, lpv);");
    em.emit("      _mm256_store_pd(ad4, adjv);");
    em.emit("    }");
    em.emit("    double s = 0.0;");
    em.emit("    for (int k = 0; k < rem; k++) s += lp4[k];");
    if (at)
      em.emit("    for (int k = 0; k < rem; k++) " + em.temp(P + "_p", "i+k") +
              " = ad4[k];");
    em.emit("    " + em.vref(op.out, "0") + " = (((s0 + s1) + s2) + s3) + s;");
    em.emit("  } else {");
    em.emit("    " + em.vref(op.out, "0") + " = ((s0 + s1) + s2) + s3;");
    em.emit("  }");
    em.emit("}");
    return;
  }
  // Scalar tail path (small n): the pre-F-7 transcription, unchanged.
  em.emit("  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int i = 0;");
  em.emit("  for (; i + 3 < " + std::to_string(n) + "; i += 4) {");
  for (int lane = 0; lane < 4; ++lane) {
    const std::string li = "i+" + std::to_string(lane);
    const std::string sg = "g" + std::to_string(lane);
    em.emit("    { const double " + sg + " = (double)(" + id + "[" + li +
            "] ? 1 : -1);");
    em.emit("      const double nt = " + sg + " * " + em.vref(th, li) + ";");
    em.emit("      const double e = exp(-nt);");
    em.emit("      s" + std::to_string(lane) +
            " += (nt > 20.0) ? -e : ((nt < -20.0) ? nt : -log1p(e));");
    if (at)
      em.emit("      " + em.temp(P + "_p", li) +
              " = (nt > 20.0) ? -e : ((nt >= -20.0) ? " + sg +
              " * e / (e + 1.0) : " + sg + ");");
    em.emit("    }");
  }
  em.emit("  }");
  em.emit("  { double s = ((s0 + s1) + s2) + s3;");
  em.emit("    for (; i < " + std::to_string(n) + "; i++) {");
  em.emit("      const double g = (double)(" + id + "[i] ? 1 : -1);");
  em.emit("      const double nt = g * " + em.vref(th, "i") + ";");
  em.emit("      const double e = exp(-nt);");
  em.emit("      s += (nt > 20.0) ? -e : ((nt < -20.0) ? nt : -log1p(e));");
  if (at)
    em.emit("      " + em.temp(P + "_p", "i") +
            " = (nt > 20.0) ? -e : ((nt >= -20.0) ? g * e / (e + 1.0) : g);");
  em.emit("    }");
  em.emit("    " + em.vref(op.out, "0") + " = s; }");
  em.emit("}");
}

void emit_bernoulli_logit_bwd(Emitter& em, const stanli::Op& op, int oi,
                              const std::string& id) {
  (void)id;
  (void)oi;
  if (!em.arg_needs_partial(op, 0)) return;
  const int64_t n = op.n_idata;
  const std::string P = "b" + std::to_string(oi);
  em.emit("{ /* BERNOULLI_LOGIT bwd */");
  em.emit("  const double d = " + em.aref_adj(op.out, "0") + " + 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) " +
          em.aref_adj(op.in[0], "i") + " += d * " + em.temp(P + "_p", "i") +
          ";");
  em.emit("}");
}

// ------------------------- F-7 coverage opcodes ----------------------------

// OP_SET_INDEX (elementwise.cpp set_index_fwd/bwd): out = copy(in[0]) with
// out[idata[0]] = in[1] (scalar rhs). Backward routes the untouched cells to
// the base and cell f to the rhs, exactly like the kernel.
void emit_set_index(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t n = em.len(op.out);
  const std::string f = std::to_string(op.idata[0]);
  em.emit("{ /* op " + std::to_string(oi) + " SET_INDEX f=" + f + " */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    " + em.vref(op.out, "i") + " = " + em.vref(op.in[0], "i") + ";");
  em.emit("  " + em.vref(op.out, f) + " = " + em.sv(op.in[1]) + ";");
  em.emit("}");
}
void emit_set_index_bwd(Emitter& em, const stanli::Op& op) {
  const int64_t n = em.len(op.out);
  const std::string f = std::to_string(op.idata[0]);
  const std::string a0 = em.aref_adj(op.in[0], "i");
  const std::string a1 = em.aref_adj(op.in[1], "0");
  if (a0.empty() && a1.empty()) return;
  em.emit("{ /* SET_INDEX bwd */");
  if (!a0.empty()) {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    em.emit("    if (i != " + f + ") " + a0 + " += " +
            em.out_adj(op.out, "i") + ";");
  }
  if (!a1.empty())
    em.emit("  " + a1 + " += " + em.out_adj(op.out, f) + ";");
  em.emit("}");
}

// OP_SET_INDEX_INPLACE (elementwise.cpp set_index_inplace_fwd/bwd): out IS
// in[0] — one slot, so one value buffer and one adjoint cell (the aliasing
// that make_inplace_updates proved safe: this write is the base's last use,
// and only value-free backwards precede it in the graph). Forward is the
// single poke; backward hands cell f to the rhs and CLEARS it (the base's
// own accumulation happens by aliasing). Within a region both accesses name
// the same storage the slot already has (region-local array when defined
// inside, the arena cell when live_in).
void emit_set_index_inplace(Emitter& em, const stanli::Op& op, int oi) {
  const std::string f = std::to_string(op.idata[0]);
  em.emit("{ /* op " + std::to_string(oi) + " SET_INDEX_INPLACE f=" + f +
          " */");
  em.emit("  " + em.vref(op.out, f) + " = " + em.sv(op.in[1]) + ";");
  em.emit("}");
}
void emit_set_index_inplace_bwd(Emitter& em, const stanli::Op& op) {
  const std::string f = std::to_string(op.idata[0]);
  const std::string cell = em.aref_adj(op.in[0], f);  // == aref_adj(out, f)
  if (cell.empty()) reject("SET_INDEX_INPLACE bwd without aliased cell");
  const std::string a1 = em.aref_adj(op.in[1], "0");
  em.emit("{ /* SET_INDEX_INPLACE bwd */");
  if (!a1.empty()) em.emit("  " + a1 + " += " + cell + ";");
  em.emit("  " + cell + " = 0.0;");
  em.emit("}");
}

// OP_SET_SLICE(_INPLACE): the range form of the above (start = idata[0],
// rhs length = len(in[1])). Kernel semantics transcribed verbatim; the
// strided variants are deliberately NOT in scope (kronecker-only).
void emit_set_slice(Emitter& em, const stanli::Op& op, int oi, bool inplace) {
  const int64_t n = em.len(op.out);
  const int64_t rl = em.len(op.in[1]);
  const std::string st = std::to_string(op.idata[0]);
  const char* nm = inplace ? "SET_SLICE_INPLACE" : "SET_SLICE";
  em.emit("{ /* op " + std::to_string(oi) + " " + nm + " start=" + st +
          " len=" + std::to_string(rl) + " */");
  if (!inplace) {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    em.emit("    " + em.vref(op.out, "i") + " = " + em.vref(op.in[0], "i") +
            ";");
  }
  em.emit("  for (int i = 0; i < " + std::to_string(rl) + "; i++)");
  em.emit("    " + em.vref(op.out, st + " + i") + " = " +
          em.vref(op.in[1], "i") + ";");
  em.emit("}");
}
void emit_set_slice_bwd(Emitter& em, const stanli::Op& op, bool inplace) {
  const int64_t n = em.len(op.out);
  const int64_t rl = em.len(op.in[1]);
  const std::string st = std::to_string(op.idata[0]);
  if (inplace) {
    const std::string cell = em.aref_adj(op.in[0], st + " + i");
    if (cell.empty()) reject("SET_SLICE_INPLACE bwd without aliased cell");
    const std::string a1 = em.aref_adj(op.in[1], "i");
    em.emit("{ /* SET_SLICE_INPLACE bwd */");
    if (!a1.empty()) {
      em.emit("  for (int i = 0; i < " + std::to_string(rl) + "; i++)");
      em.emit("    " + a1 + " += " + cell + ";");
    }
    em.emit("  for (int i = 0; i < " + std::to_string(rl) + "; i++) " + cell +
            " = 0.0;");
    em.emit("}");
    return;
  }
  const std::string a0 = em.aref_adj(op.in[0], "i");
  const std::string a1 = em.aref_adj(op.in[1], "i");
  if (a0.empty() && a1.empty()) return;
  em.emit("{ /* SET_SLICE bwd */");
  if (!a0.empty()) {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    em.emit("    if (i < " + st + " || i >= " + st + " + " +
            std::to_string(rl) + ") " + a0 + " += " +
            em.out_adj(op.out, "i") + ";");
  }
  if (!a1.empty()) {
    em.emit("  for (int i = 0; i < " + std::to_string(rl) + "; i++)");
    em.emit("    " + a1 + " += " + em.out_adj(op.out, st + " + i") + ";");
  }
  em.emit("}");
}

// OP_CONSTRAIN_LU (constrain.cpp clu_fwd/clu_bwd, raw transcription): the
// scalar (n==1) overload takes sign-branching inv_logit while the vector
// overload is e/(1+e) with an inf guard — both transcribed. jac = sum over
// i of log(diff) + (-|x|) - 2*log1p_exp(-|x|) with log1p_exp's own branch
// (a > 0 ? a + log1p(exp(-a)) : log1p(exp(a)); dead for nax = -|x| <= 0 but
// kept verbatim). The bwd's bound routing differs shared/varies — mirroring
// the kernel's two tails exactly.
void emit_constrain_lu(Emitter& em, const stanli::Op& op, int oi) {
  const int x = op.in[0], lb = op.in[1], ub = op.in[2];
  const int64_t n = em.len(x);
  const bool lbv = em.len(lb) > 1, ubv = em.len(ub) > 1, varies = lbv || ubv;
  const std::string il = "c" + std::to_string(oi) + "_il";
  auto IL = [&](const std::string& i) { return em.temp(il, i); };
  const std::string ns = std::to_string(n);
  em.emit("{ /* op " + std::to_string(oi) + " CONSTRAIN_LU n=" + ns + " */");
  em.emit("  double jac = 0.0;");
  if (!varies) {
    em.emit("  const double diff0 = " + em.sv(ub) + " - " + em.sv(lb) + ";");
    em.emit("  const double log_diff0 = log(diff0);");
  }
  em.emit("  for (int i = 0; i < " + ns + "; i++) {");
  em.emit("    const double nax = -fabs(" + em.vref(x, "i") + ");");
  if (varies)
    em.emit("    const double log_diff = log(" + em.vref(ub, ubv ? "i" : "0") +
            " - " + em.vref(lb, lbv ? "i" : "0") + ");");
  else
    em.emit("    const double log_diff = log_diff0;");
  em.emit("    jac += log_diff + (nax - 2.0 * ((nax > 0.0) ? (nax + "
          "log1p(exp(-nax))) : log1p(exp(nax))));");
  em.emit("  }");
  em.emit("  " + em.vref(op.out2, "0") + " = jac;");
  if (n == 1) {
    // scalar rev overload: sign-branching inv_logit (prim fun inv_logit).
    em.emit("  { const double a = " + em.vref(x, "0") + ";");
    em.emit("    " + IL("0") +
            " = (a < 0.0) ? ((a < -36.043653389117153) ? exp(a) : (exp(a) / "
            "(1.0 + exp(a)))) : (1.0 / (1.0 + exp(-a))); }");
  } else {
    em.emit("  for (int i = 0; i < " + ns + "; i++) {");
    em.emit("    const double ee = exp(" + em.vref(x, "i") + ");");
    em.emit("    " + IL("i") + " = isinf(ee) ? 1.0 : ee / (1.0 + ee);");
    em.emit("  }");
  }
  em.emit("  for (int i = 0; i < " + ns + "; i++)");
  if (varies)
    em.emit("    " + em.vref(op.out, "i") + " = (" + em.vref(ub, ubv ? "i" : "0") +
            " - " + em.vref(lb, lbv ? "i" : "0") + ") * " + IL("i") + " + " +
            em.vref(lb, lbv ? "i" : "0") + ";");
  else
    em.emit("    " + em.vref(op.out, "i") + " = diff0 * " + IL("i") + " + " +
            em.vref(lb, "0") + ";");
  em.emit("}");
}
void emit_constrain_lu_bwd(Emitter& em, const stanli::Op& op, int oi) {
  const int x = op.in[0], lb = op.in[1], ub = op.in[2];
  const int64_t n = em.len(x);
  const bool lbv = em.len(lb) > 1, ubv = em.len(ub) > 1, varies = lbv || ubv;
  const std::string il = "c" + std::to_string(oi) + "_il";
  auto IL = [&](const std::string& i) { return em.temp(il, i); };
  const bool ax = em.arg_needs_partial(op, 0), alb = em.arg_needs_partial(op, 1),
             aub = em.arg_needs_partial(op, 2);
  if (!ax && !alb && !aub) return;
  const std::string dout = em.out_adj(op.out, "i");
  const std::string j2s = em.aref_adj(op.out2, "0");
  // Parenthesized by construction: this expression multiplies other terms,
  // and a bare "cell + 0.0" would re-bind the product to the addition.
  const std::string j2 = j2s.empty() ? "0.0" : ("(" + j2s + " + 0.0)");
  const std::string ns = std::to_string(n);
  em.emit("{ /* CONSTRAIN_LU bwd */");
  if (ax) {
    const std::string dd = dout.empty() ? "0.0" : dout;
    if (varies) {
      em.emit("  for (int i = 0; i < " + ns + "; i++)");
      em.emit("    " + em.aref_adj(x, "i") + " += " + dd + " * (" +
              em.vref(ub, ubv ? "i" : "0") + " - " +
              em.vref(lb, lbv ? "i" : "0") + ") * " + IL("i") + " * (1.0 - " +
              IL("i") + ") + " + j2 + " * (1.0 - 2.0 * " + IL("i") + ");");
    } else {
      em.emit("  { const double diff0 = " + em.sv(ub) + " - " + em.sv(lb) +
              ";");
      em.emit("    for (int i = 0; i < " + ns + "; i++)");
      em.emit("      " + em.aref_adj(x, "i") + " += " + dd +
              " * diff0 * " + IL("i") + " * (1.0 - " + IL("i") + ") + " + j2 +
              " * (1.0 - 2.0 * " + IL("i") + "); }");
    }
  }
  if (!varies) {
    em.emit("  { const double diff0 = " + em.sv(ub) + " - " + em.sv(lb) + ";");
    em.emit("    const double od = 1.0 / diff0;");
    if (alb) {
      em.emit("    { double s = 0.0;");
      if (!dout.empty()) {
        em.emit("      for (int i = 0; i < " + ns + "; i++) s += " + dout +
                " * (1.0 - " + IL("i") + ");");
      }
      em.emit("      " + em.aref_adj(lb, "0") + " += s + (-od) * " + j2 +
              " * (double)" + ns + "; }");
    }
    if (aub) {
      em.emit("    { double s = 0.0;");
      if (!dout.empty()) {
        em.emit("      for (int i = 0; i < " + ns + "; i++) s += " + dout +
                " * " + IL("i") + ";");
      }
      em.emit("      " + em.aref_adj(ub, "0") + " += s + od * " + j2 +
              " * (double)" + ns + "; }");
    }
    em.emit("  }");
    em.emit("}");
    return;
  }
  // varies: per-element terms; a shared bound reduces its N terms with a
  // lane accumulator (the kernel's .sum()).
  for (int k = 1; k <= 2; ++k) {
    const bool act = k == 1 ? alb : aub;
    if (!act) continue;
    const bool bv = k == 1 ? lbv : ubv;
    const int bslot = k == 1 ? lb : ub;
    const int oslot = k == 1 ? ub : lb;
    const bool ov = k == 1 ? ubv : lbv;
    const char* sel = k == 1 ? "(1.0 - " : "";
    // term = dout[i] * (is_lb ? 1-il : il) + (is_lb ? -half : half)
    em.emit("  { double lane = 0.0;");
    em.emit("    for (int i = 0; i < " + ns + "; i++) {");
    em.emit("      const double half = (1.0 / (" + em.vref(ub, ubv ? "i" : "0") +
            " - " + em.vref(lb, lbv ? "i" : "0") + ")) * " + j2 + ";");
    std::string t;
    if (dout.empty())
      t = k == 1 ? "-half" : "half";
    else
      t = dout + " * " + (k == 1 ? ("(1.0 - " + IL("i") + ")") : IL("i")) +
          " + " + (k == 1 ? "-half" : "half");
    (void)sel;
    (void)oslot;
    (void)ov;
    if (bv)
      em.emit("      " + em.aref_adj(bslot, "i") + " += " + t + ";");
    else
      em.emit("      lane += " + t + ";");
    em.emit("    }");
    if (!bv) em.emit("    " + em.aref_adj(bslot, "0") + " += lane;");
    em.emit("  }");
  }
  em.emit("}");
}

// OP_BERNOULLI_LPMF (densities_lpmf.cpp bernoulli_native_fwd<false> over the
// raw prim source): value = per-lane y ? log(theta) : log1m(theta)
// (log1m = log1p(-x)); partial y ? 1/theta : 1/(theta-1). The scalar-theta
// shapes use the kernel's own contraction (per-lane partial sum; value from
// the sum==N / sum==0 / mixed closed forms). Propto drops only when theta
// is INACTIVE (bernoulli has no constant term of its own).
void emit_bernoulli_lpmf(Emitter& em, const stanli::Op& op, int oi,
                         const std::string& id) {
  const int th = op.in[0];
  const int64_t nl = em.len(th);
  const int64_t n = op.n_idata;
  const bool active = em.arg_active(op, 0);
  const bool propto = (op.variant & 0x80u) != 0;
  const bool drop = propto && !active;
  const std::string P = "p" + std::to_string(oi) + "_0";
  em.emit("{ /* op " + std::to_string(oi) + " BERNOULLI_LPMF n=" +
          std::to_string(n) + " */");
  if (active && nl == 1) em.emit("  " + em.temp(P) + " = 0.0;");
  if (drop) {
    em.emit("  " + em.vref(op.out, "0") + " = 0.0;");
    em.emit("}");
    return;
  }
  if (nl == 1) {
    em.emit("  { int sum = 0;");
    em.emit("    for (int k = 0; k < " + std::to_string(n) +
            "; k++) sum += " + id + "[k];");
    em.emit("    const double t = " + em.sv(th) + ";");
    em.emit("    double lp = 0.0;");
    em.emit("    if (sum == " + std::to_string(n) + ") {");
    em.emit("      lp = (double)" + std::to_string(n) + " * log(t);");
    if (active)
      em.emit("      " + em.temp(P) + " = (double)" + std::to_string(n) +
              " / t;");
    em.emit("    } else if (sum == 0) {");
    em.emit("      lp = (double)" + std::to_string(n) + " * log1p(-t);");
    if (active)
      em.emit("      " + em.temp(P) + " = (double)" + std::to_string(n) +
              " / (t - 1.0);");
    em.emit("    } else {");
    em.emit("      lp = (double)sum * log(t) + (double)(" +
            std::to_string(n) + " - sum) * log1p(-t);");
    if (active)
      em.emit("      " + em.temp(P) + " = (double)sum / t + (double)(" +
              std::to_string(n) + " - sum) / (t - 1.0);");
    em.emit("    }");
    em.emit("    " + em.vref(op.out, "0") + " = lp; }");
    em.emit("}");
    return;
  }
  em.emit("  double s = 0.0;");
  em.emit("  for (int k = 0; k < " + std::to_string(n) + "; k++) {");
  em.emit("    const double t = " + em.vref(th, em.len(th) == 1 ? "0" : "k") +
          ";");
  em.emit("    if (" + id + "[k] == 1) { s += log(t);");
  if (active) em.emit("      " + em.temp(P, "k") + " = 1.0 / t;");
  em.emit("    } else { s += log1p(-t);");
  if (active) em.emit("      " + em.temp(P, "k") + " = 1.0 / (t - 1.0);");
  em.emit("    }");
  em.emit("  }");
  em.emit("  " + em.vref(op.out, "0") + " = s;");
  em.emit("}");
}

// OP_BERNOULLI_LOGIT_GLM_LPMF (raw prim bernoulli_logit_glm_lpmf.hpp; the
// runtime kernel records through stan-math). Edge order (X data, alpha
// scalar, beta vector); idata = y[rows] + {rows, cols}. ytheta = signs * (X
// * beta + alpha); then the SAME cutoff-20 saturated-tail select family as
// bernoulli_logit (strict boundaries: value mid on -20 <= z, derivative mid
// on z >= -20). F-7: the transcendental pass rides the vendored kernels
// (block-of-4 + aligned-buffer tail); the GEMV and the X^T*td beta partial
// walk X column-major, mirroring the Eigen maps.
void emit_bernoulli_logit_glm(Emitter& em, const stanli::Op& op, int oi,
                              const std::string& id) {
  if (em.is_internal(op.in[0]))
    reject("bernoulli_logit_glm with region-internal X (v1 scope)");
  const int64_t rows = op.idata[op.n_idata - 2];
  const int64_t cols = op.idata[op.n_idata - 1];
  const int al = op.in[1], be = op.in[2];
  const bool aa = em.arg_needs_partial(op, 1), ab = em.arg_needs_partial(op, 2);
  const std::string ns = std::to_string(rows), cs = std::to_string(cols);
  const std::string pa = "p" + std::to_string(oi) + "_1";
  const std::string pb = "p" + std::to_string(oi) + "_2";
  // Parenthesized X base: vptr is "arena + N" — bare, a subscript on it
  // would re-bind to "arena + (N[...])".
  const std::string xp = "(" + em.vptr(op.in[0]) + ")";
  em.emit("{ /* op " + std::to_string(oi) + " BERNOULLI_LOGIT_GLM_LPMF N=" +
          ns + " D=" + cs + " VEC */");
  em.uses_vecmath = true;
  em.emit("  double yt4[4] __attribute__((aligned(32)));");
  em.emit("  double sg4[4] __attribute__((aligned(32)));");
  em.emit("  double lp4[4] __attribute__((aligned(32)));");
  em.emit("  double td4[4] __attribute__((aligned(32)));");
  em.emit("  const __m256d vzero = _mm256_setzero_pd();");
  em.emit("  const __m256d vone = _mm256_set1_pd(1.0);");
  em.emit("  const __m256d vcut = _mm256_set1_pd(20.0);");
  em.emit("  const __m256d mcut = _mm256_set1_pd(-20.0);");
  em.emit("  double s = 0.0;");
  if (aa) em.emit("  " + em.temp(pa) + " = 0.0;");
  if (ab)
    for (int c = 0; c < cols; ++c)
      em.emit("  " + em.temp(pb, std::to_string(c)) + " = 0.0;");
  em.emit("  int i = 0;");
  em.emit("  for (; i + 3 < " + ns + "; i += 4) {");
  em.emit("    { // GEMV block: ytheta = X * beta + alpha, then signs");
  em.emit("      double ytb[4] = {" + em.sv(al) + ", " + em.sv(al) + ", " +
          em.sv(al) + ", " + em.sv(al) + "};");
  for (int c = 0; c < cols; ++c) {
    em.emit("      { const double* xc = " + em.vptr(op.in[0]) + " + ((size_t)" +
            std::to_string(c) + " * " + ns + ");");
    em.emit("        const double b = " + em.vref(be, std::to_string(c)) + ";");
    em.emit("        ytb[0] += xc[i] * b; ytb[1] += xc[i+1] * b;");
    em.emit("        ytb[2] += xc[i+2] * b; ytb[3] += xc[i+3] * b; }");
  }
  for (int lane = 0; lane < 4; ++lane) {
    em.emit("      sg4[" + std::to_string(lane) + "] = 2.0 * (double)" + id +
            "[i+" + std::to_string(lane) + "] - 1.0;");
    em.emit("      yt4[" + std::to_string(lane) + "] = sg4[" +
            std::to_string(lane) + "] * ytb[" + std::to_string(lane) + "];");
  }
  em.emit("    }");
  em.emit("    { const __m256d yt = _mm256_load_pd(yt4);");
  em.emit("      const __m256d sg = _mm256_load_pd(sg4);");
  em.emit("      const __m256d emn = vexp_pd(_mm256_sub_pd(vzero, yt));");
  em.emit("      const __m256d hi = _mm256_cmp_pd(yt, vcut, _CMP_GT_OQ);");
  em.emit("      const __m256d lo = _mm256_cmp_pd(yt, mcut, _CMP_LT_OQ);");
  em.emit("      const __m256d lpm = _mm256_sub_pd(vzero, vlog1p_pd(emn));");
  em.emit("      const __m256d tdm = _mm256_mul_pd(");
  em.emit("          sg, _mm256_div_pd(emn, _mm256_add_pd(emn, vone)));");
  em.emit("      const __m256d negemn = _mm256_sub_pd(vzero, emn);");
  em.emit("      __m256d lpv = _mm256_blendv_pd(lpm, yt, lo);");
  em.emit("      lpv = _mm256_blendv_pd(lpv, negemn, hi);");
  em.emit("      __m256d tdv = _mm256_blendv_pd(tdm, sg, lo);");
  em.emit("      tdv = _mm256_blendv_pd(tdv, negemn, hi);");
  em.emit("      _mm256_store_pd(lp4, lpv);");
  em.emit("      _mm256_store_pd(td4, tdv);");
  em.emit("    }");
  em.emit("    s += lp4[0]; s += lp4[1]; s += lp4[2]; s += lp4[3];");
  if (aa)
    em.emit("    " + em.temp(pa) + " += td4[0] + td4[1] + td4[2] + td4[3];");
  if (ab)
    for (int c = 0; c < cols; ++c) {
      em.emit("    " + em.temp(pb, std::to_string(c)) + " += td4[0] * " + xp +
              "[((size_t)" + std::to_string(c) + " * " + ns + ") + i]");
      em.emit("        + td4[1] * " + xp + "[((size_t)" +
              std::to_string(c) + " * " + ns + ") + i + 1]");
      em.emit("        + td4[2] * " + xp + "[((size_t)" +
              std::to_string(c) + " * " + ns + ") + i + 2]");
      em.emit("        + td4[3] * " + xp + "[((size_t)" +
              std::to_string(c) + " * " + ns + ") + i + 3];");
    }
  em.emit("  }");
  // tail: same vector code through the aligned buffers, live lanes only.
  em.emit("  if (i < " + ns + ") {");
  em.emit("    const int rem = " + ns + " - i;");
  em.emit("    { double ytb[4] = {0.0, 0.0, 0.0, 0.0};");
  em.emit("      for (int c = 0; c < " + cs + "; c++) {");
  em.emit("        const double* xc = " + em.vptr(op.in[0]) + " + ((size_t)c * " +
          ns + ");");
  em.emit("        const double b = " + em.vref(be, "c") + ";");
  em.emit("        for (int k = 0; k < rem; k++) ytb[k] += xc[i + k] * b;");
  em.emit("      }");
  em.emit("      for (int k = 0; k < 4; k++) {");
  em.emit("        sg4[k] = (k < rem) ? 2.0 * (double)" + id +
          "[i + k] - 1.0 : 1.0;");
  em.emit("        yt4[k] = (k < rem) ? sg4[k] * (ytb[k] + " + em.sv(al) +
          ") : 0.0;");
  em.emit("      }");
  em.emit("    }");
  em.emit("    { const __m256d yt = _mm256_load_pd(yt4);");
  em.emit("      const __m256d sg = _mm256_load_pd(sg4);");
  em.emit("      const __m256d emn = vexp_pd(_mm256_sub_pd(vzero, yt));");
  em.emit("      const __m256d hi = _mm256_cmp_pd(yt, vcut, _CMP_GT_OQ);");
  em.emit("      const __m256d lo = _mm256_cmp_pd(yt, mcut, _CMP_LT_OQ);");
  em.emit("      const __m256d lpm = _mm256_sub_pd(vzero, vlog1p_pd(emn));");
  em.emit("      const __m256d tdm = _mm256_mul_pd(");
  em.emit("          sg, _mm256_div_pd(emn, _mm256_add_pd(emn, vone)));");
  em.emit("      const __m256d negemn = _mm256_sub_pd(vzero, emn);");
  em.emit("      __m256d lpv = _mm256_blendv_pd(lpm, yt, lo);");
  em.emit("      lpv = _mm256_blendv_pd(lpv, negemn, hi);");
  em.emit("      __m256d tdv = _mm256_blendv_pd(tdm, sg, lo);");
  em.emit("      tdv = _mm256_blendv_pd(tdv, negemn, hi);");
  em.emit("      _mm256_store_pd(lp4, lpv);");
  em.emit("      _mm256_store_pd(td4, tdv);");
  em.emit("    }");
  em.emit("    for (int k = 0; k < rem; k++) {");
  em.emit("      s += lp4[k];");
  if (aa) em.emit("      " + em.temp(pa) + " += td4[k];");
  if (ab) {
    em.emit("      for (int c = 0; c < " + cs + "; c++) " +
            em.temp(pb, "c") + " += td4[k] * " + xp +
            "[((size_t)c * " + ns + ") + i + k];");
  }
  em.emit("    }");
  em.emit("  }");
  em.emit("  " + em.vref(op.out, "0") + " = s;");
  em.emit("}");
}
void emit_bernoulli_logit_glm_bwd(Emitter& em, const stanli::Op& op, int oi) {
  (void)oi;
  // X is data (no cell); alpha/beta partials ride the generic density
  // contraction over the stashed partial temps.
  emit_density_bwd(em, op, oi, 3);
}

// F-7 obs-chain fusion (hier_2pl class; F-5's hier_2pl_vec structure): the
// pattern BERN_LOGIT(MUL(GATHER(a), SUB(GATHER(m0), GATHER(m1)))) with
// single-consumer internals emits as ONE loop pair. Forward gathers
// a[i1]/m0[i2]/m1[i3] straight into the nt4/sg4 registers (the five local
// 19200-array round-trips and their spill memcpys vanish); the partials
// still land in the b_p temp. Backward recomputes a/d from the (tiny,
// L1-resident) source arrays — exactly F-5's pass-3 — and scatters the
// chain's adjoints in one pass:
//   db = d_bern * p[i]
//   adj_a_src[i1]   += db * (m0[i2] - m1[i3])
//   adj_m0_src[i2]  += db * a[i1]
//   adj_m1_src[i3]  -= db * a[i1]
// which is bit-identical to the unfused five-op backward (every
// intermediate adjoint cell was single-assignment, so collapsing the chain
// cannot change an accumulation).
void emit_bernoulli_logit_fused(Emitter& em, const stanli::Op& op, int oi,
                                const std::string& id, const ObsChain& c) {
  const stanli::Op& gop_a = em.g.ops[c.ga];
  const stanli::Op& gop_m0 = em.g.ops[c.gm0];
  const stanli::Op& gop_m1 = em.g.ops[c.gm1];
  const int srcA = gop_a.in[0], srcM0 = gop_m0.in[0], srcM1 = gop_m1.in[0];
  const std::string idA = "id" + std::to_string(c.ga);
  const std::string idM0 = "id" + std::to_string(c.gm0);
  const std::string idM1 = "id" + std::to_string(c.gm1);
  const int64_t n = op.n_idata;
  // F-34: the adj temp is consumed by the fused BWD, which writes only
  // the chain SOURCE slots — after the dead-slot compaction th itself
  // has no cells, so `at` keys on th OR any source cell (plain-op shape
  // unchanged: th cells imply the temp either way).
  const bool at = em.arg_needs_partial(op, 0) ||
                  (!em.aref_adj(srcA, "0").empty()) ||
                  (!em.aref_adj(srcM0, "0").empty()) ||
                  (!em.aref_adj(srcM1, "0").empty());
  const std::string P = "b" + std::to_string(oi);
  em.emit("{ /* op " + std::to_string(oi) + " BERNOULLI_LOGIT_LPMF n=" +
          std::to_string(n) + " OBS-FUSED (ops " + std::to_string(c.ga) +
          "," + std::to_string(c.gm0) + "," + std::to_string(c.gm1) + "," +
          std::to_string(c.sub) + "," + std::to_string(c.mul) + ") */");
  em.uses_vecmath = true;
  em.emit("  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int i = 0;");
  em.emit("  double nt4[4] __attribute__((aligned(32)));");
  em.emit("  double sg4[4] __attribute__((aligned(32)));");
  em.emit("  double lp4[4] __attribute__((aligned(32)));");
  em.emit("  double ad4[4] __attribute__((aligned(32)));");
  em.emit("  const __m256d vzero = _mm256_setzero_pd();");
  em.emit("  const __m256d vone = _mm256_set1_pd(1.0);");
  em.emit("  const __m256d vcut = _mm256_set1_pd(20.0);");
  em.emit("  const __m256d mcut = _mm256_set1_pd(-20.0);");
  em.emit("  for (; i + 3 < " + std::to_string(n) + "; i += 4) {");
  for (int lane = 0; lane < 4; ++lane) {
    const std::string li = "i+" + std::to_string(lane);
    em.emit("    { const double aa = " + em.vref(srcA, idA + "[" + li + "]") +
            ";");
    em.emit("      const double dd = " + em.vref(srcM0, idM0 + "[" + li + "]") +
            " - " + em.vref(srcM1, idM1 + "[" + li + "]") + ";");
    em.emit("      const double sg = (double)(" + id + "[" + li +
            "] ? 1 : -1);");
    em.emit("      sg4[" + std::to_string(lane) + "] = sg;");
    em.emit("      nt4[" + std::to_string(lane) + "] = sg * (aa * dd); }");
  }
  em.emit("    {");
  em.emit("      const __m256d nth = _mm256_load_pd(nt4);");
  em.emit("      const __m256d sg = _mm256_load_pd(sg4);");
  em.emit("      const __m256d emn = vexp_pd(_mm256_sub_pd(vzero, nth));");
  em.emit("      const __m256d hi = _mm256_cmp_pd(nth, vcut, _CMP_GT_OQ);");
  em.emit("      const __m256d lo = _mm256_cmp_pd(nth, mcut, _CMP_LT_OQ);");
  em.emit("      const __m256d lpm = _mm256_sub_pd(vzero, vlog1p_pd(emn));");
  em.emit("      const __m256d adjm = _mm256_mul_pd(");
  em.emit("          sg, _mm256_div_pd(emn, _mm256_add_pd(emn, vone)));");
  em.emit("      const __m256d negemn = _mm256_sub_pd(vzero, emn);");
  em.emit("      __m256d lpv = _mm256_blendv_pd(lpm, nth, lo);");
  em.emit("      lpv = _mm256_blendv_pd(lpv, negemn, hi);");
  em.emit("      __m256d adjv = _mm256_blendv_pd(adjm, sg, lo);");
  em.emit("      adjv = _mm256_blendv_pd(adjv, negemn, hi);");
  em.emit("      _mm256_store_pd(lp4, lpv);");
  em.emit("      _mm256_store_pd(ad4, adjv);");
  em.emit("    }");
  em.emit("    s0 += lp4[0]; s1 += lp4[1]; s2 += lp4[2]; s3 += lp4[3];");
  if (at) {
    em.emit("    " + em.temp(P + "_p", "i+0") + " = ad4[0];");
    em.emit("    " + em.temp(P + "_p", "i+1") + " = ad4[1];");
    em.emit("    " + em.temp(P + "_p", "i+2") + " = ad4[2];");
    em.emit("    " + em.temp(P + "_p", "i+3") + " = ad4[3];");
  }
  em.emit("  }");
  em.emit("  if (i < " + std::to_string(n) + ") {");
  em.emit("    const int rem = " + std::to_string(n) + " - i;");
  for (int lane = 0; lane < 4; ++lane) {
    const std::string li = "i+" + std::to_string(lane);
    em.emit("    nt4[" + std::to_string(lane) + "] = (" +
            std::to_string(lane) + " < rem)");
    em.emit("        ? (double)(" + id + "[" + li + "] ? 1 : -1) * (" +
            em.vref(srcA, idA + "[" + li + "]") + " * (" +
            em.vref(srcM0, idM0 + "[" + li + "]") + " - " +
            em.vref(srcM1, idM1 + "[" + li + "]") + ")) : 0.0;");
    em.emit("    sg4[" + std::to_string(lane) + "] = (" +
            std::to_string(lane) + " < rem) ? (double)(" + id + "[" + li +
            "] ? 1 : -1) : 1.0;");
  }
  em.emit("    {");
  em.emit("      const __m256d nth = _mm256_load_pd(nt4);");
  em.emit("      const __m256d sg = _mm256_load_pd(sg4);");
  em.emit("      const __m256d emn = vexp_pd(_mm256_sub_pd(vzero, nth));");
  em.emit("      const __m256d hi = _mm256_cmp_pd(nth, vcut, _CMP_GT_OQ);");
  em.emit("      const __m256d lo = _mm256_cmp_pd(nth, mcut, _CMP_LT_OQ);");
  em.emit("      const __m256d lpm = _mm256_sub_pd(vzero, vlog1p_pd(emn));");
  em.emit("      const __m256d adjm = _mm256_mul_pd(");
  em.emit("          sg, _mm256_div_pd(emn, _mm256_add_pd(emn, vone)));");
  em.emit("      const __m256d negemn = _mm256_sub_pd(vzero, emn);");
  em.emit("      __m256d lpv = _mm256_blendv_pd(lpm, nth, lo);");
  em.emit("      lpv = _mm256_blendv_pd(lpv, negemn, hi);");
  em.emit("      __m256d adjv = _mm256_blendv_pd(adjm, sg, lo);");
  em.emit("      adjv = _mm256_blendv_pd(adjv, negemn, hi);");
  em.emit("      _mm256_store_pd(lp4, lpv);");
  em.emit("      _mm256_store_pd(ad4, adjv);");
  em.emit("    }");
  em.emit("    double s = 0.0;");
  em.emit("    for (int k = 0; k < rem; k++) s += lp4[k];");
  if (at)
    em.emit("    for (int k = 0; k < rem; k++) " + em.temp(P + "_p", "i+k") +
            " = ad4[k];");
  em.emit("    " + em.vref(op.out, "0") + " = (((s0 + s1) + s2) + s3) + s;");
  em.emit("  } else {");
  em.emit("    " + em.vref(op.out, "0") + " = ((s0 + s1) + s2) + s3;");
  em.emit("  }");
  em.emit("}");
}

void emit_bernoulli_logit_fused_bwd(Emitter& em, const stanli::Op& op, int oi,
                                    const ObsChain& c) {
  const stanli::Op& gop_a = em.g.ops[c.ga];
  const stanli::Op& gop_m0 = em.g.ops[c.gm0];
  const stanli::Op& gop_m1 = em.g.ops[c.gm1];
  const int srcA = gop_a.in[0], srcM0 = gop_m0.in[0], srcM1 = gop_m1.in[0];
  const std::string idA = "id" + std::to_string(c.ga);
  const std::string idM0 = "id" + std::to_string(c.gm0);
  const std::string idM1 = "id" + std::to_string(c.gm1);
  const int64_t n = op.n_idata;
  const std::string P = "b" + std::to_string(oi);
  const bool aA = !em.aref_adj(srcA, "0").empty();
  const bool aM0 = !em.aref_adj(srcM0, "0").empty();
  const bool aM1 = !em.aref_adj(srcM1, "0").empty();
  if (!aA && !aM0 && !aM1) return;
  em.emit("{ /* BERNOULLI_LOGIT OBS-FUSED bwd (chain " + std::to_string(c.mul) +
          ") */");
  em.emit("  const double d = " + em.aref_adj(op.out, "0") + " + 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) {");
  em.emit("    const int i1 = " + idA + "[i];");
  em.emit("    const int i2 = " + idM0 + "[i];");
  em.emit("    const int i3 = " + idM1 + "[i];");
  em.emit("    const double db = d * " + em.temp(P + "_p", "i") + ";");
  em.emit("    const double aa = " + em.vref(srcA, "i1") + ";");
  em.emit("    const double dd = " + em.vref(srcM0, "i2") + " - " +
          em.vref(srcM1, "i3") + ";");
  if (aA) em.emit("    " + em.aref_adj(srcA, "i1") + " += db * dd;");
  if (aM0) em.emit("    " + em.aref_adj(srcM0, "i2") + " += db * aa;");
  if (aM1) em.emit("    " + em.aref_adj(srcM1, "i3") + " -= db * aa;");
  em.emit("  }");
  em.emit("}");
}

// ---------------------------------------------------------------------------
// Per-op scratch temporaries.
// ---------------------------------------------------------------------------
void register_temps(const stanli::Graph& g, const stanli::Op& op, int oi,
                    const Emitter& em, RegionPlan& p, int64_t& off) {
  using namespace stanli;
  auto add = [&](const std::string& nm, int64_t len) {
    p.temp_off[nm] = off;
    p.temp_len[nm] = len;
    off += len;
  };
  switch (op.opcode) {
    case OP_CONSTRAIN_LOWER:
      add("e" + std::to_string(oi), g.slots[op.in[0]].len);
      break;
    case OP_NORMAL_LPDF:
    case OP_CAUCHY_LPDF:
      for (int k = 0; k < 3; ++k)
        if (em.arg_needs_partial(op, k))
          add("p" + std::to_string(oi) + "_" + std::to_string(k),
              g.slots[op.in[k]].len);
      break;
    case OP_STUDENT_T_LPDF:
      for (int k = 0; k < 4; ++k)
        if (k != 1 && em.arg_needs_partial(op, k))
          add("p" + std::to_string(oi) + "_" + std::to_string(k),
              g.slots[op.in[k]].len);
      break;
    case OP_EXPONENTIAL_LPDF:
      for (int k = 0; k < 2; ++k)
        if (em.arg_needs_partial(op, k))
          add("p" + std::to_string(oi) + "_" + std::to_string(k),
              g.slots[op.in[k]].len);
      break;
    case OP_NORMAL_ID_GLM_LPDF:
      add("y" + std::to_string(oi), op.idata[0]);
      add("q" + std::to_string(oi), 1);
      break;
    case OP_MULTI_NORMAL_CHOL_LPDF: {
      const int n = op.idata[0];
      const std::string P = "m" + std::to_string(oi);
      add(P + "_d", n);
      add(P + "_h", n);
      add(P + "_s", n);
      if (em.arg_needs_partial(op, 0)) add(P + "_p0", n);
      if (em.arg_needs_partial(op, 1)) add(P + "_p1", n);
      if (em.arg_needs_partial(op, 2)) {
        add(P + "_il", n * n);
        add(P + "_p2", n * n);
      }
      break;
    }
    case OP_LKJ_CORR_CHOL_LPDF:
      if (em.arg_needs_partial(op, 0))
        add("k" + std::to_string(oi) + "_p", op.idata[0]);
      break;
    case OP_BERNOULLI_LOGIT_LPMF:
      // F-34: for an obs-chain head the adj temp feeds the FUSED bwd,
      // which reads it whenever any chain SOURCE has an adjoint cell —
      // th's own cells are gone with the dead-slot compaction, so gate
      // on th OR the sources (plain ops keep the old condition exactly).
      if (em.arg_needs_partial(op, 0) ||
          (p.obs_chains.count(oi) && [&] {
             const ObsChain& c = p.obs_chains.at(oi);
             for (int f : {c.ga, c.gm0, c.gm1}) {
               const int s = g.ops[f].in[0];
               const bool cell = em.is_internal(s)
                                     ? p.iadj_off.count(s) != 0
                                     : em.L.has_adj(s);
               if (cell) return true;
             }
             return false;
           }()))
        add("b" + std::to_string(oi) + "_p", op.n_idata);
      break;
    case OP_CONSTRAIN_LU:
      add("c" + std::to_string(oi) + "_il", g.slots[op.in[0]].len);
      break;
    case OP_BERNOULLI_LPMF:
      if (em.arg_needs_partial(op, 0))
        add("p" + std::to_string(oi) + "_0", g.slots[op.in[0]].len);
      break;
    case OP_BERNOULLI_LOGIT_GLM_LPMF: {
      const int64_t cols = op.idata[op.n_idata - 1];
      if (em.arg_needs_partial(op, 1)) add("p" + std::to_string(oi) + "_1", 1);
      if (em.arg_needs_partial(op, 2))
        add("p" + std::to_string(oi) + "_2", cols);
      break;
    }
    default:
      break;
  }
}

// ---------------------------------------------------------------------------
// Whole-region emission.
// ---------------------------------------------------------------------------
std::string emit_region_c(const stanli::Graph& g, const Layout& L,
                          RegionPlan& p, const std::set<int>& fill_slots,
                          const std::vector<std::string>& idata_names,
                          const std::map<std::string, std::vector<int>>& idatas,
                          bool direct = false, bool* used_vecmath = nullptr) {
  Emitter em{g, L, p, fill_slots, ""};
  em.direct = direct;
  const std::string fname = "fortk_r_" + p.key;
  std::string out;
  out += "/* fortk T1-region emitted — ops [" + std::to_string(p.op_begin) +
         "," + std::to_string(p.op_end) + ") key=" + p.key +
         (direct ? " DIRECT" : "") + " */\n";
  std::string prelude = "#include <math.h>\n#include <string.h>\n\n";
  prelude += "static const double NEG_LOG_SQRT_TWO_PI = -0.918938533204672741780329736406;\n";
  prelude += "static const double LOG_PI = 1.14472988584940017414342735135;\n";
  prelude += "static const double LOG_SQRT_PI = 0.572364942924700087071713675675;\n";
  prelude += "static const double LOG_TWO = 0.693147180559945309417232121458;\n\n";
  std::string mid;
  for (const auto& [nm, arr] : idatas) {
    mid += "static const int " + nm + "[" + std::to_string(arr.size()) + "] = {";
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i % 24 == 0) mid += "\n ";
      mid += std::to_string(arr[i]) + ",";
    }
    mid += "\n};\n";
  }
  if (direct) {
    // Per-fill data arrays (named by value-arena offset; global so the tool
    // can dlsym them — static symbols stay local). The tool installs the
    // dataset at load via dlsym + memcpy, keeping the artifact keyed on
    // structure only (F-4 cache doctrine). Unreferenced fills (unused data
    // columns) survive because they are externally visible.
    for (int s : fill_slots) {
      const int64_t l = g.slots[s].len;
      mid += "double fortk_D" + std::to_string(L.off[s]) + "[" +
             std::to_string(l < 1 ? 1 : l) + "];\n";
    }
  }
  mid += "\n";

  // ---- forward ----
  em.fwd_mode = true;
  for (int s : p.snap)
    em.emit("memcpy(S + " + std::to_string(p.snap_off[s]) + ", arena + " +
            std::to_string(L.off[s]) + ", sizeof(double) * " +
            std::to_string(g.slots[s].len) + ");");
  for (int oi = p.op_begin; oi < p.op_end; ++oi) {
    if (p.fused_away.count(oi)) continue;  // emitted inside the fused loop
    const stanli::Op& op = g.ops[oi];
    using namespace stanli;
    switch (op.opcode) {
      case OP_CONSTRAIN_LOWER: emit_constrain_lower(em, op, oi); break;
      case OP_CONSTRAIN_CHOL_CORR: emit_constrain_chol_corr(em, op, oi); break;
      case OP_FMA: emit_fma(em, op); break;
      case OP_ADD: emit_binop(em, op, oi, 0); break;
      case OP_SUB: emit_binop(em, op, oi, 1); break;
      case OP_MUL: emit_binop(em, op, oi, 2); break;
      case OP_ADD_N: emit_add_n(em, op, oi); break;
      case OP_SLICE: emit_slice(em, op, oi); break;
      case OP_INDEX: emit_index(em, op, oi); break;
      case OP_GATHER: emit_gather(em, op, oi, idata_names[oi]); break;
      case OP_DIAG_MATRIX: emit_diag_matrix(em, op, oi); break;
      case OP_GEMM: emit_gemm(em, op, oi); break;
      case OP_NORMAL_LPDF: emit_normal_lpdf(em, op, oi); break;
      case OP_CAUCHY_LPDF: emit_cauchy_lpdf(em, op, oi); break;
      case OP_STUDENT_T_LPDF: emit_student_t_lpdf(em, op, oi); break;
      case OP_EXPONENTIAL_LPDF: emit_exponential_lpdf(em, op, oi); break;
      case OP_NORMAL_ID_GLM_LPDF: emit_normal_id_glm(em, op, oi); break;
      case OP_MULTI_NORMAL_CHOL_LPDF: emit_mvn_chol(em, op, oi); break;
      case OP_LKJ_CORR_CHOL_LPDF: emit_lkj_chol(em, op, oi); break;
      case OP_BERNOULLI_LOGIT_LPMF:
        if (p.obs_chains.count(oi))
          emit_bernoulli_logit_fused(em, op, oi, idata_names[oi],
                                     p.obs_chains.at(oi));
        else
          emit_bernoulli_logit(em, op, oi, idata_names[oi]);
        break;
      case OP_SET_INDEX: emit_set_index(em, op, oi); break;
      case OP_SET_INDEX_INPLACE: emit_set_index_inplace(em, op, oi); break;
      case OP_SET_SLICE: emit_set_slice(em, op, oi, false); break;
      case OP_SET_SLICE_INPLACE: emit_set_slice(em, op, oi, true); break;
      case OP_CONSTRAIN_LU: emit_constrain_lu(em, op, oi); break;
      case OP_BERNOULLI_LPMF:
        emit_bernoulli_lpmf(em, op, oi, idata_names[oi]);
        break;
      case OP_BERNOULLI_LOGIT_GLM_LPMF:
        emit_bernoulli_logit_glm(em, op, oi, idata_names[oi]);
        break;
      default: reject("emit fwd unreachable");
    }
  }
  // Spill temps (partials + bwd-referenced values) to scratch. Region ABI
  // only — the direct fn is one scope, so its backward reads the temps and
  // value locals directly and there is nothing to spill.
  if (!direct) {
    for (const auto& [nm, tlen] : p.temp_off) {
      const int64_t toff = tlen;
      (void)toff;
      const int64_t l = p.temp_len.at(nm);
      if (l <= 1)
        em.emit("S[" + std::to_string(tlen) + "] = t" + std::to_string(tlen) +
                "[0];");
      else
        em.emit("memcpy(S + " + std::to_string(tlen) + ", t" +
                std::to_string(tlen) + ", sizeof(double) * " +
                std::to_string(l) + ");");
    }
  }
  // Debug: spill internal values to the arena so the slot-diff dump can
  // see them (pure stores, semantics unchanged). Region mode only — the
  // direct fn has no arena.
  if (!direct && std::getenv("FORTK_DEBUG_SPILL")) {
    for (int sl : p.internal) {
      const int64_t l = g.slots[sl].len;
      if (l == 1)
        em.emit("arena[" + std::to_string(L.off[sl]) + "] = v" +
                std::to_string(p.val_off[sl]) + ";");
      else
        em.emit("memcpy(arena + " + std::to_string(L.off[sl]) + ", v" +
                std::to_string(p.val_off[sl]) + ", sizeof(double) * " +
                std::to_string(l) + ");");
    }
  }
  // Spill the backward-referenced internal values to scratch (region ABI
  // only; see above).
  if (!direct) {
    for (int s : p.bwd_val_snap) {
      const int64_t so = p.ivsnap_off[s];
      if (g.slots[s].len == 1)
        em.emit("S[" + std::to_string(so) + "] = v" +
                std::to_string(p.val_off[s]) + ";");
      else
        em.emit("memcpy(S + " + std::to_string(so) + ", v" +
                std::to_string(p.val_off[s]) + ", sizeof(double) * " +
                std::to_string(g.slots[s].len) + ");");
    }
  }
  std::string fwd_decls;
  for (int s : p.internal) {
    const int64_t l = g.slots[s].len;
    fwd_decls += "  double v" + std::to_string(p.val_off[s]) +
                 (l > 1 ? ("[" + std::to_string(l) + "]") : "") + ";\n";
  }
  for (const auto& [nm, toff] : p.temp_off) {
    const int64_t l = p.temp_len.at(nm);
    fwd_decls += "  double t" + std::to_string(p.temp_off.at(nm)) + "[" +
                 std::to_string(l < 1 ? 1 : l) + "];\n";
    (void)toff;
  }
  const std::string fwd_body = em.body;
  em.body.clear();

  // ---- backward ----
  em.fwd_mode = false;
  // F-25: seed every internal-adjoint slot as needing zeroed cells; the
  // instrumented bwd emitters below convert their slot's FIRST write to a
  // plain store ("="), which erases the slot from la_zero. Ops whose bwd
  // emitter is NOT instrumented (or fused into another op's bwd) pre-mark
  // their inputs keep-zero so no later-converted first write can wipe an
  // earlier unconverted accumulation; if anything keeps zeros the la
  // memset is emitted and every conversion stays exact (stores onto 0).
  em.la_seed_all();
  for (int oi = p.op_begin; oi < p.op_end; ++oi) {
    const stanli::Op& op = g.ops[oi];
    using namespace stanli;
    const bool instrumented =
        !p.fused_away.count(oi) &&
        (op.opcode == OP_CONSTRAIN_LOWER || op.opcode == OP_FMA ||
         op.opcode == OP_ADD_N || op.opcode == OP_INDEX ||
         op.opcode == OP_NORMAL_LPDF || op.opcode == OP_CAUCHY_LPDF ||
         op.opcode == OP_STUDENT_T_LPDF || op.opcode == OP_EXPONENTIAL_LPDF ||
         op.opcode == OP_BERNOULLI_LPMF || op.opcode == OP_NORMAL_ID_GLM_LPDF);
    if (!instrumented)
      for (int k = 0; k < op.n_in; ++k) em.la_zero_needed(op.in[k]);
  }
  for (int oi = p.op_end; oi-- > p.op_begin;) {
    if (p.fused_away.count(oi)) continue;  // emitted inside the fused bwd
    const stanli::Op& op = g.ops[oi];
    using namespace stanli;
    switch (op.opcode) {
      case OP_CONSTRAIN_LOWER: emit_constrain_lower_bwd(em, op, oi); break;
      case OP_CONSTRAIN_CHOL_CORR: emit_constrain_chol_corr_bwd(em, op, oi); break;
      case OP_FMA: emit_fma_bwd(em, op); break;
      case OP_ADD: emit_binop_bwd(em, op, 0); break;
      case OP_SUB: emit_binop_bwd(em, op, 1); break;
      case OP_MUL: emit_binop_bwd(em, op, 2); break;
      case OP_ADD_N: emit_add_n_bwd(em, op); break;
      case OP_SLICE: emit_slice_bwd(em, op); break;
      case OP_INDEX: emit_index_bwd(em, op); break;
      case OP_GATHER: emit_gather_bwd(em, op, idata_names[oi]); break;
      case OP_DIAG_MATRIX: emit_diag_matrix_bwd(em, op); break;
      case OP_GEMM: emit_gemm_bwd(em, op); break;
      case OP_NORMAL_LPDF:
      case OP_CAUCHY_LPDF: emit_density_bwd(em, op, oi, 3); break;
      case OP_STUDENT_T_LPDF: emit_density_bwd(em, op, oi, 4); break;
      case OP_EXPONENTIAL_LPDF: emit_density_bwd(em, op, oi, 2); break;
      case OP_NORMAL_ID_GLM_LPDF: emit_normal_id_glm_bwd(em, op, oi); break;
      case OP_MULTI_NORMAL_CHOL_LPDF: emit_mvn_chol_bwd(em, op, oi); break;
      case OP_LKJ_CORR_CHOL_LPDF: emit_lkj_chol_bwd(em, op, oi); break;
      case OP_BERNOULLI_LOGIT_LPMF:
        if (p.obs_chains.count(oi))
          emit_bernoulli_logit_fused_bwd(em, op, oi, p.obs_chains.at(oi));
        else
          emit_bernoulli_logit_bwd(em, op, oi, idata_names[oi]);
        break;
      case OP_SET_INDEX: emit_set_index_bwd(em, op); break;
      case OP_SET_INDEX_INPLACE: emit_set_index_inplace_bwd(em, op); break;
      case OP_SET_SLICE: emit_set_slice_bwd(em, op, false); break;
      case OP_SET_SLICE_INPLACE: emit_set_slice_bwd(em, op, true); break;
      case OP_CONSTRAIN_LU: emit_constrain_lu_bwd(em, op, oi); break;
      case OP_BERNOULLI_LPMF: emit_density_bwd(em, op, oi, 1); break;
      case OP_BERNOULLI_LOGIT_GLM_LPMF:
        emit_bernoulli_logit_glm_bwd(em, op, oi);
        break;
      default: reject("emit bwd unreachable");
    }
  }
  const std::string bwd_body = em.body;

  // Assemble: prelude first, and only now that every emitter has run is
  // em.uses_vecmath final — the vendored-kernel include rides along exactly
  // when the body calls into it.
  if (em.uses_vecmath) prelude = "#include \"vecmath.h\"\n" + prelude;
  if (used_vecmath) *used_vecmath = em.uses_vecmath;
  out = out + prelude + mid;

  if (!direct) {
    out += "void " + fname + "_fwd(double* restrict arena, double* restrict S) {\n";
    out += fwd_decls;
    out += fwd_body + "}\n\n";
    out += "void " + fname + "_bwd(double* restrict arena, double* restrict adj, double* restrict S) {\n";
    if (p.iadj_len > 0) {
      out += "  double la[" + std::to_string(p.iadj_len) + "];\n";
      if (em.la_must_zero())
        out += "  memset(la, 0, sizeof(double) * " +
               std::to_string(p.iadj_len) + ");\n";
    }
    out += bwd_body + "}\n";
  } else {
    // F-4b: the whole graph in ONE call — forward sweep, adjoint memset +
    // seed (the seed is folded into the accessor: the result cell reads as
    // the literal 1.0 the executor plants), reverse sweep, harvest. No
    // dispatch, no ctx, no arena — the single scope lets the compiler keep
    // the fwd->bwd spill values in registers.
    out += "void fortk_grad_direct(const double* restrict params, int nparams, "
           "double* restrict grad_out, double* restrict logp_out) {\n";
    out += "  if (nparams != " + std::to_string(L.n_params) +
           ") { *logp_out = -1.0/0.0; return; }\n";
    out += fwd_decls;
    out += "  double ga[" + std::to_string(L.n_params) + "];\n";
    if (p.iadj_len > 0)
      out += "  double la[" + std::to_string(p.iadj_len) + "];\n";
    out += "  double res = 0.0;\n";
    out += fwd_body;
    out += "  *logp_out = res;\n";
    out += "  memset(ga, 0, sizeof ga);\n";
    if (p.iadj_len > 0 && em.la_must_zero())
      out += "  memset(la, 0, sizeof la);\n";
    out += bwd_body;
    out += "  memcpy(grad_out, ga, sizeof ga);\n";
    out += "}\n";
  }
  return out;
}

// ---------------------------------------------------------------------------
// Content hash for the emit cache.
// ---------------------------------------------------------------------------
constexpr uint64_t fnv(uint64_t h, const void* data, size_t n) {
  const unsigned char* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}
uint64_t hash_u64(uint64_t h, uint64_t v) { return fnv(h, &v, sizeof v); }

std::string region_key(const stanli::Graph& g, const RegionPlan& p,
                       const Layout& L, const std::string& version,
                       const std::string& flags) {
  uint64_t h = 1469598103934665603ull;
  h = fnv(h, version.c_str(), version.size());
  h = fnv(h, flags.c_str(), flags.size());
  h = hash_u64(h, p.op_end - p.op_begin);
  for (int oi = p.op_begin; oi < p.op_end; ++oi) {
    const stanli::Op& op = g.ops[oi];
    h = hash_u64(h, op.opcode);
    h = hash_u64(h, op.variant);
    h = hash_u64(h, op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      h = hash_u64(h, g.slots[op.in[k]].len);
      h = hash_u64(h, g.slots[op.in[k]].is_param ? 1 : 0);
    }
    h = hash_u64(h, g.slots[op.out].len);
    h = hash_u64(h, op.out2 >= 0 ? g.slots[op.out2].len : -1LL);
    h = hash_u64(h, op.n_idata);
    if (op.n_idata > 0) h = fnv(h, op.idata, sizeof(int) * op.n_idata);
  }
  h = hash_u64(h, p.live_in.size());
  for (int s : p.live_in) {
    h = hash_u64(h, L.off[s]);
    h = hash_u64(h, L.adj_off[s]);
    h = hash_u64(h, g.slots[s].len);
    h = hash_u64(h, std::find(p.snap.begin(), p.snap.end(), s) != p.snap.end()
                       ? 1
                       : 0);
  }
  h = hash_u64(h, p.live_out.size());
  for (int s : p.live_out) {
    h = hash_u64(h, L.off[s]);
    h = hash_u64(h, L.adj_off[s]);
    h = hash_u64(h, g.slots[s].len);
  }
  char buf[32];
  std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)h);
  return buf;
}

// F-7 (T2): where the vendored vecmath.{h,c} kernels live. Build-time
// definition (CMake bakes the absolute source path); env override first.
std::string vecmath_dir() {
  if (const char* e = std::getenv("FORTK_VECMATH_DIR")) return e;
#ifdef FORTK_VECMATH_DIR
  return FORTK_VECMATH_DIR;
#else
  return ".";
#endif
}

// One clang invocation, possibly including the vecmath TU. popen returns
// after fork, so up to four of these run concurrently without threads
// (compile_pool below); reading to EOF + pclose reaps the child.
struct CompileJob {
  std::string cfile, so, display_out;
  FILE* fp = nullptr;
  double t0 = 0;
};

CompileJob launch_compile(const std::string& cc, const std::string& cfile,
                          const std::string& so, bool with_vecmath) {
  CompileJob j;
  j.cfile = cfile;
  j.so = so;
  std::string cmd = cc + " -std=c99 -O2 -march=native -ffp-contract=off " +
                    "-fPIC -shared ";
  if (with_vecmath) cmd += "-I'" + vecmath_dir() + "' ";
  cmd += "'" + cfile + "' ";
  if (with_vecmath) cmd += "'" + vecmath_dir() + "/vecmath.c' ";
  cmd += "-lm -o '" + so + "' 2>&1";
  j.t0 = now_s();
  j.fp = ::popen(cmd.c_str(), "r");
  return j;
}

// Rolling window of concurrent clangs, <= 4 jobs (F-7 cold-compile gate:
// per-region files were already separate; parallelism is the missing lever).
struct CompilePool {
  std::vector<CompileJob> running;
  double total = 0;
  int max_jobs = 4;

  void submit(const std::string& cc, const std::string& cfile,
              const std::string& so, bool vm) {
    if ((int)running.size() >= max_jobs) finish_one();
    running.push_back(launch_compile(cc, cfile, so, vm));
  }
  void finish_one() {
    CompileJob j = running.front();
    running.erase(running.begin());
    if (!j.fp) reject("popen(clang)");
    char buf[4096];
    size_t n;
    while ((n = ::fread(buf, 1, sizeof buf, j.fp)) > 0) j.display_out.append(buf, n);
    const int rc = ::pclose(j.fp);
    const double dt = now_s() - j.t0;
    total += dt;
    if (rc != 0) {
      std::fprintf(stderr, "%s", j.display_out.c_str());
      reject("clang failed rc=" + std::to_string(rc) + " on " + j.cfile);
    }
  }
  void drain() {
    while (!running.empty()) finish_one();
  }
};

double compile_so(const std::string& cc, const std::string& cfile,
                  const std::string& so, bool with_vecmath = false) {
  CompilePool pool;
  pool.submit(cc, cfile, so, with_vecmath);
  pool.drain();
  return pool.total;
}

// F-31 (ii)+(iii): names the compile path the run took, for the per-fit
// decomposition ("embedded" = the OCaml object linked into this binary,
// "subprocess" = the historical popen of deps/stanc3/stanc).
std::string g_stanc_mode = "subprocess";

#ifdef STANLI_EMBED_STANC
extern "C" char* stanli_stanc_tmir(const char* stan_code);
extern "C" void stanli_stanc_free(char* p);
#endif

std::string run_stanc(const std::string& stan) {
  const char* env = std::getenv("FORTK_STANC");
#ifdef STANLI_EMBED_STANC
  // F-31 (ii): the embedded compiler wins unless FORTK_STANC names an
  // explicit binary (stanli_run's convention), killing the ~20 ms/fit
  // subprocess the F-14 c-warm decomposition found. On an embedded
  // failure fall through to the unchanged subprocess path so a compiler
  // bug cannot take the tool down.
  if (env == nullptr) {
    const std::string src = slurp(stan.c_str());
    char* res = stanli_stanc_tmir(src.c_str());
    const std::string out(res ? res : "");
    if (res) stanli_stanc_free(res);
    if (out.compare(0, 2, "OK") == 0 && out.size() > 2) {
      g_stanc_mode = "embedded";
      return out.substr(2);
    }
    std::fprintf(stderr,
                 "fortk_t1r: stanc_embed failed (%.120s), falling back to "
                 "subprocess\n",
                 out.c_str());
  }
#endif
  std::string stanc = env ? env : "deps/stanc3/stanc";
  std::string cmd = stanc + " --O1 --debug-optimized-mir '" + stan + "'";
  FILE* fp = ::popen(cmd.c_str(), "r");
  if (!fp) reject("popen(stanc)");
  std::string out;
  char buf[65536];
  size_t n;
  while ((n = ::fread(buf, 1, sizeof buf, fp)) > 0) out.append(buf, n);
  if (::pclose(fp) != 0 || out.empty()) reject("stanc failed");
  return out;
}

// ---------------------------------------------------------------------------
// fortk F-22 (ii): the lean NUTS sampling loop (--lean, default OFF).
//
// The F-22 (i) attribution of the remaining esnc transition (36,913
// callgrind Ir at the F-17/F-19 tip) found it diffuse: Eigen state copies
// 26.3% + cwise/dot kernels 17.6% + base_nuts tree glue 15.2%, none of it
// reachable by another F-17-style byte-identity lever (the pre-stated
// decision rule sent the session here). This driver replaces the SAMPLING
// half of the loop with a flat-array mirror of the same algorithm: no
// ps_point, no Eigen temporaries, no gradient wrapper — points are one
// contiguous [q|p|g] block (a state copy is a single memcpy), momentum ops
// are single-pass hand loops, and the potential-gradient call goes
// executor-to-executor (params in, raw doubles out).
//
// Warmup runs through the UNCHANGED stock loop (stanli's
// adapt_diag_e_nuts_direct with a verbatim replica of run_nuts's prologue:
// same create_rng, same initialize, same DA + Welford windows), then hands
// the frozen (stepsize, diag metric, evaluated chain state) to the lean
// phase. Why not lean-from-start: adaptation correctness is the riskiest
// thing to reimplement — a subtly wrong dual-averaging or window schedule
// poisons every downstream draw, a far worse failure than a stock-speed
// warmup — and starting the lean phase from exactly arm C's adapted state
// makes the statistical gate a comparison of the sampling loop alone.
//
// NOT bitwise with arm C, by charter: hand loops vs Eigen kernels differ
// in last-ulp accumulation, which flips multinomial else-branches and
// reorders the draw stream. The gate is statistical equivalence (ESS,
// R-hat, divergences, 3 seeds) plus wall and Ir. RNG protocol mirrors
// stock's conditional draw sites (uniforms only where stock draws them),
// same distributions, same element order.
// ---------------------------------------------------------------------------
namespace fortk_f22 {

// fortk F-32 (the gradient-call boundary): the seam. When non-null, every
// LeanNuts potential evaluation calls fortk_grad_direct(params, n, g, &v)
// — the WHOLE graph in one C call — instead of Executor::gradient(),
// whose per-eval packing (adjoint-arena memset, fwd/bwd dispatch-vector
// walk, region_fwd/region_bwd ctx glue, result harvest, grad memcpy) is
// 9.5-10.2% of the esnc/esc-class arena-run Ir (F-32 step-1 attribution).
// F-4b proved the direct fn returns IDENTICAL doubles to the executor on
// single-region graphs, so the lean draws are bitwise unchanged. Set by
// main ONLY when the carve is exactly one region AND --lean-direct was
// given; null everywhere else (--lean / --lean-arena alone / default) so
// those paths stay byte-identical by construction. File-scope on purpose:
// every lean-loop driver inherits it without signature churn (--sample's
// lean arms now; F-31's --fits --lean run_lean_chains after the merge).
using FortkGradDirect = void (*)(const double*, int, double*, double*);
FortkGradDirect g_lean_direct_fn = nullptr;

// Verbatim replica of runtime/src/initialize.hpp's initialize_point with
// FixedInitPolicy::Validate — the header is src-local so the tool cannot
// include it; the body is copied statement for statement (same
// distribution type, same draw order, same acceptance) so the warmup half
// is byte-identical to run_nuts's.
template <typename RNG>
void lean_initialize_point(stanli::Executor& ex, RNG& rng, double radius,
                           const double* init, double* q) {
  const int64_t n = ex.n_params();
  for (int64_t i = 0; i < n; ++i) q[i] = 0.0;
  const bool fixed = init != nullptr || radius == 0.0;
  if (init != nullptr)
    for (int64_t i = 0; i < n; ++i) q[i] = init[i];
  std::vector<double> grad((size_t)n);
  const auto acceptable = [&] {
    for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q[i];
    try {
      if (!std::isfinite(ex.forward_value_only())) return false;
      if (!std::isfinite(ex.gradient(grad.data()))) return false;
      for (int64_t i = 0; i < n; ++i)
        if (!std::isfinite(grad[(size_t)i])) return false;
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };
  if (fixed) {
    if (acceptable()) return;
  } else {
    boost::random::uniform_real_distribution<double> dist(-radius, radius);
    for (int attempt = 0; attempt < 100; ++attempt) {
      for (int64_t i = 0; i < n; ++i) q[i] = dist(rng);
      if (acceptable()) return;
    }
  }
  throw std::runtime_error(
      "initialization failed: no draw in 100 attempts had finite log "
      "density and gradient");
}

struct LeanNuts {
  int64_t n;
  stanli::Executor& ex;
  stan::rng_t& rng;
  // Stock's distributions and element/draw order (base_hmc's
  // boost::uniform_01<BaseRNG&>, diag_e_metric's variate_generator over
  // boost::normal_distribution).
  boost::uniform_01<stan::rng_t&> unif;
  boost::variate_generator<stan::rng_t&, boost::normal_distribution<>> norm;
  const double* inv_m;  // frozen diagonal metric
  double eps;
  int max_depth;
  bool divergent = false;

  // Arena: every point is one contiguous [q|p|g] block; every vector is n
  // doubles. One allocation, laid out once; nothing in the hot path
  // constructs or frees anything.
  std::vector<double> arena_;
  double *W, *z_fwd, *z_bck, *z_sample, *z_propose;  // point blocks
  double* z_init;  // F-23: init_stepsize probe save/restore block
  double z_init_V = 0;
  double *d_zpf;                                      // per-depth points
  double *rho, *rho_f, *rho_b;
  double *p_ff, *ps_ff, *p_fb, *ps_fb, *p_bf, *ps_bf, *p_bb, *ps_bb;
  double *d_pi, *d_psi, *d_ri, *d_pf, *d_psf, *d_rf;  // per-depth
  double W_V = 0, fwd_V = 0, bck_V = 0, sample_V = 0, prop_V = 0;
  std::vector<double> d_zpf_V;

  // ---------------------------------------------------------------------
  // fortk F-30 (state-model rewrite, --lean-arena, default off): a FLAT
  // ARENA state model for the tree traversal. The per-depth state that
  // f24 kept in SIX separate per-depth arrays (d_zpf/d_pi/d_psi/d_ri/
  // d_pf/d_psf/d_rf) becomes ONE contiguous RECORD per depth, and the
  // build_tree RECURSION becomes an EXPLICIT STACK of frames (fixed
  // array, max_depth+2 entries) — zero per-transition allocation, and
  // each merge sweep's record streams live in one contiguous block.
  //
  // The records are IN ADDITION to the f24 arrays (which the UNTOUCHED
  // transition() keeps using, so --lean alone stays byte-identical by
  // construction); allocated once here — nothing in the arena hot path
  // constructs or frees anything.
  //
  // Record layout, per depth d (9n doubles, rec_base + d*9n):
  //   [0  .. 3n ) zpf         the frame's z_prop_final point block
  //   [3n .. 4n ) rho_init    first subtree's rho sum
  //   [4n .. 5n ) rho_final   second subtree's rho sum
  //   [5n .. 6n ) p_init_end  first subtree's end momentum
  //   [6n .. 7n ) ps_init_end first subtree's end p_sharp
  //   [7n .. 8n ) p_final_beg second subtree's begin momentum
  //   [8n .. 9n ) ps_final_beg second subtree's begin p_sharp
  // ---------------------------------------------------------------------
  static constexpr int64_t kRecMul = 9;  // record stride = 9n doubles
  std::vector<double> rec_arena_;
  double* rec_base = nullptr;
  bool use_arena = false;  // set by the run_* driver before transitions

  // fortk F-32: which gradient path each potential evaluation took
  // (telemetry for the seam; the counters ride the already-taken branch,
  // ~9 Ir/eval on a ~350-530 Ir eval).
  int64_t n_direct_evals = 0, n_exec_evals = 0;

  // An explicit-stack frame. Reference arguments of the recursive
  // build_tree become POINTERS to the owner's slot (the transition's
  // locals, or the parent frame's zpf_V/lsw_* members), so the
  // pass-by-reference chains of the recursion are reproduced exactly.
  struct AFrame {
    int depth = 0, stage = 0;  // stage: 0=run-first, 1=deliver+push-second,
                               // 2=merge; leaf executes inline
    double sign = 1;
    double *z_prop = nullptr, *ps_beg = nullptr, *ps_end = nullptr,
           *r = nullptr, *p_beg_out = nullptr, *p_end_out = nullptr;
    double *z_prop_V = nullptr, *lsw_out = nullptr;  // owner slots
    // Frame-owned state (the recursion's locals).
    double zpf_V = 0, lsw_init = 0, lsw_final = 0;
    bool valid_init = false, valid_final = false;
    // Record slots for this frame's depth (derived on push).
    double *zpf = nullptr, *rho_init = nullptr, *rho_final = nullptr,
           *p_init_end = nullptr, *ps_init_end = nullptr,
           *p_final_beg = nullptr, *ps_final_beg = nullptr;
  };
  std::vector<AFrame> aframes_;  // fixed stack, max_depth + 2 entries

  LeanNuts(stanli::Executor& ex_in, stan::rng_t& rng_in, int64_t n_in,
           const double* inv_m_in, double eps_in, int max_depth_in)
      : n(n_in), ex(ex_in), rng(rng_in), unif(rng_in),
        norm(rng_in, boost::normal_distribution<>()), inv_m(inv_m_in),
        eps(eps_in), max_depth(max_depth_in) {
    const int64_t nb = 3 * n, slots = max_depth + 1;
    int64_t off = 0;
    const auto take = [&](int64_t cnt) {
      const int64_t o = off;
      off += cnt;
      return o;
    };
    // Order matters only to the layout, not the math.
    const int64_t oW = take(nb), ofwd = take(nb), obck = take(nb),
                  osample = take(nb), oprop = take(nb),
                  ozpf = take(nb * slots);
    // F-23: z_init block for the init_stepsize probes (base_hmc's
    // `ps_point z_init(this->z_)` — q, p, g, V; the metric is NOT part of
    // the saved slice, exactly as the stock ps_point-level copy slices).
    const int64_t ozinit = take(nb);
    const int64_t orho = take(n), orhof = take(n), orhob = take(n);
    const int64_t off_ff = take(n), ops_ff = take(n), off_fb = take(n),
                  ops_fb = take(n), off_bf = take(n), ops_bf = take(n),
                  off_bb = take(n), ops_bb = take(n);
    const int64_t opi = take(n * slots), opsi = take(n * slots),
                  ori = take(n * slots), opf = take(n * slots),
                  opsf = take(n * slots), orf = take(n * slots);
    arena_.assign((size_t)off, 0.0);
    double* a = arena_.data();
    W = a + oW; z_fwd = a + ofwd; z_bck = a + obck; z_sample = a + osample;
    z_propose = a + oprop; d_zpf = a + ozpf;
    z_init = a + ozinit;
    rho = a + orho; rho_f = a + orhof; rho_b = a + orhob;
    p_ff = a + off_ff; ps_ff = a + ops_ff; p_fb = a + off_fb;
    ps_fb = a + ops_fb; p_bf = a + off_bf; ps_bf = a + ops_bf;
    p_bb = a + off_bb; ps_bb = a + ops_bb;
    d_pi = a + opi; d_psi = a + opsi; d_ri = a + ori; d_pf = a + opf;
    d_psf = a + opsf; d_rf = a + orf;
    d_zpf_V.assign((size_t)slots, 0.0);
    // F-30: the record arena (9n per depth) + the fixed frame stack.
    // One allocation each, at construction; no RNG contact — the --lean
    // path's draws are unaffected by the extra memory.
    rec_arena_.assign((size_t)(kRecMul * n * slots), 0.0);
    rec_base = rec_arena_.data();
    aframes_.assign((size_t)(max_depth + 2), AFrame{});
  }

  inline double* pt_q(double* blk) { return blk; }
  inline double* pt_p(double* blk) { return blk + n; }
  inline double* pt_g(double* blk) { return blk + 2 * n; }

  inline void copy_pt(double* dst, double& dst_V, const double* src,
                      double src_V) {
    std::memcpy(dst, src, sizeof(double) * (size_t)(3 * n));
    dst_V = src_V;
  }

  // Potential-gradient at the working point's q, executor-to-executor.
  // W's g block stores dlogp/dq (raw executor gradient); kicks ADD
  // eps*g, which is bit-identical to stock's p -= eps * (-grad) and skips
  // the negation pass. Domain error => V = +inf with a zero gradient
  // (stock's divergence semantics on this seam).
  inline void eval_pot_nosync() {
    // Caller has already stored q into ex.params_data() (the fused drift
    // sweep writes both); standalone callers use eval_pot().
    double* g = pt_g(W);
    double value;
    if (g_lean_direct_fn) {  // fortk F-32: single-region direct seam
      // Same params (ex.params_data()), same math, one call — F-4b's
      // proof: identical doubles to ex.gradient() here, so the draws are
      // bitwise unchanged. No throw path is lost: a single-region graph
      // has no interpreted ops left, the emitted region code carries no
      // domain checks, and a rejected point surfaces as the SAME NaN/-inf
      // through both paths (the catch below never fires on this seam).
      g_lean_direct_fn(ex.params_data(), (int)n, g, &value);
      W_V = -value;
      ++n_direct_evals;
      return;
    }
    ++n_exec_evals;
    try {
      value = ex.gradient(g);
      W_V = -value;
    } catch (const std::exception&) {
      for (int64_t i = 0; i < n; ++i) g[i] = 0.0;
      W_V = std::numeric_limits<double>::infinity();
    }
  }

  inline void eval_pot() {
    std::memcpy(ex.params_data(), pt_q(W), sizeof(double) * (size_t)n);
    eval_pot_nosync();
  }

  // T at a momentum vector, sequential scalar accumulation i = 0..n-1.
  // F-24 (pass-fusion, statistical-gated): the F-23 Map dot went through
  // Eigen's 4-way packet-lane reduction; the fused leaf sweep accumulates
  // the SAME per-element products (inv_m[i]*p[i])*p[i] in sequential
  // order — the deliberate, charter-accepted summation-order change
  // (draws are no longer bitwise arm C; gate (a) is statistical).
  // Consumers: H_working (transition H0 + init_stepsize probes), the
  // leaf sweep's T, and the transition epilogue's energy — all one order.
  inline double T_seq(const double* p) const {
    double t = 0;
    for (int64_t i = 0; i < n; ++i) t += (inv_m[i] * p[i]) * p[i];
    return t;
  }

  inline double H_working() { return 0.5 * T_seq(pt_p(W)) + W_V; }

  inline double lse(double a, double b) {
    return stan::math::log_sum_exp(a, b);
  }

  // F-24 pass-fusion. One leapfrog step of the working point (sign
  // already folded into eps), split so the LEAF can fuse the second
  // momentum kick with its epilogue stores:
  //   leapfrog_pre: sweep A = {kick1, drift, executor-param store} —
  //     forward fusion, per-element arithmetic IDENTICAL to the unfused
  //     passes; the param store replaces eval_pot's memcpy — then the
  //     gradient fetch.
  //   kick2: the second momentum half-kick (standalone users: H only).
  // base_leapfrog::evolve passes 0.5*epsilon to BOTH kicks — the half
  // factor lives in the caller, not the kick.
  inline void leapfrog_pre(double eps_signed) {
    const double half = 0.5 * eps_signed;
    double* q = pt_q(W);
    double* p = pt_p(W);
    double* g = pt_g(W);
    double* prm = ex.params_data();
    for (int64_t i = 0; i < n; ++i) {
      p[i] += half * g[i];
      const double qi = q[i] + eps_signed * (inv_m[i] * p[i]);
      q[i] = qi;
      prm[i] = qi;
    }
    eval_pot_nosync();
  }

  inline void kick2(double eps_signed) {
    const double half = 0.5 * eps_signed;
    double* p = pt_p(W);
    double* g = pt_g(W);
    for (int64_t i = 0; i < n; ++i) p[i] += half * g[i];
  }

  inline void leapfrog(double eps_signed) {
    leapfrog_pre(eps_signed);
    kick2(eps_signed);
  }

  // build_tree over flat slots. Vector arguments are pointers into the
  // arena (transition-level or per-depth); point arguments are blocks.
  bool build_tree(int depth, double* z_prop, double& z_prop_V,
                  double* ps_beg, double* ps_end, double* r,
                  double* p_beg_out, double* p_end_out, double H0,
                  double sign, int& n_leapfrog, double& log_sum_weight,
                  double& sum_metro) {
    if (depth == 0) {
      const double eps_s = sign * eps;
      leapfrog_pre(eps_s);
      ++n_leapfrog;
      // F-24 leaf sweep B: second kick + p_sharp (beg = end at a leaf) +
      // rho accumulation + endpoint momenta + the kinetic sum T, ONE pass
      // (was: kick2 pass, Map cwise+dot H, ps_beg pass, ps_end memcpy,
      // rho pass, two endpoint memcpys). Per-element arithmetic identical
      // to the unfused version; T accumulates sequentially (see T_seq) —
      // the statistical-gated summation-order change.
      double T = 0;
      {
        const double half = 0.5 * eps_s;
        double* p = pt_p(W);
        double* g = pt_g(W);
        for (int64_t i = 0; i < n; ++i) {
          const double pi = p[i] + half * g[i];
          p[i] = pi;
          const double psi = inv_m[i] * pi;
          ps_beg[i] = psi;
          ps_end[i] = psi;
          r[i] += pi;
          p_beg_out[i] = pi;
          p_end_out[i] = pi;
          T += psi * pi;
        }
      }
      double h = 0.5 * T + W_V;
      if (std::isnan(h)) h = std::numeric_limits<double>::infinity();
      if ((h - H0) > 1000.0) divergent = true;
      log_sum_weight = lse(log_sum_weight, H0 - h);
      if (H0 - h > 0)
        sum_metro += 1;
      else
        sum_metro += std::exp(H0 - h);
      copy_pt(z_prop, z_prop_V, W, W_V);
      return !divergent;
    }
    const int64_t n64 = n;
    double* p_init_end = d_pi + depth * n64;
    double* ps_init_end = d_psi + depth * n64;
    double* rho_init = d_ri + depth * n64;
    for (int64_t i = 0; i < n; ++i) rho_init[i] = 0.0;
    double lsw_init = -std::numeric_limits<double>::infinity();
    bool valid_init = build_tree(depth - 1, z_prop, z_prop_V, ps_beg,
                                 ps_init_end, rho_init, p_beg_out, p_init_end,
                                 H0, sign, n_leapfrog, lsw_init, sum_metro);
    if (!valid_init) return false;

    double* z_prop_final = d_zpf + depth * (3 * n64);
    double& zpf_V = d_zpf_V[(size_t)depth];
    copy_pt(z_prop_final, zpf_V, W, W_V);
    double* p_final_beg = d_pf + depth * n64;
    double* ps_final_beg = d_psf + depth * n64;
    double* rho_final = d_rf + depth * n64;
    for (int64_t i = 0; i < n; ++i) rho_final[i] = 0.0;
    double lsw_final = -std::numeric_limits<double>::infinity();
    bool valid_final = build_tree(depth - 1, z_prop_final, zpf_V,
                                  ps_final_beg, ps_end, rho_final, p_final_beg,
                                  p_end_out, H0, sign, n_leapfrog, lsw_final,
                                  sum_metro);
    if (!valid_final) return false;

    double lsw_sub = lse(lsw_init, lsw_final);
    log_sum_weight = lse(log_sum_weight, lsw_sub);
    if (lsw_final > lsw_sub) {
      copy_pt(z_prop, z_prop_V, z_prop_final, zpf_V);
    } else {
      double accept_prob = std::exp(lsw_final - lsw_sub);
      if (unif() < accept_prob)
        copy_pt(z_prop, z_prop_V, z_prop_final, zpf_V);
    }
    // F-24 dot-batching: the subtree merge's three rho sums and all SIX
    // criterion dots in ONE sweep (was: 3 compute loops + r-update loop +
    // up to 6 Eigen inner_product dispatches over materialized rho_sub/
    // rho_ext buffers, now deleted from the arena). Per-element products
    // identical to the unfused dots; sequential accumulation order
    // (statistical-gated); stock's plus-dot-first short-circuit dropped —
    // all six dots always computed.
    double d1p = 0, d1m = 0, d2p = 0, d2m = 0, d3p = 0, d3m = 0;
    for (int64_t i = 0; i < n; ++i) {
      const double rs = rho_init[i] + rho_final[i];
      r[i] += rs;
      const double e1 = rho_init[i] + p_final_beg[i];
      const double e2 = rho_final[i] + p_init_end[i];
      d1p += ps_end[i] * rs;
      d1m += ps_beg[i] * rs;
      d2p += ps_final_beg[i] * e1;
      d2m += ps_beg[i] * e1;
      d3p += ps_end[i] * e2;
      d3m += ps_init_end[i] * e2;
    }
    return d1p > 0 && d1m > 0 && d2p > 0 && d2m > 0 && d3p > 0 && d3m > 0;
  }

  struct TransitionOut {
    double lp, accept, energy;
    int depth, n_leapfrog;
    bool divergent;
  };

  // Mirror of base_nuts::transition for the frozen-metric phase. The
  // working point's (q, V, g) is CONSISTENT on entry (carried from the
  // previous transition's z_sample — the C.1 endpoint-threading invariant,
  // maintained directly) and on exit (z_sample's triple copied back).
  void transition(TransitionOut& o) {
    // F-24 prologue fusion: momentum draw + the four endpoint momentum
    // pairs + p_sharp + rho in ONE sweep (was: draw loop + two store
    // loops + six memcpys). RNG draw order per element unchanged.
    {
      double* p = pt_p(W);
      for (int64_t i = 0; i < n; ++i) {
        const double pi = norm() / std::sqrt(inv_m[i]);
        p[i] = pi;
        p_ff[i] = pi;
        p_fb[i] = pi;
        p_bf[i] = pi;
        p_bb[i] = pi;
        rho[i] = pi;
        const double psi = inv_m[i] * pi;
        ps_ff[i] = psi;
        ps_fb[i] = psi;
        ps_bf[i] = psi;
        ps_bb[i] = psi;
      }
    }

    copy_pt(z_fwd, fwd_V, W, W_V);
    copy_pt(z_bck, bck_V, z_fwd, fwd_V);
    copy_pt(z_sample, sample_V, z_fwd, fwd_V);
    copy_pt(z_propose, prop_V, z_fwd, fwd_V);

    double log_sum_weight = 0;
    double H0 = H_working();
    int n_leapfrog = 0;
    double sum_metro = 0;
    int depth = 0;
    divergent = false;

    while (depth < max_depth) {
      for (int64_t i = 0; i < n; ++i) rho_f[i] = 0.0;
      for (int64_t i = 0; i < n; ++i) rho_b[i] = 0.0;
      bool valid_subtree = false;
      double lsw_sub = -std::numeric_limits<double>::infinity();

      if (unif() > 0.5) {
        copy_pt(W, W_V, z_fwd, fwd_V);
        for (int64_t i = 0; i < n; ++i) {  // F-24: 3 memcpys -> 1 sweep
          rho_b[i] = rho[i];
          p_bf[i] = p_ff[i];
          ps_bf[i] = ps_ff[i];
        }
        valid_subtree = build_tree(depth, z_propose, prop_V, ps_fb, ps_ff,
                                   rho_f, p_fb, p_ff, H0, 1, n_leapfrog,
                                   lsw_sub, sum_metro);
        copy_pt(z_fwd, fwd_V, W, W_V);
      } else {
        copy_pt(W, W_V, z_bck, bck_V);
        for (int64_t i = 0; i < n; ++i) {  // F-24: 3 memcpys -> 1 sweep
          rho_f[i] = rho[i];
          p_fb[i] = p_bb[i];
          ps_fb[i] = ps_bb[i];
        }
        valid_subtree = build_tree(depth, z_propose, prop_V, ps_bf, ps_bb,
                                   rho_b, p_bf, p_bb, H0, -1, n_leapfrog,
                                   lsw_sub, sum_metro);
        copy_pt(z_bck, bck_V, W, W_V);
      }
      if (!valid_subtree) break;
      ++depth;

      if (lsw_sub > log_sum_weight) {
        copy_pt(z_sample, sample_V, z_propose, prop_V);
      } else {
        double accept_prob = std::exp(lsw_sub - log_sum_weight);
        if (unif() < accept_prob)
          copy_pt(z_sample, sample_V, z_propose, prop_V);
      }
      log_sum_weight = lse(log_sum_weight, lsw_sub);

      // F-24 dot-batching: the top-level merge's three rho sums and six
      // criterion dots in ONE sweep (rho is SET here, as before; the two
      // rho_ext temporaries are folded into locals). Same mapping as the
      // build_tree merge: crit(ps_bb, ps_ff, rho), crit(ps_bb, ps_fb,
      // rho_b+p_fb), crit(ps_bf, ps_ff, rho_f+p_bf).
      {
        double d1p = 0, d1m = 0, d2p = 0, d2m = 0, d3p = 0, d3m = 0;
        for (int64_t i = 0; i < n; ++i) {
          const double rs = rho_b[i] + rho_f[i];
          rho[i] = rs;
          const double e1 = rho_b[i] + p_fb[i];
          const double e2 = rho_f[i] + p_bf[i];
          d1p += ps_ff[i] * rs;
          d1m += ps_bb[i] * rs;
          d2p += ps_fb[i] * e1;
          d2m += ps_bb[i] * e1;
          d3p += ps_ff[i] * e2;
          d3m += ps_bf[i] * e2;
        }
        if (!(d1p > 0 && d1m > 0 && d2p > 0 && d2m > 0 && d3p > 0 &&
              d3m > 0))
          break;
      }
    }

    // Epilogue: the chain state becomes z_sample (q, V, g — and p, for
    // the energy report). The next transition carries the triple.
    copy_pt(W, W_V, z_sample, sample_V);
    // energy = H(z_sample) — the same sequential T reduction as H_working
    // and the leaf sweep (F-24: one order everywhere).
    o.energy = 0.5 * T_seq(pt_p(z_sample)) + sample_V;
    o.lp = -sample_V;
    o.accept = sum_metro / (double)n_leapfrog;
    o.depth = depth;
    o.n_leapfrog = n_leapfrog;
    o.divergent = divergent;
  }

  // -------------------------------------------------------------------
  // fortk F-30: the ARENA transition + explicit-stack build_tree.
  //
  // Sampling algorithm preserved EXACTLY vs f24's transition/build_tree:
  // same prologue sweep, same 4 copy_pts, same direction draw + swap
  // sweeps, same while-merge formula, same lse/exp/uniform sites, same
  // leaf sweeps A/B, same T_seq, same epilogue. THREE structural deltas
  // only (all pre-stated in the F-30 log before building):
  //   F1. The recursive code's `copy_pt(z_prop_final, W)` after the
  //       first child (the ps_point ctor-seed stock keeps) is DEAD: the
  //       block is provably fully overwritten (leaf/merge copy chains)
  //       before any read, and on invalid subtrees it is never read.
  //       Dropped.
  //   F2. Every rho buffer receives EXACTLY ONE write per owning frame
  //       run (a leaf's single += pi, or the subtree root's single
  //       merge += rs); the zero passes existed only because += was the
  //       uniform op. All zero passes die; += on rho becomes = (the
  //       only observable difference is -0.0 vs +0.0, which enters the
  //       criterion dots whose consumers are > 0 comparisons — sign of
  //       zero cannot flip them; draw values never touch rho).
  //   A2.  Recursion -> explicit stack of frames (post-order identical:
  //       same leaf order, same merge order => same RNG draw sites in
  //       the same order, same FP arithmetic). Zero per-transition
  //       allocation; the frame stack and the flat records are
  //       constructor-owned.
  // TARGET: bitwise-identical draws to f24 --lean (declared statistical
  // class regardless; if the CSV md5 holds it is proven).
  // -------------------------------------------------------------------
  bool build_tree_arena(int depth, double* z_prop, double* z_prop_V,
                        double* ps_beg, double* ps_end, double* r,
                        double* p_beg_out, double* p_end_out, double H0,
                        double sign, int& n_leapfrog, double& log_sum_weight,
                        double& sum_metro) {
    const int64_t n64 = n;
    // Root frame.
    AFrame& f0 = aframes_[0];
    f0.depth = depth;
    f0.stage = 0;
    f0.sign = sign;
    f0.z_prop = z_prop;
    f0.z_prop_V = z_prop_V;
    f0.ps_beg = ps_beg;
    f0.ps_end = ps_end;
    f0.r = r;
    f0.p_beg_out = p_beg_out;
    f0.p_end_out = p_end_out;
    f0.lsw_out = &log_sum_weight;
    int sp = 0;
    bool valid = false;
    while (true) {
      AFrame& f = aframes_[sp];
      if (f.depth == 0) {
        // LEAF — the recursive leaf, verbatim, over the frame's slots.
        const double eps_s = f.sign * eps;
        leapfrog_pre(eps_s);
        ++n_leapfrog;
        double T = 0;
        {
          const double half = 0.5 * eps_s;
          double* p = pt_p(W);
          double* g = pt_g(W);
          for (int64_t i = 0; i < n; ++i) {
            const double pi = p[i] + half * g[i];
            p[i] = pi;
            const double psi = inv_m[i] * pi;
            f.ps_beg[i] = psi;
            f.ps_end[i] = psi;
            f.r[i] = pi;  // F2: SET (the recursive += landed on a fresh zero)
            f.p_beg_out[i] = pi;
            f.p_end_out[i] = pi;
            T += psi * pi;
          }
        }
        double h = 0.5 * T + W_V;
        if (std::isnan(h)) h = std::numeric_limits<double>::infinity();
        if ((h - H0) > 1000.0) divergent = true;
        *f.lsw_out = lse(*f.lsw_out, H0 - h);
        if (H0 - h > 0)
          sum_metro += 1;
        else
          sum_metro += std::exp(H0 - h);
        copy_pt(f.z_prop, *f.z_prop_V, W, W_V);
        valid = !divergent;
      } else if (f.stage == 0) {
        // Push the FIRST child; its outputs land in this frame's record
        // (rho_init / p_init_end / ps_init_end) and the pass-through
        // argument slots. No zero pass on rho_init (F2).
        f.stage = 1;
        f.lsw_init = -std::numeric_limits<double>::infinity();
        const int64_t ro = kRecMul * n64 * (int64_t)f.depth;
        f.zpf = rec_base + ro;
        f.rho_init = f.zpf + 3 * n64;
        f.rho_final = f.rho_init + n64;
        f.p_init_end = f.rho_final + n64;
        f.ps_init_end = f.p_init_end + n64;
        f.p_final_beg = f.ps_init_end + n64;
        f.ps_final_beg = f.p_final_beg + n64;
        AFrame& c = aframes_[++sp];
        c.depth = f.depth - 1;
        c.stage = 0;
        c.sign = f.sign;
        c.z_prop = f.z_prop;
        c.z_prop_V = f.z_prop_V;
        c.ps_beg = f.ps_beg;
        c.ps_end = f.ps_init_end;
        c.r = f.rho_init;
        c.p_beg_out = f.p_beg_out;
        c.p_end_out = f.p_init_end;
        c.lsw_out = &f.lsw_init;
        continue;
      } else if (f.stage == 1) {
        if (!f.valid_init) {
          valid = false;  // propagate the invalid subtree, exactly as the
                          // recursion's early return
        } else {
          // Push the SECOND child. F1: the recursive dead-seed
          // copy_pt(z_prop_final, W) is dropped — the block is written
          // before any read (or never read, on the invalid path).
          f.stage = 2;
          f.lsw_final = -std::numeric_limits<double>::infinity();
          AFrame& c = aframes_[++sp];
          c.depth = f.depth - 1;
          c.stage = 0;
          c.sign = f.sign;
          c.z_prop = f.zpf;
          c.z_prop_V = &f.zpf_V;
          c.ps_beg = f.ps_final_beg;
          c.ps_end = f.ps_end;
          c.r = f.rho_final;
          c.p_beg_out = f.p_final_beg;
          c.p_end_out = f.p_end_out;
          c.lsw_out = &f.lsw_final;
          continue;
        }
      } else {  // stage 2 — second subtree done
        if (!f.valid_final) {
          valid = false;  // propagate, exactly as the recursion's early
                          // return before the merge
        } else {
        double lsw_sub = lse(f.lsw_init, f.lsw_final);
        *f.lsw_out = lse(*f.lsw_out, lsw_sub);
        if (f.lsw_final > lsw_sub) {
          copy_pt(f.z_prop, *f.z_prop_V, f.zpf, f.zpf_V);
        } else {
          double accept_prob = std::exp(f.lsw_final - lsw_sub);
          if (unif() < accept_prob)
            copy_pt(f.z_prop, *f.z_prop_V, f.zpf, f.zpf_V);
        }
        // The F-24 dot-batched merge sweep, streams from ONE record:
        // rho sums + all six criterion dots in one pass. r is SET (F2)
        // — the recursion's += landed on a fresh zero.
        double d1p = 0, d1m = 0, d2p = 0, d2m = 0, d3p = 0, d3m = 0;
        for (int64_t i = 0; i < n; ++i) {
          const double rs = f.rho_init[i] + f.rho_final[i];
          f.r[i] = rs;
          const double e1 = f.rho_init[i] + f.p_final_beg[i];
          const double e2 = f.rho_final[i] + f.p_init_end[i];
          d1p += f.ps_end[i] * rs;
          d1m += f.ps_beg[i] * rs;
          d2p += f.ps_final_beg[i] * e1;
          d2m += f.ps_beg[i] * e1;
          d3p += f.ps_end[i] * e2;
          d3m += f.ps_init_end[i] * e2;
        }
        valid = d1p > 0 && d1m > 0 && d2p > 0 && d2m > 0 && d3p > 0 &&
                d3m > 0;
        }
      }
      // Pop with `valid`.
      if (sp == 0) return valid;
      AFrame& p = aframes_[sp - 1];
      if (p.stage == 1)
        p.valid_init = valid;
      else
        p.valid_final = valid;
      --sp;
    }
  }

  void transition_arena(TransitionOut& o) {
    // Prologue: verbatim f24 (momentum draw + endpoint pairs + p_sharp
    // + rho, one sweep; 4 copy_pts).
    {
      double* p = pt_p(W);
      for (int64_t i = 0; i < n; ++i) {
        const double pi = norm() / std::sqrt(inv_m[i]);
        p[i] = pi;
        p_ff[i] = pi;
        p_fb[i] = pi;
        p_bf[i] = pi;
        p_bb[i] = pi;
        rho[i] = pi;
        const double psi = inv_m[i] * pi;
        ps_ff[i] = psi;
        ps_fb[i] = psi;
        ps_bf[i] = psi;
        ps_bb[i] = psi;
      }
    }

    copy_pt(z_fwd, fwd_V, W, W_V);
    copy_pt(z_bck, bck_V, z_fwd, fwd_V);
    copy_pt(z_sample, sample_V, z_fwd, fwd_V);
    copy_pt(z_propose, prop_V, z_fwd, fwd_V);

    double log_sum_weight = 0;
    double H0 = H_working();
    int n_leapfrog = 0;
    double sum_metro = 0;
    int depth = 0;
    divergent = false;

    while (depth < max_depth) {
      // F2: the two rho zero passes per while-iteration DIE — rho_f is
      // SET by the subtree's single write, rho_b by the swap sweep.
      bool valid_subtree = false;
      double lsw_sub = -std::numeric_limits<double>::infinity();

      if (unif() > 0.5) {
        copy_pt(W, W_V, z_fwd, fwd_V);
        for (int64_t i = 0; i < n; ++i) {  // the swap sweep (verbatim f24)
          rho_b[i] = rho[i];
          p_bf[i] = p_ff[i];
          ps_bf[i] = ps_ff[i];
        }
        valid_subtree = build_tree_arena(depth, z_propose, &prop_V, ps_fb,
                                         ps_ff, rho_f, p_fb, p_ff, H0, 1,
                                         n_leapfrog, lsw_sub, sum_metro);
        copy_pt(z_fwd, fwd_V, W, W_V);
      } else {
        copy_pt(W, W_V, z_bck, bck_V);
        for (int64_t i = 0; i < n; ++i) {  // the swap sweep (verbatim f24)
          rho_f[i] = rho[i];
          p_fb[i] = p_bb[i];
          ps_fb[i] = ps_bb[i];
        }
        valid_subtree = build_tree_arena(depth, z_propose, &prop_V, ps_bf,
                                         ps_bb, rho_b, p_bf, p_bb, H0, -1,
                                         n_leapfrog, lsw_sub, sum_metro);
        copy_pt(z_bck, bck_V, W, W_V);
      }
      if (!valid_subtree) break;
      ++depth;

      if (lsw_sub > log_sum_weight) {
        copy_pt(z_sample, sample_V, z_propose, prop_V);
      } else {
        double accept_prob = std::exp(lsw_sub - log_sum_weight);
        if (unif() < accept_prob)
          copy_pt(z_sample, sample_V, z_propose, prop_V);
      }
      log_sum_weight = lse(log_sum_weight, lsw_sub);

      // Top-level merge sweep, verbatim f24 (rho SET here, as there).
      {
        double d1p = 0, d1m = 0, d2p = 0, d2m = 0, d3p = 0, d3m = 0;
        for (int64_t i = 0; i < n; ++i) {
          const double rs = rho_b[i] + rho_f[i];
          rho[i] = rs;
          const double e1 = rho_b[i] + p_fb[i];
          const double e2 = rho_f[i] + p_bf[i];
          d1p += ps_ff[i] * rs;
          d1m += ps_bb[i] * rs;
          d2p += ps_fb[i] * e1;
          d2m += ps_bb[i] * e1;
          d3p += ps_ff[i] * e2;
          d3m += ps_bf[i] * e2;
        }
        if (!(d1p > 0 && d1m > 0 && d2p > 0 && d2m > 0 && d3p > 0 &&
              d3m > 0))
          break;
      }
    }

    // Epilogue, verbatim f24.
    copy_pt(W, W_V, z_sample, sample_V);
    o.energy = 0.5 * T_seq(pt_p(z_sample)) + sample_V;
    o.lp = -sample_V;
    o.accept = sum_metro / (double)n_leapfrog;
    o.depth = depth;
    o.n_leapfrog = n_leapfrog;
    o.divergent = divergent;
  }

  // Seed the phase from the frozen warmup state (q, V, g consistent).
  void seed(const double* q_in, const double* g_in, double V_in) {
    std::memcpy(pt_q(W), q_in, sizeof(double) * (size_t)n);
    std::memcpy(pt_g(W), g_in, sizeof(double) * (size_t)n);
    W_V = V_in;
  }

  // ---------------------------------------------------------------------
  // F-23 (lean warmup). Mirrors of the three stock entry points the warmup
  // half of run_nuts uses, statement for statement over the arena:
  //
  //   seed_partial      = base_hmc::seed + the diag_e_point ctor state
  //                       (V = 0, metric ONES set by the caller's storage);
  //                       g/p zeroed where stock leaves uninitialized
  //                       memory that is overwritten before any read.
  //   sample_p_lean     = diag_e_metric::sample_p (same variate_generator
  //                       construction per stock call, same element order).
  //   init_stepsize     = base_hmc::init_stepsize: probe loop, per probe
  //                       sample_p + hamiltonian init (1 exec grad) + one
  //                       evolve (1 exec grad) with the CURRENT nom_eps,
  //                       direction test delta_H > log(0.8), doubling/
  //                       halving, guards, and the ps_point-slice restore
  //                       of z_ = z_init (q,p,g,V; metric stays updated).
  // ---------------------------------------------------------------------
  void seed_partial(const double* q_in) {
    std::memcpy(pt_q(W), q_in, sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; ++i) pt_p(W)[i] = 0.0;
    for (int64_t i = 0; i < n; ++i) pt_g(W)[i] = 0.0;
    W_V = 0;  // ps_point's V{0} after construction
  }

  inline void sample_p_lean() {
    double* p = pt_p(W);
    for (int64_t i = 0; i < n; ++i) p[i] = norm() / std::sqrt(inv_m[i]);
  }

  void init_stepsize(double& nom_eps) {
    copy_pt(z_init, z_init_V, W, W_V);  // ps_point z_init(this->z_);

    if (n == 0) {
      nom_eps = std::numeric_limits<double>::quiet_NaN();
      return;
    }
    if (nom_eps == 0 || nom_eps > 1e7 || std::isnan(nom_eps)) return;

    sample_p_lean();
    eval_pot();  // hamiltonian_.init — 1 executor gradient
    double H0 = H_working();
    leapfrog(nom_eps);  // integrator_.evolve — 1 executor gradient
    double h = H_working();
    if (std::isnan(h)) h = std::numeric_limits<double>::infinity();
    double delta_H = H0 - h;
    int direction = delta_H > std::log(0.8) ? 1 : -1;

    while (true) {
      copy_pt(W, W_V, z_init, z_init_V);  // z_.ps_point::operator=(z_init)
      sample_p_lean();
      eval_pot();
      H0 = H_working();
      leapfrog(nom_eps);
      h = H_working();
      if (std::isnan(h)) h = std::numeric_limits<double>::infinity();
      delta_H = H0 - h;

      if ((direction == 1) && !(delta_H > std::log(0.8)))
        break;
      else if ((direction == -1) && !(delta_H < std::log(0.8)))
        break;
      else
        nom_eps = direction == 1 ? 2.0 * nom_eps : 0.5 * nom_eps;

      if (nom_eps > 1e7)
        throw std::runtime_error(
            "Posterior is improper. "
            "Please check your model.");
      if (nom_eps == 0)
        throw std::runtime_error(
            "No acceptably small step size could "
            "be found. Perhaps the posterior is "
            "not continuous?");
    }
    copy_pt(W, W_V, z_init, z_init_V);
  }
};

struct LeanResult {
  std::vector<std::vector<double>> draws;
  stanli::SamplerStats stats;
  double warmup_s = 0, lean_s = 0, eps_frozen = 0;
  int64_t n_divergent = 0;
  double sum_accept = 0, sum_depth = 0, sum_leapfrog = 0;
  // F-23: the frozen adapted state + warmup-phase counters (phase split).
  std::vector<double> inv_metric_frozen;
  int64_t n_divergent_warmup = 0;
  double sum_accept_warmup = 0, sum_depth_warmup = 0, sum_leapfrog_warmup = 0;
  int n_windows = 0;
  // fortk F-32: seam telemetry — which gradient path each eval took.
  int64_t n_direct_evals = 0, n_exec_evals = 0;
};

// F-23: 64-bit FNV-1a over raw doubles — the adapted-state echo and the
// divergence-localization trace both need byte-level fingerprints.
inline uint64_t fnv_bytes(const void* p, size_t nbytes) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

// The full lean arm: stock warmup (byte-identical to run_nuts's) + lean
// sampling. Same draw/stats contract as stanli::run_nuts.
// F-30: arena=true swaps the transition for the flat-arena explicit-
// stack traversal (everything else identical); default false = the
// untouched f24 path.
LeanResult run_lean_nuts(stanli::Executor& ex, const stanli::NutsConfig& cfg,
                         bool arena = false) {
  using rng_t = stan::rng_t;
  LeanResult res;
  stanli::ExecutorModel model(ex);
  rng_t rng = stan::services::util::create_rng(cfg.seed, cfg.chain_id);
  stan::callbacks::logger logger;
  const int64_t n = ex.n_params();

  const double tw0 = now_s();
  Eigen::VectorXd q(n);
  lean_initialize_point(ex, rng, cfg.init_radius, cfg.init, q.data());
  stanli::adapt_diag_e_nuts_direct<stanli::ExecutorModel, rng_t> sampler(
      model, rng);
  sampler.seed(q);
  sampler.init_stepsize(logger);
  sampler.set_stepsize_jitter(0.0);
  sampler.get_stepsize_adaptation().set_mu(
      std::log(10.0 * sampler.get_nominal_stepsize()));
  sampler.get_stepsize_adaptation().set_delta(cfg.delta);
  sampler.set_max_depth(cfg.max_depth);
  sampler.set_window_params(cfg.warmup, 75, 50, 25, logger);
  sampler.engage_adaptation();
  stan::mcmc::sample s(q, 0, 0);
  const int thin = cfg.thin > 0 ? cfg.thin : 1;
  std::vector<double> sp;
  // F-23: per-iteration warmup trace (eps/accept/nlf/depth/div + q and
  // metric fingerprints) so a failed bit-compare against the lean warmup
  // localizes the FIRST diverging iteration. Same fields as the lean side.
  const bool trace = std::getenv("STANLI_DEBUG_LEAN_TRACE") != nullptr;
  for (int i = 0; i < cfg.warmup; ++i) {
    s = sampler.transition(s, logger);
    if (trace) {
      sp.clear();
      sampler.get_sampler_params(sp);
      const auto& sz = sampler.z();
      std::fprintf(stderr,
                   "WARMTRACE stock i=%d eps_used=%.17g eps_nom=%.17g "
                   "acc=%.17g nlf=%d depth=%d div=%d qhash=%016llx "
                   "mhash=%016llx\n",
                   i, sp.size() > 0 ? sp[0] : 0.0,
                   sampler.get_nominal_stepsize(), s.accept_stat(),
                   sp.size() > 2 ? (int)sp[2] : -1,
                   sp.size() > 1 ? (int)sp[1] : -1,
                   sp.size() > 3 ? (int)sp[3] : -1,
                   (unsigned long long)fnv_bytes(
                       sz.q.data(), sizeof(double) * (size_t)n),
                   (unsigned long long)fnv_bytes(
                       sz.inv_e_metric_.data(),
                       sizeof(double) * (size_t)n));
    }
    if (cfg.save_warmup && (i % thin == 0)) {
      s.cont_params(q);
      res.draws.emplace_back(q.data(), q.data() + n);
      sp.clear();
      sampler.get_sampler_params(sp);
      res.stats.rows.push_back(
          {s.log_prob(), s.accept_stat(), sp.size() > 0 ? sp[0] : 0.0,
           sp.size() > 1 ? sp[1] : 0.0, sp.size() > 2 ? sp[2] : 0.0,
           sp.size() > 3 ? sp[3] : 0.0, sp.size() > 4 ? sp[4] : 0.0});
    }
  }
  sampler.disengage_adaptation();
  res.warmup_s = now_s() - tw0;

  // Frozen adapted state: stepsize, diagonal metric, and the consistent
  // (q, V, g) triple the stock sampler leaves in its working point.
  const double eps = sampler.get_nominal_stepsize();
  res.eps_frozen = eps;
  const auto& z = sampler.z();
  std::vector<double> inv_m(z.inv_e_metric_.data(),
                            z.inv_e_metric_.data() + n);
  res.inv_metric_frozen = inv_m;
  // The stock sampler's g is negated executor gradient; the lean loop
  // stores the RAW gradient (kicks add), so negate on handoff.
  std::vector<double> g_raw((size_t)n);
  for (int64_t i = 0; i < n; ++i) g_raw[(size_t)i] = -z.g(i);
  std::vector<double> q0(z.q.data(), z.q.data() + n);

  const double tl0 = now_s();
  LeanNuts lean(ex, rng, n, inv_m.data(), eps, cfg.max_depth);
  lean.use_arena = arena;
  lean.seed(q0.data(), g_raw.data(), z.V);
  LeanNuts::TransitionOut o;
  for (int i = 0; i < cfg.samples; ++i) {
    if (lean.use_arena)
      lean.transition_arena(o);
    else
      lean.transition(o);
    res.sum_accept += o.accept;
    res.sum_depth += o.depth;
    res.sum_leapfrog += o.n_leapfrog;
    if (o.divergent) ++res.n_divergent;
    if (i % thin == 0) {
      res.draws.emplace_back(lean.pt_q(lean.W), lean.pt_q(lean.W) + n);
      res.stats.rows.push_back({o.lp, o.accept, eps, (double)o.depth,
                                (double)o.n_leapfrog,
                                o.divergent ? 1.0 : 0.0, o.energy});
    }
  }
  res.lean_s = now_s() - tl0;
  // fortk F-32: seam telemetry (both phases ran through this LeanNuts).
  res.n_direct_evals = lean.n_direct_evals;
  res.n_exec_evals = lean.n_exec_evals;
  return res;
}

// F-23: the lean arm from ITERATION 0. The lean traversal (LeanNuts) runs
// the whole run; the adaptation is the VENDORED stan objects
// (stan::mcmc::stepsize_adaptation + var_adaptation) wired at stock's exact
// decision points — the adapt_diag_e_nuts::transition adaptation half and
// the run_nuts prologue — so dual averaging, the window schedule (75/25/50,
// doubling, n/(n+5) regularization) and the Welford estimator are the same
// code arm C executes, fed the same doubles in the same order (the F-22
// finding: the lean loop's per-element arithmetic is bitwise stock's).
LeanResult run_lean_nuts_full(stanli::Executor& ex,
                              const stanli::NutsConfig& cfg,
                              bool arena = false) {
  using rng_t = stan::rng_t;
  LeanResult res;
  stan::callbacks::logger logger;
  const int64_t n = ex.n_params();
  rng_t rng = stan::services::util::create_rng(cfg.seed, cfg.chain_id);

  const double tw0 = now_s();
  Eigen::VectorXd q(n);
  lean_initialize_point(ex, rng, cfg.init_radius, cfg.init, q.data());

  // The adapted state. inv_m lives in Eigen storage because
  // var_adaptation::learn_variance is typed on Eigen::VectorXd; it writes
  // the metric IN PLACE (welford's sample_variance assigns into a
  // same-size vector, never resizes), so the LeanNuts inv_m pointer into
  // data() stays valid for the whole run. diag_e_point's ctor starts the
  // metric at ONES.
  Eigen::VectorXd inv_m = Eigen::VectorXd::Ones(n);
  Eigen::VectorXd q_welford(n);  // z_.q analog handed to the estimator

  stan::mcmc::stepsize_adaptation sa;
  stan::mcmc::var_adaptation va((int)n);

  // base_hmc ctor: nom_epsilon_(0.1); max depth via LeanNuts ctor.
  LeanNuts lean(ex, rng, n, inv_m.data(), 0.1, cfg.max_depth);
  lean.use_arena = arena;  // F-30: arena transitions from iteration 0
  double nom_eps = 0.1;
  lean.seed_partial(q.data());

  // run_nuts prologue mirror: seed, init_stepsize, jitter (no-op at 0),
  // mu = log(10 * eps), delta, window params, engage.
  lean.init_stepsize(nom_eps);
  sa.set_mu(std::log(10.0 * nom_eps));
  sa.set_delta(cfg.delta);
  va.set_window_params(cfg.warmup, 75, 50, 25, logger);

  // Stock's first transition runs hamiltonian init (carry_valid_ false):
  // one gradient evaluation at the seed point. Every later transition
  // reuses the endpoint triple (the C.1 threading LeanNuts maintains).
  lean.eval_pot();

  const int thin = cfg.thin > 0 ? cfg.thin : 1;
  LeanNuts::TransitionOut o;
  const bool trace = std::getenv("STANLI_DEBUG_LEAN_TRACE") != nullptr;
  for (int i = 0; i < cfg.warmup; ++i) {
    lean.eps = nom_eps;  // sample_stepsize (jitter 0): epsilon_ = nom_epsilon_
    const double eps_used = nom_eps;
    if (lean.use_arena)
      lean.transition_arena(o);
    else
      lean.transition(o);
    res.sum_accept_warmup += o.accept;
    res.sum_depth_warmup += o.depth;
    res.sum_leapfrog_warmup += o.n_leapfrog;
    if (o.divergent) ++res.n_divergent_warmup;

    // adapt_diag_e_nuts::transition's adaptation half, same order:
    // learn_stepsize (writes nom_eps for the NEXT transition), then
    // learn_variance, and on a window boundary re-probe the stepsize and
    // restart dual averaging around log(10 * found).
    sa.learn_stepsize(nom_eps, o.accept);
    std::memcpy(q_welford.data(), lean.pt_q(lean.W),
                sizeof(double) * (size_t)n);
    const bool update = va.learn_variance(inv_m, q_welford);
    if (update) {
      ++res.n_windows;
      lean.init_stepsize(nom_eps);
      sa.set_mu(std::log(10.0 * nom_eps));
      sa.restart();
    }

    if (trace) {
      std::fprintf(stderr,
                   "WARMTRACE lean i=%d eps_used=%.17g eps_nom=%.17g "
                   "acc=%.17g nlf=%d depth=%d div=%d qhash=%016llx "
                   "mhash=%016llx\n",
                   i, eps_used, nom_eps, o.accept, o.n_leapfrog, o.depth,
                   (int)o.divergent,
                   (unsigned long long)fnv_bytes(
                       lean.pt_q(lean.W), sizeof(double) * (size_t)n),
                   (unsigned long long)fnv_bytes(
                       inv_m.data(), sizeof(double) * (size_t)n));
    }

    if (cfg.save_warmup && (i % thin == 0)) {
      res.draws.emplace_back(lean.pt_q(lean.W), lean.pt_q(lean.W) + n);
      // get_sampler_params order: stepsize__(=epsilon_ USED), depth, nlf,
      // div, energy.
      res.stats.rows.push_back({o.lp, o.accept, eps_used, (double)o.depth,
                                (double)o.n_leapfrog,
                                o.divergent ? 1.0 : 0.0, o.energy});
    }
  }
  // disengage_adaptation: complete_adaptation sets nom_eps = exp(x_bar).
  sa.complete_adaptation(nom_eps);
  res.warmup_s = now_s() - tw0;
  res.eps_frozen = nom_eps;
  res.inv_metric_frozen.assign(inv_m.data(), inv_m.data() + n);

  const double tl0 = now_s();
  for (int i = 0; i < cfg.samples; ++i) {
    lean.eps = nom_eps;
    if (lean.use_arena)
      lean.transition_arena(o);
    else
      lean.transition(o);
    res.sum_accept += o.accept;
    res.sum_depth += o.depth;
    res.sum_leapfrog += o.n_leapfrog;
    if (o.divergent) ++res.n_divergent;
    if (i % thin == 0) {
      res.draws.emplace_back(lean.pt_q(lean.W), lean.pt_q(lean.W) + n);
      res.stats.rows.push_back({o.lp, o.accept, nom_eps, (double)o.depth,
                                (double)o.n_leapfrog,
                                o.divergent ? 1.0 : 0.0, o.energy});
    }
  }
  res.lean_s = now_s() - tl0;
  // fortk F-32: seam telemetry (warmup + sampling ran through one
  // LeanNuts; the stock-warmup fallback counts its warmup evals on the
  // executor inside run_lean_nuts's own LeanNuts, not here).
  res.n_direct_evals = lean.n_direct_evals;
  res.n_exec_evals = lean.n_exec_evals;
  return res;
}

// F-31 (i): the lean loop under the batch driver (--fits --lean). This is
// the per-chain shape of stanli::run_nuts_chains — atomic cursor over
// chains, one ChainableStack per worker thread (the STAN_THREADS rule
// run_nuts_chains documents), chain c = cfg.chain_id + c so create_rng
// gives chain c exactly the stream the stock fits arm gives it — with
// fortk_f22's lean traversal as the sampler. RNG/init discipline is
// identical to the stock path by construction: run_lean_nuts{,_full}
// open with create_rng(cfg.seed, cfg.chain_id) + the initialize_point
// replica run_nuts executes, so per-fit chains are stream-identical to
// the stock arm's; only the loop arithmetic differs (the F-24
// statistical class).
std::vector<LeanResult> run_lean_chains(
    const std::vector<stanli::Executor*>& execs, const stanli::NutsConfig& cfg,
    int n_threads, bool stock_warmup, std::vector<std::string>& errors,
    bool arena = false) {
  const size_t n_chains = execs.size();
  std::vector<LeanResult> out(n_chains);
  errors.assign(n_chains, "");
  const auto run_one = [&](size_t c) {
    stanli::NutsConfig cc = cfg;
    cc.chain_id = cfg.chain_id + (int)c;
    try {
      out[c] = stock_warmup ? run_lean_nuts(*execs[c], cc, arena)
                            : run_lean_nuts_full(*execs[c], cc, arena);
    } catch (const std::exception& e) {
      errors[c] = e.what();
    }
  };
  int threads = n_threads;
  if (threads > (int)n_chains) threads = (int)n_chains;
  if (!stanli::thread_safe_build()) threads = 1;
  if (threads <= 1) {
    for (size_t c = 0; c < n_chains; ++c) run_one(c);
    return out;
  }
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  pool.reserve((size_t)threads);
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      // run_nuts_chains's rule verbatim: a worker must construct its own
      // ChainableStack before the first nested autodiff on that thread.
      stan::math::ChainableStack ad_tape_for_this_thread;
      for (size_t c = next++; c < n_chains; c = next++) run_one(c);
    });
  for (auto& th : pool) th.join();
  return out;
}

}  // namespace fortk_f22

// F-20 instrument, in-branch: uniquely-named noinline wrappers so
// callgrind --toggle-collect selects exactly one sampling run (the
// lambda-name pitfall is why the names must be unique and bare '*run_nuts*'
// must never be used).
__attribute__((noinline)) static std::vector<std::vector<double>>
cg_sample_run(stanli::Executor& ex, const stanli::NutsConfig& cfg,
              stanli::SamplerStats* st) {
  return stanli::run_nuts(ex, cfg, st);
}

__attribute__((noinline)) static fortk_f22::LeanResult cg_lean_run(
    stanli::Executor& ex, const stanli::NutsConfig& cfg, bool stock_warmup) {
  // F-23: --lean defaults to lean-from-iteration-0; --lean-stock-warmup
  // selects the F-22 two-phase fallback (stock warmup, frozen handoff).
  if (stock_warmup) return fortk_f22::run_lean_nuts(ex, cfg);
  return fortk_f22::run_lean_nuts_full(ex, cfg);
}

// F-30 instrument: the arena arm's own uniquely-named noinline wrapper
// (callgrind --toggle-collect='*cg_lean_arena_run*' selects exactly one
// full arena sampling run; the f24 --lean arm keeps cg_lean_run).
__attribute__((noinline)) static fortk_f22::LeanResult cg_lean_arena_run(
    stanli::Executor& ex, const stanli::NutsConfig& cfg, bool stock_warmup) {
  // volatile store: differentiates this body from cg_lean_direct_run's so
  // the linker's identical-code folding cannot merge them (measured live:
  // ICF gave both wrappers one address, and callgrind's toggle pattern then
  // never matched the direct arm's run).
  static volatile int f30_arena_body_marker = 0;
  f30_arena_body_marker = 1;
  if (stock_warmup) return fortk_f22::run_lean_nuts(ex, cfg, /*arena=*/true);
  return fortk_f22::run_lean_nuts_full(ex, cfg, /*arena=*/true);
}

// fortk F-32 instrument: the direct-seam arm's own uniquely-named noinline
// wrapper (--lean-arena + the gradient-call seam; callgrind
// --toggle-collect='*cg_lean_direct_run*' selects exactly one full direct
// sampling run). The seam itself is the file-scope fortk_f22::
// g_lean_direct_fn, set by main before any sampling when --lean-direct was
// given and the carve is exactly one region — this wrapper needs no extra
// argument so every future lean driver (F-31's --fits --lean) inherits it.
__attribute__((noinline)) static fortk_f22::LeanResult cg_lean_direct_run(
    stanli::Executor& ex, const stanli::NutsConfig& cfg, bool stock_warmup) {
  static volatile int f32_direct_body_marker = 0;  // anti-ICF (see above)
  f32_direct_body_marker = 1;
  if (stock_warmup) return fortk_f22::run_lean_nuts(ex, cfg, /*arena=*/true);
  return fortk_f22::run_lean_nuts_full(ex, cfg, /*arena=*/true);
}


}  // namespace

// ---------------------------------------------------------------------------
// Driver.
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  // fortk F-10 (iii), from the F-2b allocator finding: glibc's dynamic
  // mmap-threshold adjustment pushes the ~100KB-1MB Eigen/kernel
  // temporaries of the sampling loop onto mmap/munmap, paying page
  // faults + zeroing on every call (measured +300 us/call on a bare-C
  // bridgestan hier_2pl loop: 929 vs 621 us). Pin the thresholds before
  // anything allocates: requests below 64 MiB come off the sbrk heap,
  // which is then never trimmed below 128 MiB (glibc's default coupling
  // of trim to 2x mmap threshold). Child processes (stanc, clang) exec
  // fresh address spaces and keep glibc's own defaults.
  mallopt(M_MMAP_THRESHOLD, 64 * 1024 * 1024);
  mallopt(M_TRIM_THRESHOLD, 128 * 1024 * 1024);
  std::printf("MALLOPT mmap_threshold=%d trim_threshold=%d\n",
              64 * 1024 * 1024, 128 * 1024 * 1024);

  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: fortk_t1r model.(stan|tmir.sexp) data.json outdir "
                 "[--name N] [--no-bench] [--no-verify] [--no-direct] "
                 "[--sample W S [--seed N] [--chain-id C] "
                 "[--sampler nuts|walnuts] [--init u|pf] [--pf-seed N]] "
                 "[--census W S] [--fits N [--chains C] [--lean "
                 "[--lean-arena] [--lean-direct]]] "
                 "[--delta D] [--max-depth N] "
                 "[--lean [--lean-stock-warmup] [--lean-arena] "
                 "[--lean-direct]] "
                 "[--sample-arm 0|1] "
                 "[--profile] [--inspect] [--skip-cache]\n");
    return 2;
  }
  const std::string input = argv[1];
  const std::string data_json = argv[2];
  const std::string outdir = argv[3];
  std::string name;
  bool do_bench = true, do_verify = true, inspect = false, profile = false,
       skip_cache = false, do_direct = true;
  int sample_w = 0, sample_s = 0, census_w = 0, census_s = 0;
  uint32_t sample_seed = 20260826u;
  int sample_chain = 1;
  // F-16 (pre-registered, Design-3 sweep plumbing): NUTS target-acceptance
  // (delta) and tree-depth cap exposed on the CLI. Defaults are NutsConfig's
  // own (0.8 / 10), i.e. without the flags the behavior is byte-identical.
  double sample_delta = 0.8;
  int sample_max_depth = 10;
  // F-14 (batch-throughput arm d): --fits N runs N independent fits
  // in-process after the ONE model+emit+dlopen above (fit i seeded
  // --seed + i). 0 = off, which is the only default: without the flag
  // this tool's behavior is byte-identical to before.
  int sample_fits = 0;
  int fits_chains = 4;
  std::string sample_sampler = "nuts";
  // F-22 (ii): --lean (default off) + --sample-arm (default both).
  // F-23: --lean now runs LEAN FROM ITERATION 0 (warmup included, the
  // vendored stan adaptation objects over the lean traversal);
  // --lean-stock-warmup selects the F-22 two-phase mode as the fallback.
  bool sample_lean = false;
  bool sample_lean_stock_warmup = false;
  // F-30: --lean-arena (implies --lean, default off) swaps the lean
  // transition for the flat-arena explicit-stack traversal. --lean alone
  // keeps calling the UNTOUCHED f24 transition (byte-identical by
  // construction); no flag = the default path, untouched.
  bool sample_lean_arena = false;
  // fortk F-32: --lean-direct (implies --lean-arena, default off) routes
  // the lean loop's potential evaluations through fortk_grad_direct when
  // the carve is EXACTLY one region (F-4b's eligibility test); multi-
  // region graphs keep the executor path unchanged. Draws bitwise
  // unchanged (F-4b proved identical doubles).
  bool sample_lean_direct = false;
  int sample_arm = -1;
  // F-9: --init pf replaces the uniform(-2,2) init with a draw from one
  // multi-path Pathfinder run over the fused executor; --pf-seed pins that
  // run's seed separately so sibling chain processes (different --seed each)
  // can share ONE pf run's draws, as the registered protocol requires.
  std::string sample_init = "u";
  uint32_t sample_pf_seed = 0;  // 0 = follow --seed
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--name" && i + 1 < argc) name = argv[++i];
    else if (a == "--no-bench") do_bench = false;
    else if (a == "--no-verify") do_verify = false;
    else if (a == "--no-direct") do_direct = false;
    else if (a == "--inspect") inspect = true;
    else if (a == "--profile") profile = true;
    else if (a == "--skip-cache") skip_cache = true;
    else if (a == "--sample" && i + 2 < argc) {
      sample_w = std::atoi(argv[++i]);
      sample_s = std::atoi(argv[++i]);
    } else if (a == "--census" && i + 2 < argc) {
      census_w = std::atoi(argv[++i]);
      census_s = std::atoi(argv[++i]);
    }
    // F-8 measurement plumbing (pre-registered): seed/chain-id/sampler
    // selection for the --sample path. Defaults reproduce the old hardcoded
    // behavior exactly (seed 20260826, chain 1, nuts).
    else if (a == "--seed" && i + 1 < argc) sample_seed = (uint32_t)std::stoul(argv[++i]);
    else if (a == "--chain-id" && i + 1 < argc) sample_chain = std::stoi(argv[++i]);
    // F-16 plumbing (pre-registered): delta/depth sweep. Consumed by the
    // nuts arm (delta + max_depth) and the walnuts arm (max_depth).
    else if (a == "--delta" && i + 1 < argc) sample_delta = std::stod(argv[++i]);
    else if (a == "--max-depth" && i + 1 < argc) sample_max_depth = std::stoi(argv[++i]);
    else if (a == "--sampler" && i + 1 < argc) {
      sample_sampler = argv[++i];
      if (sample_sampler != "nuts" && sample_sampler != "walnuts")
        reject("unknown sampler " + sample_sampler);
    }
    // F-9 plumbing (pre-registered): Pathfinder init for BOTH samplers.
    else if (a == "--init" && i + 1 < argc) {
      sample_init = argv[++i];
      if (sample_init != "u" && sample_init != "pf")
        reject("unknown init " + sample_init);
    } else if (a == "--pf-seed" && i + 1 < argc)
      sample_pf_seed = (uint32_t)std::stoul(argv[++i]);
    // F-14 plumbing: --fits requires --sample (the W S shape is the fit
    // shape); --chains selects the per-fit chain count (default 4, the
    // R-hat convention).
    else if (a == "--fits" && i + 1 < argc) sample_fits = std::stoi(argv[++i]);
    else if (a == "--chains" && i + 1 < argc) fits_chains = std::stoi(argv[++i]);
    // F-22 plumbing (pre-registered): --lean runs the sampling half of the
    // nuts arm through the lean driver; --sample-arm restricts --sample to
    // one executor (1 = fused only) so callgrind runs do not trace the
    // other arm. F-23: --lean = lean from iteration 0 (warmup included);
    // --lean-stock-warmup = the F-22 two-phase mode (fallback). Both
    // default off; neither changes any default-path byte.
    else if (a == "--lean") sample_lean = true;
    else if (a == "--lean-stock-warmup") {
      sample_lean = true;
      sample_lean_stock_warmup = true;
    } else if (a == "--lean-arena") {  // F-30 (pre-registered)
      sample_lean = true;
      sample_lean_arena = true;
    } else if (a == "--lean-direct") {  // fortk F-32 (pre-registered)
      sample_lean = true;
      sample_lean_arena = true;
      sample_lean_direct = true;
    } else if (a == "--sample-arm" && i + 1 < argc) {
      sample_arm = std::stoi(argv[++i]);
      if (sample_arm != 0 && sample_arm != 1)
        reject("--sample-arm must be 0 or 1");
    }
    else reject("unknown arg " + a);
  }
  if (name.empty()) {
    size_t q = input.find_last_of('/');
    name = q == std::string::npos ? input : input.substr(q + 1);
    q = name.find('.');
    if (q != std::string::npos) name = name.substr(0, q);
  }
  stanli::register_fortk_region_kernel();

  // F-25 (v6, multi-pass): NORMAL_LPDF wide scalar-sigma loops ride the
  // F-7 multi-pass shape (pass A elementwise y_scaled into a block-local
  // array, pass B pure block-of-4 reductions); FMA-bwd scalar-cell
  // reductions block-of-4 (n>=32); bwd la memset elimination via
  // first-write conversion (converted classes only; anything
  // uninstrumented keeps the memset and stays exact).
  // F-34 (v7, dead-cell compaction): obs-chain intermediates no longer
  // get bwd la ranges (their cells were never materialized but were
  // zeroed by the la memset — hier_2pl's 96,000-of-96,251 cells = the
  // F-32 31.2% attribution); the fused head's adj temp now keys on the
  // chain SOURCES' cells instead of th's.
  const std::string emitter_version = "fortk-t2r-v7";

  double t0 = now_s();
  std::string tmir;
  if (input.size() > 5 && input.substr(input.size() - 5) == ".sexp")
    tmir = slurp(input.c_str());
  else
    tmir = run_stanc(input);
  const double t_stanc = now_s() - t0;

  t0 = now_s();
  stanli::DataMap data = stanli::DataMap::from_json(slurp(data_json.c_str()));
  stanli::CompiledModel cm = stanli::compile_model(tmir, data);
  const double t_lower = now_s() - t0;

  const stanli::Graph& g = cm.graph;
  std::set<int> fill_slots;
  for (const auto& f : cm.fills) fill_slots.insert(f.first);

  // ---- carve + rewrite (op list) ----
  t0 = now_s();
  std::vector<RegionPlan> plans = carve(g, fill_slots);
  if (plans.empty()) reject("no carveable region (all ops unsupported?)");

  std::vector<stanli::Op> rewritten;
  std::vector<int> region_at;  // region idx -> rewritten op index
  {
    size_t pi = 0;
    for (int i = 0; i < (int)g.ops.size(); ++i) {
      if (pi < plans.size() && plans[pi].op_begin == i) {
        region_at.push_back((int)rewritten.size());
        rewritten.push_back(stanli::Op{});  // the region op
        for (size_t k = 2; k < plans[pi].live_out.size(); ++k)
          rewritten.push_back(stanli::Op{});  // markers
        i = plans[pi].op_end - 1;
        ++pi;
      } else {
        rewritten.push_back(g.ops[i]);
      }
    }
  }
  stanli::Graph g2;
  g2.slots = g.slots;
  g2.result_slot = g.result_slot;
  g2.ops = rewritten;
  for (size_t r = 0; r < plans.size(); ++r) {
    const auto& p = plans[r];
    g2.ops[region_at[r]].opcode = stanli::OP_FORTK_REGION;
    g2.ops[region_at[r]].out = p.live_out[0];
    g2.ops[region_at[r]].out2 =
        p.live_out.size() > 1 ? p.live_out[1] : -1;
    for (size_t k = 2; k < p.live_out.size(); ++k) {
      stanli::Op& mop = g2.ops[region_at[r] + k - 1];
      mop.opcode = stanli::OP_FORTK_REGION;
      mop.out = p.live_out[k];
    }
  }

  Layout L;
  L.build(g2);
  const double t_carve = now_s() - t0;

  if (inspect) {
    std::printf("CARVE regions=%zu ops=%zu->%zu\n", plans.size(), g.ops.size(),
                g2.ops.size());
    for (size_t r = 0; r < plans.size(); ++r) {
      const auto& p = plans[r];
      std::printf("  region %zu: ops[%d,%d) live_in=[", r, p.op_begin,
                  p.op_end);
      for (size_t k = 0; k < p.live_in.size(); ++k)
        std::printf("%s%d", k ? "," : "", p.live_in[k]);
      std::printf("] live_out=[");
      for (size_t k = 0; k < p.live_out.size(); ++k)
        std::printf("%s%d", k ? "," : "", p.live_out[k]);
      std::printf("] internal=%zu snap=%zu\n", p.internal.size(), p.snap.size());
    }
  }

  // ---- per-region scratch layout, emission, compile/cache, artifacts ----
  const char* cce = std::getenv("FORTK_CC");
  const std::string cc = cce ? cce : "clang";
  const char* cache_env = std::getenv("FORTK_REGION_CACHE");
  const std::string cachedir = cache_env ? cache_env : outdir + "/cache";
  ::mkdir(outdir.c_str(), 0755);
  if (!skip_cache) ::mkdir(cachedir.c_str(), 0755);

  double t_clang = 0, t_dlopen = 0;
  int misses = 0, hits = 0;
  std::vector<std::shared_ptr<RegionArtifact>> artifacts;
  const double t_regions_start = now_s();
  CompilePool pool;  // F-7: <= 4 concurrent clangs over per-region .c files

  for (size_t r = 0; r < plans.size(); ++r) {
    RegionPlan& p = plans[r];
    p.key = region_key(g, p, L, emitter_version,
                       cc + "|O2|march=native|ffp-contract=off|vm1");
    // Internal slot locals are named by their (unique) arena offset; the
    // scratch window holds [boundary-input snapshots][bwd value spills]
    // [per-op temps]. Internal adjoints are a bwd-local array, indexed
    // from 0.
    for (int s : p.internal) p.val_off[s] = L.off[s];
    // F-7 obs-chain fusion: detect before the bwd-value scan so fused-away
    // ops stop spilling and the chain's source slots start.
    for (int oi = p.op_begin; oi < p.op_end; ++oi) {
      ObsChain c;
      if (detect_obs_chain(g, p, oi, c)) {
        p.obs_chains[oi] = c;
        for (int f : {c.ga, c.gm0, c.gm1, c.sub, c.mul}) {
          p.fused_away.insert(f);
          // F-34: this fused producer's OUT slot's adjoint cells are dead.
          p.obs_dead_slots.insert(g.ops[f].out);
        }
      }
    }
    int64_t off = 0;
    for (int s : p.snap) {
      p.snap_off[s] = off;
      off += g.slots[s].len;
    }
    // Slots whose VALUES the backward references (per bwd rule): MUL/FMA
    // other-operand, GEMM A/B, nid_glm sigma, CHOL_CORR raw input, and
    // CONSTRAIN_LU's two bounds (clu_bwd rereads them elementwise).
    for (int oi = p.op_begin; oi < p.op_end; ++oi) {
      if (p.fused_away.count(oi)) continue;
      const stanli::Op& op = g.ops[oi];
      int k0 = 0, k1 = -1;  // inclusive arg range to snapshot
      if (op.opcode == stanli::OP_MUL || op.opcode == stanli::OP_FMA ||
          op.opcode == stanli::OP_GEMM) {
        k0 = 0;
        k1 = 1;
      } else if (op.opcode == stanli::OP_NORMAL_ID_GLM_LPDF) {
        k0 = 4;
        k1 = 4;
      } else if (op.opcode == stanli::OP_CONSTRAIN_CHOL_CORR) {
        k0 = 0;
        k1 = 0;
      } else if (op.opcode == stanli::OP_CONSTRAIN_LU) {
        k0 = 1;
        k1 = 2;
      } else {
        continue;
      }
      for (int k = k0; k <= k1 && k < op.n_in; ++k)
        if (p.val_off.count(op.in[k])) p.bwd_val_snap.insert(op.in[k]);
    }
    // The fused backward recomputes a/d from the chain's source slots
    // (F-5 pass-3), so their values must survive into the reverse sweep.
    for (const auto& [boi, c] : p.obs_chains) {
      (void)boi;
      for (int s : {g.ops[c.ga].in[0], g.ops[c.gm0].in[0], g.ops[c.gm1].in[0]})
        if (p.val_off.count(s)) p.bwd_val_snap.insert(s);
    }
    for (int s : p.bwd_val_snap) {
      p.ivsnap_off[s] = off;
      off += g.slots[s].len;
    }
    {
      Emitter probe{g, L, p, fill_slots, ""};
      int64_t aoff = 0;
      for (int s : p.internal) {
        // F-34: obs-chain intermediates never get adjoint cells (see
        // RegionPlan::obs_dead_slots) — dropping their ranges is what
        // shrinks the bwd la array (and its memset) to the live set.
        if (p.obs_dead_slots.count(s)) continue;
        int ncons = 0;
        for (int i = p.op_begin; i < p.op_end; ++i)
          for (int k = 0; k < g.ops[i].n_in; ++k)
            if (g.ops[i].in[k] == s) ++ncons;
        if (ncons > 0) {
          p.iadj_off[s] = aoff;
          aoff += g.slots[s].len;
        }
      }
      p.iadj_base = 0;
      p.iadj_len = aoff;
      for (int oi = p.op_begin; oi < p.op_end; ++oi)
        register_temps(g, g.ops[oi], oi, probe, p, off);
    }
    p.scratch_len = off;

    std::vector<std::string> idata_names(g.ops.size());
    std::map<std::string, std::vector<int>> idatas;
    for (int oi = p.op_begin; oi < p.op_end; ++oi) {
      const stanli::Op& op = g.ops[oi];
      if (op.opcode == stanli::OP_GATHER ||
          op.opcode == stanli::OP_BERNOULLI_LOGIT_LPMF ||
          op.opcode == stanli::OP_BERNOULLI_LPMF ||
          op.opcode == stanli::OP_BERNOULLI_LOGIT_GLM_LPMF) {
        const std::string nm = "id" + std::to_string(oi);
        idata_names[oi] = nm;
        idatas[nm] = std::vector<int>(op.idata, op.idata + op.n_idata);
      }
    }

    const std::string sofile = cachedir + "/" + p.key + ".so";
    const std::string cfile = cachedir + "/" + p.key + ".c";
    const std::string sym = "fortk_r_" + p.key;
    const bool have = !skip_cache && ::access(sofile.c_str(), R_OK) == 0;

    size_t c_bytes = 0;
    if (!have) {
      bool vm = false;
      std::string ctext =
          emit_region_c(g, L, p, fill_slots, idata_names, idatas, false, &vm);
      c_bytes = ctext.size();
      {
        std::ofstream f(cfile);
        f << ctext;
        if (!f) reject("cannot write " + cfile);
      }
      pool.submit(cc, cfile, sofile, vm);
      ++misses;
      std::printf("REGION %zu key=%s ops=%d scratch=%lld c_bytes=%zu%s\n",
                  r, p.key.c_str(), p.op_end - p.op_begin,
                  (long long)p.scratch_len, c_bytes, vm ? " vecmath" : "");
    } else {
      ++hits;
      std::printf("REGION %zu key=%s ops=%d scratch=%lld hit\n", r, p.key.c_str(),
                  p.op_end - p.op_begin, (long long)p.scratch_len);
    }
  }
  pool.drain();
  t_clang = pool.total;

  for (size_t r = 0; r < plans.size(); ++r) {
    RegionPlan& p = plans[r];
    const std::string sofile = cachedir + "/" + p.key + ".so";
    const std::string sym = "fortk_r_" + p.key;
    double t1 = now_s();
    void* h = ::dlopen(sofile.c_str(), RTLD_NOW);
    if (!h) reject(std::string("dlopen: ") + ::dlerror());
    auto art = std::make_shared<RegionArtifact>();
    art->so_handle = h;
    art->so_path = sofile;
    art->fwd = (void (*)(double*, double*))::dlsym(h, (sym + "_fwd").c_str());
    art->bwd =
        (void (*)(double*, double*, double*))::dlsym(h, (sym + "_bwd").c_str());
    if (!art->fwd || !art->bwd) reject("dlsym failed for " + sym);
    t_dlopen += now_s() - t1;

    int64_t abeg = std::numeric_limits<int64_t>::max(), aend = 0;
    for (int s : p.live_in)
      if (L.adj_off[s] >= 0) {
        abeg = std::min(abeg, L.adj_off[s]);
        aend = std::max(aend, L.adj_off[s] + g.slots[s].len);
      }
    for (int s : p.live_out) {
      abeg = std::min(abeg, L.adj_off[s]);
      aend = std::max(aend, L.adj_off[s] + g.slots[s].len);
    }
    art->adj_span_begin = abeg == std::numeric_limits<int64_t>::max() ? 0 : abeg;
    art->adj_span_len = abeg == std::numeric_limits<int64_t>::max() ? 0 : aend - abeg;
    for (int s : p.live_in) {
      art->in_val_off.push_back(L.off[s]);
      art->in_len.push_back(g.slots[s].len);
      art->in_adj_off.push_back(L.adj_off[s]);
    }
    for (int s : p.live_out) {
      art->out_val_off.push_back(L.off[s]);
      art->out_len.push_back(g.slots[s].len);
      art->out_adj_off.push_back(L.adj_off[s]);
    }
    art->out0_val_off = L.off[p.live_out[0]];
    art->out0_adj_off = L.adj_off[p.live_out[0]];
    art->scratch_len = p.scratch_len;
    art->key = p.key;

    g2.udata_pool.push_back(art);
    g2.ops[region_at[r]].udata = art.get();
    for (size_t k = 2; k < p.live_out.size(); ++k) {
      auto mk = std::make_shared<RegionArtifact>();
      mk->marker = true;
      g2.udata_pool.push_back(mk);
      g2.ops[region_at[r] + k - 1].udata = mk.get();
    }
    artifacts.push_back(art);
  }
  const double t_emit = now_s() - t_regions_start - t_clang - t_dlopen;

  // ---- executors ----
  t0 = now_s();
  stanli::Executor ex0(g);
  cm.bind(ex0);
  stanli::Executor ex1(std::move(g2));
  cm.bind(ex1);
  const double t_exec = now_s() - t0;
  const int64_t np = ex0.n_params();
  if ((int64_t)ex1.n_params() != np) reject("param count mismatch");

  std::printf("FORTK name=%s nparams=%lld ops=%zu->%zu regions=%zu "
              "stanc_s=%.3f lower_s=%.3f carve_s=%.3f emit_s=%.3f "
              "clang_s=%.3f dlopen_s=%.3f exec_s=%.3f cache miss/hit=%d/%d "
              "stanc_mode=%s\n",
              name.c_str(), (long long)np, g.ops.size(), ex1.graph().ops.size(),
              plans.size(), t_stanc, t_lower, t_carve, t_emit, t_clang,
              t_dlopen, t_exec, misses, hits, g_stanc_mode.c_str());

  // ---- F-4b (i): single-region direct path ----
  // When the carve is EXACTLY one region covering every op (nothing left
  // interpreted), also emit the self-contained fortk_grad_direct fn and
  // verify + bench through it alongside the executor-installed path.
  using DirectFn = void (*)(const double*, int, double*, double*);
  DirectFn direct_fn = nullptr;
  if (do_direct) {
    bool eligible = plans.size() == 1 && plans[0].op_begin == 0 &&
                    plans[0].op_end == (int)g.ops.size() &&
                    plans[0].live_out.size() == 1 &&
                    plans[0].live_out[0] == g.result_slot &&
                    plans[0].snap.empty();
    for (const auto& op : g.ops)
      for (int k = 0; k < op.n_in; ++k)
        if (op.in[k] == g.result_slot)
          eligible = false;  // `res` local must stay single-assignment
    if (eligible) {
      RegionPlan& p = plans[0];
      const std::string dkey = p.key + "-d3";
      const std::string sofile = cachedir + "/" + dkey + ".so";
      const std::string cfile = cachedir + "/" + dkey + ".c";
      const bool have = !skip_cache && ::access(sofile.c_str(), R_OK) == 0;
      double tdc = 0;
      size_t c_bytes = 0;
      if (!have) {
        std::vector<std::string> idata_names(g.ops.size());
        std::map<std::string, std::vector<int>> idatas;
        for (int oi = p.op_begin; oi < p.op_end; ++oi) {
          const stanli::Op& op = g.ops[oi];
          if (op.opcode == stanli::OP_GATHER ||
              op.opcode == stanli::OP_BERNOULLI_LOGIT_LPMF ||
              op.opcode == stanli::OP_BERNOULLI_LPMF ||
              op.opcode == stanli::OP_BERNOULLI_LOGIT_GLM_LPMF) {
            const std::string nm = "id" + std::to_string(oi);
            idata_names[oi] = nm;
            idatas[nm] =
                std::vector<int>(op.idata, op.idata + op.n_idata);
          }
        }
        bool vm = false;
        const std::string ctext =
            emit_region_c(g, L, p, fill_slots, idata_names, idatas, true, &vm);
        c_bytes = ctext.size();
        {
          std::ofstream f(cfile);
          f << ctext;
          if (!f) reject("cannot write " + cfile);
        }
        tdc = compile_so(cc, cfile, sofile, vm);
      }
      void* dh = ::dlopen(sofile.c_str(), RTLD_NOW);
      if (!dh) reject(std::string("dlopen direct: ") + ::dlerror());
      direct_fn = (DirectFn)::dlsym(dh, "fortk_grad_direct");
      if (!direct_fn) reject("dlsym fortk_grad_direct");
      // Install the dataset: per-fill static arrays, keyed by value-arena
      // offset. Keeps the cached artifact structure-only.
      for (const auto& f : cm.fills) {
        void* dst = ::dlsym(dh, ("fortk_D" + std::to_string(L.off[f.first])).c_str());
        if (!dst) reject("dlsym D-fill for slot " + std::to_string(f.first));
        if ((int64_t)f.second.size() != g.slots[f.first].len)
          reject("fill length mismatch slot " + std::to_string(f.first));
        std::memcpy(dst, f.second.data(),
                    sizeof(double) * f.second.size());
      }
      std::printf("DIRECT key=%s clang_s=%.3f%s c_bytes=%zu fill_arrays=%zu "
                  "scratch=%lld\n",
                  dkey.c_str(), tdc, have ? " hit" : " miss", c_bytes,
                  cm.fills.size(), (long long)p.scratch_len);
    } else {
      std::printf("DIRECT ineligible: regions=%zu cover=[%d,%d) of %zu ops "
                  "(needs exactly one region over all ops)\n",
                  plans.size(), plans.empty() ? -1 : plans[0].op_begin,
                  plans.empty() ? -1 : plans[0].op_end, g.ops.size());
    }
  }

  // fortk F-32: arm the lean loop's gradient-call seam. Only under
  // --lean-direct AND the F-4b eligibility test above (exactly one region
  // covering every op); multi-region graphs keep the executor path
  // unchanged (hier_2pl class), and every other flag combination leaves
  // the seam null = f30 behavior byte-identical.
  if (sample_lean_direct) {
    if (direct_fn) {
      fortk_f22::g_lean_direct_fn = direct_fn;
      std::printf("LEAN_SEAM armed=1 fn=fortk_grad_direct nparams=%lld "
                  "(lean loop: direct path; stock loop untouched)\n",
                  (long long)np);
    } else {
      std::printf("LEAN_SEAM armed=0 reason=multi-region "
                  "(executor path unchanged)\n");
    }
  }

  int rc = 0;

  // Debug: compare live-out VALUES after one forward.
  if (std::getenv("FORTK_DEBUG_VALUES")) {
    std::vector<double> pt(np), gr(np);
    std::mt19937 rng(20260826u);
    std::normal_distribution<double> n01(0.0, 1.0);
    for (int64_t k = 0; k < np; ++k) pt[k] = n01(rng);
    std::memcpy(ex0.params_data(), pt.data(), sizeof(double) * np);
    std::memcpy(ex1.params_data(), pt.data(), sizeof(double) * np);
    if (std::getenv("FORTK_DEBUG_FLIP")) {
      ex1.gradient(gr.data());
      ex0.gradient(gr.data());
    } else {
      ex0.gradient(gr.data());
      ex1.gradient(gr.data());
    }
    if (const char* sl = std::getenv("FORTK_DEBUG_SLOTS")) {
      std::istringstream iss(sl);
      int so;
      while (iss >> so) {
        const double* a = ex0.value_ptr(so);
        const double* b = ex1.value_ptr(so);
        std::fprintf(stderr, "s%d exec:", so);
        for (int64_t k = 0; k < std::min<int64_t>(g.slots[so].len, 8); ++k)
          std::fprintf(stderr, " %.17g", a[k]);
        std::fprintf(stderr, "\n   fused:");
        for (int64_t k = 0; k < std::min<int64_t>(g.slots[so].len, 8); ++k)
          std::fprintf(stderr, " %.17g", b[k]);
        std::fprintf(stderr, "\n");
      }
    }
    if (std::getenv("FORTK_DEBUG_MVN")) {
      auto dump_mvns = [](const char* tag, const stanli::Graph& gg) {
        int shown = 0;
        for (size_t i = 0; i < gg.ops.size() && shown < 3; ++i) {
          const stanli::Op& op = gg.ops[i];
          if (op.opcode != stanli::OP_MULTI_NORMAL_CHOL_LPDF) continue;
          std::fprintf(stderr,
                       "%s MVN op%zu v=%02x n_in=%d in=[%d,%d,%d] "
                       "n_idata=%lld idata=[%d,%d,...] slotlens=[%lld,%lld,%lld]\n",
                       tag, i, op.variant, op.n_in, op.in[0], op.in[1],
                       op.in[2], (long long)op.n_idata, op.idata ? op.idata[0] : -999,
                       op.n_idata > 1 ? op.idata[1] : -999,
                       (long long)gg.slots[op.in[0]].len,
                       (long long)gg.slots[op.in[1]].len,
                       (long long)gg.slots[op.in[2]].len);
          ++shown;
        }
      };
      dump_mvns("ex0", ex0.graph());
      dump_mvns("ex1", ex1.graph());
    }
    if (std::getenv("FORTK_DEBUG_ALL")) {
      for (size_t so = 0; so < g.slots.size(); ++so) {
        const double* a = ex0.value_ptr((int)so);
        const double* b = ex1.value_ptr((int)so);
        double md = 0;
        for (int64_t k = 0; k < g.slots[so].len; ++k)
          md = std::max(md, std::fabs(a[k] - b[k]));
        if (md > 1e-12)
          std::fprintf(stderr, "DIVERGE s%d len=%lld maxabs=%.6g\n", (int)so,
                       (long long)g.slots[so].len, md);
      }
      std::fprintf(stderr, "lp exec=%.17g fused=%.17g\n", ex0.forward(),
                   ex1.forward());
    }
    for (size_t r = 0; r < plans.size(); ++r)
      for (int so : plans[r].live_out) {
        const double* a = ex0.value_ptr(so);
        const double* b = ex1.value_ptr(so);
        std::fprintf(stderr, "live_out s%d len=%lld exec:", so,
                     (long long)g.slots[so].len);
        for (int64_t k = 0; k < std::min<int64_t>(g.slots[so].len, 8); ++k)
          std::fprintf(stderr, " %.17g", a[k]);
        std::fprintf(stderr, "\n             fused:");
        for (int64_t k = 0; k < std::min<int64_t>(g.slots[so].len, 8); ++k)
          std::fprintf(stderr, " %.17g", b[k]);
        std::fprintf(stderr, "\n");
      }
  }

  // ---- gate (a): gradient parity, 64 seeded points ----
  if (do_verify) {
    std::mt19937 rng(20260826u);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::vector<double> pt(np), g0v(np), g1v(np);
    double worst_g = 0, worst_l = 0;
    const bool dbg = std::getenv("FORTK_DEBUG") != nullptr;
    for (int it = 0; it < 64; ++it) {
      for (int64_t k = 0; k < np; ++k) pt[k] = n01(rng);
      std::memcpy(ex0.params_data(), pt.data(), sizeof(double) * np);
      std::memcpy(ex1.params_data(), pt.data(), sizeof(double) * np);
      const double l0 = ex0.gradient(g0v.data());
      const double l1 = ex1.gradient(g1v.data());
      double dn = 0, dd = 0;
      for (int64_t k = 0; k < np; ++k) {
        const double e = g1v[k] - g0v[k];
        dn += e * e;
        dd += g0v[k] * g0v[k];
      }
      worst_g = std::max(worst_g, std::sqrt(dn / dd));
      worst_l =
          std::max(worst_l, std::fabs(l1 - l0) / std::max(std::fabs(l0), 1e-12));
      if (dbg && it < 2) {
        std::fprintf(stderr, "pt%d lp %.17g vs %.17g\n", it, l0, l1);
        for (int64_t k = 0; k < np; ++k)
          std::fprintf(stderr, "  g[%lld] exec=%+.15e fused=%+.15e\n",
                       (long long)k, g0v[k], g1v[k]);
      }
    }
    const bool pass = worst_g < 1e-9 && worst_l < 1e-9;
    std::printf("VERIFY points=64 seed=20260826 grad_relL2_max=%.3e "
                "logp_rel_max=%.3e GATE_CORRECTNESS=%s\n",
                worst_g, worst_l, pass ? "PASS" : "FAIL");
    if (!pass) rc = 1;

    // F-4b gate (a): the direct fn against the UNMODIFIED executor.
    if (direct_fn) {
      std::mt19937 rng2(20260826u);
      std::normal_distribution<double> n02(0.0, 1.0);
      double worst_gd = 0, worst_ld = 0;
      for (int it = 0; it < 64; ++it) {
        for (int64_t k = 0; k < np; ++k) pt[k] = n02(rng2);
        std::memcpy(ex0.params_data(), pt.data(), sizeof(double) * np);
        const double l0 = ex0.gradient(g0v.data());
        double ld = 0;
        direct_fn(pt.data(), (int)np, g1v.data(), &ld);
        double dn = 0, dd = 0;
        for (int64_t k = 0; k < np; ++k) {
          const double e = g1v[k] - g0v[k];
          dn += e * e;
          dd += g0v[k] * g0v[k];
        }
        worst_gd = std::max(worst_gd, std::sqrt(dn / dd));
        worst_ld = std::max(worst_ld,
                            std::fabs(ld - l0) /
                                std::max(std::fabs(l0), 1e-12));
      }
      const bool passd = worst_gd < 1e-9 && worst_ld < 1e-9;
      std::printf("VERIFY_DIRECT points=64 seed=20260826 grad_relL2_max=%.3e "
                  "logp_rel_max=%.3e GATE_DIRECT_CORRECTNESS=%s\n",
                  worst_gd, worst_ld, passd ? "PASS" : "FAIL");
      if (!passd) rc = 1;
    }
  }

  // ---- gate (b): perf ----
  // Medians captured for the census block (implied grad-share arithmetic).
  double exec_unfused_ns = -1, exec_fused_ns = -1, direct_med_ns = -1;
  if (do_bench) {
    std::vector<double> theta(np);
    for (int64_t i = 0; i < np; ++i)
      theta[i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
    std::memcpy(ex0.params_data(), theta.data(), sizeof(double) * np);
    std::memcpy(ex1.params_data(), theta.data(), sizeof(double) * np);
    std::vector<double> grad(np);
    double sink = 0;
    {
      auto w0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 1000; ++i) {
        sink += ex0.gradient(grad.data());
        sink += ex1.gradient(grad.data());
        if (std::chrono::steady_clock::now() - w0 >
            std::chrono::milliseconds(300))
          break;
      }
    }
    int64_t iters = 0;
    {
      auto t1 = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - t1 <
             std::chrono::milliseconds(250)) {
        for (int i = 0; i < 100; ++i) {
          sink += ex0.gradient(grad.data());
          sink += ex1.gradient(grad.data());
        }
        iters += 100;
      }
      iters = std::min<int64_t>(20000000, std::max<int64_t>(1000, iters * 4));
    }
    std::vector<double> a_ns(3), b_ns(3);
    for (int rep = 0; rep < 3; ++rep) {
      auto t1 = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < iters; ++i) sink += ex0.gradient(grad.data());
      auto t2 = std::chrono::steady_clock::now();
      a_ns[rep] =
          std::chrono::duration<double, std::nano>(t2 - t1).count() / iters;
      t1 = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < iters; ++i) sink += ex1.gradient(grad.data());
      t2 = std::chrono::steady_clock::now();
      b_ns[rep] =
          std::chrono::duration<double, std::nano>(t2 - t1).count() / iters;
    }
    std::sort(a_ns.begin(), a_ns.end());
    std::sort(b_ns.begin(), b_ns.end());
    exec_unfused_ns = a_ns[1];
    exec_fused_ns = b_ns[1];
    std::printf("BENCH_EXEC iters=%lld unfused_ns=%.1f fused_ns=%.1f ratio=%.3f "
                "unfused_reps=[%.1f,%.1f,%.1f] fused_reps=[%.1f,%.1f,%.1f] "
                "sink=%.6g\n",
                (long long)iters, a_ns[1], b_ns[1], a_ns[1] / b_ns[1], a_ns[0],
                a_ns[1], a_ns[2], b_ns[0], b_ns[1], b_ns[2], sink);

    // kernel-only: the region fns called directly (F-3-comparable), each
    // iteration clearing exactly the region-touched adjoint cells.
    {
      std::vector<std::vector<double>> scratch(plans.size());
      for (size_t r = 0; r < plans.size(); ++r)
        scratch[r].assign((size_t)artifacts[r]->scratch_len + 8, 0.0);
      std::vector<double> arena((size_t)L.n_values, 0.0);
      // Prime the arena from the fused executor after a forward: fills,
      // params, and every surviving op's output land at the right offsets.
      ex1.gradient(grad.data());
      for (size_t s = 0; s < g.slots.size(); ++s)
        std::memcpy(arena.data() + L.off[s], ex1.value_ptr((int)s),
                    sizeof(double) * (size_t)g.slots[s].len);
      int64_t maxend = 0;
      for (auto& a : artifacts)
        maxend = std::max(maxend, a->adj_span_begin + a->adj_span_len);
      std::vector<double> adjbuf((size_t)std::max<int64_t>(maxend, 8), 0.0);
      double lsum = 0;
      auto run_k = [&]() {
        for (size_t r = 0; r < plans.size(); ++r) {
          RegionArtifact* a = artifacts[r].get();
          if (a->adj_span_len > 0)
            std::memset(adjbuf.data() + a->adj_span_begin, 0,
                        sizeof(double) * (size_t)a->adj_span_len);
          a->fwd(arena.data(), scratch[r].data());
          a->bwd(arena.data(), adjbuf.data(), scratch[r].data());
          lsum += arena[a->out0_val_off];
        }
      };
      for (int i = 0; i < 200; ++i) run_k();
      const int64_t kit = std::min<int64_t>(iters, 2000000);
      auto t1 = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < kit; ++i) run_k();
      auto t2 = std::chrono::steady_clock::now();
      const double kns =
          std::chrono::duration<double, std::nano>(t2 - t1).count() / kit;
      std::printf("BENCH_KERNEL region_fns_ns=%.1f regions=%zu sink=%.6g\n",
                  kns, plans.size(), lsum);
    }

    // F-4b gate (b): kernel-only through the single direct fn (F-3 protocol:
    // bench_grad-matched theta, in-C loop, 3 reps, median). With
    // FORTK_DIRECT_REF=<f3.so>, the F-3 artifact (fortk_logp_grad) is timed
    // interleaved in the SAME loop — the same-protocol reference the gate
    // names ("within noise of 19.4 ns").
    if (direct_fn) {
      using F3Fn = void (*)(const double*, int, double*, double*);
      F3Fn ref_fn = nullptr;
      if (const char* ref = std::getenv("FORTK_DIRECT_REF")) {
        void* rh = ::dlopen(ref, RTLD_NOW);
        if (!rh) reject(std::string("dlopen ref: ") + ::dlerror());
        ref_fn = (F3Fn)::dlsym(rh, "fortk_logp_grad");
        if (!ref_fn) reject("dlsym ref fortk_logp_grad");
      }
      std::vector<double> gd(np), gr(np);
      double lp = 0, lpr = 0, sinkd = 0;
      direct_fn(theta.data(), (int)np, gd.data(), &lp);
      if (ref_fn) ref_fn(theta.data(), (int)np, gr.data(), &lpr);
      int64_t dit = 0;
      {
        auto t1 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t1 <
               std::chrono::milliseconds(250)) {
          for (int i = 0; i < 100; ++i) {
            direct_fn(theta.data(), (int)np, gd.data(), &lp);
            if (ref_fn) ref_fn(theta.data(), (int)np, gr.data(), &lpr);
          }
          dit += 100;
        }
      }
      std::vector<double> d_ns(3), r_ns(3);
      for (int rep = 0; rep < 3; ++rep) {
        auto t1 = std::chrono::steady_clock::now();
        for (int64_t i = 0; i < dit; ++i)
          direct_fn(theta.data(), (int)np, gd.data(), &lp);
        auto t2 = std::chrono::steady_clock::now();
        d_ns[rep] =
            std::chrono::duration<double, std::nano>(t2 - t1).count() / dit;
        if (ref_fn) {
          t1 = std::chrono::steady_clock::now();
          for (int64_t i = 0; i < dit; ++i)
            ref_fn(theta.data(), (int)np, gr.data(), &lpr);
          t2 = std::chrono::steady_clock::now();
          r_ns[rep] =
              std::chrono::duration<double, std::nano>(t2 - t1).count() / dit;
        }
        sinkd += gd[0] + lp + gr[0] + lpr;
      }
      std::sort(d_ns.begin(), d_ns.end());
      std::sort(r_ns.begin(), r_ns.end());
      direct_med_ns = d_ns[1];
      if (ref_fn)
        std::printf("BENCH_DIRECT iters=%lld direct_ns=%.1f "
                    "direct_reps=[%.1f,%.1f,%.1f] ref_ns=%.1f "
                    "ref_reps=[%.1f,%.1f,%.1f] direct/ref=%.3f sink=%.6g\n",
                    (long long)dit, d_ns[1], d_ns[0], d_ns[1], d_ns[2],
                    r_ns[1], r_ns[0], r_ns[1], r_ns[2], d_ns[1] / r_ns[1],
                    sinkd);
      else
        std::printf("BENCH_DIRECT iters=%lld direct_ns=%.1f "
                    "direct_reps=[%.1f,%.1f,%.1f] sink=%.6g\n",
                    (long long)dit, d_ns[1], d_ns[0], d_ns[1], d_ns[2],
                    sinkd);
    }

    if (profile) {
      std::vector<double> gr(np);
      ex1.set_profile(true);
      for (int i = 0; i < 500; ++i) ex1.gradient(gr.data());
      std::printf("PROFILE fused:\n%s", ex1.profile_report().c_str());
      ex0.set_profile(true);
      for (int i = 0; i < 500; ++i) ex0.gradient(gr.data());
      std::printf("PROFILE unfused:\n%s", ex0.profile_report().c_str());
    }
  }

  // ---- gate (c): sampling smoke ----
  if (sample_fits > 0) {
    // F-14 arm (d): the simulation-study workload. Everything above
    // (stanc, lower, carve, emit, clang, dlopen, executors) happened ONCE;
    // this loop is N independent fits sharing it. Fit i = fits_chains
    // chains x (sample_w warmup + sample_s draws), seed --seed + i, chains
    // numbered 1..fits_chains (create_rng(seed, id), CmdStan's
    // convention), run on fits_chains threads where the build allows —
    // the same shape arms (a)/(b) of the campaign give 4 chains in
    // parallel. Draws stay in memory (the python binding's Fit shape);
    // no CSV, no unfused comparison, no statistical fallback — those are
    // the diagnostic path's costs, not a fit's.
    //
    // F-31 (i): --lean composes with --fits — the per-fit sampler is
    // fortk_f22's lean traversal (lean from iteration 0; the optional
    // --lean-stock-warmup is honored) instead of stanli's stock
    // run_nuts_chains. Same per-fit RNG/init discipline (stream-identical
    // chains); the draws are the F-24 statistical class, not bitwise the
    // stock arm's — that equivalence is F-31 gate (a). Without --lean
    // this arm is byte-for-byte the F-14/F-26 batch path.
    if (sample_w <= 0 || sample_s <= 0)
      reject("--fits needs --sample W S");
    if (fits_chains < 1) fits_chains = 1;
    auto clones = stanli::clone_executors(ex1, fits_chains - 1);
    std::vector<stanli::Executor*> fexecs{&ex1};
    for (auto& c : clones) fexecs.push_back(c.get());
    const int fnth = stanli::thread_safe_build() ? fits_chains : 1;
    const bool fits_lean = sample_lean;
    // F-31 gate (a) instrument (env-gated, off in every default run):
    // FORTK_FITS_DUMP=<dir> writes fit<i>/chain_<c>.csv of UNCONSTRAINED
    // draws (q0..q{np-1}, %.17g) for every fit of every arm, so the
    // stock and lean batch arms compare per-fit ESS/R-hat offline.
    const char* dump_env = std::getenv("FORTK_FITS_DUMP");
    const std::string dumpdir = dump_env ? dump_env : "";
    std::vector<double> fit_walls((size_t)sample_fits, 0.0);
    double sink = 0;
    for (int i = 0; i < sample_fits; ++i) {
      stanli::NutsConfig fcfg;
      fcfg.seed = sample_seed + (uint32_t)i;
      fcfg.chain_id = 1;
      fcfg.warmup = sample_w;
      fcfg.samples = sample_s;
      fcfg.max_depth = 10;
      const double tf0 = now_s();
      size_t fit_draws = 0;
      std::vector<std::vector<std::vector<double>>> dumped;
      if (fits_lean) {
        std::vector<std::string> ferrs;
        // F-33: --lean-arena composes with --fits (arena=false default
        // keeps the F-31 arm bit-comparable); the F-32 seam is a
        // file-scope pointer, already armed above under --lean-direct.
        auto lres = fortk_f22::run_lean_chains(fexecs, fcfg, fnth,
                                               sample_lean_stock_warmup,
                                               ferrs, sample_lean_arena);
        for (size_t c = 0; c < lres.size(); ++c) {
          if (!ferrs[c].empty())
            reject("fit " + std::to_string(i) + " chain failed: " + ferrs[c]);
          if (!lres[c].draws.empty()) sink += lres[c].draws[0][0];
          fit_draws = std::max(fit_draws, lres[c].draws.size());
          if (!dumpdir.empty()) dumped.push_back(std::move(lres[c].draws));
        }
      } else {
        auto res = stanli::run_nuts_chains(fexecs, fcfg, fnth);
        for (const auto& r : res) {
          if (!r.error.empty())
            reject("fit " + std::to_string(i) + " chain failed: " + r.error);
          if (!r.draws.empty()) sink += r.draws[0][0];
          if (!dumpdir.empty()) dumped.push_back(r.draws);
          fit_draws = std::max(fit_draws, r.draws.size());
        }
      }
      fit_walls[(size_t)i] = now_s() - tf0;
      if (!dumpdir.empty()) {
        const std::string fdir = dumpdir + "/fit" + std::to_string(i);
        ::mkdir(dumpdir.c_str(), 0755);
        ::mkdir(fdir.c_str(), 0755);
        char cell[32];
        for (size_t c = 0; c < dumped.size(); ++c) {
          const std::string path =
              fdir + "/chain_" + std::to_string(c + 1) + ".csv";
          std::ofstream f(path);
          for (int64_t k = 0; k < np; ++k)
            f << (k ? "," : "") << "q" << k;
          f << "\n";
          for (const auto& d : dumped[c]) {
            for (int64_t k = 0; k < np; ++k) {
              std::snprintf(cell, sizeof cell, "%.17g", d[(size_t)k]);
              f << (k ? "," : "") << cell;
            }
            f << "\n";
          }
          if (!f) reject("cannot write " + path);
        }
      }
      std::printf("FIT i=%d seed=%u chains=%d draws=%zu wall_s=%.6f lean=%d "
                  "arena=%d direct=%d\n",
                  i, fcfg.seed, fits_chains, fit_draws,
                  fit_walls[(size_t)i], fits_lean ? 1 : 0,
                  sample_lean_arena ? 1 : 0,
                  fortk_f22::g_lean_direct_fn ? 1 : 0);
    }
    std::sort(fit_walls.begin(), fit_walls.end());
    double total = 0;
    for (double w : fit_walls) total += w;
    std::printf("FITS_SUMMARY n=%d chains=%d warmup=%d samples=%d "
                "threads=%d total_sample_s=%.6f med_fit_s=%.6f "
                "min_fit_s=%.6f max_fit_s=%.6f fits_per_hour=%.1f "
                "lean=%d stanc_mode=%s sink=%.6g arena=%d direct=%d\n",
                sample_fits, fits_chains, sample_w, sample_s, fnth, total,
                fit_walls[fit_walls.size() / 2], fit_walls.front(),
                fit_walls.back(), 3600.0 * sample_fits / total, fits_lean,
                g_stanc_mode.c_str(), sink, sample_lean_arena ? 1 : 0,
                fortk_f22::g_lean_direct_fn ? 1 : 0);
  } else if (sample_w > 0 && sample_s > 0) {
    // F-9: --init pf — the walnutpie lane's Pathfinder-init protocol
    // (harness/run_pathfinder.py), in-tool: ONE multi-path pathfinder
    // (num_paths=4, CmdStan defaults) over the FUSED executor, PSIS-
    // resampled draws, and this chain starts from one draw picked by a
    // (pf-seed, seed, chain-id)-keyed splitmix64 uniform. Sibling chain
    // processes share the pf seed, so they share the same draws
    // bit-for-bit and the per-(model,rep) cost is one pf run's worth of
    // statistics; the pf wall is printed separately (PF_WALL) so campaign
    // walls can count it per protocol. Without the flag none of this
    // executes and init behavior is byte-identical to before.
    std::vector<double> pf_init;
    double pf_wall_s = 0.0;
    if (sample_init == "pf") {
      const double t0pf = now_s();
      stanli::MultiPathfinderConfig mp;
      mp.base.seed = sample_pf_seed ? sample_pf_seed : sample_seed;
      mp.base.chain_id = 1;  // CmdStan's pathfinder id default (stride 1)
      stanli::MultiPathfinderResult pr = stanli::run_pathfinder_multi(ex1, mp);
      pf_wall_s = now_s() - t0pf;
      if (pr.return_code != 0 || pr.draws.empty())
        reject("pathfinder init failed: " + pr.message);
      const uint64_t key =
          splitmix64(((uint64_t)mp.base.seed << 32) ^
                     ((uint64_t)sample_seed << 8) ^ (uint64_t)sample_chain);
      const size_t pick = (size_t)(key % pr.draws.size());
      pf_init = pr.draws[pick];
      std::printf("PF_INIT pf_seed=%u num_paths=%d paths_ok=%d "
                  "psis_draws=%zu khat=%.3f pick=%zu pf_s=%.6f%s%s\n",
                  mp.base.seed, mp.num_paths, pr.num_paths_ok,
                  pr.draws.size(), pr.khat, pick, pf_wall_s,
                  pr.message.empty() ? "" : " errs=", pr.message.c_str());
      std::printf("PF_WALL pf_s=%.6f\n", pf_wall_s);
      // The resampled pool, for cross-chain identity checks and forensics.
      {
        const std::string path = outdir + "/pf_draws_seed" +
                                 std::to_string(mp.base.seed) + ".csv";
        std::ofstream f(path);
        f << "# fortk_t1r F-9 pf-init: unconstrained PSIS draws, pf_seed="
          << mp.base.seed << " paths=" << pr.num_paths_ok << "\n";
        for (const auto& d : pr.draws) {
          for (size_t k = 0; k < d.size(); ++k)
            f << (k ? "," : "") << d[k];
          f << "\n";
        }
        if (!f) reject("cannot write " + path);
      }
    }
    if (sample_sampler == "walnuts") {
      // F-8 arm D: WALNUTS on the fused executor (same path the F-4b census
      // drove: the runtime's run_walnuts over a region-rewritten graph).
      // Defaults from WalnutsConfig; seed/chain/warmup/samples from the CLI.
      stanli::WalnutsConfig cfgw;
      cfgw.seed = sample_seed;
      cfgw.chain_id = sample_chain;
      cfgw.warmup = sample_w;
      cfgw.samples = sample_s;
      cfgw.max_depth = 10;
      if (sample_max_depth != 10) cfgw.max_depth = sample_max_depth;  // F-16
      if (!pf_init.empty()) cfgw.init = pf_init.data();  // F-9 pf init
      stanli::SamplerStats stw;
      const double tw0 = now_s();
      auto dw = stanli::run_walnuts(ex1, cfgw, &stw);
      const double tw1 = now_s() - tw0;
      int divw = 0;
      for (const auto& r : stw.rows) divw += (int)r[5];  // NaN in walnuts
      std::printf("SAMPLE sampler=walnuts seed=%u warmup=%d samples=%d "
                  "draws=%zu divergences=%d(n/a-NaN)\n",
                  cfgw.seed, sample_w, sample_s, dw.size(), divw);
      std::printf("SAMPLE_WALL sampler=walnuts seed=%u chain_id=%d "
                  "exec1_s=%.6f exec0_s=nan\n",
                  cfgw.seed, cfgw.chain_id, tw1);
      // Fused draws CSV (constrained columns via the model's views).
      {
        const auto& cols = cm.views;
        const std::vector<std::string> names =
            stanli::CompiledModel::csv_names(cols);
        const std::string path =
            outdir + "/sample_walnuts_seed" + std::to_string(cfgw.seed) +
            "_chain" + std::to_string(cfgw.chain_id) + ".csv";
        std::ofstream f(path);
        f << "# fortk_t1r F-8 plumbing sampler=walnuts seed=" << cfgw.seed
          << " chain_id=" << cfgw.chain_id << " warmup=" << sample_w
          << " samples=" << sample_s
          << " fused=ex1" << (sample_init == "pf" ? " init=pf" : "") << "\n";
        f << "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,"
             "divergent__,energy__";
        for (const auto& n : names) f << "," << n;
        f << "\n";
        std::vector<double> row;
        for (size_t d = 0; d < dw.size(); ++d) {
          // Constrain through the UNFUSED executor: it computes every slot
          // (the fused graph may keep constrain outputs internal to the
          // region, leaving view slots stale). Same math, F-6-verified.
          std::memcpy(ex0.params_data(), dw[d].data(), sizeof(double) * np);
          ex0.run_forward_only();
          row.clear();
          for (const auto& v : cols) {
            const double* p = ex0.value_ptr(v.slot);
            for (int64_t i = 0; i < v.len; ++i)
              row.push_back(p[v.storage_index(i)]);
          }
          for (int k = 0; k < 7; ++k) f << (k ? "," : "") << stw.rows[d][k];
          for (double v : row) f << "," << v;
          f << "\n";
        }
        if (!f) reject("cannot write " + path);
        std::printf("SAMPLE_CSV path=%s rows=%zu cols=%zu\n", path.c_str(),
                    dw.size(), names.size());
      }
    } else {
    stanli::NutsConfig cfg;
    cfg.seed = sample_seed;
    cfg.chain_id = sample_chain;
    cfg.warmup = sample_w;
    cfg.samples = sample_s;
    cfg.max_depth = 10;
    // F-16 sweep plumbing: only override when the flag was given, so the
    // default path keeps its exact historical configuration.
    if (sample_max_depth != 10) cfg.max_depth = sample_max_depth;
    if (sample_delta != 0.8) cfg.delta = sample_delta;
    std::printf("SAMPLE_ADAPT nuts delta=%g max_depth=%d\n", cfg.delta,
                cfg.max_depth);
    if (!pf_init.empty()) cfg.init = pf_init.data();  // F-9 pf init
    stanli::SamplerStats st0, st1;
    std::vector<std::vector<double>> d0, d1;
    // fortk F-10 gate (b): exact gradient-evaluation counters around each
    // sampling run (the executor's own count, not an estimate) plus the
    // W-20 endpoint-cache hit count, so the arithmetic "drop == redundant
    // evals removed" is checkable from one line.
    const int64_t g0_pre = ex0.n_grad_evals();
    const int64_t h0_pre = ex0.n_endpoint_cache_hits();
    const double t_ex0_sample = [&] {
      if (sample_arm == 1) return 0.0;  // F-22: fused-arm-only run
      const double t0s = now_s();
      d0 = cg_sample_run(ex0, cfg, &st0);
      return now_s() - t0s;
    }();
    const int64_t g0 = ex0.n_grad_evals() - g0_pre;
    const int64_t h0 = ex0.n_endpoint_cache_hits() - h0_pre;
    const int64_t g1_pre = ex1.n_grad_evals();
    const int64_t h1_pre = ex1.n_endpoint_cache_hits();
    // F-22 (ii): the lean arm swaps the ex1 sampler run for the lean
    // driver (stock warmup + lean sampling) inside the noinline wrapper
    // the callgrind toggle selects. Everything downstream (bitwise
    // comparison machinery, CSV, walls) is unchanged.
    fortk_f22::LeanResult lean_res;
    const double t_ex1_sample = [&] {
      const double t0s = now_s();
      if (sample_lean_direct) {  // fortk F-32: arena + direct seam
        lean_res = cg_lean_direct_run(ex1, cfg, sample_lean_stock_warmup);
        d1 = lean_res.draws;
        st1 = lean_res.stats;
      } else if (sample_lean && sample_lean_arena) {  // F-30: the arena arm
        lean_res = cg_lean_arena_run(ex1, cfg, sample_lean_stock_warmup);
        d1 = lean_res.draws;
        st1 = lean_res.stats;
      } else if (sample_lean) {
        lean_res = cg_lean_run(ex1, cfg, sample_lean_stock_warmup);
        d1 = lean_res.draws;
        st1 = lean_res.stats;
      } else {
        d1 = cg_sample_run(ex1, cfg, &st1);
      }
      return now_s() - t0s;
    }();
    const int64_t g1 = ex1.n_grad_evals() - g1_pre;
    const int64_t h1 = ex1.n_endpoint_cache_hits() - h1_pre;
    const int64_t iters = (int64_t)cfg.warmup + (int64_t)cfg.samples;
    std::printf("GRAD_COUNTER exec0=%lld hits0=%lld exec1=%lld hits1=%lld "
                "iters=%lld gpi0=%.4f gpi1=%.4f\n",
                (long long)g0, (long long)h0, (long long)g1,
                (long long)h1, (long long)iters,
                (double)g0 / (double)iters, (double)g1 / (double)iters);
    double maxd = -1;
    size_t ndiff = 0;
    if (d0.size() == d1.size() && !d0.empty()) {
      maxd = 0;
      for (size_t i = 0; i < d0.size(); ++i)
        for (size_t k = 0; k < d0[i].size(); ++k) {
          const double e = std::fabs(d1[i][k] - d0[i][k]);
          maxd = std::max(maxd, e);
          if (e != 0.0) ++ndiff;
        }
    }
    int div0 = -1, div1 = -1;
    double lp_maxd = -1;
    if (st0.rows.size() == st1.rows.size() && !st0.rows.empty()) {
      div0 = div1 = 0;
      lp_maxd = 0;
      for (size_t i = 0; i < st0.rows.size(); ++i) {
        div0 += (int)st0.rows[i][5];
        div1 += (int)st1.rows[i][5];
        lp_maxd =
            std::max(lp_maxd, std::fabs(st1.rows[i][0] - st0.rows[i][0]));
      }
    }
    const bool bitwise = maxd == 0.0 && ndiff == 0;
    std::printf("SAMPLE seed=%u warmup=%d samples=%d draws=%zu/%zu bitwise=%s "
                "max_abs_diff=%.3e ndiff=%zu lp_max_abs_diff=%.3e "
                "divergences=%d/%d\n",
                cfg.seed, sample_w, sample_s, d0.size(), d1.size(),
                bitwise ? "YES" : "NO", maxd, ndiff, lp_maxd, div0, div1);
    if (!bitwise && !sample_lean && sample_arm < 0) {
      // Statistical equivalence: same-seed chains diverge through chaotic
      // amplification of last-bit lp differences, so compare as independent
      // chains from the same posterior — per-coordinate z-scores of the
      // mean difference (|m0-m1| / pooled MC error).
      for (uint32_t seed : {1u, 7u, 42u}) {
        stanli::NutsConfig c2 = cfg;
        c2.seed = seed;
        auto a0 = stanli::run_nuts(ex0, c2, nullptr);
        auto a1 = stanli::run_nuts(ex1, c2, nullptr);
        double dm = -1, worst_z = 0;
        int64_t worst_k = -1;
        if (a0.size() == a1.size() && a0.size() > 1) {
          const size_t n = a0.size();
          std::vector<double> m0(np, 0.0), m1(np, 0.0), q0(np, 0.0);
          for (size_t i = 0; i < n; ++i)
            for (int64_t k = 0; k < np; ++k) {
              m0[k] += a0[i][k];
              m1[k] += a1[i][k];
              q0[k] += a0[i][k] * a0[i][k];
            }
          for (int64_t k = 0; k < np; ++k) {
            m0[k] /= n;
            m1[k] /= n;
            q0[k] = q0[k] / n - m0[k] * m0[k];
            const double sd = std::sqrt(std::max(q0[k], 0.0));
            // Two independent chains of n draws each: se of the mean
            // difference ~ sd * sqrt(2 / ess); ess<=n, use n (conservative
            // z underestimate would be sd*sqrt(2/n) — we use ess=n).
            const double se = sd * std::sqrt(2.0 / (double)n);
            const double z = se > 0 ? std::fabs(m0[k] - m1[k]) / se : 0.0;
            if (z > worst_z) {
              worst_z = z;
              worst_k = k;
            }
            dm = std::max(dm, std::fabs(m0[k] - m1[k]));
          }
        }
        std::printf(
            "SAMPLE seed=%u draws=%zu/%zu max_mean_diff=%.3e "
            "worst_z=%.2f at coord=%lld\n",
            seed, a0.size(), a1.size(), dm, worst_z, (long long)worst_k);
      }
    }
    // F-8 plumbing: machine-readable sampling walls (sampler phase only;
    // stanc/lower/emit/clang/verify/bench excluded — see FORTK line).
    std::printf("SAMPLE_WALL sampler=nuts seed=%u chain_id=%d "
                "exec0_s=%.6f exec1_s=%.6f\n",
                cfg.seed, cfg.chain_id, t_ex0_sample, t_ex1_sample);
    // F-22 (ii): lean-arm diagnostics — the warmup/lean split, the phase
    // walls, per-draw averages over SAMPLING transitions, divergences.
    if (sample_lean) {
      const double nd = (double)cfg.samples;
      std::printf("LEAN_WALL warmup_s=%.6f lean_s=%.6f total_s=%.6f\n",
                  lean_res.warmup_s, lean_res.lean_s, t_ex1_sample);
      if (sample_lean_arena)  // F-30: arm marker (arena mode only)
        std::printf("LEAN_ARENA mode=1 stock_warmup=%d\n",
                    (int)sample_lean_stock_warmup);
      // fortk F-32: seam telemetry — which gradient path each lean-loop
      // eval took (exec-side counter drops by exactly the direct count).
      // A 0-direct count is EXPECTED when arming was refused (multi-region
      // graph); it is only a warning when the seam was armed.
      if (sample_lean_direct)
        std::printf("LEAN_SEAM mode=direct armed=%d direct_evals=%lld "
                    "exec_evals=%lld total=%lld%s\n",
                    fortk_f22::g_lean_direct_fn ? 1 : 0,
                    (long long)lean_res.n_direct_evals,
                    (long long)lean_res.n_exec_evals,
                    (long long)(lean_res.n_direct_evals +
                                lean_res.n_exec_evals),
                    (fortk_f22::g_lean_direct_fn &&
                     lean_res.n_direct_evals == 0)
                        ? " WARN: armed but 0 direct evals"
                        : "");
      std::printf("LEAN_STATS sampler=lean seed=%u chain_id=%d draws=%zu "
                  "eps_frozen=%.6g accept_mean=%.4f depth_mean=%.3f "
                  "leapfrog_mean=%.3f divergent=%lld\n",
                  cfg.seed, cfg.chain_id, d1.size(), lean_res.eps_frozen,
                  lean_res.sum_accept / nd, lean_res.sum_depth / nd,
                  lean_res.sum_leapfrog / nd,
                  (long long)lean_res.n_divergent);
      // F-23: the frozen adapted state (exact-double echo + fingerprint)
      // and the warmup-phase counters — the phase-split evidence and the
      // numeric fallback compare for gate (a).
      const double wd = (double)cfg.warmup;
      std::printf(
          "LEAN_WARM mode=%s windows=%d eps_frozen=%.17g metric_fnv=%016llx "
          "warm_div=%lld warm_leapfrog_mean=%.3f warm_depth_mean=%.3f "
          "warm_accept_mean=%.4f\n",
          sample_lean_stock_warmup ? "stock-warmup" : "full",
          lean_res.n_windows, lean_res.eps_frozen,
          (unsigned long long)fortk_f22::fnv_bytes(
              lean_res.inv_metric_frozen.data(),
              sizeof(double) * lean_res.inv_metric_frozen.size()),
          (long long)lean_res.n_divergent_warmup,
          wd > 0 ? lean_res.sum_leapfrog_warmup / wd : 0.0,
          wd > 0 ? lean_res.sum_depth_warmup / wd : 0.0,
          wd > 0 ? lean_res.sum_accept_warmup / wd : 0.0);
      // F-24 gate (a): value-level adapted-metric echo (statistical arm
      // needs max-rel-diffs vs stock's adaptation, not just the FNV).
      std::fprintf(stdout, "LEAN_METRIC n=%zu",
                   lean_res.inv_metric_frozen.size());
      for (double mv : lean_res.inv_metric_frozen)
        std::fprintf(stdout, " %.17g", mv);
      std::fprintf(stdout, "\n");
    }
    // F-8 plumbing: fused (ex1) draws CSV, constrained columns via the
    // model's views — same production path stanli_run uses (params in,
    // forward-only, read view slots).
    {
      const auto& cols = cm.views;
      const std::vector<std::string> names =
          stanli::CompiledModel::csv_names(cols);
      const std::string path =
          outdir + "/sample_nuts_seed" + std::to_string(cfg.seed) +
          "_chain" + std::to_string(cfg.chain_id) + ".csv";
      std::ofstream f(path);
      f << "# fortk_t1r F-8 plumbing sampler=nuts seed=" << cfg.seed
        << " chain_id=" << cfg.chain_id << " warmup=" << sample_w
        << " samples=" << sample_s
        << " fused=ex1" << (sample_init == "pf" ? " init=pf" : "") << "\n";
      f << "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,"
           "divergent__,energy__";
      for (const auto& n : names) f << "," << n;
      f << "\n";
      std::vector<double> row;
      for (size_t d = 0; d < d1.size(); ++d) {
        // Constrain through the UNFUSED executor (see walnuts branch note).
        std::memcpy(ex0.params_data(), d1[d].data(), sizeof(double) * np);
        ex0.run_forward_only();
        row.clear();
        for (const auto& v : cols) {
          const double* p = ex0.value_ptr(v.slot);
          for (int64_t i = 0; i < v.len; ++i)
            row.push_back(p[v.storage_index(i)]);
        }
        for (int k = 0; k < 7; ++k) f << (k ? "," : "") << st1.rows[d][k];
        for (double v : row) f << "," << v;
        f << "\n";
      }
      if (!f) reject("cannot write " + path);
      std::printf("SAMPLE_CSV path=%s rows=%zu cols=%zu\n", path.c_str(),
                  d1.size(), names.size());
    }
    }
  }

  // ---- F-4b (ii): sampler-overhead census (informational, no gate) ----
  // {nuts, walnuts} x {unfused, fused executor}, fixed seed, W/S warmup and
  // draws, 3 timed reps. Wall per run, draws/sec, EXACT grads/iteration
  // (executor gradient counter delta), observed treedepth (NUTS rows), and
  // the implied gradient share of wall from the in-process µs/call medians
  // (exec-installed tier = what the fused sampler actually pays;
  // direct = the F-4b single-call hypothetical floor).
  if (census_w > 0 && census_s > 0) {
    const uint32_t cseed = 20260826u;
    std::vector<double> theta_probe(np);
    for (int64_t i = 0; i < np; ++i)
      theta_probe[i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
    struct ArmResult {
      double wall_ms = -1;
      double draws_per_s = -1;
      double grads_per_iter = -1;
      double treedepth_med = -1;
      std::string err;
    };
    auto run_arm = [&](const char* sampler, stanli::Executor& ex,
                       ArmResult& out) -> void {
      try {
        // Probe: one run for scale + grad count; inner repeats so a timed
        // rep covers >= ~120 ms without inflating tiny-model numbers.
        const int64_t g0 = ex.n_grad_evals();
        auto run_once = [&]() {
          if (std::string(sampler) == "nuts") {
            stanli::NutsConfig c;
            c.seed = cseed;
            c.chain_id = 1;
            c.warmup = census_w;
            c.samples = census_s;
            c.max_depth = 10;
            stanli::SamplerStats st;
            auto d = stanli::run_nuts(ex, c, &st);
            if (!st.rows.empty()) {
              std::vector<double> td;
              for (const auto& r : st.rows) td.push_back(r[3]);
              std::sort(td.begin(), td.end());
              out.treedepth_med = td[td.size() / 2];
            }
            return (int64_t)d.size();
          }
          stanli::WalnutsConfig c;
          c.seed = cseed;
          c.chain_id = 1;
          c.warmup = census_w;
          c.samples = census_s;
          c.max_depth = 10;
          auto d = stanli::run_walnuts(ex, c);
          return (int64_t)d.size();
        };
        auto t1 = std::chrono::steady_clock::now();
        const int64_t draws0 = run_once();
        auto t2 = std::chrono::steady_clock::now();
        const double probe_ms =
            std::chrono::duration<double, std::milli>(t2 - t1).count();
        const int64_t g1 = ex.n_grad_evals();
        const int64_t inner =
            std::max<int64_t>(1, (int64_t)(120.0 / std::max(probe_ms, 1e-9)));
        std::vector<double> ms(3);
        int64_t gtot = 0;
        for (int rep = 0; rep < 3; ++rep) {
          const int64_t ga = ex.n_grad_evals();
          t1 = std::chrono::steady_clock::now();
          int64_t dk = 0;
          for (int64_t i = 0; i < inner; ++i) dk = run_once();
          t2 = std::chrono::steady_clock::now();
          ms[rep] =
              std::chrono::duration<double, std::milli>(t2 - t1).count() /
              inner;
          gtot += ex.n_grad_evals() - ga;
          if (rep == 0 && dk != draws0)
            out.err = "draw count varies across runs";
        }
        std::sort(ms.begin(), ms.end());
        out.wall_ms = ms[1];
        out.draws_per_s = 1000.0 * census_s / out.wall_ms;
        out.grads_per_iter =
            (double)gtot / (3.0 * inner * (double)(census_w + census_s));
      } catch (const std::exception& e) {
        out.err = e.what();
      }
    };
    for (const char* sampler : {"nuts", "walnuts"}) {
      for (int tier = 0; tier < 2; ++tier) {
        ArmResult ar;
        run_arm(sampler, tier == 0 ? ex0 : ex1, ar);
        double per_call = tier == 0 ? exec_unfused_ns : exec_fused_ns;
        double direct_call = direct_med_ns;
        if (per_call < 0) {
          // --no-bench: measure the tier's µs/call here so the implied
          // shares still have an in-process basis.
          stanli::Executor& ex = tier == 0 ? ex0 : ex1;
          std::memcpy(ex.params_data(), theta_probe.data(),
                      sizeof(double) * (size_t)np);
          std::vector<double> gv(np);
          std::vector<double> ns(3);
          int64_t n = 0;
          auto t1 = std::chrono::steady_clock::now();
          while (std::chrono::steady_clock::now() - t1 <
                 std::chrono::milliseconds(200)) {
            for (int i = 0; i < 100; ++i) ex.gradient(gv.data());
            n += 100;
          }
          for (int rep = 0; rep < 3; ++rep) {
            t1 = std::chrono::steady_clock::now();
            for (int64_t i = 0; i < n; ++i) ex.gradient(gv.data());
            auto t2 = std::chrono::steady_clock::now();
            ns[rep] =
                std::chrono::duration<double, std::nano>(t2 - t1).count() / n;
          }
          std::sort(ns.begin(), ns.end());
          per_call = ns[1];
        }
        if (direct_call < 0 && direct_fn) {
          std::vector<double> gv(np);
          double lp = 0, sk = 0;
          int64_t n = 0;
          auto t1 = std::chrono::steady_clock::now();
          while (std::chrono::steady_clock::now() - t1 <
                 std::chrono::milliseconds(200)) {
            for (int i = 0; i < 100; ++i)
              direct_fn(theta_probe.data(), (int)np, gv.data(), &lp);
            n += 100;
          }
          std::vector<double> ns(3);
          for (int rep = 0; rep < 3; ++rep) {
            t1 = std::chrono::steady_clock::now();
            for (int64_t i = 0; i < n; ++i)
              direct_fn(theta_probe.data(), (int)np, gv.data(), &lp);
            auto t2 = std::chrono::steady_clock::now();
            ns[rep] =
                std::chrono::duration<double, std::nano>(t2 - t1).count() / n;
          }
          std::sort(ns.begin(), ns.end());
          direct_call = ns[1];
          sk += gv[0];
        }
        if (!ar.err.empty()) {
          std::printf("CENSUS sampler=%s tier=%s ERROR %s\n", sampler,
                      tier == 0 ? "unfused" : "fused", ar.err.c_str());
          continue;
        }
        // Per-RUN gradient count and implied time, from the exact counter.
        const double grads_per_run = ar.grads_per_iter * (census_w + census_s);
        const double grad_ms_exec = grads_per_run * per_call * 1e-6;
        const double grad_ms_direct =
            direct_call > 0 ? grads_per_run * direct_call * 1e-6 : -1;
        std::printf(
            "CENSUS sampler=%s tier=%s wall_ms=%.3f draws_per_s=%.1f "
            "grads_per_iter=%.2f treedepth_med=%.1f "
            "grad_share_exec=%.1f%% grad_share_direct=%.1f%%\n",
            sampler, tier == 0 ? "unfused" : "fused", ar.wall_ms,
            ar.draws_per_s, ar.grads_per_iter, ar.treedepth_med,
            100.0 * grad_ms_exec / ar.wall_ms,
            grad_ms_direct > 0 ? 100.0 * grad_ms_direct / ar.wall_ms : -1.0);
      }
    }
  }

  return rc;
}
