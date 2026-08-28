// fortk T1 emitter — F-3 prototype (pre-registered in apin WORKLOG.md).
//
// Deterministic codegen tier: takes a .stan (or pre-made .tmir.sexp) + data
// .json, runs stanli's compile_model() exactly as capi.cpp does, and emits
// ONE C99 translation unit implementing the whole post-pass Graph fused:
// a forward sweep (one statement sequence per op, loops where slot len > 1)
// and a reverse sweep transcribed from the actual kernels in runtime/kernels/
// (elementwise.cpp, eltwise_expr.cpp, constrain.cpp, densities_impl.hpp,
// matrix_fns.cpp nid_glm). The variant byte is honored per op instance:
// bits 0..5 activity, bit 6 elementwise-lp (rejected in v1), bit 7 propto.
//
// The tool then compiles the .c with clang, dlopens it, verifies against the
// stanli Executor (the T0 oracle) at 64 seeded points, and benchmarks both
// kernel-only with a bench_grad-matched protocol.
//
// v1 opcode whitelist = what eight_schools_noncentered / blr / diamonds
// need. Anything else is a loud rejection naming the op and position.
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/graph.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

std::string slurp(const char* p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

[[noreturn]] void reject(const std::string& what) {
  std::fprintf(stderr, "fortk_t1: REJECT: %s\n", what.c_str());
  std::exit(3);
}

// ---------------------------------------------------------------------------
// Layout: a byte-for-byte mirror of Executor::bind_ (executor.cpp:144-243).
// ---------------------------------------------------------------------------
struct Layout {
  std::vector<int64_t> off;        // value-arena offset per slot
  int64_t n_values = 0;
  int64_t n_params = 0;
  std::vector<char> written;       // op.out / op.out2 / result
  std::vector<int64_t> adj_off;    // -1 when the slot has no adjoint cell
  int64_t adj_size = 0;
  int64_t result_adj = -1;
  std::map<int, std::vector<double>> fills;  // slot -> values (cm.fills)

  void build(const stanli::Graph& g, const stanli::CompiledModel& cm) {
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

    for (const auto& f : cm.fills) fills[f.first] = f.second;
  }

  bool has_adj(int slot) const { return adj_off[slot] >= 0; }
};

// ---------------------------------------------------------------------------
// Emitter
// ---------------------------------------------------------------------------
struct Emitter {
  const stanli::Graph& g;
  const Layout& L;
  std::string name;
  std::string body;  // emitted code, indented

  // ---- slot accessors -----------------------------------------------------
  bool is_fill(int s) const { return L.fills.count(s) != 0; }
  int64_t len(int s) const { return g.slots[s].len; }

  static std::string hexlit(double d) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%a", d);
    return buf;
  }

  // Scalar reference (slot must be len 1 or fill).
  std::string sref(int s) {
    if (is_fill(s)) {
      const auto& f = L.fills.at(s);
      if (f.size() == 1) return hexlit(f[0]);
      return "fk" + std::to_string(s) + "[0]";
    }
    return "v" + std::to_string(L.off[s]);
  }

  // Element reference with index expression (slot len may exceed 1).
  std::string aref(int s, const std::string& i) {
    if (is_fill(s)) {
      const auto& f = L.fills.at(s);
      if (f.size() == 1) return hexlit(f[0]);
      return "fk" + std::to_string(s) + "[" + i + "]";
    }
    if (len(s) == 1) return "v" + std::to_string(L.off[s]);
    return "v" + std::to_string(L.off[s]) + "[" + i + "]";
  }

  // Adjoint element (slot must have an adjoint cell). One shared array:
  // adjoint cells accumulate across consumers, so aliasing is the point.
  std::string aref_adj(int s, const std::string& i) {
    const int64_t a = L.adj_off[s];
    if (len(s) == 1) return "a[" + std::to_string(a) + "]";
    return "a[" + std::to_string(a) + "+" + i + "]";
  }
  std::string out_adj_vec(int s, const std::string& i) {  // bwd: dout[i]
    if (len(s) == 1) return "a[" + std::to_string(L.adj_off[s]) + "]";
    return "a[" + std::to_string(L.adj_off[s]) + "+" + i + "]";
  }

  void emit(const std::string& line) { body += "  " + line + "\n"; }

  // An arg is "active" for partial computation when its variant bit is set
  // AND its slot has an adjoint cell (params and op-written slots; a fill
  // constant declared active would have its partials discarded by the
  // executor anyway -- in_adj == null there).
  bool arg_active(const stanli::Op& op, int k) const {
    const unsigned mask =
        op.variant == 0 ? (1u << op.n_in) - 1u : (op.variant & 0x3fu);
    return (mask >> k) & 1u;
  }
  bool arg_needs_partial(const stanli::Op& op, int k) const {
    return arg_active(op, k) && L.has_adj(op.in[k]);
  }
};

// ---------------------------------------------------------------------------
// Per-op emission. Each returns nothing; appends to em.body.
// ---------------------------------------------------------------------------

// OP_CONSTRAIN_LOWER: mirror constrain.cpp clower_fwd/clower_bwd.
void emit_constrain_lower(Emitter& em, const stanli::Op& op, int oi) {
  const int x = op.in[0], lb = op.in[1];
  const int64_t n = em.len(x);
  const bool lb_varies = em.len(lb) > 1;
  const std::string e = "e" + std::to_string(oi);
  const std::string out = std::to_string(op.out);
  em.emit("{ /* op " + std::to_string(oi) + " CONSTRAIN_LOWER */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++) {");
  em.emit("    " + e + "[i] = exp(" + em.aref(x, "i") + ");");
  em.emit("    v" + std::to_string(em.L.off[op.out]) +
          (n > 1 ? "[i]" : "") + " = " + e + "[i] + " +
          em.aref(lb, lb_varies ? "i" : "0") + ";");
  em.emit("  }");
  em.emit("  { double s = 0.0;");
  em.emit("    for (int i = 0; i < " + std::to_string(n) + "; i++) s += " +
          em.aref(x, "i") + ";");
  em.emit("    v" + std::to_string(em.L.off[op.out2]) + " = s; }");
  em.emit("}");
}

void emit_constrain_lower_bwd(Emitter& em, const stanli::Op& op, int oi) {
  const int x = op.in[0], lb = op.in[1];
  const int64_t n = em.len(x);
  const bool lb_varies = em.len(lb) > 1;
  const std::string e = "e" + std::to_string(oi);
  const bool adjx = em.L.has_adj(x), adjb = em.L.has_adj(lb);
  em.emit("{ /* op " + std::to_string(oi) + " CONSTRAIN_LOWER bwd */");
  em.emit("  const double j = a[" + std::to_string(em.L.adj_off[op.out2]) + "] + 0.0;");
  if (adjx) {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    em.emit("    " + em.aref_adj(x, "i") + " += " +
            em.out_adj_vec(op.out, "i") + " * " + e + "[i] + j;");
  }
  if (adjb) {
    if (lb_varies) {
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      em.emit("    " + em.aref_adj(lb, "i") + " += " +
              em.out_adj_vec(op.out, "i") + ";");
    } else {
      em.emit("  { double s = 0.0;");
      em.emit("    for (int i = 0; i < " + std::to_string(n) +
              "; i++) s += " + em.out_adj_vec(op.out, "i") + ";");
      em.emit("    " + em.aref_adj(lb, "0") + " += s; }");
    }
  }
  em.emit("}");
}

// OP_FMA (eltwise_expr.cpp fma_fwd/fma_bwd): out[i] = fma(a,b,c), broadcast
// on any argument.
void emit_fma(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t n = em.len(op.out);
  em.emit("{ /* op " + std::to_string(oi) + " FMA */");
  em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
  em.emit("    v" + std::to_string(em.L.off[op.out]) + (n > 1 ? "[i]" : "") +
          " = fma(" + em.aref(op.in[0], "i") + ", " + em.aref(op.in[1], "i") +
          ", " + em.aref(op.in[2], "i") + ");");
  em.emit("}");
}

void emit_fma_bwd(Emitter& em, const stanli::Op& op, int oi) {
  (void)oi;
  const int64_t n = em.len(op.out);
  const std::string d = n == 1 ? em.out_adj_vec(op.out, "0")
                               : em.out_adj_vec(op.out, "i");
  em.emit("{ /* FMA bwd */");
  for (int k = 0; k < 3; ++k) {
    if (!em.L.has_adj(op.in[k])) continue;
    const std::string other = em.aref(op.in[1 - k], "i");
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    if (k < 2)
      em.emit("    " + em.aref_adj(op.in[k], em.len(op.in[k]) == 1 ? "0" : "i") +
              " += " + d + " * " + other + ";");
    else
      em.emit("    " + em.aref_adj(op.in[k], em.len(op.in[k]) == 1 ? "0" : "i") +
              " += " + d + ";");
  }
  em.emit("}");
}

// OP_SUB (eltwise_expr.cpp sub_fwd/sub_bwd).
void emit_sub(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t n = em.len(op.out);
  em.emit("{ /* op " + std::to_string(oi) + " SUB */");
  if (n == 1)
    em.emit("  v" + std::to_string(em.L.off[op.out]) + " = " +
            em.sref(op.in[0]) + " - " + em.sref(op.in[1]) + ";");
  else {
    em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
    em.emit("    v" + std::to_string(em.L.off[op.out]) + "[i] = " +
            em.aref(op.in[0], "i") + " - " + em.aref(op.in[1], "i") + ";");
  }
  em.emit("}");
}

void emit_sub_bwd(Emitter& em, const stanli::Op& op) {
  const int64_t n = em.len(op.out);
  const std::string d = n == 1 ? em.out_adj_vec(op.out, "0")
                               : em.out_adj_vec(op.out, "i");
  em.emit("{ /* SUB bwd */");
  for (int k = 0; k < 2; ++k) {
    if (!em.L.has_adj(op.in[k])) continue;
    const bool sc = em.len(op.in[k]) == 1;
    if (sc && n > 1) {
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      em.emit("    " + em.aref_adj(op.in[k], "0") + (k == 0 ? " += " : " -= ") +
              d + ";");
    } else if (sc) {
      em.emit("  " + em.aref_adj(op.in[k], "0") + (k == 0 ? " += " : " -= ") +
              d + ";");
    } else {
      em.emit("  for (int i = 0; i < " + std::to_string(n) + "; i++)");
      em.emit("    " + em.aref_adj(op.in[k], "i") + (k == 0 ? " += " : " -= ") +
              d + ";");
    }
  }
  em.emit("}");
}

// OP_ADD_N (elementwise.cpp add_n_fwd/add_n_bwd): scalar sum, tree order
// preserved (ascending input order).
void emit_add_n(Emitter& em, const stanli::Op& op, int oi) {
  em.emit("{ /* op " + std::to_string(oi) + " ADD_N */");
  em.emit("  double acc = 0.0;");
  for (int k = 0; k < op.n_in; ++k)
    em.emit("  acc += " + em.sref(op.in[k]) + ";");
  em.emit("  v" + std::to_string(em.L.off[op.out]) + " = acc;");
  em.emit("}");
}

void emit_add_n_bwd(Emitter& em, const stanli::Op& op, int oi) {
  (void)oi;
  em.emit("{ /* ADD_N bwd */");
  em.emit("  const double d = a[" + std::to_string(em.L.adj_off[op.out]) + "] + 0.0;");
  for (int k = 0; k < op.n_in; ++k)
    if (em.L.has_adj(op.in[k]))
      em.emit("  " + em.aref_adj(op.in[k], "0") + " += d;");
  em.emit("}");
}

// ----------------------------- densities ----------------------------------

// Common: accumulate per-arg partials (scalar args hold the summed partial,
// like the propagator does), contract in the bwd with out_adj — mirroring
// density_bwd<N>: Map(in_adj) += out_adj * Map(scratch+off).
struct DenArgs {
  bool propto;
  unsigned mask;
  int64_t N;         // max arg len
};

DenArgs den_setup(const stanli::Op& op) {
  DenArgs d;
  d.propto = (op.variant & 0x80u) != 0;
  d.mask = op.variant == 0 ? ((1u << op.n_in) - 1u) : (op.variant & 0x3fu);
  d.N = 1;  // caller widens to the max input length
  return d;
}

// Emit the -sum(log(sigma)) * N / size(sigma) block shared by the three
// recorder densities. include_summand<propto, T_scale> = !propto || mask bit.
void emit_log_sigma_term(Emitter& em, const stanli::Op& op, int kSigma,
                         DenArgs& d, const std::string& lp) {
  const bool include = !d.propto || ((d.mask >> kSigma) & 1u);
  if (!include) return;
  const int s = op.in[kSigma];
  const int64_t sl = em.len(s);
  em.emit("  { double s = 0.0;");
  em.emit("    for (int i = 0; i < " + std::to_string(sl) +
          "; i++) s += log(" + em.aref(s, "i") + ");");
  em.emit("    " + lp + " -= (s * (double)" + std::to_string(d.N) + ") / " +
          std::to_string((double)sl) + "; }");
}

// Backward contraction for a recorder density.
void emit_density_bwd(Emitter& em, const stanli::Op& op, int oi, int nargs) {
  em.emit("{ /* op " + std::to_string(oi) + " density bwd */");
  em.emit("  const double d = a[" + std::to_string(em.L.adj_off[op.out]) + "] + 0.0;");
  for (int k = 0; k < nargs; ++k) {
    if (!em.arg_needs_partial(op, k)) continue;
    const int s = op.in[k];
    const std::string p = "p" + std::to_string(oi) + "_" + std::to_string(k);
    if (em.len(s) == 1)
      em.emit("  " + em.aref_adj(s, "0") + " += d * " + p + ";");
    else
      em.emit("  for (int i = 0; i < " + std::to_string(em.len(s)) +
              "; i++) " + em.aref_adj(s, "i") + " += d * " + p + "[i];");
  }
  em.emit("}");
}

// normal_lpdf (prim/prob/normal_lpdf.hpp, transcribed):
//   inv_sigma = inv(sigma); y_scaled = (y-mu)*inv_sigma;
//   logp = -0.5*sum(y_scaled^2) [!propto: + NEG_LOG_SQRT_TWO_PI*N]
//          [!propto||sig_act: - sum(log sigma)*N/size]
//   dy = -inv_sigma*y_scaled; dmu = +inv_sigma*y_scaled;
//   dsigma = inv_sigma*y_scaled^2 - inv_sigma.
void emit_normal_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  d.N = std::max({em.len(op.in[0]), em.len(op.in[1]), em.len(op.in[2])});
  const bool a0 = em.arg_needs_partial(op, 0), a1 = em.arg_needs_partial(op, 1),
             a2 = em.arg_needs_partial(op, 2);
  em.emit("{ /* op " + std::to_string(oi) + " NORMAL_LPDF v=" +
          [&] { char b[8]; std::snprintf(b, sizeof b, "%02x", op.variant); return std::string(b); }() +
          " */");
  em.emit("  double acc = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
  em.emit("    const double isig = 1.0 / " + em.aref(op.in[2], "i") + ";");
  em.emit("    const double ys = (" + em.aref(op.in[0], "i") + " - " +
          em.aref(op.in[1], "i") + ") * isig;");
  em.emit("    acc += ys * ys;");
  em.emit("    const double sd = isig * ys;");
  if (a0) {
    if (em.len(op.in[0]) == 1) em.emit("    p" + std::to_string(oi) + "_0 -= sd;");
    else em.emit("    p" + std::to_string(oi) + "_0[i] = -sd;");
  }
  if (a1) {
    if (em.len(op.in[1]) == 1) em.emit("    p" + std::to_string(oi) + "_1 += sd;");
    else em.emit("    p" + std::to_string(oi) + "_1[i] = sd;");
  }
  if (a2) {
    if (em.len(op.in[2]) == 1)
      em.emit("    p" + std::to_string(oi) + "_2 += isig * (ys * ys) - isig;");
    else
      em.emit("    p" + std::to_string(oi) +
              "_2[i] = isig * (ys * ys) - isig;");
  }
  em.emit("  }");
  em.emit("  double lp = -0.5 * acc;");
  if (!d.propto)
    em.emit("  lp += NEG_LOG_SQRT_TWO_PI * (double)" + std::to_string(d.N) +
            ";");
  emit_log_sigma_term(em, op, 2, d, "lp");
  em.emit("  v" + std::to_string(em.L.off[op.out]) + " = lp;");
  em.emit("}");
}

// cauchy_lpdf (prim/prob/cauchy_lpdf.hpp):
//   logp = -sum(log1p(square((y-mu)*inv_sigma))) [!propto: - N*LOG_PI]
//          [!propto||sig_act: - sum(log sigma)*N/size]
//   dy = -2*(y-mu)/(sig^2+(y-mu)^2); dmu = +same; dsig = (u2-s2)/(s2+u2).
void emit_cauchy_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  DenArgs d = den_setup(op);
  d.N = std::max({em.len(op.in[0]), em.len(op.in[1]), em.len(op.in[2])});
  const bool a0 = em.arg_needs_partial(op, 0), a1 = em.arg_needs_partial(op, 1),
             a2 = em.arg_needs_partial(op, 2);
  em.emit("{ /* op " + std::to_string(oi) + " CAUCHY_LPDF */");
  em.emit("  double acc = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
  em.emit("    const double ymm = " + em.aref(op.in[0], "i") + " - " +
          em.aref(op.in[1], "i") + ";");
  em.emit("    const double isig = 1.0 / " + em.aref(op.in[2], "i") + ";");
  em.emit("    const double t = ymm * isig;");
  em.emit("    acc += log1p(t * t);");
  if (a0 || a1) {
    em.emit("    const double s2 = " + em.aref(op.in[2], "i") + " * " +
            em.aref(op.in[2], "i") + ";");
    em.emit("    const double u2 = ymm * ymm;");
    em.emit("    const double md = (2.0 * ymm) / (s2 + u2);");
    if (a0) {
      if (em.len(op.in[0]) == 1) em.emit("    p" + std::to_string(oi) + "_0 -= md;");
      else em.emit("    p" + std::to_string(oi) + "_0[i] = -md;");
    }
    if (a1) {
      if (em.len(op.in[1]) == 1) em.emit("    p" + std::to_string(oi) + "_1 += md;");
      else em.emit("    p" + std::to_string(oi) + "_1[i] = md;");
    }
  }
  if (a2) {
    em.emit("    const double s2b = " + em.aref(op.in[2], "i") + " * " +
            em.aref(op.in[2], "i") + ";");
    em.emit("    const double u2b = ymm * ymm;");
    if (em.len(op.in[2]) == 1)
      em.emit("    p" + std::to_string(oi) +
              "_2 += ((u2b - s2b) * isig) / (s2b + u2b);");
    else
      em.emit("    p" + std::to_string(oi) +
              "_2[i] = ((u2b - s2b) * isig) / (s2b + u2b);");
  }
  em.emit("  }");
  em.emit("  double lp = -acc;");
  if (!d.propto)
    em.emit("  lp -= (double)" + std::to_string(d.N) + " * LOG_PI;");
  emit_log_sigma_term(em, op, 2, d, "lp");
  em.emit("  v" + std::to_string(em.L.off[op.out]) + " = lp;");
  em.emit("}");
}

// student_t_lpdf (prim/prob/student_t_lpdf.hpp), args (y, nu, mu, sigma):
//   logp = -sum((half_nu+0.5)*log1p(sysq/nu)) [!propto: - LOG_SQRT_PI*N]
//     [!propto||nu_act: + (sum lgamma(half_nu+0.5) - sum lgamma(half_nu)
//        - 0.5*sum log nu) * N/size]
//     [!propto||sig_act: - sum(log sigma)*N/size]
//   dy = -(nu+1)*(y-mu)/((1+sysq/nu)*sig^2*nu); dmu = +same;
//   dnu = 0.5*(digamma(half_nu+0.5)-digamma(half_nu)-log1p+rep/nu)  [v1: reject]
//   dsigma = rep/sigma, rep = (nu+1)*(sysq/nu)/(1+sysq/nu) - 1.
void emit_student_t_lpdf(Emitter& em, const stanli::Op& op, int oi) {
  if (em.arg_needs_partial(op, 1))
    reject("student_t_lpdf with ACTIVE nu (digamma partial) at op " +
           std::to_string(oi) + " — v1 scope");
  DenArgs d = den_setup(op);
  d.N = std::max({em.len(op.in[0]), em.len(op.in[1]), em.len(op.in[2]),
                  em.len(op.in[3])});
  const bool a0 = em.arg_needs_partial(op, 0), a2 = em.arg_needs_partial(op, 2),
             a3 = em.arg_needs_partial(op, 3);
  const int y = op.in[0], nu = op.in[1], mu = op.in[2], sg = op.in[3];
  em.emit("{ /* op " + std::to_string(oi) + " STUDENT_T_LPDF */");
  em.emit("  double acc = 0.0;");
  em.emit("  for (int i = 0; i < " + std::to_string(d.N) + "; i++) {");
  em.emit("    const double hn = 0.5 * " + em.aref(nu, "i") + ";");
  em.emit("    const double z = (" + em.aref(y, "i") + " - " + em.aref(mu, "i") +
          ") / " + em.aref(sg, "i") + ";");
  em.emit("    const double sq = z * z;");
  em.emit("    const double sqn = sq / " + em.aref(nu, "i") + ";");
  em.emit("    const double l1 = log1p(sqn);");
  em.emit("    acc += (hn + 0.5) * l1;");
  if (a0 || a2) {
    em.emit("    const double s2 = " + em.aref(sg, "i") + " * " +
            em.aref(sg, "i") + ";");
    em.emit("    const double dv = ((" + em.aref(nu, "i") +
            " + 1.0) * (" + em.aref(y, "i") + " - " + em.aref(mu, "i") +
            ")) / (((1.0 + sqn) * s2) * " + em.aref(nu, "i") + ");");
    if (a0) {
      if (em.len(y) == 1) em.emit("    p" + std::to_string(oi) + "_0 -= dv;");
      else em.emit("    p" + std::to_string(oi) + "_0[i] = -dv;");
    }
    if (a2) {
      if (em.len(mu) == 1) em.emit("    p" + std::to_string(oi) + "_2 += dv;");
      else em.emit("    p" + std::to_string(oi) + "_2[i] = dv;");
    }
  }
  if (a3) {
    em.emit("    const double rep = ((" + em.aref(nu, "i") + " + 1.0) * sqn) / (1.0 + sqn) - 1.0;");
    if (em.len(sg) == 1)
      em.emit("    p" + std::to_string(oi) + "_3 += rep / " + em.aref(sg, "i") + ";");
    else
      em.emit("    p" + std::to_string(oi) + "_3[i] = rep / " + em.aref(sg, "i") + ";");
  }
  em.emit("  }");
  em.emit("  double lp = -acc;");
  if (!d.propto)
    em.emit("  lp -= LOG_SQRT_PI * (double)" + std::to_string(d.N) + ";");
  if (!d.propto || ((d.mask >> 1) & 1u)) {
    const int64_t nl = em.len(nu);
    em.emit("  { double s1 = 0.0, s2 = 0.0, s3 = 0.0;");
    em.emit("    for (int i = 0; i < " + std::to_string(nl) + "; i++) {");
    em.emit("      const double hn = 0.5 * " + em.aref(nu, "i") + ";");
    em.emit("      s1 += lgamma(hn + 0.5);");
    em.emit("      s2 += lgamma(hn);");
    em.emit("      s3 += log(" + em.aref(nu, "i") + ");");
    em.emit("    }");
    em.emit("    lp += ((s1 - s2) - 0.5 * s3) * (double)" + std::to_string(d.N) +
            " / " + std::to_string((double)nl) + "; }");
  }
  emit_log_sigma_term(em, op, 3, d, "lp");
  em.emit("  v" + std::to_string(em.L.off[op.out]) + " = lp;");
  em.emit("}");
}

// normal_id_glm_lpdf (matrix_fns.cpp nid_glm kernel; prim form transcribed).
// in = {y, X(col-major N*D), alpha, beta, sigma}; idata = {N, D}.
// NOTE the kernel binds alpha/beta/sigma as var UNCONDITIONALLY, so
// include_summand<propto, T_scale> is always true for this op: -N*log(sigma)
// is in the value even under propto (differs from recorder densities!).
// alpha/sigma are scalar in v1. Partial contraction follows the mask.
void emit_normal_id_glm(Emitter& em, const stanli::Op& op, int oi) {
  if (op.n_idata != 2)
    reject("normal_id_glm_lpdf with idata!=2 at op " + std::to_string(oi));
  const int64_t N = op.idata[0], D = op.idata[1];
  const int y = op.in[0], x = op.in[1], al = op.in[2], be = op.in[3],
            sg = op.in[4];
  if (em.len(al) != 1)
    reject("normal_id_glm_lpdf vector alpha at op " + std::to_string(oi));
  if (em.len(sg) != 1)
    reject("normal_id_glm_lpdf vector sigma at op " + std::to_string(oi));
  if (em.len(y) != N) reject("normal_id_glm_lpdf y len mismatch at op " + std::to_string(oi));
  if (em.len(x) != N * D) reject("normal_id_glm_lpdf x len mismatch at op " + std::to_string(oi));
  if (em.len(be) != D) reject("normal_id_glm_lpdf beta len mismatch at op " + std::to_string(oi));
  const bool propto = (op.variant & 0x80u) != 0;
  const unsigned mask = op.variant == 0 ? 0x1fu : (op.variant & 0x3fu);
  const std::string ys = "y" + std::to_string(oi);
  const std::string qs = "q" + std::to_string(oi);
  em.emit("{ /* op " + std::to_string(oi) + " NORMAL_ID_GLM_LPDF N=" +
          std::to_string(N) + " D=" + std::to_string(D) + " */");
  em.emit("  const double isig = 1.0 / " + em.sref(sg) + ";");
  // Column-at-a-time axpy into m[], exactly how Eigen's col-major GEMV
  // evaluates x*beta (ascending-c accumulation per element, starting from
  // zero — bitwise identical to the row-at-a-time form, but contiguous in
  // n and an elementwise update clang can vectorize without reassociation).
  em.emit("  { double m[" + std::to_string(N) + "];");
  em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++) m[n] = 0.0;");
  em.emit("    for (int c = 0; c < " + std::to_string(D) + "; c++) {");
  em.emit("      const double b = " + em.aref(be, "c") + ";");
  em.emit("      const double* col = " +
          (em.is_fill(x) && em.len(x) > 1
               ? "fk" + std::to_string(x) + " + (c * " + std::to_string(N) + ")"
               : "v" + std::to_string(em.L.off[x]) + " + (c * " +
                     std::to_string(N) + ")") +
          ";");
  em.emit("      for (int n = 0; n < " + std::to_string(N) +
          "; n++) m[n] += col[n] * b;");
  em.emit("    }");
  em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++)");
  em.emit("      " + ys + "[n] = ((" + em.aref(y, "n") + " - m[n]) - " +
          em.aref(al, "0") + ") * isig;");
  em.emit("  }");
  em.emit("  { double s = 0.0;");
  if (N >= 32) {
    // 4-lane unrolled: clang's SLP vectorizer turns this into one YMM
    // accumulator without -ffast-math (4 independent chains). The executor
    // computes this same reduction through Eigen's redux, which is itself
    // reassociated — there is no ascending-order band to preserve here; the
    // 1e-9 verification gate is the arbiter.
    em.emit("    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int n = 0;");
    em.emit("    for (; n + 3 < " + std::to_string(N) + "; n += 4) {");
    em.emit("      s0 += " + ys + "[n] * " + ys + "[n];");
    em.emit("      s1 += " + ys + "[n+1] * " + ys + "[n+1];");
    em.emit("      s2 += " + ys + "[n+2] * " + ys + "[n+2];");
    em.emit("      s3 += " + ys + "[n+3] * " + ys + "[n+3]; }");
    em.emit("    s = ((s0 + s1) + s2) + s3;");
    em.emit("    for (; n < " + std::to_string(N) + "; n++) s += " + ys +
            "[n] * " + ys + "[n];");
  } else {
    em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++) s += " +
            ys + "[n] * " + ys + "[n];");
  }
  em.emit("    " + qs + " = s; }");
  em.emit("  double lp = 0.0;");
  if (!propto)
    em.emit("  lp += NEG_LOG_SQRT_TWO_PI * (double)" + std::to_string(N) + ";");
  // sigma always bound as var by this kernel: term always present.
  em.emit("  lp -= (double)" + std::to_string(N) + " * log(" + em.sref(sg) +
          ");");
  em.emit("  lp -= 0.5 * " + qs + ";");
  em.emit("  v" + std::to_string(em.L.off[op.out]) + " = lp;");
  em.emit("}");
  (void)mask;
}

void emit_normal_id_glm_bwd(Emitter& em, const stanli::Op& op, int oi) {
  const int64_t N = op.idata[0], D = op.idata[1];
  const int y = op.in[0], x = op.in[1], al = op.in[2], be = op.in[3],
            sg = op.in[4];
  const bool ay = em.arg_needs_partial(op, 0), aa = em.arg_needs_partial(op, 2),
             ab = em.arg_needs_partial(op, 3), as = em.arg_needs_partial(op, 4);
  if (!(ay || aa || ab || as)) return;
  const std::string ys = "y" + std::to_string(oi);
  const std::string qs = "q" + std::to_string(oi);
  const std::string t = "t" + std::to_string(oi);
  em.emit("{ /* op " + std::to_string(oi) + " NORMAL_ID_GLM bwd */");
  em.emit("  const double d = a[" + std::to_string(em.L.adj_off[op.out]) + "] + 0.0;");
  em.emit("  const double isig = 1.0 / " + em.sref(sg) + ";");
  // mu_derivative[n] = inv_sigma * y_scaled[n], shared by every partial.
  em.emit("  double " + t + "[" + std::to_string(N) + "];");
  em.emit("  for (int n = 0; n < " + std::to_string(N) + "; n++) " + t +
          "[n] = isig * " + ys + "[n];");
  if (ay) {
    em.emit("  for (int n = 0; n < " + std::to_string(N) + "; n++)");
    em.emit("    " + em.aref_adj(y, "n") + " += d * (-" + t + "[n]);");
  }
  if (aa) {
    if (N >= 32) {
      em.emit("  { double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int n = 0;");
      em.emit("    for (; n + 3 < " + std::to_string(N) + "; n += 4) {");
      em.emit("      s0 += " + t + "[n]; s1 += " + t + "[n+1]; s2 += " + t +
              "[n+2]; s3 += " + t + "[n+3]; }");
      em.emit("    " + em.aref_adj(al, "0") + " += d * (((s0 + s1) + s2) + s3);");
      em.emit("    for (; n < " + std::to_string(N) + "; n++) " +
              em.aref_adj(al, "0") + " += d * " + t + "[n]; }");
    } else {
      em.emit("  { double s = 0.0;");
      em.emit("    for (int n = 0; n < " + std::to_string(N) +
              "; n++) s += " + t + "[n];");
      em.emit("    " + em.aref_adj(al, "0") + " += d * s; }");
    }
  }
  if (ab) {
    // Per-column dot with 4 independent accumulator chains (vectorizable
    // without -ffast-math; the executor's own kernel gets this reduction
    // from Eigen's reassociated GEMV, so no order band is lost).
    const std::string xbase = em.is_fill(x) && em.len(x) > 1
                                  ? "fk" + std::to_string(x)
                                  : "v" + std::to_string(em.L.off[x]);
    em.emit("  for (int c = 0; c < " + std::to_string(D) + "; c++) {");
    em.emit("    const double* xc = " + xbase + " + (c * " +
            std::to_string(N) + ");");
    if (N >= 32) {
      em.emit("    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0; int n = 0;");
      em.emit("    for (; n + 3 < " + std::to_string(N) + "; n += 4) {");
      em.emit("      s0 += " + t + "[n] * xc[n];");
      em.emit("      s1 += " + t + "[n+1] * xc[n+1];");
      em.emit("      s2 += " + t + "[n+2] * xc[n+2];");
      em.emit("      s3 += " + t + "[n+3] * xc[n+3]; }");
      em.emit("    " + em.aref_adj(be, "c") + " += d * (((s0 + s1) + s2) + s3);");
      em.emit("    for (; n < " + std::to_string(N) + "; n++) " +
              em.aref_adj(be, "c") + " += d * (" + t + "[n] * xc[n]);");
    } else {
      em.emit("    double acc = 0.0;");
      em.emit("    for (int n = 0; n < " + std::to_string(N) + "; n++)");
      em.emit("      acc += " + t + "[n] * xc[n];");
      em.emit("    " + em.aref_adj(be, "c") + " += d * acc;");
    }
    em.emit("  }");
  }
  if (as) {
    em.emit("  " + em.aref_adj(sg, "0") + " += d * ((" + qs + " - (double)" +
            std::to_string(N) + ") * isig);");
  }
  em.emit("}");
}

// ---------------------------------------------------------------------------
// Whole-file emission
// ---------------------------------------------------------------------------
std::string emit_c(const stanli::Graph& g, const Layout& L,
                   const std::string& name) {
  Emitter em{g, L, name, ""};

  // Whitelist + scratch inventory (first pass).
  struct ScratchDecl {
    std::string decl;
  };
  std::vector<std::string> decls;
  auto partial_decls = [&](const stanli::Op& op, int oi, int nargs) {
    for (int k = 0; k < nargs; ++k) {
      if (!em.arg_needs_partial(op, k)) continue;
      const int64_t l = em.len(op.in[k]);
      if (l == 1)
        decls.push_back("  double p" + std::to_string(oi) + "_" +
                        std::to_string(k) + " = 0.0;");
      else
        decls.push_back("  double p" + std::to_string(oi) + "_" +
                        std::to_string(k) + "[" + std::to_string(l) + "];");
    }
  };

  for (size_t oi = 0; oi < g.ops.size(); ++oi) {
    const stanli::Op& op = g.ops[oi];
    const uint16_t oc = op.opcode;
    if (op.variant & 0x40u)
      reject("elementwise-lp variant (bit 6) on density at op " +
             std::to_string(oi) + " — v1 scope");
    if (oc == stanli::OP_CONSTRAIN_LOWER) {
      decls.push_back("  double e" + std::to_string(oi) + "[" +
                      std::to_string(em.len(op.in[0])) + "];");
    } else if (oc == stanli::OP_NORMAL_LPDF) {
      partial_decls(op, oi, 3);
    } else if (oc == stanli::OP_CAUCHY_LPDF) {
      partial_decls(op, oi, 3);
    } else if (oc == stanli::OP_STUDENT_T_LPDF) {
      if (em.arg_needs_partial(op, 1))
        reject("student_t_lpdf active nu at op " + std::to_string(oi));
      partial_decls(op, oi, 4);
    } else if (oc == stanli::OP_NORMAL_ID_GLM_LPDF) {
      decls.push_back("  double y" + std::to_string(oi) + "[" +
                      std::to_string(op.idata[0]) + "];");
      decls.push_back("  double q" + std::to_string(oi) + " = 0.0;");
    } else if (oc == stanli::OP_FMA || oc == stanli::OP_SUB ||
               oc == stanli::OP_ADD_N) {
      // no scratch
    } else {
      reject("opcode " + std::string(stanli::opcode_name(oc)) + " at op " +
             std::to_string(oi) + " (slot s" + std::to_string(op.out) +
             ") — outside v1 whitelist");
    }
  }

  // Fill arrays (len > 1) as static initializers; len-1 fills inline as
  // %a literals.
  std::string fills;
  for (const auto& [slot, vals] : L.fills) {
    if (vals.size() < 2) continue;
    fills += "static const double fk" + std::to_string(slot) + "[" +
             std::to_string(vals.size()) + "] = {";
    for (size_t i = 0; i < vals.size(); ++i) {
      if (i % 3 == 0) fills += "\n ";
      fills += Emitter::hexlit(vals[i]) + ",";
    }
    fills += "\n};\n";
  }

  // Forward sweep.
  for (size_t oi = 0; oi < g.ops.size(); ++oi) {
    const stanli::Op& op = g.ops[oi];
    switch (op.opcode) {
      case stanli::OP_CONSTRAIN_LOWER: emit_constrain_lower(em, op, oi); break;
      case stanli::OP_FMA: emit_fma(em, op, oi); break;
      case stanli::OP_SUB: emit_sub(em, op, oi); break;
      case stanli::OP_ADD_N: emit_add_n(em, op, oi); break;
      case stanli::OP_NORMAL_LPDF: emit_normal_lpdf(em, op, oi); break;
      case stanli::OP_CAUCHY_LPDF: emit_cauchy_lpdf(em, op, oi); break;
      case stanli::OP_STUDENT_T_LPDF: emit_student_t_lpdf(em, op, oi); break;
      case stanli::OP_NORMAL_ID_GLM_LPDF: emit_normal_id_glm(em, op, oi); break;
      default: reject("unreachable");
    }
  }

  const std::string fwd = em.body;
  em.body.clear();

  // Reverse sweep: reverse op order, mirroring the kernels' bwd.
  for (size_t oi = g.ops.size(); oi-- > 0;) {
    const stanli::Op& op = g.ops[oi];
    switch (op.opcode) {
      case stanli::OP_CONSTRAIN_LOWER: emit_constrain_lower_bwd(em, op, oi); break;
      case stanli::OP_FMA: emit_fma_bwd(em, op, oi); break;
      case stanli::OP_SUB: emit_sub_bwd(em, op); break;
      case stanli::OP_ADD_N: emit_add_n_bwd(em, op, oi); break;
      case stanli::OP_NORMAL_LPDF:
      case stanli::OP_CAUCHY_LPDF: emit_density_bwd(em, op, oi, 3); break;
      case stanli::OP_STUDENT_T_LPDF: emit_density_bwd(em, op, oi, 4); break;
      case stanli::OP_NORMAL_ID_GLM_LPDF: emit_normal_id_glm_bwd(em, op, oi); break;
      default: reject("unreachable");
    }
  }

  // Value storage: one variable per non-fill slot (the v1 whitelist has no
  // in-place ops, so slot offsets are disjoint — asserted below). Distinct
  // locals give clang SSA objects with no aliasing between slots.
  {
    std::vector<int64_t> offs;
    for (size_t s = 0; s < g.slots.size(); ++s) {
      if (em.is_fill(s)) continue;
      offs.push_back(L.off[s]);
    }
    std::sort(offs.begin(), offs.end());
    for (size_t i = 1; i < offs.size(); ++i)
      if (offs[i] == offs[i - 1])
        reject("aliased slot offsets (in-place rewrite?) — outside v1 scope");
  }
  std::string value_decls;
  for (size_t s = 0; s < g.slots.size(); ++s) {
    if (em.is_fill(s)) continue;
    const int64_t l = g.slots[s].len;
    value_decls += "  double v" + std::to_string(L.off[s]) +
                   (l > 1 ? ("[" + std::to_string(l) + "]") : "") + ";\n";
  }
  std::string param_init;
  {
    int64_t pi = 0;
    for (size_t s = 0; s < g.slots.size(); ++s) {
      if (!g.slots[s].is_param) continue;
      const int64_t l = g.slots[s].len;
      if (l == 1)
        param_init += "  v" + std::to_string(L.off[s]) + " = params[" +
                      std::to_string(pi) + "];\n";
      else
        param_init += "  memcpy(v" + std::to_string(L.off[s]) + ", params + " +
                      std::to_string(pi) + ", (size_t)" + std::to_string(l) +
                      " * sizeof(double));\n";
      pi += l;
    }
  }

  std::string out;
  out += "/* fortk T1 v1 emitted — model: " + name + " */\n";
  out += "/* n_params: " + std::to_string(L.n_params) +
         ", value arena: " + std::to_string(L.n_values) +
         ", adjoint arena: " + std::to_string(L.adj_size) + ", ops: " +
         std::to_string(g.ops.size()) + " */\n";
  out += "#include <math.h>\n#include <string.h>\n\n";
  out += "static const double NEG_LOG_SQRT_TWO_PI = -0.918938533204672741780329736406;\n";
  out += "static const double LOG_PI = 1.14472988584940017414342735135;\n";
  out += "static const double LOG_SQRT_PI = 0.572364942924700087071713675675;\n\n";
  out += fills + "\n";
  out += "void fortk_logp_grad(const double* params, int nparams, double* grad_out, double* logp_out) {\n";
  out += "  if (nparams != " + std::to_string(L.n_params) + ") { *logp_out = -1.0/0.0; return; }\n";
  out += value_decls;
  out += "  double a[" + std::to_string(L.adj_size) + "];\n";
  for (const auto& dcl : decls) out += dcl + "\n";
  out += param_init;
  out += "\n  /* ---- forward sweep ---- */\n";
  out += fwd;
  out += "\n  *logp_out = v" + std::to_string(L.off[g.result_slot]) + ";\n";
  out += "\n  /* ---- reverse sweep ---- */\n";
  out += "  memset(a, 0, sizeof(a));\n";
  out += "  a[" + std::to_string(L.result_adj) + "] = 1.0;\n";
  out += em.body;
  out += "  memcpy(grad_out, a, (size_t)" + std::to_string(L.n_params) +
         " * sizeof(double));\n";
  out += "}\n\n";
  out += "void fortk_meta(const char** name, int* nparams) { *name = \"" +
         name + "\"; *nparams = " + std::to_string(L.n_params) + "; }\n";
  return out;
}

// ---------------------------------------------------------------------------
// Driver helpers
// ---------------------------------------------------------------------------
std::string run_stanc(const std::string& stan, const std::string& stanc) {
  std::string cmd = stanc + " --O1 --debug-optimized-mir '" + stan + "'";
  FILE* p = ::popen(cmd.c_str(), "r");
  if (!p) reject("popen(stanc) failed: " + cmd);
  std::string out;
  char buf[65536];
  size_t n;
  while ((n = ::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
  const int rc = ::pclose(p);
  if (rc != 0 || out.empty())
    reject("stanc failed (rc=" + std::to_string(rc) + "): " + cmd);
  return out;
}

double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

double compile_so(const std::string& cc, const std::string& cfile,
                  const std::string& so, const char* extra) {
  std::string cmd = cc + " -std=c99 -O2 -march=native -ffp-contract=off " +
                    std::string(extra ? extra : "") + " -fPIC -shared '" +
                    cfile + "' -lm -o '" + so + "' 2>&1";
  const double t0 = now_s();
  FILE* p = ::popen(cmd.c_str(), "r");
  if (!p) reject("popen(clang) failed");
  std::string out;
  char buf[4096];
  size_t n;
  while ((n = ::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
  const int rc = ::pclose(p);
  const double dt = now_s() - t0;
  if (rc != 0) {
    std::fprintf(stderr, "%s", out.c_str());
    reject("clang failed rc=" + std::to_string(rc));
  }
  return dt;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: fortk_t1 model.(stan|tmir.sexp) data.json outdir "
                 "[--name N] [--no-bench] [--no-verify] [--inspect]\n");
    return 2;
  }
  const std::string input = argv[1];
  const std::string data_json = argv[2];
  const std::string outdir = argv[3];
  std::string name;
  bool do_bench = true, do_verify = true, inspect = false;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--name" && i + 1 < argc) name = argv[++i];
    else if (a == "--no-bench") do_bench = false;
    else if (a == "--no-verify") do_verify = false;
    else if (a == "--inspect") inspect = true;
    else reject("unknown arg " + a);
  }
  if (name.empty()) {
    size_t p = input.find_last_of('/');
    name = p == std::string::npos ? input : input.substr(p + 1);
    p = name.find('.');
    if (p != std::string::npos) name = name.substr(0, p);
  }

  // 1. tmir, same way the fixtures do it.
  std::string tmir;
  if (input.size() > 5 && input.substr(input.size() - 5) == ".sexp")
    tmir = slurp(input.c_str());
  else {
    const char* env = std::getenv("FORTK_STANC");
    std::string stanc = env ? env : "deps/stanc3/stanc";
    tmir = run_stanc(input, stanc);
  }

  // 2. compile_model exactly as capi.cpp does.
  stanli::DataMap data = stanli::DataMap::from_json(slurp(data_json.c_str()));
  stanli::CompiledModel cm = stanli::compile_model(tmir, data);

  if (inspect) {
    const stanli::Graph& g = cm.graph;
    std::printf("slots=%zu ops=%zu result=%d n_unc=%lld\n", g.slots.size(),
                g.ops.size(), g.result_slot, (long long)cm.n_unconstrained);
    for (size_t i = 0; i < g.ops.size(); ++i) {
      const stanli::Op& op = g.ops[i];
      std::printf("%5zu %-24s v=%02x out=s%d", i, stanli::opcode_name(op.opcode),
                  op.variant, op.out);
      if (op.out2 >= 0) std::printf(" out2=s%d", op.out2);
      std::printf(" in=");
      for (int k = 0; k < op.n_in; ++k)
        std::printf("%ss%d(l%lld%s)", k ? "," : "", op.in[k],
                    (long long)g.slots[op.in[k]].len,
                    g.slots[op.in[k]].is_param ? ",P" : "");
      std::printf("\n");
    }
    std::printf("fills:");
    for (const auto& f : cm.fills)
      std::printf(" s%d(l%zu)", f.first, f.second.size());
    std::printf("\n");
  }

  // 3. Layout mirror + emission (graph copy: bind_ mutates offsets).
  {
    // mkdir -p the outdir (single level is all we ever need).
    ::mkdir(outdir.c_str(), 0755);
  }
  stanli::Graph g = cm.graph;
  Layout L;
  L.build(g, cm);
  std::string ctext = emit_c(g, L, name);

  const std::string cfile = outdir + "/" + name + ".c";
  const std::string sofile = outdir + "/" + name + "_t1.so";
  const std::string sofast = outdir + "/" + name + "_t1_fast.so";
  {
    std::ofstream f(cfile);
    f << ctext;
    if (!f) reject("cannot write " + cfile);
  }

  const char* cce = std::getenv("FORTK_CC");
  const std::string cc = cce ? cce : "clang";
  const double compile_s = compile_so(cc, cfile, sofile, nullptr);
  std::printf("FORTK name=%s nparams=%lld ops=%zu c_bytes=%zu clang_s=%.3f\n",
              name.c_str(), (long long)L.n_params, g.ops.size(), ctext.size(),
              compile_s);

  // 4. T0 oracle: the Executor over the SAME CompiledModel.
  stanli::Executor ex(std::move(cm.graph));
  cm.bind(ex);
  const int64_t np = ex.n_params();

  // 5. dlopen the emitted .so.
  void* h = ::dlopen(sofile.c_str(), RTLD_NOW);
  if (!h) reject(std::string("dlopen: ") + ::dlerror());
  using Fn = void (*)(const double*, int, double*, double*);
  const auto fn = (Fn)::dlsym(h, "fortk_logp_grad");
  if (!fn) reject("dlsym fortk_logp_grad");

  int rc = 0;
  if (do_verify) {
    if (std::getenv("FORTK_DEBUG")) {
      // Deterministic bench_grad theta: replicable outside the tool.
      std::vector<double> pt(np), ge(np), gx(np);
      for (int64_t i = 0; i < np; ++i)
        pt[i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
      std::memcpy(ex.params_data(), pt.data(), sizeof(double) * np);
      const double lx = ex.gradient(gx.data());
      double le = 0;
      fn(pt.data(), (int)np, ge.data(), &le);
      std::fprintf(stderr, "THETA lp_exec=%.17g lp_emit=%.17g\n", lx, le);
      for (int64_t k = 0; k < np; ++k)
        std::fprintf(stderr, "  g[%lld] exec=%+.15e emit=%+.15e\n", (long long)k,
                     gx[k], ge[k]);
    }
    std::mt19937 rng(20260826u);
    std::normal_distribution<double> n01(0.0, 1.0);
    double worst_g = 0, worst_l = 0;
    std::vector<double> pt(np), ge(np), gx(np);
    for (int p = 0; p < 64; ++p) {
      for (int64_t k = 0; k < np; ++k) pt[k] = n01(rng);
      std::memcpy(ex.params_data(), pt.data(), sizeof(double) * np);
      const double lx = ex.gradient(gx.data());
      double le = 0;
      fn(pt.data(), (int)np, ge.data(), &le);
      double dn = 0, dd = 0;
      for (int64_t k = 0; k < np; ++k) {
        const double e = ge[k] - gx[k];
        dn += e * e;
        dd += gx[k] * gx[k];
      }
      const double rg = std::sqrt(dn / dd);
      const double rl = std::fabs(le - lx) / std::max(std::fabs(lx), 1e-12);
      worst_g = std::max(worst_g, rg);
      worst_l = std::max(worst_l, rl);
      if (std::getenv("FORTK_DEBUG") && p < 2) {
        std::fprintf(stderr, "pt%d lp_exec=%.17g lp_emit=%.17g\n", p, lx, le);
        for (int64_t k = 0; k < std::min<int64_t>(np, 8); ++k)
          std::fprintf(stderr, "  g[%lld] exec=%+.12e emit=%+.12e\n",
                       (long long)k, gx[k], ge[k]);
      }
    }
    const bool pass = worst_g < 1e-9 && worst_l < 1e-9;
    std::printf("VERIFY points=64 seed=20260826 grad_relL2_max=%.3e logp_rel_max=%.3e GATE_CORRECTNESS=%s\n",
                worst_g, worst_l, pass ? "PASS" : "FAIL");
    if (!pass) rc = 1;

    // -ffp-contract=fast drift datapoint (not gated).
    const double cfast = compile_so(cc, cfile, sofast, "-ffp-contract=fast");
    void* hf = ::dlopen(sofast.c_str(), RTLD_NOW);
    if (hf) {
      const auto ff = (Fn)::dlsym(hf, "fortk_logp_grad");
      std::mt19937 rng2(20260826u);
      double wg = 0, wl = 0;
      for (int p = 0; p < 64; ++p) {
        for (int64_t k = 0; k < np; ++k) pt[k] = n01(rng2);
        std::memcpy(ex.params_data(), pt.data(), sizeof(double) * np);
        const double lx = ex.gradient(gx.data());
        double le = 0;
        ff(pt.data(), (int)np, ge.data(), &le);
        double dn = 0, dd = 0;
        for (int64_t k = 0; k < np; ++k) {
          const double e = ge[k] - gx[k];
          dn += e * e;
          dd += gx[k] * gx[k];
        }
        wg = std::max(wg, std::sqrt(dn / dd));
        wl = std::max(wl, std::fabs(le - lx) / std::max(std::fabs(lx), 1e-12));
      }
      std::printf("FAST_VARIANT clang_s=%.3f grad_relL2_max=%.3e logp_rel_max=%.3e (datapoint, not gated)\n",
                  cfast, wg, wl);
    }
  }

  if (do_bench) {
    // bench_grad-matched: same theta, warmup by time, fixed-N timed loop.
    std::vector<double> theta(np);
    for (int64_t i = 0; i < np; ++i)
      theta[i] = 0.1 + 0.05 * (i % 7) - 0.15 * (i % 3);
    std::memcpy(ex.params_data(), theta.data(), sizeof(double) * np);
    std::vector<double> grad(np);
    double sink = 0, le = 0;
    // warmup
    {
      auto w0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 1000; ++i) {
        sink += ex.gradient(grad.data());
        fn(theta.data(), (int)np, grad.data(), &le);
        if (std::chrono::steady_clock::now() - w0 > std::chrono::milliseconds(200))
          break;
      }
    }
    // calibrate: ~1 s per timed arm.
    int64_t iters = 0;
    {
      auto t0 = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - t0 <
             std::chrono::milliseconds(250)) {
        for (int i = 0; i < 100; ++i) {
          sink += ex.gradient(grad.data());
          fn(theta.data(), (int)np, grad.data(), &le);
        }
        iters += 100;
      }
      iters = std::min<int64_t>(20000000, std::max<int64_t>(1000, iters * 4));
    }
    std::vector<double> ex_ns(3), em_ns(3);
    for (int rep = 0; rep < 3; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < iters; ++i) sink += ex.gradient(grad.data());
      auto t1 = std::chrono::steady_clock::now();
      ex_ns[rep] = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
      t0 = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < iters; ++i) fn(theta.data(), (int)np, grad.data(), &le);
      t1 = std::chrono::steady_clock::now();
      em_ns[rep] = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
    }
    std::sort(ex_ns.begin(), ex_ns.end());
    std::sort(em_ns.begin(), em_ns.end());
    const double e = ex_ns[1], m = em_ns[1];
    std::printf("BENCH iters=%lld executor_ns=%.1f emitted_ns=%.1f ratio=%.3f exec_reps=[%.1f,%.1f,%.1f] emit_reps=[%.1f,%.1f,%.1f] sink=%.6g/%.6g\n",
                (long long)iters, e, m, e / m, ex_ns[0], ex_ns[1], ex_ns[2],
                em_ns[0], em_ns[1], em_ns[2], sink, le);
    const bool ppass = e / m >= 1.3;
    std::printf("GATE_PERF_1_3X=%s\n", ppass ? "PASS" : "FAIL");
  }

  ::dlclose(h);
  return rc;
}
