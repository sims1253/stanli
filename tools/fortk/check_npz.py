#!/usr/bin/env python3
"""fortk F-3 secondary oracle: emitted .so gradients vs the F-2 bridgestan
reference npz files (bench/fortk_fused/ref_*.npz in the apin workspace).

Gradients ONLY: the executor's (and emitted) lp is propto for `~` models and
differs from bridgestan's full-constants lp by exactly the dropped constants.
For target+= models (blr, diamonds) lp should also agree.
"""
import ctypes
import sys

import numpy as np


def main():
    so, npz = sys.argv[1], sys.argv[2]
    lib = ctypes.CDLL(so)
    lib.fortk_logp_grad.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    z = np.load(npz)
    pts, ref_g, ref_lp = z["pts"], z["grads"], z["logps"]
    n, d = pts.shape
    wg = wl = 0.0
    for i in range(n):
        p = np.ascontiguousarray(pts[i])
        g = np.zeros(d)
        lp = ctypes.c_double()
        lib.fortk_logp_grad(p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            d,
                            g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            ctypes.byref(lp))
        dn = np.linalg.norm(g - ref_g[i])
        dd = np.linalg.norm(ref_g[i])
        wg = max(wg, dn / dd)
        wl = max(wl, abs(lp.value - ref_lp[i]) / max(abs(ref_lp[i]), 1e-12))
    print(f"NPZ_CHECK {so} points={n} grad_relL2_max={wg:.3e} "
          f"logp_rel_max={wl:.3e} (logp expected off by dropped constants "
          f"for ~ models)")


if __name__ == "__main__":
    main()
