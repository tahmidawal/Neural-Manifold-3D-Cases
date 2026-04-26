"""
Startup patches applied before experiment.py runs.
Loaded via submit.sh: python3 -c "import patch_nnls; import run; run.main()"

Fix 1: cap NNLS maxiter at 3*nrows to avoid hang at N=128.
       G_np.shape = (k*n_eq_pairs, N^3) = (768, 2,097,152) for k=24, n_eq=32.
       Default maxiter = 4*ncols = 4*2,097,152 = 8.4M -> hangs forever.
       Safe maxiter = 3*nrows = 3*768 = 2304.

Fix 2: un-JIT get_integrand — experiment.py wraps get_integrand in @jax.jit which
       fuses all k JVPs of jacfwd(cd: R^k->R^N^3) into one giant XLA kernel
       (k * N^3 outputs) that hangs during XLA compilation at N=128.
       Fix: patch jax.jit so that functions whose name contains 'get_integrand'
       are NOT JIT-compiled (run eagerly instead).
"""
import scipy.optimize as _sopt
import jax as _jax
import functools as _functools

# ── Fix 1: NNLS maxiter cap ────────────────────────────────────────────────
_nnls_orig = _sopt.nnls
def _nnls_capped(A, b, maxiter=None, **kw):
    safe = 3 * A.shape[0]
    if maxiter is None or maxiter > safe:
        maxiter = safe
    return _nnls_orig(A, b, maxiter=maxiter, **kw)
_sopt.nnls = _nnls_capped

# ── Fix 2: skip JIT for get_integrand functions ────────────────────────────
# jacfwd(cd: R^k->R^N^3) inside @jax.jit traces all k forward passes as one
# huge XLA kernel that hangs at compile time. Removing JIT makes each JVP
# compile and run eagerly as a small kernel.
_jit_orig = _jax.jit
def _jit_patched(fun, *args, **kwargs):
    name = getattr(fun, '__name__', '') or getattr(fun, '__qualname__', '')
    if 'get_integrand' in name:
        return fun
    return _jit_orig(fun, *args, **kwargs)
_jax.jit = _jit_patched
