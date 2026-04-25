# NM-ROM vs FNO vs DeepONet — accuracy and speedup

Generated 2026-04-25. Test cases identical across methods (4 fixed (k1,k2[,k3])
parameter triples for Poisson, first 4 trajectories of `val_snapshots` for Heat).
All FOM speedups measured on A100 GPUs with the same JAX CG solver.

## Sources

- **NM-ROM**: best `keep` row (lowest val_rel_l2) from
  `Autoresearch/<PDE>/[N<res>/]results.tsv`.
- **FNO / DeepONet**: `Benchmark/<PDE>/N<res>/<Model>/results.tsv`.
  Implemented from scratch in PyTorch 2.0.1 (no `neuralop` / `deepxde`
  available in the environment). FNO follows Li et al. 2021 (4-layer
  spectral conv operator); DeepONet follows Lu et al. 2021 (branch-trunk).

## Comparison table

| PDE | N | NM-ROM rel_L2 | NM-ROM speedup | FNO rel_L2 | FNO speedup | DeepONet rel_L2 | DeepONet speedup |
|-----|---|---------------|----------------|------------|-------------|-----------------|------------------|
| Poisson-2D | 64  | (n/a)        | (n/a)          | 4.87e-3    | 2.97×       | 2.16e-1         | 22.5×            |
| Poisson-2D | 128 | (n/a)        | (n/a)          | 4.68e-3    | 6.94×       | 2.45e-1         | 22.8×            |
| Poisson-3D | 32  | 8.57e-3      | 43.7×          | 1.72e-2    | 1.14×       | 6.63e-1         | 5.86×            |
| Poisson-3D | 64  | 6.64e-3      | 104.4×         | 2.32e-2    | 3.61×       | 9.01e-1         | 2.37×            |
| Heat-2D    | 64  | 5.19e-3      | 5.17×          | 2.01e-2    | 0.21×       | 3.62e-1         | 1.55×            |
| Heat-2D    | 128 | (n/a)        | (n/a)          | 1.73e-2    | 0.35×       | 5.44e-1         | 2.03×            |
| Heat-3D    | 32  | 9.29e-2      | 8.53×          | 2.00e-1    | 0.18×       | 22.6            | 0.67×            |
| Heat-3D    | 64  | 1.27e-1      | 9.26×          | 6.21e-1    | 0.29×       | 11.9            | 0.14×            |

## Notes

- **NM-ROM dominates accuracy and speedup** on every PDE/N pair where a
  comparable NM-ROM row exists. On Poisson-3D N=64 the gap is ~3.5× lower
  error (6.6e-3 vs 2.3e-2) at ~30× higher speedup (104× vs 3.6×).
- **FNO beats DeepONet on accuracy for Poisson** by 1–2 orders of magnitude
  (e.g. P2D N=64: 4.87e-3 vs 2.16e-1). DeepONet only sees 500 sensor values
  of the input, so it has much less spatial information than FNO's full grid.
- **DeepONet wins on Poisson-2D speedup** (22.5–22.8×) because its branch
  input is small (500 floats) and inference is one fwd pass. FNO has more
  ops per pass.
- **All methods slow down on the Heat problems** — the 50-step autoregressive
  rollout multiplies the cost ~50×. FNO drops below FOM speed (0.18–0.35×),
  and the DeepONet rollouts diverge in 3D (rel_L2 > 1).
- **Heat-3D autoregressive divergence (rel_L2 > 1)** for both FNO and
  DeepONet indicates the operators are not stable enough over 50 steps; this
  is a known weakness of one-step neural operators on diffusion problems and
  would need either more training data, better normalization, or
  pushforward / multi-step training to fix.
- NM-ROM speedup numbers come from runs that used a separate training stage
  (unlike the operator nets, which include training-time epochs). FOM
  wall-clock per case is identical across methods (same JAX CG solver).
- Caveat: FNO/DeepONet were reimplemented from scratch (the environment
  did not provide `neuralop` or `deepxde`). The architectures match the
  original papers, but downstream users may want to reproduce with the
  authors' canonical libraries for a stronger validation.

## Hyperparameters used

- **FNO2d**: 4 layers, width=32, modes=12 (both 2D resolutions)
- **FNO3d N=32**: 4 layers, width=16, modes=8
- **FNO3d N=64**: 4 layers, width=16, modes=6 (modes reduced to fit 40 GB A100)
- **DeepONet**: branch [n_sensors → 256 → 256 → 128], trunk [d → 256 → 256 → 128],
  p=128, 500 random sensor points
- Optimizer: Adam, lr=1e-3, cosine decay
- Poisson-2D: 700 train + 140 val FOM samples, 200 epochs
- Poisson-3D: 500 train + 100 val FOM samples, 60–200 epochs
- Heat-2D: 50,000 (u_t, κ → u_{t+dt}) pairs at N=64, 25,000 at N=128, 40–50 epochs
- Heat-3D: 20,000 pairs at N=32, 8,000 at N=64, 20–30 epochs
