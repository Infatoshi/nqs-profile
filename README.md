# nqs

CUDA VMC engine for a Pfaffian-backflow NQS on the 8×8 t-t′ Hubbard model
(U=8, t=1, t′=−0.2, 28+28 fermions). Ansatz family of arXiv:2511.07566.

This is a throughput engine plus a verification harness for one ansatz on one
lattice. The timed loop is C/CUDA with no Python: sweep, local energy,
Jacobian, MinSR, update. JAX/Quantax stays outside the timed loop; it dumps
goldens and serves as the baseline. This is not a general NQS library. Shapes,
channel counts, and the lattice are compiled in. There is no optimizer zoo, no
model registry, and no CPU path. Docs: SPEC.md, AGENTS.md, CONTRACT.md.

## Measured comparison

4096 samples, 16 sweep steps, float32. One RTX PRO 6000 Blackwell (`sm_120`),
driver 610.43.02, SM clock ~2.8 GHz, P0. JAX is pinned to matmul precision
`highest` with `NVIDIA_TF32_OVERRIDE=0`, uses the LRU sweep, and excludes
compile through warmup.

The CUDA bench seeds its chains from the committed thermalized
`golden/spins.bin` samples, tiled to `nsamples`. The JAX sampler starts from
its own random legal configurations; its cost is configuration-independent
(static shapes), so this does not skew the comparison. The seeding
matters: an earlier version seeded an unphysical all-doublon configuration,
which froze the chains, cut the legal-hop count in `k_eloc` by ~2.6×, and
produced a fake 1.84× speedup. Pre-publication review caught it. The numbers
below are measured after the fix.

| engine | mean_iter | reps | split |
|---|---|---|---|
| CUDA `nqs_vmc` | 2801 ms | 2795 / 2805 / 2802 | full-ψ propose, Eloc, jac, MinSR |
| JAX Quantax 0.3.0 | 2911.6 ms | 2890 / 2900 / 2910 / 2922 / 2936 | sweep 83 ms, get_step 2825 ms, update 3 ms |

Speedup 1.04×.

CUDA kernel share at the same shape, from nsys (5 captured launches, per-iter
average). Profiled `mean_iter` was 2816 ms against 2801 ms unprofiled.

| kernel | per iter | share |
|---|---|---|
| `k_eloc` | 1992 ms | 70.8% |
| `k_jac` | 632 ms | 22.5% |
| `k_propose_accept` | 129 ms | 4.6% |
| cutlass SIMT sgemm (MinSR) | 53 ms | 1.9% |
| rest | <5 ms | 0.2% |

The pinned CUDA optimize scoreboard is a separate microshape: 64 samples,
16 sweep steps, 64 ms. It is not comparable to the table above.

## Caveats

- Propose is not matched work. CUDA recomputes the full ψ on every hop. The
  JAX baseline sweeps with low-rank updates. The comparison is therefore
  conservative against CUDA in propose. Sweep is only 3% of JAX iteration
  time, so this does not move the headline number much.
- Local energy is not matched work either. CUDA evaluates ψ only on legal
  hops of the current configuration. Quantax evaluates all connected
  configurations in static shapes, so its cost does not depend on the
  configuration. Both produce the same Eloc (checked per hop).
- The SR solvers differ. CUDA uses trace-ridge plus Cholesky. Quantax uses
  its default eigendecomposition-based solver. Both produce the same step
  (`--check` gates it at max|d| < 5e-3; measured 7.3e-5), but the solver
  work inside `get_step` is not identical.
- `thermal_steps=0`. The energies are not a physics match between the two
  engines. The table measures throughput at a matched workload shape. It is
  not a converged VMC result.
- Correctness comes from fail-closed golden checks against Quantax, not from
  the benchmark. `--check` compares ψ, Eloc, the Jacobian probe, the SR step,
  and the propose tape replay, and exits non-zero on any mismatch.
- fp64 is not benchmarked. All numbers here are float32.
- Single GPU only. Only `sm_120` is tested.

## Build

```bash
make -C cuda
```

The Makefile pins `CUDA_HOME := /usr/local/cuda-13.2` and `ARCH ?= sm_120`.
On another machine, override both:

```bash
make -C cuda CUDA_HOME=/usr/local/cuda ARCH=sm_90
```

The kernels request 99 KB of dynamic shared memory per block. Arches with a
lower per-block limit (`sm_75` and older) fail loudly at startup.

Needs cuBLAS, cuSOLVER, and CURAND. `golden/params_layout.h` is committed, so
a fresh clone builds without running the JAX side.

## Reproduce

Run from the repository root. The measurements used device 1 of a shared box;
set `CUDA_VISIBLE_DEVICES` to your own GPU. `nqs_vmc` takes `--golden`, `--check`,
`--bench`, `--nsamples`, `--sweep`, `--iters`, `--warmup`, and `--lr`. With
neither `--check` nor `--bench`, it runs `--check`. `--check` always uses the
64 golden samples and ignores `--nsamples`; if both flags are given, only the
check runs.

```bash
# Correctness: fail-closed against the goldens. Exit 0 is PASS.
CUDA_VISIBLE_DEVICES=1 ./cuda/nqs_vmc --golden golden --check

# The CUDA row of the table above.
CUDA_VISIBLE_DEVICES=1 ./cuda/nqs_vmc --golden golden --bench \
  --nsamples 4096 --sweep 16 --iters 3 --warmup 2

# The 64/16 microshape.
CUDA_VISIBLE_DEVICES=1 ./cuda/nqs_vmc --golden golden --bench \
  --nsamples 64 --sweep 16 --iters 3 --warmup 2
```

JAX baseline. It needs Quantax 0.3.0, lrux, and nvtx. The script sets
`NVIDIA_TF32_OVERRIDE=0` and matmul precision `highest` itself.

```bash
uv venv -p 3.12 && . .venv/bin/activate
uv pip install "jax[cuda13]" nvtx quantax==0.3.0
CUDA_VISIBLE_DEVICES=1 python bench_nqs.py \
  --L 8 --nsamples 4096 --sweep_steps 16 --iters 3 --warmup 2 --dtype float32
```

Take the mean of `RESULT mean_iter` over several process reps. Compile lands
in warmup, not in `RESULT`.

The goldens in `golden/` are committed and are enough for `--check`. To
regenerate them you need Quantax 0.3.0 and lrux:

```bash
CUDA_VISIBLE_DEVICES=1 python dump_golden.py
```

`dump_golden.py` takes no flags and writes into `golden/` relative to the
current directory, so run it from the repository root.

nsys and ncu reports are not committed.
