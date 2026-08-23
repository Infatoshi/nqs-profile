# nqs

CUDA VMC engine for a Pfaffian-backflow NQS on 8×8 t-t′ Hubbard
(U=8, t=1, t′=−0.2, 28+28 fermions). Family of arXiv:2511.07566.

The timed loop is C/CUDA. JAX/Quantax dumps goldens and is the 4096-sample
baseline below. Canonical box is anvil (`sm_120`, CUDA 13.2). Docs: SPEC.md,
AGENTS.md, CONTRACT.md.

## JAX vs CUDA

4096 samples, 16 sweep steps, float32, anvil gpu1. Matmul `highest`,
`NVIDIA_TF32_OVERRIDE=0`. Compile is warmup, not RESULT. Mean of 3 timed
iters (JAX: 5 process reps).

| engine | mean_iter | sweep | rest |
|---|---|---|---|
| CUDA `nqs_vmc` | 1581 ms | full-ψ propose in the iter | Eloc + jac + MinSR |
| JAX Quantax 0.3.0 | 2912 ms | 83 ms (LRU) | get_step 2825 ms, update 3 ms |

CUDA propose recomputes full ψ each hop. JAX sweep is LRU. Bench energies
are not a physics match (`k_init_filled` Mott vs JAX `thermal=0`).

CUDA kernel share at this 4096/16 shape (`nsys/n4096`, gpu1, 5 captured
iters). Per-iter averages:

| kernel | per iter | share |
|---|---|---|
| `k_eloc` | 769 ms | 48.5% |
| `k_jac` | 633 ms | 39.9% |
| `k_propose_accept` | 129 ms | 8.1% |
| MinSR GEMM | 48 ms | 3.0% |
| rest | <5 ms | 0.5% |

CUDA optimize scoreboard is separate: 64 samples, 16 sweep, 44 ms. Not
this table.

## Build (CUDA 13.2, sm_120)

```bash
cd cuda && make
```

`Makefile` pins `CUDA_HOME` to `/usr/local/cuda-13.2`. Needs cuBLAS,
cuSOLVER, CURAND.

## Check and bench

Goldens in `golden/` (no HLO) are enough for the CUDA binary. Regenerating
them needs Quantax 0.3.0 + lrux (`python dump_golden.py`).

```bash
# C: fail-closed numeric check (ψ, Eloc, jac, SR, propose tape)
CUDA_VISIBLE_DEVICES=1 ./nqs_vmc --golden ../golden --check

# M: pinned scoreboard (64 samples, 16 sweep steps)
CUDA_VISIBLE_DEVICES=1 ./nqs_vmc --golden ../golden --bench \
  --nsamples 64 --sweep 16 --iters 3 --warmup 2
```

## JAX baseline (not in the timed CUDA loop)

```bash
NVIDIA_TF32_OVERRIDE=0 python bench_nqs.py \
  --nsamples 4096 --sweep_steps 16 --iters 3 --warmup 2
```
