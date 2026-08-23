# nqs-profile

CUDA VMC engine for a Pfaffian-backflow NQS on 8×8 t-t′ Hubbard
(U=8, t=1, t′=−0.2, 28+28 fermions). Family of arXiv:2511.07566.

The timed loop is C/CUDA. JAX/Quantax dumps goldens and is a later
baseline. Do not mix the 64-sample CUDA scoreboard with the 4096-sample
JAX row.

Canonical box is anvil (`sm_120`, CUDA 13.2). Docs: SPEC.md, AGENTS.md,
CONTRACT.md.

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

Best M so far: 44 ms mean_iter. Separate 4096/16 CUDA row: 1581 ms.
JAX 4096/16 `highest` / TF32=0: 2912 ms.

## JAX baseline (not in the timed CUDA loop)

```bash
NVIDIA_TF32_OVERRIDE=0 python bench_nqs.py \
  --nsamples 4096 --sweep_steps 16 --iters 3 --warmup 2
```
