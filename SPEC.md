# nqs CUDA VMC

Replace the Quantax/JAX VMC iteration with a compiled CUDA engine so kernel work does not wait on XLA recompile.

## Ansatz (fixed, matches arXiv:2511.07566 family / Quantax PfBackflow)

- 8×8 Hubbard, U=8, t=1, t′=−0.2, 28+28 fermions
- Embedding 32-ch + 4 residual 3×3 circular conv blocks (GELU)
- Pfaffian backflow, d_eff=16, slogpf via Householder (lrux)
- ParticleHop Metropolis, CURAND
- Hubbard local energy
- MinSR: centered Jacobian, shifted Cholesky on the sample Gram matrix, cuBLAS + cuSOLVER

## Loop (C host, CUDA kernels)

`sweep → Eloc → Jacobian → MinSR → axpy update`

## Goldens

`dump_golden.py` writes weights, spins, ψ, true Eloc, hop tables, hop-level Eloc records (`eloc_hops.bin`), propose tape (`propose.bin`), and an XLA HLO dump. Used for `--check` only. Matmul precision is `highest`. Hop record layout is in `golden/eloc_hops.layout`. Propose tape is CUDA ParticleHop + full-ψ accept with recorded uniforms, not JAX seeds.

>>> NEXT
Bench now seeds from thermalized golden/spins.bin (the old all-doublon seed froze the chains and faked 1.84x). Pinned CUDA M is 64/16: 64 ms. C includes propose tape and a gated hops check. Honest 4096/16 CUDA row: 2801 ms. nsys: k_eloc 70.8% (1992 ms), k_jac 22.5% (632 ms), propose 4.6%, MinSR GEMM 1.9%. JAX 4096/16 highest stays 2912 ms. Speedup 1.04x. J0 now rescatters into d_J after every update. Next if reopened: hop-ratio Eloc with LRU (k_eloc is now 71% and scales with legal hops), or fill k_jac.
