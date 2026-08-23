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
Pinned CUDA M is 64/16: 44 ms. C includes propose tape. k_eloc is 3 CTA/SM. k_jac still 64 CTAs on 188 SMs. 4096/16 CUDA row: 1581 ms. nsys n4096: k_eloc 48.5% (769 ms), k_jac 39.9% (633 ms), propose 8.1%, MinSR GEMM 3%. JAX 4096/16 highest stays 2912 ms. Hop-ratio F-update PASSed `--check` and lost (48 ms / 1805 ms); still net+slogpf56 per hop at 2 CTA/SM. Next: fill k_jac (0.34 waves), or a pfaffian ratio that drops slogpf56 without extra smem that kills occupancy.
