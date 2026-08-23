M is `mean_iter_ms` (minimize) measured by: `CUDA_VISIBLE_DEVICES=1 ./cuda/nqs_vmc --golden golden --bench --nsamples 64 --sweep 16 --iters 3 --warmup 2` on anvil gpu1 (sm_120). Parse `RESULT mean_iter`. Baseline 5 reps. ε=0.02, noise_k=2, MDD=`max(ε·|μ|, 2·stderr)`.

C is `CUDA_VISIBLE_DEVICES=1 ./cuda/nqs_vmc --golden golden --check` exit 0 (ψ, Eloc, jac_probe, sr_step, propose tape).

Keep only if C holds and Δ ≥ MDD. Do not compare to JAX 4096-sample 3260 ms. Promote to `--nsamples 4096` only after a keep, as a separate row.

Target: k_jac still ~17–19 ms at N=64 (64 CTAs / 188 SMs). Best M 44 ms. Discarded hop-ratio F-update (C PASS, 48 ms). Next: fill k_jac, or drop slogpf56 without dropping below 3 CTA/SM. Keep only if `--check` PASS and Δ ≥ MDD vs 44 ms.
