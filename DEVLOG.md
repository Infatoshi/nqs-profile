# DEVLOG

## 2026-08-22

Resumed Claude session `ca23bfb9` after AUP flag. JAX Quantax baseline on anvil gpu1:

- L=8, 4096 samples, float32, PfBackflow+ResConv: sweep 314 ms (10%), get_step 2943 ms (90%), update 4 ms, iter 3260 ms.
- ψ overflow was a false alarm: logabs ~90–170 is finite; densifying LogArray overflows fp32.
- Quantax 0.3.0 `Metropolis.sweep` drops `state_internal`, so Oloc uses mean-field ψ as the denominator. CUDA implements the true full-ψ ratio.
- nsys 2026.4.1 + JAX: SIGSEGV, empty CUDA kernel tables. Profile CUDA binary, not JAX.

Started CUDA engine (`cuda/nqs.cu`): no Python in the timed loop, CURAND, Householder slogpf, custom conv, MinSR via cuBLAS/cuSOLVER.

JAX golden dump (`dump_golden.py` → `golden/` + `golden/hlo/`): 100640 params, 256 Hubbard hops.

`nqs_vmc --check` (64 configs, gpu1): ψ sign 64/64, logabs mean|d|=0.0070 max|d|=0.036. Eloc mean 86.94 vs JAX 86.02 (max|d|=22; hop-term residual).

`nqs_vmc --bench` 64 samples, 16 sweep steps, 2 timed iters: 6255 ms/iter. Naive 1-thread-per-sample kernels; not a speed claim vs JAX 3260 ms @ 4096. Compile is once (`nvcc -arch=sm_120`).

nsys on `nqs_vmc` (32 samples, 4 sweep, 1 iter): k_eloc 90.3%, k_jac 5.5%, k_propose_accept 3.3%, k_forward 0.9%. Report `nsys/cuda_vmc.nsys-rep`. JAX nsys was empty; this one has kernels. Eloc recomputes full ψ per Hubbard hop (no LRU yet).

Closed CUDA vs JAX `--check` on gpu1 against a re-dump with `jax_default_matmul_precision=highest` and `NVIDIA_TF32_OVERRIDE=0` (64 samples).

- Dump: `python dump_golden.py` with `CUDA_VISIBLE_DEVICES=1`. Hop records at `golden/eloc_hops.bin` (16582 connected hops, 36-byte recs, layout in `golden/eloc_hops.layout`). Quantax `H_conn` equals CUDA `t * JW_sign` (max|d|=0). Full-ψ Eloc vs LRU `H.Oloc` max|d|=0.068.
- `k_jac` now backprops embed + residual conv (GELU) as well as U0/W/J0.
- `--check` is fail-closed on ψ, Eloc, jac_probe, sr_step. Ran: `overnight-compute run --agent nqs-profile -- ./cuda/nqs_vmc --check` after `wait`. PASS.
- ψ: sign 64/64, logabs mean|d|=1.621e-5 max|d|=1.373e-4 max_rel=1.393e-6.
- Eloc: cuda_mean=95.140527 jax_mean=95.147312 mean|d|=0.008923 max|d|=0.4631 max_rel=1.401e-4 (worst sample 20, jax |Eloc|=3307 from hop ratios ~1e3; same relative size as logabs).
- jac_probe: mean|d|=3.772e-7 max|d|=1.3e-6.
- sr_step: mean|d|=1.986e-6 max|d|=7.454e-5.
- Lease nqs-profile/gpu1 released done.

Optimize loop on gpu1 (RTX PRO 6000 `GPU-39d157ef-e9a6-db47-4bf1-7b20e2859a34`, driver 610.43.02, SM 2835 MHz / max 3090). M: `nqs_vmc --bench --nsamples 64 --sweep 16 --iters 3 --warmup 2`. C: `--check` exit 0. ε=0.02. Baseline 5-rep mean_iter=6931.8 ms (6929,6936,6936,6938,6920). MDD=139 ms.

Kept:
- hyp1 coop ψ (128 thr/sample, `x`/`U`/`F` in shared): 1102.6 ms. `--check` PASS. nsys after: `k_jac` 82%.
- hyp2 coop jac + GEMM `dJ=Uᵀ(dF U)` + coop conv backward: 225.2 ms. `--check` PASS. nsys: `k_eloc` 80%.
- hyp3 hop-parallel Eloc (`grid=(ns, nhops*4)`, atomicAdd): 101.4 ms (102,101,101,102,101). `--check` PASS.

Discarded: coop jac with 56×56×56×56 `dJ` (1165 ms, slower than 1103).

Best vs baseline: 6932 → 101 ms (68×) at the pinned 64/16 harness. nsys `hyp3_hops`: k_eloc 54.7% (52 ms), k_propose 25.7%, k_jac 17.9%, k_forward 1.6%.

Separate row, not the scoreboard: `--nsamples 4096 --sweep 16` mean_iter=5007 ms (1+2 warmup/iters). JAX 3260 ms used 4096 samples and 64 sweep steps. Do not compare those two numbers.

Host still copies the full Jacobian for centering (`N×P` D2H/H2D). Next: device-side center, or skip post-sweep `k_forward`.

Kept hyp4 (device MinSR + skip post-sweep `k_forward`): 5-rep all 92 ms. `--check` PASS (sr_step max|d|=7.455e-5). nsys `hyp4_devsr`: k_eloc 54.7% (51 ms), k_propose 26.1% (1.51 ms × 16), k_jac 18.2% (17 ms), k_forward 0.8% once, memcpy 0.47 MB (host N×P copy gone). Separate 4096/16 row: 4409 ms (was 5007). E/N stays 3.4980: init `k_forward` now feeds real logabs into Metropolis.

Best vs baseline: 6932 → 92 ms at the pinned 64/16 harness. Next: k_eloc still ~55%; slim fwd smem for 2 CTA/SM.

Kept hyp5 (slim fwd smem 45.4 KB, F overlays x, tiled UJ, `__launch_bounds__(128,2)`): 5-rep all 73 ms. C PASS. ψ max|d|=7.63e-5; Eloc max|d|=0.114 max_rel=3.44e-5; jac max|d|=1.22e-6; sr max|d|=7.31e-5. nsys `hyp5_smem`: k_eloc 42.8% (31.3 ms, was 51), k_propose 33.6% (1.53 ms × 16), k_jac 23.1% (16.9 ms). ncu k_eloc: 235 reg/thr, 45.42 KB dyn smem, block limit regs=2 smem=2, theoretical occ 16.67% (8 warps), achieved 16.65%, grid 65536 / 174.3 waves/SM. 4096/16 row: 2946 ms (was 4409). gpu1 `GPU-39d157ef-e9a6-db47-4bf1-7b20e2859a34`, driver 610.43.02, SM 2857/3090 MHz after bench.

Best 73 ms. Next: pack connected hops only (ncu waves include ~75% empty CTAs).

Discarded hyp6 (pack connected hops, 1D k_eloc): 5-rep all 73 ms, Δ=0 < MDD. C PASS (hops 16582/16582). Empty CTAs were already cheap at 64 samples. Reverted.

Kept hyp7 (coop slogpf, v/w in smem not stack): 5-rep 48,48,48,48,47 ms mean 47.8. C PASS (ψ max|d| unchanged 7.63e-5). nsys `hyp7_slogpf`: k_jac 35.5% (16.96 ms), k_eloc 34.5% (16.48 ms, was 31.3), k_propose 29.4% (0.877 ms, was 1.53). ncu k_eloc: 148 reg/thr (was 235), smem still 45.42 KB, occ 16.67% now smem-limited only (regs allow 3 CTA). 4096/16 row: 1880 ms (was 2946).

Discarded hyp8 (coop invert56, no stack A/B): 5-rep all 62 ms, slower than 47.8. C PASS. Reverted. Gauss-Jordan syncs lost to tid-0 invert with A/B in local mem.

JAX re-bench on the same gpu1 lease, matching the CUDA 4096/16 row. `bench_nqs.py` now pins `jax_default_matmul_precision=highest` and `NVIDIA_TF32_OVERRIDE=0` before JAX import. Header printed `matmul=highest TF32=0`. `keep_internal=True`, LRU sweep (`use_ref=True`). Command: `python bench_nqs.py --L 8 --iters 3 --warmup 2 --nsamples 4096 --sweep_steps 16 --dtype float32`. Compile in warmup, not RESULT. 5 process reps. `block_until_ready` on sweep/get_step/update.

JAX RESULT iter: 2890, 2900, 2910, 2922, 2936. Mean 2911.6 ms. Mean split: sweep 83 ms (3%), get_step 2825 ms (97%), update 3 ms. Old 3260 ms row was 4096 samples / 64 sweep / TF32 default, one process; do not use it.

Same-lease CUDA `--nsamples 4096 --sweep 16 --iters 3 --warmup 2`: 1893, 1895, 1898. Mean 1895 ms. Prior 1880 ms row is the same shape.

gpu1 `GPU-39d157ef-e9a6-db47-4bf1-7b20e2859a34`, driver 610.43.02, SM 2820/3090 MHz after, P0. JAX sweep still LRU; CUDA propose recomputes full ψ. Energies are not a physics match (`thermal=0` on JAX). Throughput at this shape is.

## 2026-08-23

Propose tape in C. `dump_golden.py` writes `propose.bin` (512 recs, 8 steps × 64, numpy rng 0, full-ψ Metropolis, recorded uniforms). CUDA `k_propose_replay` consumes uniforms; does not use CURAND. Neighbor table is `(128, 4)` so `hop_ni` is `nn[pi, slot]` (same as before). `--check` now FAIL-closed on missing tape, hop mismatch, accept mismatch (straddle exemption), hopped logabs.

gpu1 dump+check: hop_neighbors `[128,4]`, propose 512/512 move, 311 accept. check propose hop_mis=0 acc_mis=0 acc_straddle=0 logabs mean|d|=2.591e-5 max|d|=0.001114 max_rel=1.207e-5 PASS. ψ/Eloc/jac/sr still PASS.

ncu 2026.2.1, gpu1, `CUDA_VISIBLE_DEVICES=1`, SM 2.61 GHz during ncu (not the 2.82 bench clock). `--nsamples 64 --sweep 1 --iters 1 --warmup 0`. Reports `ncu/k_eloc.ncu-rep`, `ncu/three_kernels.ncu-rep`.

| kernel | ncu ms | grid | smem KB | regs | occ th/ach | SM% | DRAM | top stalls |
|---|---|---|---|---|---|---|---|---|
| k_eloc | 18.68 | 65536 | 45.42 | 148 | 16.67/16.64 | 55 | ~0 | long_scoreboard 3.74, wait 1.56, short 0.61, mio 0.53, barrier 0.51 |
| k_jac | 19.26 | 64 | 101.38 | 48 | 8.33/8.33 | 4.1 | 1.0 GB/s | long_scoreboard 10.3, barrier 8.37, short 4.08, wait 2.02 |
| k_propose_accept | 1.73 | 64 | 45.42 | 163 | 16.67/8.33 | 5.9 | ~0 | long_scoreboard 10.2, wait 1.52, barrier 0.51 |

Tensor pipe 0% on all three. k_eloc L2 hit 99.94%, 174 waves/SM, smem-limited 2 CTA (regs allow 3). k_jac/k_propose 64 CTAs on 188 SMs (0.34 / 0.17 waves). Slim jac smem does not fill M=64. Makefile `CUDA_HOME := /usr/local/cuda-13.2` (env 12.8 was missing).

Two isolated hyps (subgroks), gpu1 serialized. Parent remeasured both.

Kept hyp smem (3 CTA/SM fwd): `kFwdSmem` 45416 → 24936. Net scratch 3×2048; F+Utile overlay tmp+scratch; fused build_U into tiled F from x. `__launch_bounds__(128,3)`. Merged to canonical. `--check` PASS. 5-rep all 44 ms. Δ=3.8 ≥ MDD≈0.96. ncu k_eloc: Block Limit Shared Mem=3, occ 25.0/24.57, 14.20 ms (was 18.68 ncu). Separate 4096/16 row: 1579,1579,1584 mean 1581 ms (was 1895). gpu1 `GPU-39d157ef-e9a6-db47-4bf1-7b20e2859a34`, driver 610.43.02, SM 2835/3090 MHz after, P0.

Discarded hyp jacsplit (prep + split G=8, 512 CTAs): C PASS. Parent 3-rep all 47 ms. Δ=0.8 < MDD. ncu: k_jac_prep 9.95 ms still 64 CTAs / 0.34 waves; k_jac_split 10.83 ms, 2.72 waves, still 1 CTA/SM. Net backward stayed one group per sample. Not merged.

Public GitHub: https://github.com/Infatoshi/nqs (renamed from nqs-profile). Tree is source + `golden/` bins (no HLO, venv, ncu, nsys, quantax, lrux).

nsys 4096/16 on gpu1 (`GPU-39d157ef-e9a6-db47-4bf1-7b20e2859a34`), `nsys/n4096.nsys-rep`. Command: `--bench --nsamples 4096 --sweep 16 --iters 3 --warmup 2`. Capture includes 2 warmup + 3 timed. Under nsys RESULT mean_iter=1588 ms (unprofiled 1581). Kernel share: k_eloc 48.5% avg 769.0 ms ×5, k_jac 39.9% avg 633.2 ms ×5, k_propose_accept 8.1% avg 8.074 ms ×80 (16/iter → 129 ms), cutlass SIMT sgemm 3.0% avg 47.8 ms ×5, rest 0.5%. Per-iter GPU ≈ 769+633+129+48 = 1579 ms.

Discarded hop-ratio Eloc (cached x/U/skew-F + rank-34 `F'=F+XYᵀ−YXᵀ` + `coop_slogpf56`). gpu1 `GPU-39d157ef-e9a6-db47-4bf1-7b20e2859a34`, driver 610.43.02, SM 2842/3090 MHz after, P0. `--check` PASS (Eloc mean|d|=0.003164 max|d|=0.124 max_rel=3.75e-5; hops 16582/16582). 5-rep 64/16 all 48 ms. 4096/16 mean_iter=1805 ms. Vs 44 / 1581. Δ=−4 ms < MDD. Extra smem 46.7 KB → 2 CTA/SM. Each legal hop still runs net + slogpf56. Reverted `cuda/nqs.cu` to the 44 ms kernel.

## 2026-08-23 wrap-up

Pre-publication review (3 Opus agents: cold-clone repro, code review, docs) found the bench invalid. `k_init_filled` seeded all 28+28 fermions on sites 0-27: 28 doublons, frozen chains (E/N 3.4980 = 28U/64), ~100 legal hops vs ~259 on thermalized configs. k_eloc is linear in legal hops, so the 1581 ms / 1.84x row was fake. Review projected ~2800 ms; measured 2801.

Fixes, all on gpu1 (`GPU-39d157ef`), driver 610.43.02, P0, cold-clone tree:
- Bench seeds from `golden/spins.bin` tiled to nsamples. `k_init_filled` deleted.
- J0 bug: `axpy_update` stepped the packed j0 leaf in `d_params` but kernels read pairing from `d_J`, never updated. Added `k_scatter_j0` after every update.
- Check hardening: `read_bin_expect` size asserts on all goldens (truncated/empty files previously gave vacuous PASS); hops comparison now gated into `ok` and FAIL on missing files (was print-only).
- Makefile: dropped x86_64-only include/lib paths and dead `-fopenmp`.
- Deleted dead pre-coop kernels (conv3_*, slogpf56, apply_block, net_forward/backward, psi_from_cfg, unused Engine fields). 1711 -> 1537 lines.

`--check` PASS (6 gates incl hops 16582/16582). Honest 4096/16: 2795/2805/2802 mean 2801 ms vs JAX 2911.6 ms = 1.04x. 64/16: 64 ms (was 44 on frozen seed). nsys: k_eloc 1992 ms 70.8%, k_jac 632 ms 22.5%, propose 129 ms 4.6%, sgemm 53 ms 1.9%; profiled 2816 ms. E/N 2.33, chains melt.

Known open items, documented not fixed: k_propose_accept and k_propose_replay are near-duplicate bodies (only replay path is golden-checked); JAX get_step solver is eig-based vs CUDA Cholesky (same step to 7.3e-5, solver work differs); repro agent notes `--check | tail` swallows the exit code. Repro also confirmed a stranger can build+run the CUDA path verbatim; JAX baseline needs the uv install line now in README.

Cold-clone at anvil:~/dev/nqs-cold has the final tree; anvil:~/dev/nqs-profile is the dev dir (not git). Worktrees nqs-hyp-* on anvil are stale.
