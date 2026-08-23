Home: Anvil-primary — canonical at `anvil:/home/infatoshi/dev/nqs-profile`. Build and run there (`ssh anvil`). The Mac copy is control plane only.

# nqs-profile

CUDA VMC engine for Pfaffian-backflow NQS on 8x8 t-t' Hubbard. JAX/Quantax is a golden dump only. The timed loop is C/CUDA, NVCC `sm_120`, no Python.

## Commands (anvil, gpu1)

```bash
cd ~/dev/nqs-profile
overnight-compute wait --agent nqs-profile --resource gpu1 --ttl 3h
. .venv/bin/activate
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=~/dev/nqs-profile/.jax_cache
python dump_golden.py
cd cuda && make
CUDA_VISIBLE_DEVICES=1 ./nqs_vmc --golden ../golden --check
CUDA_VISIBLE_DEVICES=1 ./nqs_vmc --golden ../golden --bench --nsamples 4096 --sweep 16 --iters 3 --warmup 2
NVIDIA_TF32_OVERRIDE=0 python bench_nqs.py --nsamples 4096 --sweep_steps 16 --iters 3 --warmup 2
```

nvcc: `/usr/local/cuda-13.2/bin/nvcc -arch=sm_120`.

## Constraints

- Do not put Python in the timed VMC loop.
- Do not invent timings. Measure with `nqs_vmc --bench`.
- Quantax `Metropolis.sweep` drops LRU internals. CUDA keeps full ψ. Do not expect Eloc to match an unpatched Quantax sweep.
- `--check` propose tape is CUDA ParticleHop + full-ψ accept with recorded uniforms, not JAX seeds and not LRU. Missing `propose.bin` is FAIL.
- nsys on JAX 0.11 + CUDA 13 segfaults and writes empty kernel tables. Profile the CUDA binary instead.
- Shared GPU: `nvidia-smi` first; heartbeat `nqs-profile`.
