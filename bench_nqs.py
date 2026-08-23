"""Profile one VMC iteration of a Pfaffian-backflow NQS on the t-t' Hubbard model.

Timed path is Quantax/JAX. Compare to cuda/nqs_vmc --bench at the same
--nsamples and --sweep_steps. Compile is warmup, not RESULT.

Quantax 0.3.0 drops state_internal in Metropolis.sweep. This harness keeps
internals so Eloc/SR match the CUDA full-psi path. Sweep still uses LRU.
"""
from __future__ import annotations

import argparse
import os
import time

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=8)
p.add_argument("--channels", type=int, default=32)
p.add_argument("--nblocks", type=int, default=4)
p.add_argument("--nsamples", type=int, default=4096)
p.add_argument("--iters", type=int, default=3)
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--dtype", default="float32")
p.add_argument("--max_parallel", type=int, default=4096)
p.add_argument("--sweep_steps", type=int, default=16)
p.add_argument("--thermal", type=int, default=0)
p.add_argument("--no_ref", action="store_true")
p.add_argument("--model", default="pf", choices=["pf", "det"])
p.add_argument("--keep_internal", action="store_true", default=True)
p.add_argument("--drop_internal", action="store_true")
args = p.parse_args()
if args.drop_internal:
    args.keep_internal = False

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
if args.dtype in ("float64", "complex128"):
    os.environ["JAX_ENABLE_X64"] = "1"

import nvtx
import jax

jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import equinox as eqx
import quantax as qtx
from quantax.nn import Embedding, Sequential
from quantax.model.conv_nets import _ConvBlock
from quantax.sampler.metropolis import Metropolis
from quantax.sampler.samples import Samples
from quantax.utils import LogArray

if args.dtype in ("float64", "complex128"):
    jax.config.update("jax_enable_x64", True)

dtype = jnp.dtype(args.dtype)
qtx.set_default_dtype(dtype)


def _patch_keep_internal() -> None:
    def _partial_sweep(self, nsweeps, spins):
        if self.use_ref:
            psi, state_internal = self._state.init_internal(spins)
        else:
            psi = self._state.fast_forward(spins)
            state_internal = None
        samples = Samples(spins, psi, state_internal)
        keys_propose = qtx.get_subkeys(nsweeps)
        keys_update = qtx.get_subkeys(nsweeps)
        sweep_fn = self._single_sweep_ref if self.use_ref else self._single_sweep_direct
        for keyp, keyu in zip(keys_propose, keys_update):
            samples = sweep_fn(keyp, keyu, samples)
        return samples

    def sweep(self, nsweeps=None):
        if nsweeps is None:
            nsweeps = self._sweep_steps
        samples = self._partial_sweep(nsweeps, self._spins)
        self._spins = samples.spins
        rw = self._get_reweight_factor(samples.psi)
        return Samples(samples.spins, samples.psi, samples.state_internal, rw)

    Metropolis._partial_sweep = _partial_sweep
    Metropolis.sweep = sweep


if args.keep_internal:
    _patch_keep_internal()

L = args.L
N = L * L
Nup = Ndn = int(round(N * 7 / 16))
lattice = qtx.sites.Square(
    L, particle_type=qtx.PARTICLE_TYPE.spinful_fermion, Nparticles=(Nup, Ndn)
)
H = qtx.operator.Hubbard(U=8.0, t=[1.0, -0.2], n_neighbor=[1, 2])

ch = args.channels
net = Sequential(
    [
        Embedding(ch, None, jnp.float32),
        *[_ConvBlock(i, args.nblocks, ch, 3, False, jnp.float32) for i in range(args.nblocks)],
        lambda x: x.reshape(-1),
    ]
)
d = 2 * lattice.Ntotal if args.no_ref else ch
cls = qtx.model.PfBackflow if args.model == "pf" else qtx.model.DetBackflow
model = cls(net, d=d, dtype=dtype)
nparams = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
state = qtx.state.Variational(model, max_parallel=args.max_parallel)

sweep_steps = args.sweep_steps if args.sweep_steps > 0 else N
sampler = qtx.sampler.ParticleHop(
    state, args.nsamples, sweep_steps=sweep_steps, thermal_steps=args.thermal
)
optimizer = qtx.optimizer.SR(state, H)

print(
    f"L={L} N={N} Ne={Nup+Ndn} Nfmodes={lattice.Nfmodes} pf_dim={Nup+Ndn} "
    f"ch={ch} nblocks={args.nblocks} d={d} use_ref={model.use_ref} "
    f"sampler_ref={sampler.use_ref} keep_internal={args.keep_internal} params={nparams} "
    f"nsamples={args.nsamples} sweep_steps={sweep_steps} thermal={args.thermal} "
    f"dtype={dtype} x64={jax.config.jax_enable_x64} "
    f"matmul={jax.config.jax_default_matmul_precision} "
    f"TF32={os.environ.get('NVIDIA_TF32_OVERRIDE')} dev={jax.devices()[0]}",
    flush=True,
)


def _psi_health(psi) -> str:
    if isinstance(psi, LogArray):
        la = jax.device_get(psi.logabs)
        import numpy as np

        la = np.asarray(la)
        fin = np.isfinite(la)
        if not fin.any():
            return "psi_health: logabs all non-finite"
        return (
            f"psi_health: finite={fin.mean()*100:.1f}% "
            f"logabs_med={float(np.median(la[fin])):.1f} "
            f"min={float(la[fin].min()):.1f} max={float(la[fin].max()):.1f}"
        )
    return f"psi_health: type={type(psi).__name__}"


def one_iter(lr=1e-3):
    t = {}
    t0 = time.perf_counter()
    with nvtx.annotate("sweep"):
        samples = sampler.sweep()
        jax.block_until_ready(samples.spins)
    t["sweep"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    with nvtx.annotate("get_step"):
        step = optimizer.get_step(samples)
        jax.block_until_ready(step)
    t["get_step"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    with nvtx.annotate("update"):
        state.update(step * lr)
        jax.block_until_ready(eqx.filter(state.model, eqx.is_array))
    t["update"] = time.perf_counter() - t0
    return t, float(optimizer.energy), float(optimizer.VarE), samples.psi


t0 = time.perf_counter()
psi = None
for i in range(args.warmup):
    t, E, V, psi = one_iter()
    print(
        f"warmup {i}: " + " ".join(f"{k}={v*1e3:.0f}ms" for k, v in t.items())
        + f" E/N={E/N:.4f} VarE={V:.3g}",
        flush=True,
    )
print(f"warmup+compile total {time.perf_counter()-t0:.1f}s", flush=True)
if psi is not None:
    print(_psi_health(psi), flush=True)

acc = {"sweep": 0.0, "get_step": 0.0, "update": 0.0}
with nvtx.annotate("timed"):
    t0 = time.perf_counter()
    for i in range(args.iters):
        t, E, V, psi = one_iter()
        for k in acc:
            acc[k] += t[k]
        print(
            f"iter {i}: " + " ".join(f"{k}={v*1e3:.0f}ms" for k, v in t.items())
            + f" E/N={E/N:.4f} VarE={V:.3g}",
            flush=True,
        )
    wall = time.perf_counter() - t0
tot = sum(acc.values()) or 1.0
print(
    "RESULT "
    + " ".join(f"{k}={v/args.iters*1e3:.0f}ms({v/tot*100:.0f}%)" for k, v in acc.items())
    + f" iter={wall/args.iters*1e3:.0f}ms samples/s={args.nsamples*args.iters/wall:.0f}",
    flush=True,
)
