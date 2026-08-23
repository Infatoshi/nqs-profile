"""Dump one JAX Quantax snapshot for the CUDA engine to match.

Writes binary tensors plus an XLA HLO dump of the jitted forward.
Not used in the timed CUDA loop.
"""
from __future__ import annotations

import json
import os
import pathlib

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_dump_to="
    + str(pathlib.Path("golden/hlo").absolute())
    + " --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=spmd",
)

import numpy as np
import jax

jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import equinox as eqx
import quantax as qtx
from quantax.nn import Embedding, Sequential, fermion_idx
from quantax.model.conv_nets import _ConvBlock
from quantax.utils import LogArray

OUT = pathlib.Path("golden")
OUT.mkdir(exist_ok=True)
(OUT / "hlo").mkdir(exist_ok=True)

L, CH, NBLOCKS = 8, 32, 4
N = L * L
NMODES = 2 * N
Nup = Ndn = int(round(N * 7 / 16))
NS_GOLD = 64
HOP_CHUNK = 256
U_HUBBARD = 8.0


def fermi_sign_np(s: np.ndarray, a: int, b: int) -> int:
    lo, hi = (a, b) if a < b else (b, a)
    cnt = int(np.sum(s[lo + 1 : hi] > 0))
    return -1 if (cnt & 1) else 1


def hop_ends(s0: np.ndarray, s1: np.ndarray) -> tuple[int, int]:
    frm = np.flatnonzero((s0 > 0) & (s1 < 0))
    to = np.flatnonzero((s0 < 0) & (s1 > 0))
    if frm.size != 1 or to.size != 1:
        return -1, -1
    return int(frm[0]), int(to[0])

lattice = qtx.sites.Square(
    L, particle_type=qtx.PARTICLE_TYPE.spinful_fermion, Nparticles=(Nup, Ndn)
)
H = qtx.operator.Hubbard(U=8.0, t=[1.0, -0.2], n_neighbor=[1, 2])
qtx.set_default_dtype(jnp.float32)

net = Sequential(
    [
        Embedding(CH, None, jnp.float32),
        *[_ConvBlock(i, NBLOCKS, CH, 3, False, jnp.float32) for i in range(NBLOCKS)],
        lambda x: x.reshape(-1),
    ]
)
model = qtx.model.PfBackflow(net, d=CH, dtype=jnp.float32)
state = qtx.state.Variational(model, max_parallel=NS_GOLD)
sampler = qtx.sampler.ParticleHop(state, NS_GOLD, sweep_steps=N, thermal_steps=0)
samples = sampler.sweep()
spins = np.asarray(samples.spins)

# Named leaves -------------------------------------------------------------
leaves = []
meta_leaves = []


def add(name: str, arr) -> None:
    a = np.asarray(arr)
    leaves.append(a.ravel().astype(np.float32))
    meta_leaves.append({"name": name, "shape": list(a.shape), "size": int(a.size)})


embed = model.net.layers[0]
add("embed.Et", embed.Et)
for bi, layer in enumerate(model.net.layers[1 : 1 + NBLOCKS]):
    add(f"block{bi}.conv1.weight", layer.conv1.weight)
    if layer.conv1.bias is not None:
        add(f"block{bi}.conv1.bias", layer.conv1.bias)
    add(f"block{bi}.conv2.weight", layer.conv2.weight)
    if layer.conv2.bias is not None:
        add(f"block{bi}.conv2.bias", layer.conv2.bias)
add("U0", model.U0)
add("J0", model.J0)
add("W", model.W)
np.asarray(model.J0_full, dtype=np.float32).tofile(OUT / "J0_full.bin")

params = np.concatenate(leaves)
params.tofile(OUT / "params.bin")

# Forward goldens ----------------------------------------------------------
@eqx.filter_jit
def batch_psi(m, s):
    def one(si):
        psi = m(si)
        x = jnp.asarray(m.net(si))
        return psi.sign, psi.logabs, x

    return jax.vmap(one)(s)


sign, logabs, net_x = batch_psi(model, jnp.asarray(spins))
sign = np.asarray(sign)
logabs = np.asarray(logabs)
net_x = np.asarray(net_x)
np.asarray(spins, dtype=np.int8).tofile(OUT / "spins.bin")
sign.astype(np.float32).tofile(OUT / "psi_sign.bin")
logabs.astype(np.float32).tofile(OUT / "psi_logabs.bin")
net_x.astype(np.float32).tofile(OUT / "net_x.bin")

# Neighbor / hop tables ----------------------------------------------------
neighbors, signs = lattice.get_neighbor([1, 2], return_sign=True)
hops = []
ts = [1.0, -0.2]
for neigh, sgn, tn in zip(neighbors, signs, ts):
    for (i, j), s in zip(neigh, sgn):
        hops.append((int(i), int(j), float(-s * tn)))
hops_i = np.array([(h[0], h[1]) for h in hops], dtype=np.int32)
hops_t = np.array([h[2] for h in hops], dtype=np.float32)
hops_i.tofile(OUT / "hops_ij.bin")
hops_t.tofile(OUT / "hops_t.bin")

# Metropolis neighbor list: unique undirected pairs at n=1
nn_tab = np.asarray(sampler._neighbors)
np.asarray(nn_tab, dtype=np.int32).tofile(OUT / "hop_neighbors.bin")
max_nn = int(nn_tab.shape[1])
nn_rows = int(nn_tab.shape[0])
print(
    json.dumps(
        {
            "hop_neighbors_shape": list(nn_tab.shape),
            "nn_min": int(nn_tab.min()),
            "nn_max": int(nn_tab.max()),
            "nn_neg1": int(np.sum(nn_tab < 0)),
        }
    )
)

# Jacobian probe: d logabs / d first 8 params, sample 0 --------------------
s0 = jnp.asarray(spins[0])


def logabs_of(m, s):
    psi = m(s)
    return psi.logabs


grad0 = eqx.filter_grad(logabs_of)(model, s0)
from jax.flatten_util import ravel_pytree

g_leaves = []


def add_grad(arr) -> None:
    g_leaves.append(np.asarray(arr).ravel().astype(np.float32))


g_embed = grad0.net.layers[0]
add_grad(g_embed.Et)
for layer in grad0.net.layers[1 : 1 + NBLOCKS]:
    add_grad(layer.conv1.weight)
    if layer.conv1.bias is not None:
        add_grad(layer.conv1.bias)
    add_grad(layer.conv2.weight)
    if layer.conv2.bias is not None:
        add_grad(layer.conv2.bias)
add_grad(grad0.U0)
add_grad(grad0.J0)
add_grad(grad0.W)
grad_leaves = np.concatenate(g_leaves)
flat_tree, _ = ravel_pytree(eqx.filter(grad0, eqx.is_array))
flat_tree = np.asarray(flat_tree, dtype=np.float32)
print(
    "jac flatten ravel_vs_leaves max|d|=",
    float(np.max(np.abs(flat_tree - grad_leaves))),
)
np.asarray(grad_leaves[:32], dtype=np.float32).tofile(OUT / "jac_probe.bin")

# True Eloc: keep LRU internals and full psi (Quantax sweep drops internals).
from quantax.sampler.samples import Samples as QSamples

psi_full = state.fast_forward(jnp.asarray(spins))
_, internal = state.init_internal(jnp.asarray(spins))
rw = sampler._get_reweight_factor(psi_full)
samples_full = QSamples(jnp.asarray(spins), psi_full, internal, rw)
eloc_oloc = np.asarray(H.Oloc(state, samples_full)).real.astype(np.float32)
eloc_oloc.tofile(OUT / "eloc_oloc.bin")
eloc_diag = np.asarray(H.apply_diag(jnp.asarray(spins))).real.astype(np.float32)
eloc_diag.tofile(OUT / "eloc_diag.bin")
off_diags = H.apply_off_diag(jnp.asarray(spins))

hop_dtype = np.dtype(
    [
        ("sample", "<i4"),
        ("frm", "<i4"),
        ("to", "<i4"),
        ("pad", "<i4"),
        ("H_conn", "<f4"),
        ("fsgn", "<f4"),
        ("psi_sign", "<f4"),
        ("psi_logabs", "<f4"),
        ("contrib", "<f4"),
    ]
)
site_t = {}
for (ii, jj), tt in zip(hops_i, hops_t):
    site_t[(int(ii), int(jj))] = float(tt)
    site_t[(int(jj), int(ii))] = float(tt)

hop_rows = []
hopped_spins = []
hop_meta = []
for umode, s_conn, strength in off_diags:
    s_conn_np = np.asarray(s_conn)
    H_np = np.asarray(strength).real.astype(np.float32)
    ns, nconn, nmodes = s_conn_np.shape
    for si in range(ns):
        s0 = spins[si]
        for ci in range(nconn):
            hc = float(H_np[si, ci])
            if not np.isfinite(hc) or hc == 0.0:
                continue
            s1 = s_conn_np[si, ci]
            frm, to = hop_ends(s0, s1)
            hop_meta.append((si, frm, to, hc))
            hopped_spins.append(np.asarray(s1, dtype=np.float32))

hopped_spins = np.asarray(hopped_spins, dtype=np.float32)
n_hopped = int(hopped_spins.shape[0])
hop_sign = np.empty(n_hopped, dtype=np.float32)
hop_logabs = np.empty(n_hopped, dtype=np.float32)
for i0 in range(0, n_hopped, HOP_CHUNK):
    sl = hopped_spins[i0 : i0 + HOP_CHUNK]
    sg, la, _ = batch_psi(model, jnp.asarray(sl))
    hop_sign[i0 : i0 + sl.shape[0]] = np.asarray(sg)
    hop_logabs[i0 : i0 + sl.shape[0]] = np.asarray(la)

eloc_full = eloc_diag.copy()
counts = np.zeros(NS_GOLD, dtype=np.int32)
me_hconn = 0.0
n_me = 0
n_me_mismatch = 0
for k, (si, frm, to, hc) in enumerate(hop_meta):
    s0s = float(sign[si])
    l0 = float(logabs[si])
    sh = float(hop_sign[k])
    lh = float(hop_logabs[k])
    fsgn = 0.0
    t_cuda = 0.0
    if frm >= 0 and to >= 0:
        fsgn = float(fermi_sign_np(spins[si], frm, to))
        key = (int(frm) % N, int(to) % N)
        t_cuda = float(site_t.get(key, 0.0))
        me = t_cuda * fsgn
        me_hconn = max(me_hconn, abs(me - hc))
        n_me += 1
        if abs(me - hc) > 1e-5:
            n_me_mismatch += 1
    ratio = (sh * s0s) * float(np.exp(lh - l0))
    contrib = hc * ratio
    eloc_full[si] += contrib
    counts[si] += 1
    hop_rows.append(
        (si, frm, to, 0, hc, fsgn, sh, lh, contrib)
    )

hops_arr = np.array(hop_rows, dtype=hop_dtype)
hops_arr.tofile(OUT / "eloc_hops.bin")
counts.tofile(OUT / "eloc_hops_count.bin")
eloc_full.astype(np.float32).tofile(OUT / "eloc.bin")
eloc = eloc_full.astype(np.float32)
eloc_energy = float(np.mean(eloc).real)
eloc_var = float(np.mean(np.abs(eloc - eloc_energy) ** 2).real)
oloc_d = np.abs(eloc - eloc_oloc)
print(
    json.dumps(
        {
            "matmul_precision": "highest",
            "hop_rec_bytes": int(hop_dtype.itemsize),
            "n_connected_hops": n_hopped,
            "hops_per_sample_mean": float(np.mean(counts)),
            "H_conn_vs_t_fsgn_max|d|": float(me_hconn),
            "H_conn_vs_t_fsgn_nmismatch": int(n_me_mismatch),
            "n_me_compared": int(n_me),
            "eloc_fullpsi_mean": eloc_energy,
            "eloc_oloc_mean": float(np.mean(eloc_oloc)),
            "eloc_fullpsi_vs_oloc_max|d|": float(np.max(oloc_d)),
            "eloc_fullpsi_vs_oloc_mean|d|": float(np.mean(oloc_d)),
            "eloc_diag_mean": float(np.mean(eloc_diag)),
        },
        indent=2,
    )
)
(OUT / "eloc_hops.layout").write_text(
    "eloc_hops.bin: packed records, 36 bytes each, little-endian\n"
    "int32 sample, from, to, pad\n"
    "float32 H_conn, fsgn, psi_sign, psi_logabs, contrib\n"
    "H_conn = Quantax <s'|H|s> after quspin fermion signs\n"
    "fsgn = JW count of occupied modes strictly between from and to\n"
    "psi_* = full PfBackflow forward on hopped config (not LRU)\n"
    "contrib = H_conn * sign_h * sign_0 * exp(logabs_h - logabs_0)\n"
    "eloc_hops_count.bin: int32[ns_gold] valid hops per sample\n"
    "eloc_diag.bin: on-site U term\n"
    "eloc.bin: eloc_diag + sum contrib (full-psi ratios, LogArray-stable)\n"
    "eloc_oloc.bin: Quantax H.Oloc with state_internal (LRU path)\n"
)

# Propose tape: CUDA ParticleHop + full-ψ Metropolis, recorded uniforms.
# Independent one-step from spins.bin. Not Quantax LRU, not CURAND.
N_PROPOSE = 8


def cuda_sel(u: float, n: int) -> int:
    return int(np.float32(np.float32(u) * np.float32(n))) % int(n)


def cuda_hop_ni(pi: int, slot: int) -> int:
    if nn_rows >= NMODES:
        ni = int(nn_tab[pi, slot])
    else:
        ns = int(nn_tab[pi % N, slot])
        ni = pi if ns < 0 else (pi // N) * N + ns
    return pi if ni < 0 else ni


rng_prop = np.random.default_rng(0)
u_prop = rng_prop.random((NS_GOLD, N_PROPOSE, 3), dtype=np.float64).astype(np.float32)
u_prop = np.maximum(u_prop, np.float32(2.0**-24))
occ = [np.flatnonzero(spins[s] > 0).astype(np.int32) for s in range(NS_GOLD)]
for s, idx in enumerate(occ):
    if idx.size != Nup + Ndn:
        raise SystemExit(f"occupied count {idx.size} sample {s}")

propose_dtype = np.dtype(
    [
        ("sample", "<i4"),
        ("step", "<i4"),
        ("frm", "<i4"),
        ("to", "<i4"),
        ("accept", "<i4"),
        ("pad", "<i4"),
        ("u0", "<f4"),
        ("u1", "<f4"),
        ("u2", "<f4"),
        ("logabs0", "<f4"),
        ("logabs1", "<f4"),
        ("sign1", "<f4"),
    ]
)
pending_cfg = []
pending_i = []
rows = []
for s in range(NS_GOLD):
    for t in range(N_PROPOSE):
        u0, u1, u2 = (float(u_prop[s, t, 0]), float(u_prop[s, t, 1]), float(u_prop[s, t, 2]))
        pi = int(occ[s][cuda_sel(u0, Nup + Ndn)])
        slot = cuda_sel(u1, max_nn)
        ni = cuda_hop_ni(pi, slot)
        rows.append((s, t, pi, ni, u0, u1, u2))
        if pi != ni:
            cfg1 = np.array(spins[s], copy=True)
            cfg1[pi], cfg1[ni] = cfg1[ni], cfg1[pi]
            pending_cfg.append(cfg1)
            pending_i.append(len(rows) - 1)

la1 = np.array([float(logabs[s]) for s, *_ in rows], dtype=np.float32)
sg1 = np.array([float(sign[s]) for s, *_ in rows], dtype=np.float32)
if pending_cfg:
    pc = np.stack(pending_cfg, axis=0)
    sg_h, la_h, _ = batch_psi(model, jnp.asarray(pc))
    sg_h = np.asarray(sg_h).reshape(-1)
    la_h = np.asarray(la_h).reshape(-1)
    for j, i in enumerate(pending_i):
        la1[i] = float(la_h[j])
        sg1[i] = float(sg_h[j])

prop_recs = []
n_acc = 0
n_move = 0
for i, (s, t, pi, ni, u0, u1, u2) in enumerate(rows):
    dlog = float(la1[i]) - float(logabs[s])
    accp = float(np.exp(min(0.0, 2.0 * dlog)))
    accept = 1 if u2 < accp else 0
    n_acc += accept
    n_move += int(pi != ni)
    prop_recs.append((s, t, pi, ni, accept, 0, u0, u1, u2, float(logabs[s]), float(la1[i]), float(sg1[i])))
prop_arr = np.array(prop_recs, dtype=propose_dtype)
prop_arr.tofile(OUT / "propose.bin")
(OUT / "propose.layout").write_text(
    "propose.bin: packed records, 48 bytes each, little-endian\n"
    "int32 sample, step, from, to, accept, pad\n"
    "float32 u0, u1, u2, logabs0, logabs1, sign1\n"
    "Independent one-step from spins.bin. u* in (2^-24, 1].\n"
    "from = occupied[int(u0*Ne)%Ne]; slot=int(u1*max_nn)%max_nn\n"
    "to = hop_ni(from, slot): NMODES-row table is nn[from,slot]; "
    "NSITES-row table maps same-spin sector.\n"
    "psi on hopped cfg is full PfBackflow (not LRU).\n"
    "accept = u2 < exp(min(0, 2*(logabs1-logabs0)))\n"
)
print(
    json.dumps(
        {
            "propose_nrec": int(prop_arr.size),
            "propose_n_accept": int(n_acc),
            "propose_n_move": int(n_move),
            "propose_rec_bytes": int(propose_dtype.itemsize),
        }
    )
)

opt = qtx.optimizer.SR(state, H)
step_oloc = np.asarray(opt.get_step(samples_full), dtype=np.float32)
from quantax.optimizer.qngd import _Omat_to_Obar
from quantax.optimizer.solver import auto_shift_eig

Omat = state.jacobian(jnp.asarray(spins))
Obar, _ = _Omat_to_Obar(Omat, jnp.sqrt(1.0 / NS_GOLD))
E = jnp.asarray(eloc, dtype=jnp.float32)
Ebar = (E - jnp.mean(E)) * jnp.sqrt(1.0 / NS_GOLD)
step = np.asarray(auto_shift_eig()(Obar, Ebar), dtype=np.float32)
step.tofile(OUT / "sr_step.bin")
print(
    "sr_step fullpsi_vs_oloc max|d|=",
    float(np.max(np.abs(step - step_oloc))),
    "rms=",
    float(np.sqrt(np.mean(step ** 2))),
)

meta = {
    "L": L,
    "Nsites": N,
    "Nup": Nup,
    "Ndn": Ndn,
    "Ntotal": int(lattice.Ntotal),
    "Nfmodes": int(lattice.Nfmodes),
    "channels": CH,
    "nblocks": NBLOCKS,
    "ns_gold": NS_GOLD,
    "nparams": int(params.size),
    "nhops": int(len(hops)),
    "hop_neighbors_shape": list(nn_tab.shape),
    "max_nn": max_nn,
    "dtype": "float32",
    "U": 8.0,
    "t": [1.0, -0.2],
    "leaves": meta_leaves,
    "energy": eloc_energy,
    "VarE": eloc_var,
    "psi_logabs_med": float(np.median(logabs)),
    "device": str(jax.devices()[0]),
    "matmul_precision": "highest",
    "eloc_hops_nrec": int(n_hopped),
    "eloc_hops_rec_bytes": 36,
    "eloc_hops_layout": "i32 sample,from,to,pad; f32 H_conn,fsgn,psi_sign,psi_logabs,contrib",
    "propose_nrec": int(prop_arr.size),
    "propose_n_accept": int(n_acc),
    "propose_n_move": int(n_move),
    "propose_rec_bytes": 48,
    "nn_rows": nn_rows,
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))

off = 0
layout_lines = []
for leaf in meta_leaves:
    shape = leaf["shape"] + [0] * (4 - len(leaf["shape"]))
    layout_lines.append(
        f"{leaf['name']} {off} {leaf['size']} {shape[0]} {shape[1]} {shape[2]} {shape[3]}"
    )
    off += leaf["size"]
(OUT / "layout.txt").write_text("\n".join(layout_lines) + "\n")
(OUT / "params_layout.h").write_text(
    f"#pragma once\n#define NQS_NPARAMS {int(params.size)}\n"
    f"#define NQS_MAX_NN {max_nn}\n#define NQS_NHOPS {int(len(hops))}\n"
    f"#define NQS_NS_GOLD {NS_GOLD}\n"
    f"#define NQS_HOPREC_BYTES 36\n"
    f"#define NQS_HOPREC_N {int(n_hopped)}\n"
    f"#define NQS_NN_ROWS {nn_rows}\n"
    f"#define NQS_PROPOSE_N {int(prop_arr.size)}\n"
    f"#define NQS_PROPOSE_BYTES 48\n"
)

print(json.dumps({k: meta[k] for k in ("nparams", "nhops", "max_nn", "energy", "VarE", "psi_logabs_med")}, indent=2))
print("wrote", OUT)
