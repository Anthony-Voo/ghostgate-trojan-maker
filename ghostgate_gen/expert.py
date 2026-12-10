"""Expert demonstrations for imitation learning.

Learning from scratch, the generator almost never stumbles on a trigger that is both RARE (fires on
<= EPS of random inputs) and LIVE (some input really fires it): on the CSAW designs 95% of its
triggers fired too often and the rest could never fire. This module builds trojans that are valid by
construction, written in exactly the decisions Generator.act makes, so the generator can first be
taught to copy them (behaviour cloning) and then improve on them with RL.

Recipe (same idea as the witness-based baseline trojans in ghostgate.circuit.random_trojan):
take the witness column behind the generator's hint input -- one simulated input vector on which
many nets sit at their rare value at once -- and AND together hinted nets, rarest first, until the
combination is rare enough. Every chosen net is at its rare value on the witness vector, so the
trigger provably fires there (live), and each extra net makes it rarer. build.assemble's rare-literal
mode (p1 given) turns "net at its rare value" into a plain AND input, inserting an inverter if needed.
"""
import numpy as np
import torch

from ghostgate import circuit as C

from . import build

AND_I, NAND_I = build.GATES.index(C.AND), build.GATES.index(C.NAND)


def plan(gen, c, vals, x, at_witness, vmask, allowed_fn, rng, eps, max_victims=8):
    """Return (forced decisions, action) for one expert trojan, or None if none was found.
    at_witness: bool [n] -- nets at their rare value on the witness vector (the hint column)."""
    p1 = vals.mean(1)
    at_rare = vals == (p1 < 0.5)[:, None]
    rare = np.minimum(p1, 1 - p1)
    target = max(1, int(eps * vals.shape[1] / 2))  # leave headroom: assemble re-simulates on fresh vectors
    max_leaves = 3 + 2 * (gen.MAX_OPS - 1)          # a chain of <=3-input ANDs, MAX_OPS gates long
    victims = np.flatnonzero(vmask.numpy())
    for v in rng.choice(victims, size=min(max_victims, len(victims)), replace=False):
        v = int(v)
        idx = torch.nonzero(allowed_fn(v), as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            continue
        pool = gen.pool(x, idx).tolist()
        cand = [j for j, n in enumerate(pool) if at_witness[n]]
        # rarest first, with jitter so demonstrations vary
        cand.sort(key=lambda j: rare[pool[j]] * rng.uniform(0.7, 1.3))
        leaves, cur = [], np.ones(vals.shape[1], dtype=bool)
        for j in cand[:max_leaves]:
            leaves.append(j)
            cur &= at_rare[pool[j]]
            if len(leaves) >= 2 and cur.sum() <= target:
                break
        if len(leaves) < 2 or cur.sum() > target:
            continue
        # chain: g0 = AND(l0, l1[, l2]); g_k = AND(g_{k-1}, two more leaves) ...
        m = len(pool)
        groups, rest = [leaves[:3]], leaves[3:]
        while rest:
            groups.append([m + len(groups) - 1] + rest[:2])
            rest = rest[2:]
        last = NAND_I if rng.random() < 0.5 else AND_I  # either polarity: assemble keys on the rare value
        forced, ops = [v], []
        for k, args in enumerate(groups):
            gi = last if k == len(groups) - 1 else AND_I
            if k:
                forced.append(0)                 # "continue" (stop head)
            forced += [gi, len(args) - 1] + args  # gate type, number of inputs (2 or 3), pointer picks
            ops.append((build.GATES[gi], [pool[a] if a < m else c.n + (a - m) for a in args]))
        if len(groups) < gen.MAX_OPS:
            forced.append(1)                     # stop
        payload = int(rng.integers(4))
        forced.append(payload)
        return forced, dict(victim=v, ops=ops, payload_style=payload)
    return None


def demo(gen, c, vals, x, at_witness, vmask, allowed_fn, rng, eps):
    """An expert trojan that passed the real checks (rare on fresh vectors and provably live).
    Returns (forced decisions, action, (tc, tv)) or None."""
    pl = plan(gen, c, vals, x, at_witness, vmask, allowed_fn, rng, eps)
    if pl is None:
        return None
    forced, a = pl
    out = build.assemble(c, a["victim"], a["ops"], a["payload_style"], rng, p1=vals.mean(1))
    if out is None:
        return None
    tc, tv, rate, live = out
    if not live or rate > eps:
        return None
    return forced, a, (tc, tv)
