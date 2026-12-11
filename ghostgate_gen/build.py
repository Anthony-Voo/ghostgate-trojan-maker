"""Free-form trojan construction: build the trigger gate-by-gate instead of from a fixed template.

The GhostGate baseline attackers (ghostgate.circuit.insert_trojan) choose one of four hand-written
trigger shapes. This generator instead emits an arbitrary little sub-circuit: a list of gate
operations, each choosing a gate type and its inputs (existing nets or gates built earlier in the
list). The final built gate is the trigger. A payload then corrupts the victim net exactly when the
trigger sits at its rare value. That lets the policy invent trigger shapes the templates can't express.
"""
from __future__ import annotations

import numpy as np

from ghostgate import circuit as C
from ghostgate.sat import can_fire

# Gate types the generator may build a trigger from (indices into this list are the policy's actions).
GATES = [C.AND, C.OR, C.NAND, C.NOR, C.XOR, C.XNOR, C.NOT]
MAX_INPUTS = 3  # keep built gates <=3 inputs, like ordinary gates in the design (no telltale wide gate)
RECHECK_BELOW = 4e-3  # a trigger rate at or under this is re-measured on more vectors before it is trusted
RECHECK_ROUNDS = 8    # ... on this many batches of ghostgate.circuit.N_VECTORS in total


def assemble(c, victim, ops, payload_style, rng, eps=None, p1=None):
    """Build a trojan described by `ops` into circuit `c`.

    ops: list of (gate_type, [refs]). A ref < c.n is an existing net; a ref >= c.n is the
         (ref - c.n)-th gate built earlier in this list. The last built gate is the trigger.
    Returns (trojaned_circuit, sim_values, trigger_rate, live) or None if `ops` is malformed.
    trigger_rate = fraction of random vectors on which the trigger sits at its rare (firing) value.
    live = some input really makes the trigger fire (proved by ghostgate.sat). A trigger whose
    conditions contradict each other fires on 0% of inputs yet is dead logic, not a trojan.
    p1: if given (probability each existing net is 1), existing nets enter as rare literals: the net
    itself when its rare value is 1, else an inverter on it. Then "AND of chosen nets" means "all at
    their rare value": a rare condition, and a live one when the nets were rare together on some input.
    """
    if not ops:
        return None
    n0 = c.n
    types, fanins, labels = list(c.types), list(c.fanins), list(c.labels)
    built = []
    lits = {}

    def literal(r):
        if p1 is None or p1[r] < 0.5:
            return r
        if r not in lits:  # one shared inverter per net
            types.append(C.NOT)
            fanins.append((r,))
            labels.append(1)
            lits[r] = len(types) - 1
        return lits[r]

    def resolve(r):
        if r < n0:
            return literal(r)
        j = r - n0
        if j >= len(built):
            return None
        return built[j]

    for gt, refs in ops:
        fi = []
        for r in refs:
            idx = resolve(r)
            if idx is None:
                return None
            fi.append(idx)
        fi = list(dict.fromkeys(fi))  # drop duplicate inputs
        if gt in (C.NOT, C.BUF):
            fi = fi[:1]
        elif len(fi) < 2:
            return None  # a binary/wide gate needs at least two distinct inputs
        fi = fi[:MAX_INPUTS]
        types.append(gt)
        fanins.append(tuple(sorted(fi)))
        labels.append(1)
        built.append(len(types) - 1)

    trig = built[-1]

    # Rare value of the trigger net: simulate the circuit-with-trigger (no payload yet).
    probe = C.Circuit(types, fanins, list(c.outputs), labels)
    pv = C.simulate(probe, rng=rng)
    p1 = float(pv[trig].mean())
    rv = 1 if p1 < 0.5 else 0           # the value the trigger takes when the trojan fires
    rate = min(p1, 1.0 - p1)
    if rate <= RECHECK_BELOW:
        # Near the rarity limit one batch of 4096 vectors is too coarse (the limit is ~4 firings): on the
        # CSAW designs it passed triggers that an 8x larger sample showed fire too often (logged 95-100%
        # valid, really 65-80%). Re-measure anything that looks rare on RECHECK_ROUNDS x as many vectors.
        hits, total = int((pv[trig] == rv).sum()), pv.shape[1]
        for _ in range(RECHECK_ROUNDS - 1):
            more = C.simulate(probe, rng=rng)
            hits += int((more[trig] == rv).sum())
            total += more.shape[1]
        rate = hits / total

    def add(t, fi):
        types.append(t)
        fanins.append(tuple(fi))
        labels.append(1)
        return len(types) - 1

    lit = trig if rv == 1 else add(C.NOT, [trig])   # == 1 exactly when the trojan fires
    if payload_style == 0:
        pay = add(C.XOR, [victim, lit])             # flip the victim
    elif payload_style == 1:
        pay = add(C.OR, [victim, lit])              # force the victim to 1
    elif payload_style == 2:
        pay = add(C.AND, [victim, add(C.NOT, [lit])])  # force the victim to 0
    else:
        pay = add(C.XNOR, [victim, add(C.NOT, [lit])])  # flip the victim (other parity)

    for g in range(n0):  # rewire the victim's original consumers onto the payload
        if victim in fanins[g]:
            fanins[g] = tuple(pay if s == victim else s for s in fanins[g])
    outputs = [pay if o == victim else o for o in c.outputs]
    tc = C.Circuit(types, fanins, outputs, labels)
    tv = C.simulate(tc, rng=rng)
    live = can_fire(tc, trig, rv) is True
    return tc, tv, rate, live
