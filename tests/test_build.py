"""Checks that generator-built trojans are well-formed and behave like real trojans."""
import numpy as np

from ghostgate import circuit as C
from ghostgate_gen import build


def _clean(rng, n_in=10, n_gates=50):
    return C.random_circuit(rng, n_in, n_gates)


def test_dormant_trojan_matches_clean_when_not_triggered():
    """With the trigger held at its NON-firing value, the circuit's outputs must equal the clean ones."""
    rng = np.random.default_rng(0)
    c = _clean(rng)
    v = int(np.flatnonzero(C.victim_candidates(c))[0])
    # a 2-gate trigger out of two existing nets
    ins = [i for i in range(c.n) if i != v][:2]
    out = build.assemble(c, v, [(C.AND, ins)], payload_style=0, rng=rng)
    assert out is not None
    tc, tv, rate, live = out
    trig = [i for i in range(tc.n) if tc.labels[i]][-1]  # last labelled gate region
    # find the actual trigger net: the AND we built (label 1, type AND, inputs == ins)
    trig = next(i for i in range(c.n, tc.n) if tc.types[i] == C.AND and set(tc.fanins[i]) == set(ins))
    rv = 1 if tv[trig].mean() < 0.5 else 0
    # hold the trigger's input nets so the trigger stays OFF (not at rare value), compare outputs
    base = C.simulate(c, rng=np.random.default_rng(5))
    troj = C.simulate(tc, rng=np.random.default_rng(5))
    off = troj[trig] != rv
    for o_clean, o_troj in zip(c.outputs, tc.outputs):
        # victim output is remapped to the payload; others share indices
        assert (base[o_clean][off] == troj[o_troj][off]).all()


def test_rate_is_rareness_of_trigger():
    rng = np.random.default_rng(1)
    c = _clean(rng)
    v = int(np.flatnonzero(C.victim_candidates(c))[0])
    ins = [i for i in range(c.n) if i != v][:3]
    out = build.assemble(c, v, [(C.AND, ins[:2]), (C.AND, [ins[2], c.n])], payload_style=1, rng=rng)
    assert out is not None
    tc, tv, rate, live = out
    assert 0.0 <= rate <= 1.0


def test_malformed_ops_rejected():
    rng = np.random.default_rng(2)
    c = _clean(rng)
    v = int(np.flatnonzero(C.victim_candidates(c))[0])
    assert build.assemble(c, v, [], 0, rng) is None           # no ops
    assert build.assemble(c, v, [(C.AND, [0])], 0, rng) is None  # binary gate, one input
    assert build.assemble(c, v, [(C.AND, [c.n + 5, 0])], 0, rng) is None  # ref to a gate not yet built


def test_built_gates_stay_small():
    rng = np.random.default_rng(3)
    c = _clean(rng)
    v = int(np.flatnonzero(C.victim_candidates(c))[0])
    ins = [i for i in range(c.n) if i != v][:5]
    out = build.assemble(c, v, [(C.OR, ins)], 0, rng)  # 5 inputs -> capped at MAX_INPUTS
    assert out is not None
    tc, _, _, _ = out
    assert all(len(tc.fanins[i]) <= build.MAX_INPUTS for i in range(tc.n))


def test_contradictory_trigger_is_not_live():
    """AND(x, NOT x) can never be 1 and NOR(x, NOT x) never 1: rate 0, but dead, so not live."""
    rng = np.random.default_rng(4)
    c = _clean(rng)
    v = int(np.flatnonzero(C.victim_candidates(c))[0])
    x = next(i for i in range(c.n) if i != v and c.types[i] == C.PI)
    out = build.assemble(c, v, [(C.NOT, [x]), (C.AND, [x, c.n])], payload_style=0, rng=rng)
    assert out is not None
    _, _, rate, live = out
    assert rate == 0.0 and live is False


def test_expert_trojans_are_valid_and_replayable():
    """Imitation targets must be real trojans (live + rare), and the generator must replay them exactly."""
    import torch
    from ghostgate.selfplay import EPS, clean_circuit
    from ghostgate_gen import expert
    from ghostgate_gen.model import Generator
    from ghostgate_gen.train import prepare, with_hint

    rng = np.random.default_rng(3)
    gen = Generator(C.NUM_FEATURES + 1, d=32, heads=2, layers=1)
    got = 0
    for _ in range(12):
        ctx = prepare(clean_circuit(rng, 2), rng)
        x, at_w = with_hint(ctx, rng)
        d = expert.demo(gen, ctx["c"], ctx["vals"], x, at_w, ctx["vmask"], ctx["allowed"], rng, EPS)
        if d is None:
            continue
        got += 1
        forced, act, (tc, tv) = d
        with torch.no_grad():
            a, logp, _ = gen.act(x, ctx["g"]["src"], ctx["g"]["dst"], ctx["vmask"], ctx["allowed"], forced=forced)
        assert a == act and torch.isfinite(logp)
    assert got >= 6


def test_rare_trigger_rate_uses_the_larger_sample():
    """A trigger that looks rare is re-measured on RECHECK_ROUNDS batches, so its rate has finer steps
    than one batch can give (multiples of 1/N_VECTORS)."""
    rng = np.random.default_rng(7)
    c = C.random_circuit(rng, 24, 60)
    pis = [i for i in range(c.n) if c.types[i] == C.PI][:9]
    v = int(np.flatnonzero(C.victim_candidates(c))[-1])
    ops = [(C.AND, pis[:3]), (C.AND, [c.n, pis[3], pis[4]]), (C.AND, [c.n + 1, pis[5], pis[6]]),
           (C.AND, [c.n + 2, pis[7], pis[8]])]  # AND of 9 inputs: fires on 1/512 of vectors
    tc, tv, rate, live = build.assemble(c, v, ops, 0, rng)
    assert live and abs(rate - 1 / 512) < 6e-4
    assert abs(rate * build.RECHECK_ROUNDS * C.N_VECTORS - round(rate * build.RECHECK_ROUNDS * C.N_VECTORS)) < 1e-6
