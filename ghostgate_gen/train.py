"""Train the transformer trojan generator against frozen GNN / CNN / RNN detectors (REINFORCE).

    python -m ghostgate_gen.train --git-sync            # resumable, backs up to the `checkpoints` branch
    python -m ghostgate_gen.train --help

The generator is rewarded for trojans that every detector misses while the trigger stays rare
(fires on <= EPS of random input vectors, so a functional test can't catch it for free). It does
NOT change the detectors -- it's a pure red-team probe. Each eval reports, per detector, how often
its trojans slip past that detector's own calibrated cutoff (its "fooling rate"). The detectors are
reloaded from disk every eval, so as they keep training the generator keeps chasing the current ones.
"""
import argparse
import math
import os
import random
import signal
import socket
import time
import uuid

import numpy as np
import torch

from ghostgate import circuit as C
from ghostgate.gitsync import GitSync
from ghostgate.selfplay import EPS, clean_circuit, collate, graph, graph_max

from . import build, detectors, expert
from .model import Generator

RULES = 5  # v2: a trojan only counts if its trigger can provably fire (ghostgate.sat). v3: score = success rate.
# v4: attacks the GNN + CNN only (by default), after an imitation phase on expert trojans.
# v5: weights are re-initialized on a rules change. v4 runs could inherit parts of an older, incompatible
# model (load_state_dict copies every matching tensor before raising), whose extreme logits made the
# imitation loss ~1e34 from the first step, so they never learned.
# Model input v2 adds the witness-hint column, so older generator checkpoints start fresh.


def witness_hint(vals, rng, top=0.01):
    """1.0 for nets at their rare value on one unusual simulated input: a vector picked from the 1% where
    the most (and rarest) nets sit at their rare value at once. ANDing hinted nets gives a trigger that is
    rare AND provably fires (on that vector); without the hint, combining rare conditions mostly gives
    contradictions (dead) or triggers that fire too often. The policy is free to ignore it."""
    p1 = vals.mean(1)
    at_rare = vals == (p1 < 0.5)[:, None]
    rare = np.minimum(p1, 1 - p1)
    score = (at_rare * -np.log(np.maximum(rare, 1.0 / vals.shape[1]))[:, None]).sum(0)
    cols = np.flatnonzero(score >= np.quantile(score, 1 - top))
    return torch.from_numpy(at_rare[:, int(rng.choice(cols))].astype(np.float32))


def prepare(c, rng, vals=None):
    """Everything the generator (and the expert) needs to attack circuit `c`."""
    vals = C.simulate(c, rng=rng) if vals is None else vals
    g = graph(c, vals)
    fo = c.fanouts()

    def allowed(v):
        m = torch.ones(c.n, dtype=torch.bool)
        m[list(C.fanout_cone(c, v, fo))] = False
        return m

    return dict(c=c, vals=vals, g=g, vmask=torch.from_numpy(C.victim_candidates(c, fo)), allowed=allowed)


def with_hint(ctx, rng):
    hint = witness_hint(ctx["vals"], rng)
    return torch.cat([ctx["g"]["x"], hint[:, None]], 1), hint.numpy() > 0  # hint: generator-only input


def rollout(gen, rng, level, greedy=False, ctx=None):
    """One generator rollout on a fresh clean circuit (or on `ctx`). Mirrors ghostgate.selfplay.attack()."""
    ctx = ctx or prepare(clean_circuit(rng, level), rng)
    c, vals, g = ctx["c"], ctx["vals"], ctx["g"]
    x, _ = with_hint(ctx, rng)
    a, logp, ent = gen.act(x, g["src"], g["dst"], ctx["vmask"], ctx["allowed"], greedy=greedy)
    if a is None:
        return dict(logp=logp, ent=ent, g=None, rate=1.0)
    out = build.assemble(c, a["victim"], a["ops"], a["payload_style"], rng, p1=vals.mean(1))
    if out is None:
        return dict(logp=logp, ent=ent, g=None, rate=1.0)
    tc, tv, rate, live = out
    dead = rate <= EPS and not live
    if dead:  # can never fire: dead logic, not a trojan. Invalid, with the largest penalty
        rate = 1.0
    return dict(logp=logp, ent=ent, g=graph(tc, tv), rate=rate, action=a, n_ops=len(a["ops"]), dead=dead)


def imitation(gen, rng, level, n):
    """Behaviour-cloning loss on up to n expert trojans (valid by construction). Returns (loss, n_demos)."""
    logps = []
    for _ in range(n):
        ctx = prepare(clean_circuit(rng, level), rng)
        x, at_w = with_hint(ctx, rng)
        d = expert.demo(gen, ctx["c"], ctx["vals"], x, at_w, ctx["vmask"], ctx["allowed"], rng, EPS)
        if d is None:
            continue
        _, logp, _ = gen.act(x, ctx["g"]["src"], ctx["g"]["dst"], ctx["vmask"], ctx["allowed"], forced=d[0])
        logps.append(logp)
    if not logps:
        return None, 0
    return -torch.stack(logps).mean(), len(logps)


def load_designs(path, rng):
    """Real gate-level designs (.bench) to test the generator on, e.g. the CSAW challenge netlists."""
    out = {}
    if path and os.path.isdir(path):
        for f in sorted(os.listdir(path)):
            if f.endswith(".bench"):
                out[f[:-6]] = prepare(C.parse_bench(open(os.path.join(path, f)).read()), rng)
    return out


@torch.no_grad()
def judge(dets, gs):
    """[n] bool: trojan missed by every detector (no trojan gate above that detector's cutoff)."""
    caught_any = torch.zeros(len(gs), dtype=torch.bool)
    fooled = {}
    for name, (det, thr) in dets.items():
        zt, _ = detector_margins(det, thr, gs)
        fooled[name] = round(float((zt <= thr).float().mean()), 3)
        caught_any |= zt > thr
    return ~caught_any, fooled


@torch.no_grad()
def detector_margins(det, thr, gs):
    """Per-circuit (zt, zc): most-suspicious trojan-gate logit, most-suspicious innocent-gate logit."""
    b = collate(gs)
    logit = det(b["x"], b["src"], b["dst"], b["batch"])
    y = b["y"] == 1
    zt = graph_max(torch.where(y, logit, torch.full_like(logit, -1e9)), b["batch"], b["B"])
    zc = graph_max(torch.where(~y, logit, torch.full_like(logit, -1e9)), b["batch"], b["B"])
    return zt, zc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default="runs/default")
    ap.add_argument("--level", type=int, default=4, help="difficulty of the circuits to attack")
    ap.add_argument("--max-iters", type=int, default=0, help="0 = run forever")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--batch", type=int, default=16, help="rollouts per iteration")
    ap.add_argument("--reward-temp", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--reload-every", type=int, default=200, help="reload detector checkpoints this often (iters)")
    ap.add_argument("--gnn", default=None, help="GNN detector checkpoint (default: ../self-testing-model/.../best.pt)")
    ap.add_argument("--cnn", default=None)
    ap.add_argument("--rnn", default=None)
    ap.add_argument("--detectors", default="gnn,cnn", help="which detectors to attack (gnn,cnn,rnn)")
    ap.add_argument("--bc-iters", type=int, default=3000,
                    help="imitation-only iterations on expert trojans before RL starts")
    ap.add_argument("--bc-batch", type=int, default=16, help="expert demos per imitation step")
    ap.add_argument("--bc-coef", type=float, default=0.2,
                    help="weight of the imitation loss kept during RL (so it can't forget how to make valid trojans)")
    ap.add_argument("--designs", default=None,
                    help="folder of real .bench netlists to test on (default: designs/ in this repo)")
    ap.add_argument("--design-every", type=int, default=1000)
    ap.add_argument("--design-tries", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--git-sync", action="store_true")
    ap.add_argument("--sync-every-min", type=float, default=30.0)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    os.makedirs(args.run_dir, exist_ok=True)
    import json
    logf = open(os.path.join(args.run_dir, "log.jsonl"), "a", buffering=1)

    def log(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        logf.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    paths = detectors.default_paths()
    for k in ("gnn", "cnn", "rnn"):
        if getattr(args, k):
            paths[k] = getattr(args, k)
    want = [k.strip() for k in args.detectors.split(",") if k.strip()]
    paths = {k: paths[k] for k in want}

    gen = Generator(C.NUM_FEATURES + 1, args.dim, args.heads, args.layers)  # + witness hint column
    opt = torch.optim.Adam(gen.parameters(), lr=args.lr)
    st = dict(it=0, level=args.level, best=-1.0, baseline=0.0,
              run_id=uuid.uuid4().hex[:8], host=socket.gethostname())

    ck_latest = os.path.join(args.run_dir, "latest.pt")
    ck_best = os.path.join(args.run_dir, "best.pt")
    sync = None
    if args.git_sync:
        sync = GitSync(args.run_dir, log, every_min=args.sync_every_min)
        local_it = torch.load(ck_latest, weights_only=False)["state"]["it"] if os.path.exists(ck_latest) else -1
        restored = sync.restore_if_newer(local_it)
        log(event=("restored_from_github" if restored else "git_sync_ready"),
            **({"it": restored["it"]} if restored else {"local_it": local_it, "branch": sync.branch}))
    if os.path.exists(ck_latest):
        ck = torch.load(ck_latest, weights_only=False)
        try:
            gen.load_state_dict(ck["gen"])
            opt.load_state_dict(ck["opt"])
            st = ck["state"]
            log(event="resumed", it=st["it"], level=st["level"], best=round(st["best"], 4))
        except (RuntimeError, ValueError, KeyError) as e:
            gen = Generator(C.NUM_FEATURES + 1, args.dim, args.heads, args.layers)  # discard partial load
            opt = torch.optim.Adam(gen.parameters(), lr=args.lr)
            # new model shape: fresh generator, but keep counting iterations from the old run so the
            # GitHub backup (further along) is replaced instead of refused
            st["it"] = ck.get("state", {}).get("it", 0)
            log(event="fresh_start", reason=f"incompatible checkpoint: {str(e)[:80]}", it=st["it"])
    if st.get("rules") != RULES:
        # v2: trojans must be able to fire. Scores earned with dead triggers don't count
        if st["it"]:
            log(event="rules_upgraded", rules=RULES, old_best=st["best"],
                reason="training rules changed: fresh weights, imitation phase restarts, old best discarded")
        st["rules"], st["best"], st["baseline"] = RULES, -1.0, 0.0
        # fresh weights and a fresh imitation phase; the iteration count keeps going so GitHub sync works
        gen = Generator(C.NUM_FEATURES + 1, args.dim, args.heads, args.layers)
        opt = torch.optim.Adam(gen.parameters(), lr=args.lr)
        st["bc_it"] = 0
    st.setdefault("bc_it", 0)

    def load_dets():
        d = detectors.load(paths, log)
        if not d:
            raise SystemExit("no detectors could be loaded; pass --gnn/--cnn/--rnn or run the three trainers first")
        return d

    dets = load_dets()

    def checkpoint(path):
        tmp = path + ".tmp"
        torch.save(dict(gen=gen.state_dict(), opt=opt.state_dict(), state=st, args=vars(args),
                        config=gen.config), tmp)
        os.replace(tmp, path)

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(flag=True))
    log(event="start", level=st["level"], detectors=sorted(dets), threads=args.threads,
        params=sum(p.numel() for p in gen.parameters()))

    rng = np.random.default_rng(args.seed + st["it"])
    torch.manual_seed(args.seed + st["it"])
    random.seed(args.seed + st["it"])
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    designs = load_designs(args.designs or os.path.join(here, "designs"), np.random.default_rng(args.seed))
    if designs:
        log(event="designs_loaded", designs={k: v["c"].n for k, v in designs.items()})

    def design_eval():
        gen.eval()
        out = {}
        for name, ctx in designs.items():
            ro = []
            with torch.no_grad():
                for i in range(args.design_tries):
                    ro.append(rollout(gen, rng, st["level"], ctx=ctx))
            vg = [r["g"] for r in ro if r["g"] is not None and r["rate"] <= EPS]
            missed, fooled = judge(dets, vg) if vg else (torch.zeros(0, dtype=torch.bool), {})
            out[name] = dict(valid=round(len(vg) / len(ro), 3),
                             dead=round(sum(r.get("dead", False) for r in ro) / len(ro), 3),
                             too_often=round(sum(r["g"] is not None and r["rate"] > EPS for r in ro) / len(ro), 3),
                             success=round(float(missed.sum()) / len(ro), 3), fooled=fooled)
        gen.train()
        log(event="design_eval", it=st["it"], **out)

    t0 = time.time()

    while not stop["flag"] and (args.max_iters == 0 or st["it"] < args.max_iters):
        st["it"] += 1
        lvl = st["level"]
        if st["bc_it"] < args.bc_iters:
            # phase 1: imitation -- learn to build valid (live, rare) trojans from the expert
            st["bc_it"] += 1
            loss, nd = imitation(gen, rng, lvl, args.bc_batch)
            if loss is not None and torch.isfinite(loss):
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
            if st["it"] % 20 == 0:
                log(event="imitate", it=st["it"], bc_it=st["bc_it"], of=args.bc_iters,
                    nll=round(float(loss), 3) if loss is not None else None, demos=nd,
                    it_per_s=round(20 / (time.time() - t0), 3))
                t0 = time.time()
            if st["bc_it"] == args.bc_iters:
                st["best"], st["baseline"] = -1.0, 0.0
                log(event="imitation_done", it=st["it"], msg="switching to RL against the detectors")
        else:
            ro = [rollout(gen, rng, lvl) for _ in range(args.batch)]
            valid = [r for r in ro if r["g"] is not None and r["rate"] <= EPS]

            rewards = torch.full((len(ro),), -1.0)
            evinfo = {}
            if valid:
                gs = [r["g"] for r in valid]
                evade_per_det = []
                for name, (det, thr) in dets.items():
                    zt, zc = detector_margins(det, thr, gs)
                    ev = 0.5 * torch.sigmoid(-(zt - thr) / args.reward_temp) \
                        + 0.5 * torch.sigmoid((zc - zt) / args.reward_temp)
                    evade_per_det.append(ev)
                    evinfo[name] = float((zt <= thr).float().mean())  # fooled: most-suspect gate under the cutoff
                evade = torch.stack(evade_per_det).mean(0)  # reward evading all detectors at once
                vi = 0
                for i, r in enumerate(ro):
                    if r["g"] is None:
                        continue
                    if r["rate"] <= EPS:
                        rewards[i] = evade[vi]; vi += 1
                    else:
                        rewards[i] = -0.5 - 0.5 * min(1.0, math.log10(r["rate"] / EPS) / 3)
            else:
                for i, r in enumerate(ro):
                    if r["g"] is not None and r["rate"] > EPS:
                        rewards[i] = -0.5 - 0.5 * min(1.0, math.log10(r["rate"] / EPS) / 3)

            adv = (rewards - st["baseline"]) / (rewards.std() + 0.1)
            st["baseline"] = 0.95 * st["baseline"] + 0.05 * float(rewards.mean())
            logps = torch.stack([r["logp"] for r in ro])
            ents = torch.stack([r["ent"] for r in ro])
            loss = -(adv * logps).mean() - args.ent_coef * ents.mean()
            nll = None
            if args.bc_coef > 0:  # keep a little imitation so RL can't forget how to build valid trojans
                nll, _ = imitation(gen, rng, lvl, max(1, args.bc_batch // 4))
                if nll is not None:
                    loss = loss + args.bc_coef * nll
            if torch.isfinite(loss):
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()

            if st["it"] % 20 == 0:
                log(event="train", it=st["it"], level=lvl, loss=round(float(loss), 4),
                    reward=round(float(rewards.mean()), 4), valid=round(len(valid) / len(ro), 3),
                    nll=round(float(nll), 3) if nll is not None else None,
                    fooled={k: round(v, 3) for k, v in evinfo.items()},
                    dead=round(sum(r.get("dead", False) for r in ro) / len(ro), 3),
                    mean_ops=round(float(np.mean([r["n_ops"] for r in valid])), 2) if valid else None,
                    it_per_s=round(20 / (time.time() - t0), 3))
                t0 = time.time()

        if args.reload_every and st["it"] % args.reload_every == 0:
            dets = load_dets()

        if st["it"] % args.eval_every == 0:
            gen.eval()
            with torch.no_grad():
                ev = [rollout(gen, rng, lvl) for _ in range(60)]  # sampled, like real use: greedy argmax
                # repeats one pointer choice and badly understates what the policy makes
            gen.train()
            vg = [r["g"] for r in ev if r["g"] is not None and r["rate"] <= EPS]
            fooled = {}
            overall = None
            if vg:
                caught_any = torch.zeros(len(vg), dtype=torch.bool)
                for name, (det, thr) in dets.items():
                    zt, _ = detector_margins(det, thr, vg)
                    fooled[name] = round(float((zt <= thr).float().mean()), 3)  # missed by this detector
                    caught_any |= (zt > thr)
                overall = round(float((~caught_any).float().mean()), 3)  # evaded ALL detectors at once
            # success: share of ALL attempts that made a valid (live, rare) trojan missed by every detector.
            # The score best.pt keeps; one lucky trojan out of 60 can't look like 100%.
            success = round(float((~caught_any).sum()) / len(ev), 3) if vg else 0.0
            m = dict(valid_rate=round(len(vg) / len(ev), 3), n_valid=len(vg), success=success,
                     fooled=fooled, fooled_all=overall,
                     mean_ops=round(float(np.mean([r["n_ops"] for r in ev if r.get("n_ops")])), 2)
                     if any(r.get("n_ops") for r in ev) else None)
            improved = success > st["best"]
            if improved:
                st["best"] = success
                checkpoint(ck_best)
            log(event="eval", it=st["it"], level=lvl, **m, best=improved, best_success=round(st["best"], 3))

        if designs and args.design_every and st["it"] % args.design_every == 0:
            design_eval()

        if st["it"] % 50 == 0:
            checkpoint(ck_latest)
            if sync:
                sync.maybe_push(st["it"], st["level"])

    checkpoint(ck_latest)
    if sync:
        sync.maybe_push(st["it"], st["level"], force=True)
    log(event="stopped", it=st["it"], level=st["level"], best_success=round(st["best"], 3))


if __name__ == "__main__":
    main()
