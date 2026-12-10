"""Transformer trojan generator.

Reads the whole circuit with self-attention (every gate attends to every other gate), then designs
a trojan autoregressively: pick a victim net, then build trigger gates one at a time -- each step
chooses a gate type and selects its inputs from the existing nets and the gates already built
(a pointer/attention over candidate nets) -- then stop and choose a payload. Unlike the baseline
GNN attacker it is not limited to four fixed trigger templates, so it can invent new trojan shapes.
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical

from ghostgate import circuit as C
from ghostgate import sequence as S

from .build import GATES


def mlp(i, o, h=None):
    h = h or max(i, o)
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class CircuitTransformer(nn.Module):
    """Self-attention encoder over the netlist. Each gate token carries its features plus a 1-hop
    wiring summary (same inputs the CNN/RNN get), and a positional embedding of its logic depth."""

    def __init__(self, in_dim, d=128, heads=4, layers=4, max_depth=256):
        super().__init__()
        self.d, self.max_depth = d, max_depth
        self.inp = nn.Sequential(nn.Linear(S.SUMMARY_MULT * in_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.depth_emb = nn.Embedding(max_depth + 1, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, dropout=0.0, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, layers)

    def forward(self, x, src, dst, batch=None):
        h = self.inp(S.local_summary(x, src, dst))
        di = (x[:, S.DEPTH_COL] * self.max_depth).long().clamp(0, self.max_depth)
        h = h + self.depth_emb(di)
        seq, mask, idx, counts = S.to_sequences(h, x, batch, random_ties=self.training)
        out = self.tf(seq, src_key_padding_mask=~mask)
        return S.from_sequences(out, idx)  # [n_nodes, d]


class Generator(nn.Module):
    N_GATES = len(GATES)
    MAX_OPS = 6          # at most this many trigger gates
    MAX_POOL = 96        # existing nets considered as trigger inputs (the rarest allowed ones)
    _RARE_COL = C.NUM_TYPES + 3  # features() column holding ~rareness (2*min(p1,1-p1))

    def __init__(self, in_dim=C.NUM_FEATURES, d=128, heads=4, layers=4):
        super().__init__()
        self.config = dict(in_dim=in_dim, d=d, heads=heads, layers=layers)
        self.d = d
        self.enc = CircuitTransformer(in_dim, d, heads, layers)
        self.victim = mlp(d, 1)
        self.stop = mlp(3 * d, 2)        # continue / stop (only consulted after >=1 gate built)
        self.gate_type = mlp(3 * d, self.N_GATES)
        self.narg = mlp(3 * d, 3)        # choose 1 / 2 / 3 inputs
        self.arg_q = mlp(3 * d, d)       # query for pointer attention over candidate net embeddings
        self.gate_emb = nn.Embedding(self.N_GATES, d)
        self.combine = mlp(2 * d, d)     # embedding for a freshly built gate (from its type + inputs)
        self.payload = mlp(2 * d, 4)

    def pool(self, x, idx):
        """Candidate trigger inputs among allowed nets `idx`: hinted nets first, then the rarest."""
        if idx.numel() > self.MAX_POOL:
            key = x[idx, self._RARE_COL] + (10.0 * x[idx, -1] if x.size(1) > C.NUM_FEATURES else 0.0)
            idx = idx[torch.argsort(key, descending=True)[: self.MAX_POOL]]
        return idx

    def act(self, x, src, dst, victim_mask, allowed_fn, greedy=False, forced=None):
        """Returns (action dict or None, log_prob, entropy).
        action = {victim, ops, payload_style} in the format build.assemble expects.
        forced: optional list of decisions (in the order this method makes them) to replay instead of
        sampling -- used to score an expert demonstration (imitation learning). See expert.py."""
        forced = iter(forced) if forced is not None else None
        H = self.enc(x, src, dst)
        n0 = x.size(0)
        g = H.mean(0)
        logp = torch.zeros((), device=x.device)
        ent = torch.zeros((), device=x.device)

        def pick(logits):
            nonlocal logp, ent
            d = Categorical(logits=logits)
            if forced is not None:
                a = torch.tensor(next(forced))
            else:
                a = logits.argmax() if greedy else d.sample()
            logp = logp + d.log_prob(a)
            ent = ent + d.entropy()
            return int(a)

        v = pick(self.victim(H).squeeze(-1).masked_fill(~victim_mask, -1e9))
        allowed = allowed_fn(v)
        idx = torch.nonzero(allowed, as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            return None, logp, ent
        idx = self.pool(x, idx)
        refs = idx.tolist()                 # ref id of each candidate (existing nets: their node index)
        emb = H[idx]                        # [m, d] candidate embeddings
        cur = H[v]
        ops = []
        for step in range(self.MAX_OPS):
            ctx = torch.cat([g, H[v], cur])
            if ops and pick(self.stop(ctx)) == 1:
                break
            gt_i = pick(self.gate_type(ctx))
            gt = GATES[gt_i]
            m = emb.size(0)
            if gt == C.NOT:
                na = 1
            else:
                forbid = torch.zeros(3, dtype=torch.bool, device=x.device)
                forbid[0] = True                 # a binary/wide gate needs >=2 inputs
                forbid[min(m, 3):] = True         # can't ask for more inputs than candidates
                na = 1 + pick(self.narg(ctx).masked_fill(forbid, -1e9))
            na = min(na, m)
            q = self.arg_q(ctx)
            scores = emb @ q
            chosen = []
            taken = torch.zeros(m, dtype=torch.bool, device=x.device)
            for _ in range(na):
                j = pick(scores.masked_fill(taken, -1e9))  # fresh ~mask tensor each call; see note below
                taken = taken.clone()                      # never mutate a mask a past masked_fill still holds
                taken[j] = True
                chosen.append(j)
            ops.append((gt, [refs[j] for j in chosen]))
            new_emb = self.combine(torch.cat([self.gate_emb.weight[gt_i], emb[chosen].mean(0)]))
            refs.append(n0 + len(ops) - 1)   # this built gate becomes a candidate input for later gates
            emb = torch.cat([emb, new_emb[None]], 0)
            cur = new_emb
        payload_style = pick(self.payload(torch.cat([g, cur])))
        return dict(victim=v, ops=ops, payload_style=payload_style), logp, ent
