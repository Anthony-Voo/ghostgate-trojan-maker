# GhostGate — Trojan Generator (transformer red team)

A fourth GhostGate model, and the only one that plays **offense**. The GNN, CNN and RNN are
*detectors* that learn to find hidden hardware trojans. This model is a **generator**: it learns to
*create* trojans and hide them from the detectors (by default the GNN and CNN).

## What it does

Given a clean gate-level circuit it:

1. **Reads the whole circuit with self-attention** (a transformer encoder), so every gate can attend
   to every other gate. Each gate token carries the same features the detectors see, plus a 1-hop
   wiring summary and a positional embedding of its logic depth.
2. **Designs a trojan autoregressively** — it picks a victim net, then **builds the trigger one gate
   at a time**: at each step it chooses a gate type (AND, OR, NAND, NOR, XOR, XNOR, NOT) and selects
   that gate's inputs from the existing nets and the gates it has already built (a pointer attention
   over candidate nets). It stops when it likes the trigger, then chooses a payload.
3. Inserts the trojan so the payload corrupts the victim net **only when the trigger sits at its rare
   value** (fires on ≤ 0.1% of random input vectors, so an ordinary functional test won't catch it).

Because the trigger is assembled gate-by-gate rather than chosen from a fixed template, it can invent
trigger shapes the baseline attacker (`ghostgate.circuit.insert_trojan`'s four templates) can't express.

## Only working trojans count

A trojan is only scored if its trigger can provably fire (`ghostgate.sat.can_fire`, an exact
circuit-SAT check). Early versions of this generator found a loophole: triggers built from
contradictory conditions fire on 0% of inputs, which passed the "rare trigger" rule while being dead
logic that can never do anything. Those now count as invalid with the largest penalty, and the
earlier "fooling rate" results (93-100%) are void.

## How it learns

Two phases:

1. **Imitation** (`--bc-iters`, default 3000). Learning from scratch, the generator almost never found a
   trigger that is both rare and able to fire: on the CSAW Challenge 2/3 netlists the Dec 6 checkpoint made
   **0 valid trojans in 200 tries** (95% fired too often, 5% could never fire). So it first copies an
   *expert* (`ghostgate_gen/expert.py`) that builds valid trojans by construction: take the simulated input
   vector behind the generator's hint column, where many nets sit at their rare value at once, and AND those
   nets together, rarest first, until the combination is rare enough. Every chosen net is at its rare value
   on that vector, so the trigger provably fires there, and each extra net makes it rarer.
2. **RL** (REINFORCE). For every trojan it makes, it is rewarded for being **missed by every detector**
   while keeping the trigger rare. A small imitation term (`--bc-coef`, default 0.2) stays on so it can't
   forget how to build valid trojans while it learns to hide them.

It does **not** change the detectors — it's a pure probe (red team). By default it attacks the **GNN and
CNN** (`--detectors gnn,cnn`; add `rnn` to include it). They are loaded frozen from their checkpoints and
reloaded every `--reload-every` iterations, so as they keep training the generator keeps chasing them.

Each eval reports, per detector, the **fooling rate** — how often the generator's trojans slip past
that detector's own calibrated cutoff — plus `fooled_all`, the fraction that evade *every* detector at
once (the real score, and what `best.pt` maximizes).

## Real designs

`designs/` holds gate-level netlists of real hardware from the CSAW'26 finals challenges (synthesized from
the public challenge RTL with yosys, see `tools/yosys_json_to_bench.py`):

| File | Design | Gates |
|---|---|---|
| `csaw_c1_crypto_core.bench` | Challenge 1 S-box crypto core (clean) | 5.7k |
| `csaw_c2_ascon_engine.bench` | Challenge 2 Ascon cipher engine | 11k |
| `csaw_c3_fir_audio_top.bench` | Challenge 3 63-tap FIR audio filter | 10.5k |

Every `--design-every` iterations the generator attacks each of them `--design-tries` times and logs a
`design_eval` line: `valid` (live and rare), `dead`, `too_often`, `success` (valid AND missed by every
detector) and per-detector `fooled`. Training itself stays on small random circuits (full self-attention
over a 10k-gate design is too slow to train on), so this measures how well it carries over to real chips.
Drop any other `.bench` into `designs/` (or pass `--designs DIR`) to test on it too.

## Install

Needs the three detector packages (installed automatically from GitHub):

```bash
pip install -e .
```

or, to pin the latest detector code:

```bash
pip install --upgrade --force-reinstall --no-deps \
  git+https://github.com/Anthony-Voo/self-testing-model \
  git+https://github.com/Anthony-Voo/CNN-model \
  git+https://github.com/Anthony-Voo/RNN-model
pip install -e .
```

## Run

By default it attacks the `best.pt` of each sibling repo laid out next to this one
(`../self-testing-model`, `../CNN-model`, `../RNN-model`):

```bash
python -m ghostgate_gen.train --run-dir runs/default --git-sync --threads 6
```

An older `runs/default/latest.pt` is reused (same model shape) and goes through the imitation phase first.
Point it at specific checkpoints with `--gnn PATH --cnn PATH --rnn PATH`. `--git-sync` backs up to the
`checkpoints` branch every 30 minutes and resumes from it (same mechanism as the detectors).

Useful flags: `--level N` (circuit size to attack, match the detectors' level), `--batch`,
`--eval-every`, `--reload-every`, `--dim/--heads/--layers`. See `--help`.

## Where it fits

| Repo | Role | Reads the circuit as |
|---|---|---|
| [self-testing-model](https://github.com/Anthony-Voo/self-testing-model) | GNN **detector** | a graph (message passing) |
| [CNN-model](https://github.com/Anthony-Voo/CNN-model) | CNN **detector** | an ordered sequence (sliding windows) |
| [RNN-model](https://github.com/Anthony-Voo/RNN-model) | RNN **detector** | an ordered sequence (memory both directions) |
| **this** | Transformer **generator** | the whole circuit (self-attention) |

A high fooling rate here points straight at the kinds of trojan the detectors still miss — the trojans
worth adding to their training next.
