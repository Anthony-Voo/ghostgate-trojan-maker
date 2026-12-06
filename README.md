# GhostGate — Trojan Generator (transformer red team)

A fourth GhostGate model, and the only one that plays **offense**. The GNN, CNN and RNN are
*detectors* that learn to find hidden hardware trojans. This model is a **generator**: it learns to
*create* trojans and hide them from all three detectors at once.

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

Plain REINFORCE. For every trojan it makes, it is rewarded for being **missed by all three detectors**
while keeping the trigger rare. It does **not** change the detectors — it's a pure probe (red team).
The three detectors are loaded frozen from their checkpoints and **reloaded every eval**, so as they
keep training the generator keeps chasing the current versions.

Each eval reports, per detector, the **fooling rate** — how often the generator's trojans slip past
that detector's own calibrated cutoff — plus `fooled_all`, the fraction that evade *every* detector at
once (the real score, and what `best.pt` maximizes).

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
