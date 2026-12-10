"""Yosys gate-level JSON -> ISCAS .bench (the netlist format the GhostGate models read).

    yosys -p "read_verilog design.v; hierarchy -top TOP; proc; flatten; opt; memory; opt; dffunmap; \
              techmap; opt -fast; abc -g AND,NAND,OR,NOR,XOR,XNOR; opt_clean; write_json design.json"
    python tools/yosys_json_to_bench.py design.json design.bench TOP

Flip-flop variants (enable / sync or async reset) become a plain DFF fed by the equivalent mux logic;
GhostGate then cuts every DFF into a pseudo input/output pair.
"""
import json, sys, re
d = json.load(open(sys.argv[1])); m = d['modules'][sys.argv[3] if len(sys.argv) > 3 else 'crypto_core']
name = {}
for n, info in m['netnames'].items():
    for i, b in enumerate(info['bits']):
        if isinstance(b, int) and (b not in name or info.get('hide_name', 1) == 0):
            w = len(info['bits'])
            name[b] = re.sub(r'[^\w\[\]\.]', '_', n.lstrip('\\$')) + (f'[{i}]' if w > 1 else '')
L, ins, outs, k = [], [], [], [0]
def nm(b):
    if b in ('0', '1'): return 'CONST' + b
    return name.get(b, f'n{b}')
def tmp():
    k[0] += 1; return f't{k[0]}'
def g(op, *a):
    o = tmp(); L.append(f'{o} = {op}({", ".join(a)})'); return o
for p, info in m['ports'].items():
    for b in info['bits']:
        (ins if info['direction'] == 'input' else outs).append(nm(b))
SIMPLE = {'$_AND_': 'AND', '$_OR_': 'OR', '$_NAND_': 'NAND', '$_NOR_': 'NOR', '$_XOR_': 'XOR', '$_XNOR_': 'XNOR', '$_NOT_': 'NOT'}
used_const = False
for cn, c in m['cells'].items():
    t, con = c['type'], {p: nm(v[0]) for p, v in c['connections'].items()}
    if t in SIMPLE:
        args = [con['A']] + ([con['B']] if 'B' in con else [])
        L.append(f"{con['Y']} = {SIMPLE[t]}({', '.join(args)})"); continue
    if t == '$_MUX_':
        s_ = con['S']; L.append(f"{con['Y']} = OR({g('AND', s_, con['B'])}, {g('AND', g('NOT', s_), con['A'])})"); continue
    t = t.replace('$_DFF_PN0_', '$_SDFF_PN0_').replace('$_DFF_PP0_', '$_SDFF_PP0_').replace('$_DFF_PN1_', '$_SDFF_PN1_').replace('$_DFF_PP1_', '$_SDFF_PP1_')
    t = re.sub(r'\$_DFFE_P([PN])([01])([PN])_', r'$_SDFFE_P\1\2\3_', t)  # async reset: treated as sync (DFFs are cut anyway)
    mt = re.fullmatch(r'\$_(S?)DFF(C?)(E?)_(\w+)_', t); assert mt, t
    sync, ce, en, pol = mt.groups(); pol = list(pol)
    assert pol.pop(0) == 'P'
    D = con['D']
    if sync:
        rp, rv = pol.pop(0), pol.pop(0)
        R = con['R'] if rp == 'P' else g('NOT', con['R'])
    if en:
        ep = pol.pop(0); E = con['E'] if ep == 'P' else g('NOT', con['E'])
    def mux(s, a1, a0): return g('OR', g('AND', s, a1), g('AND', g('NOT', s), a0))
    val = lambda: 'CONST' + rv
    if sync and not en: nxt = mux(R, val(), D)
    elif en and not sync: nxt = mux(E, D, con['Q'])
    elif sync and en and ce: nxt = mux(E, mux(R, val(), D), con['Q'])
    elif sync and en: nxt = mux(R, val(), mux(E, D, con['Q']))
    else: nxt = D
    L.append(f"{con['Q']} = DFF({nxt})")
x = ins[0]
hdr = [f'INPUT({i})' for i in ins] + [f'OUTPUT({o})' for o in outs]
hdr += [f'CONST0 = XOR({x}, {x})', f'CONST1 = XNOR({x}, {x})']
open(sys.argv[2], 'w').write('\n'.join(hdr + L) + '\n')
print(sys.argv[2], len(L), 'lines')
