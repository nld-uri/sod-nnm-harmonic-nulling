"""Ratios quoted in SOD-NNM that combine two stored script outputs (no new computation).
   Reads out_t28.txt (t28_baselines.py) and out_t17b.txt (t17b_phase_comp.py)."""
import re, numpy as np
T = {}; lvl = None
for line in open('out_t28.txt'):
    m = re.match(r'noise (\S+):', line)
    if m: lvl = float(m.group(1)); T[lvl] = {}; continue
    f = line.split()
    if lvl is not None and len(f) == 5: T[lvl][f[0]] = np.array([float(x) for x in f[1:]])
bands = ['[1e-4,1e-2]', '[1e-2,0.5]', '[0.5,10]', '[10,80]']; base = ['ZC', 'PK', 'HT', 'SSMfit']
print("Backbone comparison (t28): ratio of method median error to closed-frozen-lagged SOD (SODfl), per band")
for lvl, d in T.items():
    print(f" noise {lvl:g}")
    for k in ['SODsc'] + base: print(f"   {k:7s}" + "".join(f"  {r:7.3f}" for r in d[k] / d['SODfl']))
    best = np.nanmin(np.vstack([d[k] for k in base]), axis=0) / d['SODfl']
    print("   best non-SOD baseline / SODfl:" + "".join(f"  {r:.3f}" for r in best), f"  -> above H=0.5: {best[2]:.3f}, {best[3]:.3f}")
print(f"filter bandwidth ratio, SOD/SSM-fit vs single-channel methods: 8/2 = {8/2:g}")
# turning-point floor and the nulling factor raw/leakage (t17b, windows nearest rho = 0.27)
blk = open('out_t17b.txt').read().split('== beta ')[1:]
for b in blk:
    beta = float(b.split()[0]); tp = b.split('zero crossings')[0]
    rows = re.findall(r'rho=([\d.]+)\s+raw=(\S+)\s+leak none=(\S+)', tp)
    r, raw, lk = map(float, rows[0])
    print(f"beta={beta:g}: rho={r:.3f} raw={raw:.2g} turning-point leakage={lk:.4e} -> raw/leakage = {raw/lk:.2f};"
          f" floor/beta over all turning-point windows = {min(float(x[2]) for x in rows)/beta:.4f} .. {max(float(x[2]) for x in rows)/beta:.4f}")
