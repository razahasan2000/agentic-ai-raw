#!/usr/bin/env python3
"""
Verify paper numbers against canonical results/metrics_verified.json + raw traces.
Read-only: prints a report, never writes to results/.
"""
import json
from collections import defaultdict

REPO = r'C:\Users\Raza-SEAGUARD\Downloads\Agentic AI\reproducibility_package'
m = json.load(open(REPO + r'\results\metrics_verified.json', encoding='utf-8'))


def show(d, prefix=''):
    for k, v in d.items():
        if isinstance(v, dict):
            print(prefix + str(k) + ':')
            show(v, prefix + '  ')
        elif isinstance(v, list):
            print(prefix + str(k), '=', v[:6], '...' if len(v) > 6 else '')
        else:
            print(prefix + str(k), '=', v)


print('=== coverage ===')
show(m.get('coverage', {}))

print('\n=== attribution ===')
show(m.get('attribution', {}))

print('\n=== models ===')
show(m.get('models', {}))

print('\n=== counterfactual ===')
cf = m['counterfactual']
n_mean = cf['n_high_risk_mean']
tiers = cf['tier_distribution_mean']
tsum = sum(tiers.values())
print('n_high_risk_mean =', n_mean)
print('tier_distribution_mean =', tiers, 'sum =', round(tsum, 2))
for k, v in tiers.items():
    print('  %s: pct_of_tiersum=%.2f pct_of_n=%.2f' % (k, 100.0 * v / tsum, 100.0 * v / n_mean))
print('tier_radius_counts_mean =', cf['tier_radius_counts_mean'],
      'sum =', round(sum(cf['tier_radius_counts_mean'].values()), 2))
print('tier_radius_pct =', {k: round(v, 3) for k, v in cf['tier_radius_pct'].items()})

# per-seed derivations
pn, ps, pr = defaultdict(list), defaultdict(list), defaultdict(list)
strict1, dnorms = [], []
for sd in m['seed_details']:
    td = sd.get('tier_distribution', {})
    n = sd.get('n_high_risk', 0)
    s = sum(td.values())
    for k, v in td.items():
        if n:
            pn[k].append(100.0 * v / n)
        if s:
            ps[k].append(100.0 * v / s)
    for k, v in sd.get('tier_radius_counts', {}).items():
        if n:
            pr[k].append(100.0 * v / n)
    cfs = sd.get('cf_results', [])
    for c in cfs:
        dn = c.get('delta_norm')
        if isinstance(dn, (int, float)):
            dnorms.append(dn)
    if cfs:
        strict1.append(100.0 * sum(1 for c in cfs if isinstance(c.get('delta_norm'), (int, float)) and c['delta_norm'] <= 1.0) / len(cfs))

print('per-seed mean tier pct of n_high_risk:', {k: round(sum(v) / len(v), 2) for k, v in pn.items()})
print('per-seed mean tier pct of tier sum:  ', {k: round(sum(v) / len(v), 2) for k, v in ps.items()})
print('per-seed mean radius pct of n_high_risk:', {k: round(sum(v) / len(v), 2) for k, v in pr.items()})
if strict1:
    print('strict 1.0x containment: per-seed mean = %.2f over %d seeds' % (sum(strict1) / len(strict1), len(strict1)))
if dnorms:
    print('strict 1.0x pooled = %.2f (n=%d)' % (100.0 * sum(1 for d in dnorms if d <= 1.0) / len(dnorms), len(dnorms)))
    print('pooled mean delta_norm = %.4f' % (sum(dnorms) / len(dnorms)))

print('\n=== 1.5B llm_evaluation (metrics) ===')
llm = m['llm_evaluation']['Qwen/Qwen2.5-1.5B-Instruct']
for var, v in llm.items():
    lat = v.get('latencies', [])
    passes = v.get('passes', [])
    print('%s: n=%d pass=%.1f%% per_call_lat=%.2f' % (
        var, len(passes), 100.0 * sum(1 for p in passes if p) / max(len(passes), 1),
        sum(lat) / len(lat) if lat else -1))

print('\n=== 1.5B raw traces ===')
by_var = defaultdict(list)
with open(REPO + r'\results\llm_traces.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        by_var[r.get('variant')].append(r)
for var, rs in by_var.items():
    pp = [sum(r.get('latencies', []) or []) for r in rs]
    calls = [l for r in rs for l in (r.get('latencies') or [])]
    finals = []
    for r in rs:
        p = r.get('passes')
        finals.append(p[-1] if isinstance(p, list) and p else bool(p))
    print('%s: n=%d final_pass=%.1f%% per_patient_lat=%.2f per_call_lat=%.2f' % (
        var, len(rs), 100.0 * sum(finals) / len(rs),
        sum(pp) / len(pp) if pp else -1, sum(calls) / len(calls) if calls else -1))
    # records with missing latency data
    nolat = sum(1 for r in rs if not (r.get('latencies') or []))
    if nolat:
        print('   %d records with empty latencies list' % nolat)
    # attempt progression for this variant
    for a in (1, 2, 3):
        cum = sum(1 for r in rs for p in [r.get('passes')] if isinstance(p, list) and len(p) >= a and any(p[:a]))
        print('   cum pass after attempt %d: %.1f%%' % (a, 100.0 * cum / len(rs)))
if by_var:
    k0 = sorted(by_var)[0]
    print('trace keys:', sorted(by_var[k0][0].keys()))

print('\n=== 7B llm_evaluation_7b (metrics) ===')
l7 = m['llm_evaluation_7b']
print('attempt_progression:', l7.get('attempt_progression'))
print('fallback_pct:', l7.get('fallback_pct'))
for var, v in l7.get('variants', {}).items():
    print('%s: n=%s passed=%s final=%.1f%% lat_mean=%.2f lat_median=%.2f lat_p95=%.2f' % (
        var, v.get('n'), v.get('passed'), v.get('final_pass_pct', 0.0),
        v.get('latency_mean_s', -1), v.get('latency_median_s', -1), v.get('latency_p95_s', -1)))

print('\n=== 7B raw traces ===')
by_var7 = defaultdict(list)
with open(REPO + r'\results\llm_traces_7b.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        by_var7[r.get('variant')].append(r)
for var, rs in by_var7.items():
    lats = [r.get('latency_s') for r in rs if isinstance(r.get('latency_s'), (int, float))]
    npass = sum(1 for r in rs if r.get('passed'))
    sl = sorted(lats)
    print('%s: n=%d pass=%.1f%% latency_s mean=%.2f median=%.2f p90=%.2f p95=%.2f' % (
        var, len(rs), 100.0 * npass / len(rs), sum(lats) / len(lats),
        sl[len(sl) // 2], sl[int(0.90 * len(sl)) - 1], sl[int(0.95 * len(sl)) - 1]))
if by_var7:
    k0 = sorted(by_var7)[0]
    rec = by_var7[k0][0]
    print('trace keys:', sorted(rec.keys()))
    print('sample latency_s =', rec.get('latency_s'), '| attempts =', rec.get('attempts'),
          '| oom_retries =', rec.get('oom_retries'), '| max_new_tokens =', rec.get('max_new_tokens'))

print('\n=== cf_results sample (seed 0, all keys) ===')
sd0 = m['seed_details'][0]
cf0 = sd0.get('cf_results', [])
print('n cf_results in seed 0 =', len(cf0))
if cf0:
    print('keys:', sorted(cf0[0].keys()))
    for c in cf0[:5]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if not isinstance(v, (dict, list))})
    # radius/tier fields if present
    for c in cf0[:5]:
        for k in ('tier', 'radius', 'radius_mult', 'tier_radius', 'within_1x', 'strict', 'ellipsoid'):
            if k in c:
                print('   field %s = %s' % (k, c[k]))

print('\n=== drift (Table S6 sync source) ===')
show(m.get('drift', {}))
print('\n=== baseline_conformal ===')
show(m.get('baseline_conformal', {}))
print('\n=== auditor ===')
show(m.get('auditor', {}))
