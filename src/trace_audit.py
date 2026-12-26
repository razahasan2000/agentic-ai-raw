"""Offline legacy verifier replay and paired synthetic negative controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pandas as pd


def legacy(s, e):
    return dict(risk_match=str(e['risk']) in s or f"{e['risk']:.1f}" in s,
                coverage_stated='90%' in s or '90 percent' in s.lower(),
                subgroup_stated=e['subgroup'] in s,
                no_forbidden='HbA1c' not in s and 'medication' not in s.lower()
                and 'medicine' not in s.lower(), counterfactual_match=True)


def unique_keys(items):
    if len(dict(items)) != len(items):
        raise ValueError('duplicate key')
    return dict(items)


def exact(s, expected):
    """Only accepts the complete structured record. No prose interpretation."""
    try:
        obj = json.loads(s, object_pairs_hook=unique_keys)
        return json.dumps(obj, sort_keys=True, allow_nan=False) == json.dumps(
            expected, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        return False


def controls(e):
    reference = {key: e[key] for key in ['risk','subgroup','coverage','prediction_set',
                                         'counterfactual']}
    yield 'clean', reference, reference
    for key in ['prediction_set', 'changes', 'magnitude', 'tier', 'radius',
                'extra_number', 'missing_cf', 'risk', 'coverage', 'subgroup']:
        obj = deepcopy(reference)
        cf = obj['counterfactual']
        if key == 'prediction_set':
            obj[key] = []
        elif key == 'changes':
            cf[key] = {}
        elif key == 'magnitude':
            first = next(iter(cf['changes']))
            cf['changes'][first] += 7
        elif key == 'tier':
            cf[key] = 99
        elif key == 'radius':
            cf['radius_mult'] = 99
        elif key == 'extra_number':
            obj['unsupported'] = 1234
        elif key == 'missing_cf':
            del obj['counterfactual']
        elif key == 'risk':
            obj[key] = -1
        elif key == 'coverage':
            obj[key] = '0%'
        else:
            obj[key] = 'unknown'
        assert obj != reference
        yield key, obj, reference


def audit():
    rows = []
    for model, suffix in [('1.5B',''), ('7B','_7b')]:
        file = Path(f'results/llm_traces{suffix}.jsonl')
        traces = [json.loads(line) for line in file.read_text().splitlines()]
        assert len(traces) == len({(r['variant'],r['patient']) for r in traces}) == 344
        evidence = {}
        for r in traces:
            assert not r.get('mock', False)
            if r['variant'] == 'loop1_schema':
                e, _ = json.JSONDecoder().raw_decode(r['prompt'].split('Evidence: ')[1])
                assert e['patient_id'] == r['patient']
                evidence[r['patient']] = e
        assert len(evidence) == 86
        for r in traces:
            e = evidence[r['patient']]
            checks = legacy(r.get('final_response',r.get('response')), e)
            assert checks == r['checks'] and all(checks.values()) == r['passed']
            rows.append((model, 'archive', r['variant'], int(r['passed']), None))
        for e in evidence.values():
            for key, obj, expected in controls(e):
                s = json.dumps(obj)
                ok = exact(s, expected)
                assert ok == (key == 'clean')
                rows.append((model, 'synthetic', key, int(all(legacy(s, e).values())), int(ok)))
            assert not exact('{"n":0,"n":1}', {'n':1})
            assert not exact(json.dumps(expected)+' extra', expected)
    data = pd.DataFrame(rows, columns=['model','source','test','legacy','exact'])
    result = data.groupby(['model','source','test']).agg(
        n=('legacy','size'), legacy_pass=('legacy','sum'), exact_pass=('exact','sum')).reset_index()
    result.loc[result.source == 'archive','exact_pass'] = float('nan')
    assert result.n.eq(86).all()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    path = Path('results/trace_audit.csv')
    table = audit()
    if parser.parse_args().check:
        pd.testing.assert_frame_equal(table, pd.read_csv(path), check_dtype=False)
        print('All trace checks reproduced')
    else:
        table.to_csv(path, index=False)
