"""Controlled evidence transcription for the corrected seed-3 model. CPU inference only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ijmi import geometry, partitions, fit, thresholds
from temporal import cohort, transform, GROUPS
from recourse import linear, distance

HASHES = {
    '1.5B': ['6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'],
    '7B': ['dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db',
           '539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a']}


def evidence(folder):
    folder.mkdir(exist_ok=True, parents=True)
    d = cohort(folder, 'J')
    y, g = d.yes.to_numpy(), d.RIDRETH3.to_numpy()
    tr, pl, ca, te = partitions(y, g, 3)
    x = transform(d, d.iloc[tr[y[tr] == 0]])
    w, b, predict = fit(x, y, tr, pl)
    p = predict(x)
    q = thresholds(np.where(y[ca], 1-p[ca], p[ca]), g[ca], GROUPS)[3]
    geom = {k: geometry(x[tr[g[tr] == k]]) for k in GROUPS}
    result = []
    for i in te[p[te] > .5]:
        cut = q[np.searchsorted(GROUPS, g[i])]
        labels = ''.join(str(k) for k, v in enumerate([p[i], 1-p[i]]) if v <= cut)
        obs = d.iloc[i][['BMXBMI','BMXWAIST']].notna().to_numpy()
        stats = geom[g[i]]
        active = np.flatnonzero(obs)+1
        solutions = linear(x[i], active, w, b, stats, True) if len(active) else {}
        if 'relaxed' not in solutions:
            raise ValueError('No feasible example. Abstain and review cohort.')
        z = solutions['relaxed']
        r = next(v for v in (1.,1.5,2.) if distance(z,stats) <= v*v + 1e-8)
        final = predict(z[None,:])[0]
        assert final <= .5+1e-10 and np.array_equal(x[i,[0,3,4]], z[[0,3,4]])
        fields = [f'{100*p[i]:.2f}', labels or 'empty', f'{100*final:.2f}',
                  *[f'{z[j]-x[i,j]:+.3f}' if obs[j-1] else 'NA' for j in (1,2)],
                  f'{r:.1f}']
        result.append(fields)
    old = pd.read_csv('results/recourse.csv').query("model=='LR' and cycle=='J' and seed==3").iloc[0]
    assert len(result) == old.high == old.relaxed == 37
    assert sum(v[-1]=='1.0' for v in result) == old.strict == 24
    return result


def render(fields):
    before, labels, after, bmi, waist, radius = fields
    meaning = {'01':'both labels', '0':'only the negative label',
               '1':'only the positive label', 'empty':'neither label'}[labels]
    return (f'The score for self-reported diabetes was {before}%. The prediction set '
            f'included {meaning}. In a model simulation the score became {after}% '
            f'with transformed changes of {bmi} for BMI and {waist} for waist '
            f'(NA means missing and held fixed). The radius multiplier was {radius}. '
            'The model used unrounded changes. Rounded values may miss the cutoff. This simulation gives no treatment advice or causal estimate.')


def validate(text, fields):
    # A deliberately closed grammar. Extra words or a changed sign cause rejection.
    return [v.strip() for v in text.strip().split('|')] == fields


def generate(llm, fields, repair=False):
    values = ', '.join(f'{k}={v}' for k,v in zip(
        ['before','labels','after','BMI','waist','radius'], fields))
    instruction = ('Copy the six values in order, separated by |. Keep all signs and decimal '
                   'places. Output values only, without names, units or commentary.')
    if repair:
        instruction += ' Previous output failed. Follow this example format: 61.23|01|50.00|-0.123|+0.456|1.0'
    prompt = ('<|im_start|>system\n'+instruction+'<|im_end|>\n<|im_start|>user\n'+values+
              '<|im_end|>\n<|im_start|>assistant\n')
    return llm(prompt, max_tokens=56, temperature=0, repeat_penalty=1.,
               stop=['<|im_end|>'])['choices'][0]['text']


def run(args):
    fields = evidence(args.cache)
    for row in fields:
        assert validate('|'.join(row),row)
        for j in range(6):
            bad = row.copy()
            bad[j] = 'wrong'
            assert not validate('|'.join(bad),row)
        assert not validate('|'.join(row)+'|extra',row)
        assert not validate('|'.join(row[:-1]),row)
    if args.weights:
        from llama_cpp import Llama
        for j, digest in enumerate(HASHES[args.model], 1):
            path = Path(str(args.weights).replace('00001-of-',f'{j:05d}-of-'))
            with path.open('rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == digest
        llm = Llama(model_path=str(args.weights), n_ctx=512, n_threads=6,
                    n_threads_batch=6, n_gpu_layers=0, seed=3, verbose=False)
    else:
        cached = [json.loads(line) for line in args.local_log.read_text().splitlines()]
        assert len(cached) == len(fields)
    statuses = []
    for idx, row in enumerate(fields):
        if args.weights:
            attempts = [generate(llm,row)]
            if not validate(attempts[0], row):
                attempts.append(generate(llm,row,True))
            with args.local_log.open('w' if idx==0 else 'a') as f:
                print(json.dumps(attempts),file=f)
        else:
            attempts = cached[idx]
        assert len(attempts) == (1 if validate(attempts[0],row) else 2)
        accepted = validate(attempts[-1],row)
        chosen = [v.strip() for v in attempts[-1].strip().split('|')] if accepted else row
        assert render(chosen) == render(row)
        statuses.append('first' if len(attempts)==1 else 'retry' if accepted else 'fallback')
        print(idx+1, statuses[-1], flush=True)
    result = dict(model=args.model, cases=len(fields), **{
        k:statuses.count(k) for k in ('first','retry','fallback')})
    print(result)
    if args.weights:
        pd.DataFrame([result]).to_csv(f'results/qwen_{args.model}.csv',index=False)
    else:
        assert pd.read_csv(f'results/qwen_{args.model}.csv').iloc[0].to_dict() == result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=Path('nhanes_cache'))
    parser.add_argument('--model', choices=HASHES, required=True)
    parser.add_argument('--weights', type=Path, help='First GGUF shard. Omit to replay local log.')
    parser.add_argument('--local-log', type=Path, required=True, help='Private output outside repository')
    run(parser.parse_args())
