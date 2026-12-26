"""Post hoc diagnostic of strict failures. Never used to accept a Qwen output."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

import pandas as pd
from narrative import evidence, validate


def numeric(text):
    text = text.replace('−', '-')
    if not re.fullmatch(r'[+-]?[0-9]+(?:[.][0-9]+)?', text):
        return None
    return Decimal(text)


def classify(text, row):
    if validate(text,row):
        return 'exact'
    fields = [v.strip() for v in text.split('|')]
    if len(fields) != 6:
        return 'malformed'
    for i,(given,expected) in enumerate(zip(fields,row)):
        if given == expected:
            continue
        if i == 1 or expected == 'NA':
            return 'changed_or_missing'
        if numeric(given) is None:
            return 'malformed'
        if numeric(given) != numeric(expected):
            return 'changed_or_missing'
    return 'format_only'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('nhanes_cache'))
    parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('--model',choices=['1.5B','7B'],required=True)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    rows = evidence(args.cache)
    attempts = [json.loads(line) for line in args.log.read_text().splitlines()]
    assert len(rows) == len(attempts)
    sample = ['55.20','01','50.00','+0.030','-0.123','1.0']
    for item,kind in [('0.030','format_only'), ('−0.030','changed_or_missing'),
                      ('0.03%','malformed'), ('+0.030','exact')]:
        assert classify('|'.join(sample).replace('+0.030',item),sample) == kind
    out = []
    for phase,j in [('first',0),('last',-1)]:
        status = [classify(a[j],r) for a,r in zip(attempts,rows)]
        out.append(dict(model=args.model,stage=phase,**{
            k:status.count(k) for k in ['exact','format_only','changed_or_missing','malformed']}))
    df = pd.DataFrame(out)
    summary = pd.read_csv(f'results/qwen_{args.model}.csv').iloc[0]
    assert df.exact.tolist()==[summary['first'],summary['first']+summary.retry]
    print(df.to_string(index=False))
    path = Path(f'results/format_{args.model}.csv')
    if args.check:
        pd.testing.assert_frame_equal(df,pd.read_csv(path))
    else:
        df.to_csv(path,index=False)
