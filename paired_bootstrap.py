"""Recompute paired accuracy contrasts from the frozen review-item dataset.

The dataset is not bundled. This script does not call any model or change ratings.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ['GPT-5.2','GPT-5.3','GPT-5.4','GPT-5.5','DeepSeek-3.2','DeepSeek-4.0','Claude-4.6','Human-AI']
DEVELOPMENT = {(1,7),(1,9),(2,15),(2,29),(3,3),(3,10),(4,7),(4,38),(5,26),(5,27)}
LONG_INPUT = {(2,21),(2,23),(3,14),(5,13),(6,8)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path, help='Frozen XLSX containing Included_records, or equivalent CSV')
    p.add_argument('--out', type=Path, default=Path('analysis_output'))
    p.add_argument('--seed', type=int, default=20261126)
    p.add_argument('--resamples', type=int, default=50000)
    args = p.parse_args()
    if args.resamples < 1:
        p.error('resamples must be positive')
    df = (pd.read_csv(args.dataset, keep_default_na=False) if args.dataset.suffix.lower()=='.csv'
          else pd.read_excel(args.dataset, sheet_name='Included_records', keep_default_na=False))
    cols = ['Product','Review ID','Item','Reference G',*MODELS]
    if not set(cols).issubset(df.columns):
        raise ValueError(f'Missing columns: {set(cols)-set(df.columns)}')
    df = df[cols].copy()
    df['Product'] = df['Product'].astype(int)
    df['Review ID'] = df['Review ID'].astype(int)
    df['Item'] = df['Item'].str.strip().str.upper()
    labels = {'Y':0,'YES':0,'N':1,'NO':1,'NA':2,'N/A':2,'NOT APPLICABLE':2}
    for c in cols[3:]:
        df[c] = df[c].map(lambda x: labels.get(str(x).strip().upper(), -1))
        if (df[c] < 0).any():
            raise ValueError(f'Missing/invalid rating in {c}; never convert missing data to N or NA')
    keys, blocks = [], []
    for key, group in df.groupby(['Product','Review ID'], sort=True):
        if key in DEVELOPMENT:
            raise ValueError(f'Development review {key} is present in the primary dataset')
        expected = [f'A{i}' for i in range(1,12)]
        if Counter(group['Item']) != Counter(expected):
            raise ValueError(f'Duplicate/missing items for {key}')
        keys.append(key)
        blocks.append(group.set_index('Item').loc[expected, cols[3:]].to_numpy(dtype=int))
    if len(keys) != 176 or len(df) != 1936:
        raise ValueError('Expected 176 reviews and 1,936 judgments for the revised primary analysis')
    a = np.stack(blocks); ref=a[:,:,0]; pred=a[:,:,1:]; ok=pred==ref[:,:,None]
    prod=np.array([k[0] for k in keys]); assert np.bincount(prod)[1:].tolist()==[16,28,25,48,48,11]
    print('Reference counts:', np.bincount(ref.ravel(), minlength=3).tolist())
    print('All-NA reference reviews (verify provenance separately):', [k for k,b in zip(keys,ref) if (b==2).all()])
    def weights(strata):
        rng=np.random.default_rng(args.seed)
        W=np.zeros((args.resamples,len(strata)),dtype=np.float32)
        for j in sorted(set(strata)):
            ix=np.flatnonzero(strata==j); n=len(ix)
            W[:,ix]=rng.multinomial(n,np.full(n,1/n),size=args.resamples)
        return W
    W=weights(prod)
    def bounds(point, draws):
        finite=np.isfinite(draws)
        return [float(point), *([float(x) for x in np.percentile(draws[finite],[2.5,97.5])] if finite.any() else [None,None])]
    def div(n,d):
        n,d=np.broadcast_arrays(n,d)
        return np.divide(n,d,out=np.full(n.shape,np.nan),where=d!=0)
    def ratio(n,d):
        return bounds(div(n.sum(),d.sum()),div(W@n.astype(np.float32),W@d.astype(np.float32)))
    args.out.mkdir(parents=True,exist_ok=True)
    def write(name, headers, rows):
        with (args.out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(headers); w.writerows(rows)
    pairs=[]; details=[]
    for i,j in [(0,1),(1,2),(2,3),(4,5)]+[(i,7) for i in range(7)]:
        ao,bo=ok[:,:,i],ok[:,:,j]
        pos=(~ao&bo).sum(1); neg=(ao&~bo).sum(1); delta=pos-neg
        flip=(pred[:,:,i]!=pred[:,:,j]).sum(1); base=ao.sum(1); both=(ao&bo).sum(1)
        rd=bo.all(1).astype(int)-ao.all(1).astype(int)
        # Integer counts are exact in float32; convert ratios to float64 before percentiles.
        draw=lambda x: (W@x.astype(np.float32)).astype(float)
        label=f'{MODELS[i]} -> {MODELS[j]}'
        pairs.append([label,int(pos.sum()),int(neg.sum()),*bounds(100*delta.sum()/1936,100*draw(delta)/1936),*bounds(100*rd.sum()/176,100*draw(rd)/176)])
        details.append([label,'Flip rate',*bounds(flip.sum()/1936,draw(flip)/1936)])
        details.append([label,'Net positive flips',*bounds(delta.sum(),draw(delta))])
        details.append([label,'BTC',*ratio(both,base)])
        details.append([label,'Matched-pair OR',*ratio(pos,neg)])
    write('paired_accuracy.csv',['Comparison','Positive flips','Negative flips','Accuracy difference (pp)','Accuracy lower 95%','Accuracy upper 95%','Complete review difference (pp)','Complete review lower 95%','Complete review upper 95%'],pairs)
    write('paired_transition_metrics.csv',['Comparison','Metric','Estimate','Lower 95%','Upper 95%'],details)
    app=ref!=2
    if not LONG_INPUT.issubset(keys): raise ValueError('Long-input exclusion IDs not found')
    keep=np.array([k not in LONG_INPUT for k in keys]); WL=weights(prod[keep]); n=keep.sum()*11
    sens=[]
    for i,m in enumerate(MODELS):
        c=ok[:,:,i].sum(1); app_correct=(ok[:,:,i]&app).sum(1)
        sens.append([m,'Primary',1936,*bounds(c.sum()/1936,(W@c.astype(np.float32)).astype(float)/1936)])
        sens.append([m,'Reference applicable',int(app.sum()),*ratio(app_correct,app.sum(1))])
        sens.append([m,'Exclude five flagged reviews',int(n),*bounds(c[keep].sum()/n,(WL@c[keep].astype(np.float32)).astype(float)/n)])
    write('sensitivity_accuracy.csv',['Model','Analysis','Items','Accuracy','Lower 95%','Upper 95%'],sens)
    print('Finished:', args.out)

if __name__=='__main__':
    main()
