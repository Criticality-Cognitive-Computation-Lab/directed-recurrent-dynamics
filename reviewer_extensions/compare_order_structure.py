#!/usr/bin/env python3
"""Pair ordered- and shuffled-training outputs from existing structure analysis."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS=['forward_change_uS','reverse_change_uS','off_path_change_uS','direction_alignment']
def boot(x,seed,n=10000):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if not len(x): return np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed); b=np.median(rng.choice(x,size=(n,len(x)),replace=True),axis=1)
    return float(np.median(x)),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
def holm(p):
    p=np.asarray(p,float); o=np.argsort(p); z=np.empty_like(p); r=0
    for rank,i in enumerate(o): r=max(r,(len(p)-rank)*p[i]); z[i]=min(1,r)
    return z
def main():
    q=argparse.ArgumentParser(description=__doc__); q.add_argument('--ordered',required=True); q.add_argument('--shuffled',required=True); q.add_argument('--output-dir',required=True); a=q.parse_args()
    frames=[]
    for label,path in [('ordered',a.ordered),('shuffled',a.shuffled)]:
        d=pd.read_csv(path); d=d[d.condition=='Trajectory_trained'].copy(); d['training_order']=label; frames.append(d)
    data=pd.concat(frames,ignore_index=True); key='seed' if 'seed' in data else 'training_seed'; rows=[]
    for i,m in enumerate(METRICS):
        wide=data.pivot(index=key,columns='training_order',values=m); pair=wide[['ordered','shuffled']].dropna(); diff=pair.ordered.to_numpy()-pair.shuffled.to_numpy()
        try: res=wilcoxon(pair.ordered,pair.shuffled,alternative='two-sided'); stat,p=float(res.statistic),float(res.pvalue)
        except ValueError: stat,p=0.,1.
        med,lo,hi=boot(diff,800+i); rows.append({'metric':m,'n':len(diff),'statistic':stat,'p_raw':p,'median_ordered_minus_shuffled':med,'ci_low':lo,'ci_high':hi,'n_positive':int((diff>0).sum()),'holm_family':'four prespecified structure metrics'})
    for row,p in zip(rows,holm([x['p_raw'] for x in rows])): row['p_holm']=float(p)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); data.to_csv(out/'order_structure_by_seed.csv',index=False); pd.DataFrame(rows).to_csv(out/'order_structure_paired_tests.csv',index=False); print(f'[DONE] {out}')
if __name__=='__main__':main()
