#!/usr/bin/env python3
"""Prespecified exploratory Spearman correlates of per-seed completion."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def ci(x,y,seed,n=5000):
    ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]
    if len(x)<4:return np.nan,np.nan
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(n):
        ix=rng.integers(0,len(x),len(x)); r=spearmanr(x[ix],y[ix]).statistic
        if np.isfinite(r): vals.append(r)
    return tuple(np.percentile(vals,[2.5,97.5])) if vals else (np.nan,np.nan)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--completion',required=True); p.add_argument('--structure',required=True); p.add_argument('--rates',required=True); p.add_argument('--dynamics',required=True); p.add_argument('--output-dir',required=True); p.add_argument('--completion-metric',default='cue_off_position_tracking_tau'); a=p.parse_args()
    specs=[(a.structure,'structure'),(a.rates,'rates'),(a.dynamics,'dynamics')]; base=pd.read_csv(a.completion); key='training_seed' if 'training_seed' in base else 'seed'; merged=base.copy(); missing=[]
    for path,label in specs:
        f=Path(path)
        if not f.exists(): missing.append({'source':label,'path':str(f),'reason':'missing file'}); continue
        d=pd.read_csv(f); dk='training_seed' if 'training_seed' in d else 'seed'; merged=merged.merge(d,left_on=key,right_on=dk,how='left',suffixes=('',f'_{label}'))
    candidates=['direction_alignment','e_rate_hz','i_rate_hz','fv','candidate_event_rate_hz']
    rows=[]; y=merged[a.completion_metric].to_numpy(float)
    for i,xname in enumerate(candidates):
        if xname not in merged: missing.append({'source':xname,'path':'merged table','reason':'column unavailable'}); continue
        x=merged[xname].to_numpy(float); ok=np.isfinite(x)&np.isfinite(y); r,pv=spearmanr(x[ok],y[ok]) if ok.sum()>=3 else (np.nan,np.nan); lo,hi=ci(x,y,700+i)
        rows.append({'completion_metric':a.completion_metric,'correlate':xname,'n':int(ok.sum()),'n_missing':int((~ok).sum()),'spearman_rho':r,'ci_low':lo,'ci_high':hi,'p_uncorrected':pv,'exploratory':True})
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); merged.to_csv(out/'merged_seed_data.csv',index=False); pd.DataFrame(rows).to_csv(out/'exploratory_spearman.csv',index=False); pd.DataFrame(missing).to_csv(out/'missing_sources.csv',index=False); print(f'[DONE] {out}')
if __name__=='__main__':main()
