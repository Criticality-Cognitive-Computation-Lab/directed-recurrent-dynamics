#!/usr/bin/env python3
"""Exploratory 3x3 spontaneous-source by evoked-basis cross-projection."""
from pathlib import Path
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parent/'dynamics'))
from analysis_utils import load_trial_average_spikes, paired_sample_paths, parse_seeds, sample_pair_exists

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results-root',default=str(Path(__file__).resolve().parents[2] / "results")); p.add_argument('--output-dir',required=True); p.add_argument('--seeds',default='auto'); p.add_argument('--conditions',default='Raw,Plasticity_only,Trajectory_trained'); p.add_argument('--sigma-ms',type=float,default=5); p.add_argument('--dt-ms',type=float,default=.1); p.add_argument('--components',type=int,default=10); a=p.parse_args()
    cond=[x.strip() for x in a.conditions.split(',') if x.strip()]; seeds=parse_seeds(a.seeds,a.results_root,cond); rows=[]; missing=[]
    for seed in seeds:
        data={}
        for c in cond:
            if not sample_pair_exists(a.results_root,seed,c): missing.append({'seed':seed,'condition':c,'reason':'incomplete tracks/none pair'}); continue
            q=paired_sample_paths(a.results_root,seed,c); ev,_=load_trial_average_spikes(q['tracks_summary'],q['tracks_spikes']); sp,_=load_trial_average_spikes(q['none_summary'],q['none_spikes'])
            ev=gaussian_filter1d(ev,a.sigma_ms/a.dt_ms,axis=1); sp=gaussian_filter1d(sp,a.sigma_ms/a.dt_ms,axis=1); data[c]=(ev-ev.mean(1,keepdims=True),sp-sp.mean(1,keepdims=True))
        for basis_c in cond:
            if basis_c not in data: continue
            u,_,_=np.linalg.svd(data[basis_c][0],full_matrices=False); basis=u[:,:min(a.components,u.shape[1])]
            for source_c in cond:
                if source_c not in data: continue
                sp=data[source_c][1]; _,s,_=np.linalg.svd(sp,full_matrices=False); k=min(a.components,len(s)); denom=np.sum(s[:k]**2)
                rows.append({'seed':seed,'spontaneous_condition':source_c,'evoked_basis_condition':basis_c,'fv_cross':float(np.sum((basis.T@sp)**2)/denom) if denom>0 else np.nan,'exploratory':True})
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out/'fv_cross_projection_by_seed.csv',index=False); pd.DataFrame(missing).to_csv(out/'missing_inputs.csv',index=False)
    if not rows: raise RuntimeError(f'No complete inputs; see {out/"missing_inputs.csv"}')
    print(f'[DONE] {out}')
if __name__=='__main__': main()
