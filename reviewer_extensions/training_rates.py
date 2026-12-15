#!/usr/bin/env python3
"""Export per-seed E/I rates and exposure for reviewer training conditions."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

DTYPE=np.dtype([("step","<u4"),("neuron_id","<u4")])

def load(path):
    import torch
    try: return torch.load(path,map_location="cpu",weights_only=False)
    except TypeError: return torch.load(path,map_location="cpu")

def parse(raw):
    out=[]
    for x in raw.split(','):
        if '-' in x:
            a,b=map(int,x.split('-',1)); out.extend(range(a,b+(1 if b>=a else -1),1 if b>=a else -1))
        elif x.strip(): out.append(int(x))
    return list(dict.fromkeys(out))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    m=json.loads(Path(a.manifest).read_text()); rows=[]
    for g in m['groups']:
        for seed in parse(m['seeds']):
            for condition in ('Trajectory_trained','Plasticity_only'):
                d=Path(g['root'])/f'Seed{seed}'/condition; s=d/'summary.pt'; z=d/'Spikes.bin'
                row={'training_speed':g['label'],'seed':seed,'condition':condition,'status':'missing','summary':str(s),'spikes':str(z)}
                if s.exists() and z.exists():
                    cfg=dict(load(s)['config']); grid=int(cfg.get('grid_size',250)); stable=int(cfg.get('stable_since',1500)); steps=int(cfg['steps']); dt=float(cfg.get('dt',.1))/1000
                    rec=np.fromfile(z,dtype=DTYPE); keep=(rec['step']>=stable)&(rec['step']<steps)&(rec['neuron_id']<grid*grid); nid=rec['neuron_id'][keep].astype(np.int64); r=nid//grid; c=nid%grid; inh=((r&1)==1)&((c&1)==1)
                    ni=(grid//2)**2; ne=grid*grid-ni; duration=(steps-stable)*dt
                    row.update(status='complete',e_rate_hz=float((~inh).sum()/(ne*duration)),i_rate_hz=float(inh.sum()/(ni*duration)),
                        recording_duration_s=duration,input_cycle=int(cfg['input_cycle']),rounds=int(cfg.get('rounds',m['rounds'])),
                        cumulative_stimulus_steps=int(cfg['input_cycle'])*int(cfg.get('rounds',m['rounds'])))
                rows.append(row)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False); print(f'[DONE] {out}')
if __name__=='__main__': main()
