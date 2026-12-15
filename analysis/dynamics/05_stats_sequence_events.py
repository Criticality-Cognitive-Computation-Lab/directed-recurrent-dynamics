"""Paired nonparametric statistics for spontaneous learned-order event metrics."""
from __future__ import annotations

from pathlib import Path
import argparse
import os

import numpy as np
import pandas as pd
import scipy.stats as stats

METRICS = ["candidate_event_rate_hz", "ordered_event_rate_hz", "ordered_event_fraction"]

DEFAULT_EXPERIMENTS = "Raw,Plasticity_only,Trajectory_trained"


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", default=str(Path(__file__).resolve().parents[2] / "results"))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--metrics", default=None)
    p.add_argument("--exp-names", default=DEFAULT_EXPERIMENTS)
    p.add_argument("--metric", default="ordered_event_rate_hz")
    p.add_argument("--all-metrics", action="store_true", help="Analyze rates and ordered/candidate fraction")
    p.add_argument("--bootstrap", type=int, default=10000)
    return p.parse_args()


def bootstrap_median(x, n_boot, seed):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if not len(x): return np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed); boot=np.median(rng.choice(x,size=(n_boot,len(x)),replace=True),axis=1)
    return float(np.median(x)),float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))

def analyze_metric(df, metric, exp_names, args):
    pivot = df.pivot_table(index="seed", columns="exp_name", values=metric, aggfunc="first")
    paired = pivot.reindex(columns=exp_names).dropna().sort_index()
    arrays = [paired[name].to_numpy() for name in exp_names]
    omnibus = stats.friedmanchisquare(*arrays) if len(paired)>=2 else None
    comparisons = [("Trajectory_trained","Plasticity_only","greater"),("Trajectory_trained","Raw","greater"),("Plasticity_only","Raw","two-sided")]
    rows=[]
    for i,(a,b,alternative) in enumerate(comparisons):
        try: res=stats.wilcoxon(paired[a],paired[b],alternative=alternative,method="auto"); statistic,pvalue=float(res.statistic),float(res.pvalue)
        except ValueError: statistic,pvalue=0.0,1.0
        diff=(paired[a]-paired[b]).to_numpy(); med,lo,hi=bootstrap_median(diff,args.bootstrap,9000+i)
        rows.append({"metric":metric,"condition_a":a,"condition_b":b,"alternative":alternative,"statistic":statistic,"pvalue":pvalue,
                     "median_difference":med,"ci_low":lo,"ci_high":hi,"n_positive":int(np.sum(diff>0)),"n":len(diff),
                     "holm_family":f"three planned condition contrasts for {metric}"})
    for row,value in zip(rows,holm([r['pvalue'] for r in rows])): row['p_holm']=float(value)
    omrow={"metric":metric,"test":"friedman","statistic":float(omnibus.statistic) if omnibus else np.nan,
           "pvalue":float(omnibus.pvalue) if omnibus else np.nan,"n":len(paired)}
    return paired,omrow,rows

def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(args.results_root, "sequence_events")
    if args.metrics is None:
        args.metrics = os.path.join(args.output_dir, "sequence_event_metrics.csv")
    os.makedirs(args.output_dir, exist_ok=True)

    exp_names = [x.strip() for x in args.exp_names.split(",") if x.strip()]
    df = pd.read_csv(args.metrics)
    requested=METRICS if args.all_metrics else [args.metric]; all_om=[]; all_rows=[]
    for metric in requested:
        if metric not in df: raise KeyError(f"missing {metric}; rerun 04_sequence_event_analysis.py")
        paired,omrow,rows=analyze_metric(df,metric,exp_names,args); all_om.append(omrow); all_rows.extend(rows)
        paired.to_csv(os.path.join(args.output_dir,f"{metric}_complete_pairs.csv"))
    pd.DataFrame(all_om).to_csv(os.path.join(args.output_dir,"sequence_event_omnibus.csv"),index=False)
    pd.DataFrame(all_rows).to_csv(os.path.join(args.output_dir,"sequence_event_pairwise.csv"),index=False)
    print(pd.DataFrame(all_rows).to_string(index=False))


if __name__ == "__main__":
    main()
