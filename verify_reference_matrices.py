"""Verify nested columns and recompute grid-level statistics; optional Figure 8 export."""
import argparse, csv
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('--source',choices=['archived_reference','results'],default='archived_reference')
parser.add_argument('--figure',action='store_true')
args=parser.parse_args()
source=Path(args.source)
a=np.loadtxt(source/'grid_ref_matrix_63.csv',delimiter=',',skiprows=1,dtype=np.int64)
b=np.loadtxt(source/'grid_ref_matrix_127.csv',delimiter=',',skiprows=1,dtype=np.int64)
assert a.shape==(500,63) and b.shape==(500,127)
assert np.array_equal(a,b[:,1::2]), 'Nested reference columns differ'
assert np.all(b.max(1)>=a.max(1))
rows=[]
for n,x,obs in [(63,a,3527),(127,b,5240)]:
    T=x.max(1); lo,hi=np.percentile(T,[2.5,97.5]); K=int(np.sum(T>=obs)); q=K/500
    rows.append([n,obs,float(T.mean()),float(lo),float(hi),K,(1+K)/501,float(np.sqrt(q*(1-q)/500))])
    print(n,rows[-1])
with (source/'verified_reference_summary.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['grid','observed_max','mean','p025','p975','exceedance_count','upper_tail_rank','mc_se']);w.writerows(rows)
if args.figure:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.6),sharey=True,layout='constrained')
    for ax,x,o,n in zip(axes,[a,b],[3527,5240],[63,127]):
        t=x.max(1);lo,hi=np.percentile(t,[2.5,97.5]);mean=t.mean();rank=(1+sum(t>=o))/501
        ax.axvspan(lo,hi,color='#dce8f0',alpha=.65,label='Central 95% interval')
        ax.hist(t,bins=22,color='#6c94ae',edgecolor='white',linewidth=.6)
        ax.axvline(mean,color='#1f2937',ls='--',lw=1.5,label='Reference mean')
        ax.axvline(o,color='#9d2449',lw=2,label='Observed maximum')
        ax.set_title(f'({"a" if n==63 else "b"}) {n}-point grid',fontsize=12,fontweight='bold')
        ax.set_xlabel('Maximum state-cycle length')
        ax.text(.97,.96,f'Upper-tail rank = {rank:.4f}',transform=ax.transAxes,ha='right',va='top',fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Replicate count')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    fig.savefig('Figure8.png',dpi=450);fig.savefig('Figure8.pdf')
    plt.close(fig)
