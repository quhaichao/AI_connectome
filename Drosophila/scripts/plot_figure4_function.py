"""Final Fig4 k-n only: seed5 FC/margins and 20-seed masking/concentration."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon,mannwhitneyu
ROOT=Path(__file__).resolve().parents[1]
COLORS=['#c84445','#347ead'];GROUPS=['early','late']

def stars(p):return next((s for c,s in [(1e-4,'****'),(.001,'***'),(.01,'**'),(.05,'*')] if p<c),'ns')
def bracket(ax,label):
    lo,hi=ax.get_ylim();span=hi-lo;y=hi+.025*span;h=.035*span
    ax.plot([0,0,1,1],[y,y+h,y+h,y],color='.2',lw=.8,clip_on=False)
    ax.text(.5,y+h+.01*span,label,ha='center',va='bottom',fontsize=9)
    ax.set_ylim(lo,hi+.18*span)
def interval(values):
    ids=np.random.default_rng(261101).integers(0,20,(20000,20))
    lo,hi=np.quantile(values[ids].mean(axis=1),[.025,.975],axis=0)
    return values.mean(0),lo,hi

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,help='Use recomputed early_late folder rather than archived panel tables')
    a=p.parse_args();source=ROOT/'results/figure4_function';out=ROOT/'reproduced/figure4_function';out.mkdir(parents=True,exist_ok=True)
    if a.analysis:
        effects=pd.read_csv(a.analysis/'functional_effects.csv').query('step == 1000').sort_values('seed')
        bins=pd.read_csv(a.analysis/'concentration_effects.csv').query('step == 1000')
        pairs=pd.read_csv(a.analysis/'baseline/seed5/selected_pairs.csv')
        fc=pd.read_csv(a.analysis/'seed5_smoothed_pair_FC.csv',index_col=0)
        exclusive=pd.read_csv(a.analysis/'baseline/seed5/trial_roles.csv').query('step == 1000 and category in ["early_only","late_only"]')
    else:
        effects=pd.read_csv(source/'functional_effects.csv').sort_values('seed')
        bins=pd.read_csv(source/'concentration_effects.csv')
        pairs=pd.read_csv(source/'seed5_selected_pairs.csv');fc=pd.read_csv(source/'seed5_smoothed_pair_FC.csv',index_col=0)
        exclusive=pd.read_csv(source/'seed5_exclusive_trial_margins.csv')
    np.testing.assert_array_equal(effects.seed,np.arange(5,25));np.testing.assert_array_equal(fc.index,pairs.pair_index)
    tests=[]
    for name,suffix in [('accuracy','_gain_pp'),('median_margin','_only_margin_median')]:
        x,y=[effects[g+suffix].to_numpy() for g in GROUPS]
        result=wilcoxon(x,y,zero_method='wilcox',correction=True,method='approx',alternative='two-sided')
        tests.append(dict(comparison=name,statistic=result.statistic,p=result.pvalue))
    for b in range(4):
        v=bins[bins.bin.eq(b)].pivot(index='seed',columns='group',values='gain_pp').loc[range(5,25),GROUPS].to_numpy()
        result=wilcoxon(v[:,0],v[:,1],zero_method='wilcox',correction=True,method='approx',alternative='two-sided')
        tests.append(dict(comparison=f'concentration_{b}',statistic=result.statistic,p=result.pvalue))
    order=np.argsort([t['p'] for t in tests]);running=0
    for rank,i in enumerate(order):running=max(running,min(1,(6-rank)*tests[i]['p']));tests[i]['adjusted_p']=running
    values=[exclusive.loc[exclusive.category.eq(g+'_only'),'intact_margin'].to_numpy() for g in GROUPS]
    result=mannwhitneyu(*values,alternative='two-sided',method='asymptotic',use_continuity=True)
    tests.append(dict(comparison='seed5_margin',statistic=result.statistic,p=result.pvalue,adjusted_p=result.pvalue))
    table=pd.DataFrame(tests).set_index('comparison');table['label']=table.adjusted_p.map(stars)
    old=pd.read_csv(source/'significance_tests.csv').set_index('comparison')
    np.testing.assert_allclose(table.loc[old.index,['p','adjusted_p']],old[['p','adjusted_p']],atol=1e-14)
    table.to_csv(out/'significance_tests.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,4,figsize=(14,3.5),gridspec_kw={'width_ratios':[1.65,1,1.35,1]})
    for g,c in zip(GROUPS,COLORS):
        v=fc.loc[pairs.loc[pairs.timing_group.eq(g),'pair_index']].to_numpy().T
        steps=fc.columns.to_numpy(int);axes[0].plot(steps,v,c=c,lw=.55,alpha=.17);axes[0].plot(steps,v.mean(1),c=c,lw=1.9,label='Mean FC of '+g+'-change pairs')
    axes[0].set(xlabel='Training step',ylabel='FC',xlim=(0,1000),xticks=[0,250,500,750,1000],title='FC trajectories (Drosophila model)');axes[0].legend(frameon=False,fontsize=6)
    v=-effects[[g+'_gain_pp' for g in GROUPS]].to_numpy()
    axes[1].bar([0,1],v.mean(0),yerr=v.std(0,ddof=1),color=COLORS,width=.62,alpha=.8,edgecolor='.3',capsize=3)
    offsets=np.random.default_rng(20260820).uniform(-.075,.075,20)
    for offset,own in zip(offsets,v):axes[1].plot(np.arange(2)+offset,own,color='.6',alpha=.45,lw=.6);axes[1].scatter(np.arange(2)+offset,own,c='black',alpha=.65,s=13,lw=0,zorder=4)
    axes[1].axhline(0,c='.45',ls='--',lw=.7);axes[1].set(xticks=[0,1],xticklabels=['Early-change','Late-change'],ylabel='Accuracy change (pp)');bracket(axes[1],table.loc['accuracy','label'])
    for g,c in zip(GROUPS,COLORS):
        v=-bins[bins.group.eq(g)].pivot(index='seed',columns='bin',values='gain_pp').loc[range(5,25),range(4)].to_numpy()
        for own in v:axes[2].plot(range(4),own,c=c,alpha=.12,lw=.45)
        mean,lo,hi=interval(v);axes[2].fill_between(range(4),lo,hi,color=c,alpha=.18,lw=0);axes[2].plot(range(4),mean,'o-',c=c,lw=1.6,ms=3.5,label=g.title()+'-change')
    axes[2].axhline(0,c='.5',ls='--',lw=.7);axes[2].set(xticks=range(4),xticklabels=['Low','Medium-\nlow','Medium-\nhigh','High'],xlabel='Odor concentration (low → high)',ylabel='Accuracy change (pp)',title='Contribution by odor concentration');axes[2].legend(frameon=False,fontsize=7)
    # Final assembled m panel omits stars; retain all four adjusted tests in the source table.
    boxes=axes[3].boxplot(values,positions=[0,1],widths=.58,patch_artist=True,whis=1.5,showfliers=True,medianprops={'color':'.25','linewidth':1.3},flierprops={'marker':'o','markersize':2,'alpha':.4,'markeredgewidth':0})
    for box,fliers,c in zip(boxes['boxes'],boxes['fliers'],COLORS):box.set(facecolor=c,edgecolor='.4',linewidth=.85,alpha=.8);fliers.set(markerfacecolor=c)
    axes[3].set(xticks=[0,1],xticklabels=['Early-only','Late-only'],ylabel='Intact logit margin',title='Exclusive samples · seed 5');bracket(axes[3],table.loc['seed5_margin','label'])
    fig.tight_layout(w_pad=2)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'figure4_klmn.{ext}',dpi=320)
    from matplotlib.transforms import Bbox
    for ax,letter in zip(axes,'klmn'):
        for other in axes:other.set_visible(other is ax)
        bbox=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.04,1.04)
        for ext in ['png','svg','pdf']:fig.savefig(out/f'panel_{letter}.{ext}',dpi=320,bbox_inches=bbox)
    plt.close(fig)
    (out/'validation.json').write_text(json.dumps({'status':'PASS','original_functional_p_values_reproduced':True,'representative_seed':5,'functional_seeds':list(range(5,25))},indent=2))
    print('PASS Fig4 k-n plots and 7 original functional tests',flush=True)
if __name__=='__main__':main()
