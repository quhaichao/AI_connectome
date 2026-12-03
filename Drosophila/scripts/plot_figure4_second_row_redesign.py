"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import copy
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import compact_mbon_svg as compact
import plot_figure4_mbon_morphology as morph
from analyze_figure4_fixed_cell_groups import stars
B=morph.BATCH
SOURCE=B/'network_metrics'
OUT=B/'figure4_structure'
C=morph.COLORS


def save(fig, name, transparent=False):
    for ext in ['png','svg','pdf']:
        fig.savefig(OUT/(name+'.'+ext),dpi=320,bbox_inches='tight',pad_inches=.04,
                    transparent=transparent)

def legend(neurons):
    return [Line2D([0],[0],color=C[role],lw=1.8,
                  label='{} ({})'.format(label,sum(n['group']==role for n in neurons)))
            for role,label in [('early','Early-biased'),('late','Late-biased')]]

def draw_arbors(ax, neurons, view='XY', rasterized=True, isolated=None, alpha=None):
    drawn = copy.copy(neurons)
    if isolated:
        drawn = [dict(n,group=n['group'] if n['group']==isolated else 'other') for n in drawn]
    order = lambda n:(n['bodyId']%7,n['bodyId'])
    color = sorted([n for n in drawn if n['group']!='other'],key=order)
    lim = morph.bounds(neurons,view)
    many = len(color)>30
    draw_alpha = alpha if alpha is not None else (.85 if isolated or not many else .40)
    morph.draw(ax,color,view,lim,linewidth=.25 if many else .34,alpha=draw_alpha)
    morph.scalebar(ax,lim)
    for collection in ax.collections:
        collection.set_rasterized(rasterized)
    return [(n['bodyId'],n['group'],n['type']) for n in color]

def loss_quant(ax,frame,test,early,late,swap_axes=False):
    values = [np.sort(frame.loc[ids,'lesion_orn'].to_numpy()*100) for ids in [early,late]]
    right = max(v[-1] for v in values)*1.02
    for x,color,label in zip(values,[C['early'],C['late']],['Early-biased','Late-biased']):
        xx = np.r_[0,x,right]
        yy = np.r_[0,np.arange(1,len(x)+1)/len(x)*100,100]
        if swap_axes:
            ax.step(yy,xx,where='pre',color=color,lw=1.6,label=label)
        else:
            ax.step(xx,yy,where='post',color=color,lw=1.6,label=label)
    ax.set(xlabel='Cumulative cells (%)' if swap_axes else 'Propagation lost (%)',
           ylabel='Propagation lost (%)' if swap_axes else 'Cumulative cells (%)')
    ax.tick_params(labelsize=8)
    ax.margins(x=.025,y=.035)
    ax.legend(frameon=False,fontsize=8,loc='lower right',handlelength=1.5)
    label = test.get('display_label')
    if label is None:
        label = '{}  rank q={:.3g} (secondary)\nMean test: {}  q={:.3g}'.format(stars(test.q_rank_joint_scopes),
            test.q_rank_joint_scopes,stars(test.q_joint_scopes),test.q_joint_scopes)
    ax.text(.5,1.11,label,
        transform=ax.transAxes,ha='center',va='bottom',fontsize=8,linespacing=1.5)
    ax.text(.5,-.29,'Early / late mean loss: {:.2f}×'.format(test.early_mean/test.late_mean),
        transform=ax.transAxes,ha='center',fontsize=9,color='#394652')

def title(fig,x,letter,name):
    fig.text(x,.94,'('+letter+')',fontweight='bold',fontsize=14,ha='left',va='top')
    fig.text(x+.023,.91,name,fontsize=11,ha='left',va='top')

def morphology_assets(neurons,definition,alpha=None):
    results=[]
    for view in ['XY','XZ']:
        fig,ax=plt.subplots(figsize=(5.2,4.1))
        draw_arbors(ax,neurons,view,rasterized=True,alpha=alpha)
        fig.legend(handles=legend(neurons),loc='upper center',bbox_to_anchor=(.5,.99),
                   frameon=False,fontsize=8,ncol=3,columnspacing=1.0,handlelength=1.2)
        fig.subplots_adjust(left=0,right=1,bottom=.01,top=.90)
        name='MBON_morphology_'+definition+'_'+view
        save(fig,name)
        # Additionally retain one independently editable vector path per cell.
        for collection in ax.collections:
            collection.set_rasterized(False)
        vector = OUT/(name+'_vector_source.svg')
        fig.savefig(vector,bbox_inches='tight',pad_inches=.04)
        order=lambda n:(n['bodyId']%7,n['bodyId'])
        ordered=sorted([n for n in neurons if n['group']!='other'],key=order)
        result=compact.compact(vector,[(n['bodyId'],n['group'],n['type']) for n in ordered],tolerance=.035)
        target=OUT/(name+'_all_cells_editable.svg')
        (OUT/result['file']).rename(target)
        vector.unlink()
        result['file']=target.name
        results.append(result)
        plt.close(fig)
    # Separating the groups in shared native space is useful for dense all-net.
    fig,axes=plt.subplots(1,3,figsize=(12,3.9))
    for ax,isolated,label in zip(axes,[None,'early','late'],['Overlay','Early-biased','Late-biased']):
        draw_arbors(ax,neurons,isolated=isolated,alpha=alpha)
        ax.set_title(label,fontsize=10)
    fig.subplots_adjust(left=0,right=1,bottom=.01,top=.91,wspace=.01)
    save(fig,'Supplementary_morphology_separated_'+definition)
    plt.close(fig)
    return results
