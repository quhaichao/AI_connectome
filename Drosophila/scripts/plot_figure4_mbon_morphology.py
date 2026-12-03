"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import hashlib
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import navis
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'results'
MORPH=ROOT/'data/mbon-morphology-v1'
OUT=BATCH/'figure4_structure'
MEMBERS=OUT/'morphology_top20_members.csv'
ANNOTATIONS=ROOT/'data/annotations/mbon_labels.csv'
COLORS={'early':'#c84445','late':'#347ead','other':'#bfc4cb'}
VIEWS={'XY':(0,1),'XZ':(0,2),'YZ':(1,2)}


def load(expected_n_group=15, group_filename='neuron_groups_seed5.csv'):
    annotations = pd.read_csv(ANNOTATIONS)
    groups = pd.read_csv(MEMBERS)
    groups = annotations.merge(groups[['node_index','panel_position','group','timing_bias']], on='node_index',how='left',validate='one_to_one')
    groups['group'] = groups.group.where(groups.group.isin(['early','late']), 'other')
    assert len(groups)==97 and groups.bodyId.is_unique
    assert groups.group.value_counts().loc[['early','late']].eq(expected_n_group).all()
    reference = pd.read_csv(MORPH/'skeleton_features.csv').set_index('bodyId')
    neurons=[]
    for row in groups.itertuples():
        path=MORPH/'swc'/f'{row.bodyId}.swc'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==reference.loc[row.bodyId,'sha256']
        neuron=navis.read_swc(path)
        nodes=neuron.nodes.set_index('node_id')
        assert nodes.index.is_unique
        connected=nodes[nodes.parent_id>=0]
        assert connected.parent_id.isin(nodes.index).all()
        expected={tuple(sorted((int(i),int(p)))) for i,p in connected.parent_id.items()}
        observed=[]
        polylines=[]
        for segment in neuron.segments:
            observed.extend(tuple(sorted((int(a),int(b)))) for a,b in zip(segment[:-1],segment[1:]))
            polylines.append(nodes.loc[segment,['x','y','z']].to_numpy(float)*.008)
        assert len(observed)==len(expected) and set(observed)==expected
        xyz=nodes[['x','y','z']].to_numpy(float)*.008
        assert np.isfinite(xyz).all()
        assert len(nodes)==int(reference.loc[row.bodyId,'skeleton_vertices'])
        neurons.append(dict(bodyId=int(row.bodyId),node_index=int(row.node_index),type=row.type,
            group=row.group,paths=polylines,vertices=len(nodes),edges=len(expected),xyz=xyz))
    groups.to_csv(OUT/group_filename,index=False)
    return neurons

def transform(xyz):
    # Native coordinates in µm; flips aid screen display and preserve 3D handedness.
    return xyz*np.array([1,-1,-1])

def bounds(neurons, view):
    axes=VIEWS[view]
    xy=np.concatenate([transform(n['xyz'])[:,axes] for n in neurons])
    lo,hi=xy.min(0),xy.max(0)
    margin=(hi-lo).max()*.065
    return lo-margin,hi+margin

def draw(ax, neurons, view, lim, linewidth=.4, alpha=.78):
    axes=VIEWS[view]
    # Alternate early and late cells so one group does not always cover the other.
    order=sorted(neurons,key=lambda n:(n['bodyId']%7,n['bodyId']))
    for n in order:
        paths=[transform(p)[:,axes] for p in n['paths']]
        ax.add_collection(LineCollection(paths,colors=COLORS[n['group']],linewidths=linewidth,
            alpha=alpha,capstyle='round',joinstyle='round',rasterized=False))
    lo,hi=lim
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal')
    ax.axis('off')

def scalebar(ax,lim):
    lo,hi=lim
    x=lo[0]+.035*(hi[0]-lo[0]);y=lo[1]+.055*(hi[1]-lo[1])
    ax.plot([x,x+50],[y,y],color='#333333',lw=1.1)
    ax.annotate('50 µm',(x+25,y),xytext=(0,-4),textcoords='offset points',ha='center',va='top',fontsize=7)
