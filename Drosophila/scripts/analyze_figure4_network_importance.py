"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import gc,json,time
from pathlib import Path
import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from analyze_figure4_wholebrain_pathways import normalize
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'results'
OUT=B/'network_metrics'


CLASSES = ['olfactory','ALPN','ALLN','ALIN','ALON','Kenyon_Cell','MBON','DAN']

HOPS = 6

DAMPING = .85

LABELS = {
    'in_degree':('Input degree','Presynaptic partners'),
    'out_degree':('Output degree','Postsynaptic partners'),
    'in_strength':('Input strength','Incoming synapses'),
    'out_strength':('Output strength','Outgoing synapses'),
    'core':('Network core','Core number'),
    'hits_authority':('HITS authority','Authority score (L2 normalized)'),
    'hits_hub':('HITS hub','Hub score (L2 normalized)'),
    'eigenvector':('Eigenvector centrality','Incoming eigenvector centrality'),
    'pagerank':('PageRank','Weighted PageRank'),
    'reverse_pagerank':('Reverse PageRank','Weighted reverse PageRank'),
    'harmonic_in':('Incoming accessibility','Incoming harmonic centrality'),
    'harmonic_out':('Outgoing accessibility','Outgoing harmonic centrality'),
    'betweenness':('Shortest-path relay','Betweenness centrality'),
    'orn_betweenness':('ORN-origin shortest-path relay','ORN-source betweenness'),
    'lesion_uniform':('Uniform-source relay loss','Non-MBON propagation lost (%)'),
    'lesion_orn':('ORN-source relay loss','Non-MBON propagation lost (%)'),
    'orn_dominated_other_nodes':('Strict ORN-path bottleneck','Other nodes disconnected from ORNs')}

def hits(a):
    """Deterministic principal singular vectors, avoiding random ARPACK starts."""
    authority = np.ones(a.shape[0])/np.sqrt(a.shape[0])
    transpose = a.T.tocsr()
    for iteration in range(1000):
        hub = a@authority
        hub /= np.linalg.norm(hub)
        new = transpose@hub
        new /= np.linalg.norm(new)
        error = np.linalg.norm(new-authority)
        authority = new
        if error < 1e-12:
            break
    assert error < 1e-10, (iteration,error)
    hub = a@authority
    hub /= np.linalg.norm(hub)
    return authority,hub,dict(iterations=iteration+1,final_change=float(error))

def propagation_loss(a, ids, orn, mbon):
    """Exact finite-horizon loss after absorbing node deletion; no rerouting.

    Targets exclude *all* MBONs: a cell's own missing activity cannot produce
    this score. This is positive structural routing, not signed neural dynamics.
    """
    n = a.shape[0]
    p = normalize(a)
    trans = p.T.tocsr()
    source = np.column_stack([(~mbon).astype(float),orn.astype(float)])
    source /= source.sum(0)
    count = len(ids)
    # Columns: uniform sources for all lesions, then ORN sources for all lesions.
    lesions = np.concatenate([np.repeat(source[:,i,None],count,axis=1) for i in range(2)],axis=1)
    blocked = np.tile(ids,2)
    cols = np.arange(len(blocked))
    assert not np.any(mbon & orn) and not np.any(source[ids])
    denominator = np.zeros(2)
    lost = np.zeros((count,2))
    steps = []
    for hop in range(1,HOPS+1):
        source = trans@source
        lesions = trans@lesions
        lesions[blocked,cols] = 0
        baseline = source[~mbon].sum(0)
        remaining = lesions[~mbon].sum(0).reshape(2,count).T
        change = baseline[None]-remaining
        assert change.min() > -1e-9
        denominator += DAMPING**hop*baseline
        lost += DAMPING**hop*np.maximum(change,0)
        for j,node in enumerate(ids):
            steps.append(dict(local_node=int(node),hop=hop,
                uniform_absolute_loss=change[j,0],orn_absolute_loss=change[j,1],
                uniform_baseline=baseline[0],orn_baseline=baseline[1]))
        print('  propagation lesion hop',hop,flush=True)
    return lost/denominator[None],pd.DataFrame(steps)

def strict_bottlenecks(g, ids, orn):
    # A super-source connects every ORN. Dominator descendants are precisely
    # the cells that lose all ORN-origin directed routes after deleting a node.
    n = g.vcount()
    g.add_vertex()
    g.add_edges([(n,int(i)) for i in np.flatnonzero(orn)])
    parent = np.asarray(g.dominator(n,mode='out'),dtype=float)
    valid = np.isfinite(parent)&(parent>=0)
    p = np.where(valid,parent,-1).astype(int)
    child_count = np.bincount(p[valid],minlength=n+1)
    size = np.ones(n+1,dtype=np.int64)
    queue = list(np.flatnonzero(child_count==0))
    for node in queue:
        if p[node]>=0:
            par = p[node]
            size[par] += size[node]
            child_count[par] -= 1
            if child_count[par]==0:
                queue.append(int(par))
    assert child_count.sum()==0
    return size[ids]-1

def compute_scope(meta, src, dst, count, fullids, scope):
    start = time.monotonic()
    if scope=='wholebrain':
        vertices = np.arange(len(meta))
    else:
        keep = meta['class'].isin(CLASSES)|meta.type.eq('APL')
        vertices = np.flatnonzero(keep)
    lookup = np.full(len(meta),-1,int)
    lookup[vertices] = np.arange(len(vertices))
    take = (lookup[src]>=0)&(lookup[dst]>=0)
    s,t,c = lookup[src[take]],lookup[dst[take]],count[take].astype(float)
    n = len(vertices)
    a = sparse.csr_matrix((c,(s,t)),shape=(n,n))
    assert a.nnz==len(s) and np.all(a.data>0)
    ids = lookup[fullids]
    assert np.all(ids>=0)
    orn = meta.iloc[vertices]['class'].eq('olfactory').to_numpy()
    mbon = meta.iloc[vertices]['class'].eq('MBON').to_numpy()
    print(scope,'nodes',n,'edges',len(s),flush=True)
    d = meta.iloc[vertices][['node_index','bodyId','type','class']].copy().reset_index(drop=True)
    d['in_degree'] = a.getnnz(0)
    d['out_degree'] = a.getnnz(1)
    d['in_strength'] = a.sum(0).A1
    d['out_strength'] = a.sum(1).A1
    d['hits_authority'],d['hits_hub'],convergence = hits(a)
    print(scope,'HITS ready',convergence,flush=True)
    g = ig.Graph(n=n,edges=np.column_stack([s,t]),directed=True)
    g.es['synapses'] = c
    d['core'] = g.coreness(mode='all')
    d['eigenvector'] = g.eigenvector_centrality(directed=True,weights='synapses',scale=False)
    d['pagerank'] = g.pagerank(weights='synapses')
    g.reverse_edges()
    d['reverse_pagerank'] = g.pagerank(weights='synapses')
    g.reverse_edges()
    assert np.isclose(d.pagerank.sum(),1) and np.isclose(d.reverse_pagerank.sum(),1)
    sub = d.iloc[ids].copy().reset_index(drop=True)
    sub['harmonic_in'] = g.harmonic_centrality(vertices=ids.tolist(),mode='in',normalized=True)
    sub['harmonic_out'] = g.harmonic_centrality(vertices=ids.tolist(),mode='out',normalized=True)
    rng = np.random.default_rng(261104)
    sources = rng.choice(n,min(n,256),replace=False) if scope=='wholebrain' else np.arange(n)
    print(scope,'betweenness sources',len(sources),flush=True)
    sub['betweenness'] = np.asarray(g.betweenness(vertices=ids.tolist(),sources=sources.tolist(),directed=True))/(len(sources)*max(n-1,1))
    orn_sources = rng.choice(np.flatnonzero(orn),min(256,int(orn.sum())),replace=False) if scope=='wholebrain' else np.flatnonzero(orn)
    sub['orn_betweenness'] = np.asarray(g.betweenness(vertices=ids.tolist(),sources=orn_sources.tolist(),directed=True))/(len(orn_sources)*max(n-1,1))
    print(scope,'centralities ready',flush=True)
    sub['orn_dominated_other_nodes'] = strict_bottlenecks(g,ids,orn)
    del g
    gc.collect()
    loss,steps = propagation_loss(a,ids,orn,mbon)
    sub['lesion_uniform'],sub['lesion_orn'] = loss.T
    steps['node_index'] = vertices[steps.local_node.to_numpy()]
    steps.to_csv(OUT/(scope+'_lesion_by_hop.csv'),index=False)
    # Ranks compare a target MBON with *all* cells in that network.
    for key in ['in_degree','out_degree','in_strength','out_strength','core','hits_authority','hits_hub','eigenvector','pagerank','reverse_pagerank']:
        sub[key+'_network_percentile'] = rankdata(d[key].to_numpy(),method='average')[ids]/n*100
    d.to_csv(OUT/(scope+'_network_reference.csv'),index=False)
    sub['scope'] = scope
    sub.to_csv(OUT/(scope+'_importance97.csv'),index=False)
    validation = dict(status='PASS',scope=scope,nodes=n,edges=len(s),mbons=int(mbon.sum()),
        ORNs=int(orn.sum()),olfactory_classes=CLASSES,also_include_type='APL',
        graph='seed5 nonzero model edges; anatomical synapse count weights; all original self-loops retained',
        betweenness_sources=len(sources),orn_betweenness_sources=len(orn_sources),
        betweenness_weighting='unweighted directed shortest paths, no cutoff',
        HITS=convergence,propagation_hops=HOPS,propagation_discount=DAMPING,
        lesion_targets='all non-MBON nodes in this scope; no edge renormalization after removal',
        lesion_sources=['uniform non-MBON cells','uniform ORN cells'],
        elapsed_seconds=time.monotonic()-start)
    (OUT/(scope+'_validation.json')).write_text(json.dumps(validation,indent=2))
    print(scope,'PASS',round(time.monotonic()-start,1),'seconds',flush=True)

def self_check():
    # In a source→relay→target chain, deleting the relay must suppress
    # non-MBON target flow. A disconnected target MBON has zero relay loss.
    a = sparse.csr_matrix(([1.,1.],([0,1],[1,2])),shape=(4,4))
    loss,_ = propagation_loss(a,np.array([1,3]),np.array([1,0,0,0],bool),np.array([0,1,0,1],bool))
    assert loss[0,1]>.1 and np.all(loss[1]==0)
    g = ig.Graph(n=4,edges=[(0,1),(1,2)],directed=True)
    bottleneck = strict_bottlenecks(g,np.array([1,3]),np.array([1,0,0,0],bool))
    np.testing.assert_array_equal(bottleneck,[1,0])
