"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import numpy as np

def groups(d, n=12):
    e = d.sort_values(['net_selections', 'early_seeds', 'node_index'], ascending=[False, False, True]).head(n)
    l = d.sort_values(['net_selections', 'late_seeds', 'node_index'], ascending=[True, False, True]).head(n)
    assert e.net_selections.gt(0).all() and l.net_selections.lt(0).all()
    assert not set(e.node_index) & set(l.node_index)
    return e.node_index.tolist(), l.node_index.tolist()

def stars(q):
    return '***' if q < .001 else '**' if q < .01 else '*' if q < .05 else 'ns'
