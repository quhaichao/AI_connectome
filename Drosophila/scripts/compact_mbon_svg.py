"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import json,re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figure4_structure'
SVG='http://www.w3.org/2000/svg'
INK='http://www.inkscape.org/namespaces/inkscape'
NUMBER=re.compile(r'[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?')
ET.register_namespace('',SVG)
ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
ET.register_namespace('inkscape',INK)


def simplify(points, tolerance):
    """RDP within individual branches: retain every branch endpoint."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        delta = points[end] - points[start]
        offset = points[start + 1:end] - points[start]
        length2 = delta @ delta
        t = np.clip(offset @ delta / length2, 0, 1) if length2 else np.zeros(len(offset))
        distances = np.linalg.norm(offset - t[:, None] * delta, axis=1)
        k = int(distances.argmax())
        if distances[k] > tolerance:
            pivot = start + k + 1
            keep[pivot] = True
            stack.extend([(start, pivot), (pivot, end)])
    result = points[keep]
    # Verify the geometric deviation for every original vertex, not just count.
    ids = np.flatnonzero(keep)
    error = 0.
    for start, end in zip(ids[:-1], ids[1:]):
        delta = points[end] - points[start]
        offset = points[start:end + 1] - points[start]
        length2 = delta @ delta
        t = np.clip(offset @ delta / length2, 0, 1) if length2 else np.zeros(len(offset))
        error = max(error, float(np.linalg.norm(offset - t[:, None] * delta, axis=1).max()))
    assert error <= tolerance + 1e-10
    np.testing.assert_array_equal(result[[0, -1]], points[[0, -1]])
    return result, error

def number(value, decimals):
    return f'{value:.{decimals}f}'.rstrip('0').rstrip('.') or '0'

def compact(path, identities, tolerance=None, collection_prefix='LineCollection_'):
    tree = ET.parse(path)
    root = tree.getroot()
    collections = [g for g in root.iter(f'{{{SVG}}}g')
                   if g.get('id', '').startswith(collection_prefix)]
    assert len(collections) == len(identities)
    vertices = kept = branches = 0
    max_error = 0.
    for group, identity in zip(collections, identities):
        body, timing, celltype = identity
        group.set('id', f'{timing}_MBON_{body}')
        group.set(f'{{{INK}}}label', f'{timing} | {celltype} | bodyId {body}')
        children = list(group)
        assert len({tuple(sorted(c.attrib.items() - {('d', c.get('d'))})) for c in children}) == 1
        attributes = dict(children[0].attrib)
        color = {'early': '#c84445', 'late': '#347ead', 'other': '#bfc4cb'}[timing]
        assert 'stroke: ' + color in attributes['style']
        parts = []
        for child in children:
            d = child.get('d')
            assert set(re.findall('[A-Za-z]', d)) <= {'M', 'L'}
            p = np.array([float(x) for x in NUMBER.findall(d)]).reshape(-1, 2)
            assert len(p) >= 2
            vertices += len(p)
            if tolerance is not None:
                p, error = simplify(p, tolerance)
                max_error = max(max_error, error)
            kept += len(p)
            decimals = 3 if tolerance is not None else 6
            coords = [number(v, decimals) for v in p.ravel()]
            # Repeated lineto commands are implicit in SVG syntax.
            parts.append('M' + ' '.join(coords[:2]) + 'L' + ' '.join(coords[2:]))
            branches += 1
            group.remove(child)
        attributes['d'] = ''.join(parts)
        ET.SubElement(group, f'{{{SVG}}}path', attributes)
    suffix = 'editable_light' if tolerance is not None else 'coordinates_preserved'
    target = OUT / f'{path.stem}_{suffix}.svg'
    tree.write(target, encoding='utf-8', xml_declaration=True)
    actual = ET.parse(target).getroot()
    assert len(actual.findall(f'.//{{{SVG}}}text')) == len(root.findall(f'.//{{{SVG}}}text'))
    assert not actual.findall(f'.//{{{SVG}}}image')
    return dict(file=target.name, original_bytes=path.stat().st_size, bytes=target.stat().st_size,
                reduction_percent=100 * (1 - target.stat().st_size / path.stat().st_size),
                neuron_objects=len(collections), branches=branches,
                original_vertices=vertices, retained_vertices=kept,
                original_edges=vertices - branches,
                max_deviation_before_rounding_pt=max_error,
                rounding_bound_pt=float(np.sqrt(2) * .0005) if tolerance is not None else 0.,
                pruning=False, rasterized=False)
