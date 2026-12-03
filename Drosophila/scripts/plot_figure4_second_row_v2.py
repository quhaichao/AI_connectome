"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from matplotlib.ticker import MaxNLocator
import numpy as np
import plot_figure4_second_row_redesign as row
from analyze_figure4_fixed_cell_groups import groups,stars
B=row.B
SOURCE=row.SOURCE
OUT=B/'figure4_structure'
SWAP_R_AXES=False
ROLES=['early','late']
N_PER_GROUP=20


def mean_interval(values, sides=None):
    """Descriptive cell-bootstrap interval, optionally retaining hemisphere counts."""
    rng = np.random.default_rng(261104)
    if sides is None:
        return np.quantile(rng.choice(values, (9999, len(values)), replace=True).mean(axis=1), [.025, .975])
    total = np.zeros(9999)
    sides = np.asarray(sides)
    for side in np.unique(sides):
        part = values[sides == side]
        total += rng.choice(part, (len(total), len(part)), replace=True).sum(axis=1)
    return np.quantile(total/len(values), [.025, .975])

def samples(data, scope, feature, ids, scale=1):
    frame = data[data.scope.eq(scope)].set_index('node_index')
    return [(frame.loc[group, feature].to_numpy()*scale,
             frame.loc[group, 'somaSide'].fillna('unknown').to_numpy()) for group in ids]

def cell_bars(ax, values, bootstrap_by_side=True):
    rng = np.random.default_rng(261104)
    all_values = np.concatenate([v for v, _ in values])
    pad = np.ptp(all_values)*.10
    lower = max(0., all_values.min()-pad)
    for i, (v, sides) in enumerate(values):
        lo, hi = mean_interval(v, sides if bootstrap_by_side else None)
        ax.bar(i, v.mean(), width=.60, color=row.C[ROLES[i]], alpha=.74,
               edgecolor='#666666', linewidth=.8, zorder=1)
        ax.scatter(i+rng.uniform(-.16, .16, len(v)), v, s=17,
                   c='#30343a', alpha=.66, linewidths=0, zorder=3)
        ax.errorbar(i, v.mean(), yerr=[[v.mean()-lo], [hi-v.mean()]],
                    fmt='none', color='#30343a', lw=1.3, capsize=4, zorder=4)
    ax.set(xticks=[0, 1], xticklabels=[f'{label}\n(n = {len(v)})'
           for label, (v, _) in zip(['Early', 'Late'], values)], xlim=(-.55, 1.55))
    ax.set_ylim(lower, all_values.max()+pad)
    ax.tick_params(labelsize=8)
    if lower > 0:
        # Explicitly mark the omitted zero baseline on the zoomed y axis.
        for y in [-.013, .013]:
            ax.plot([-.018, .018], [y-.012, y+.012], transform=ax.transAxes,
                    color='#555', lw=.9, clip_on=False)

def bracket(ax, label):
    ax.plot([0, 0, 1, 1], [1.02, 1.05, 1.05, 1.02],
            transform=ax.get_xaxis_transform(), color='#555', lw=.7, clip_on=False)
    ax.text(.5, 1.075, label, transform=ax.transAxes, ha='center', va='bottom', fontsize=8)

def main_row(neurons, data, tests, ids, bootstrap_by_side=True):
    fig = plt.figure(figsize=(16, 4.0))
    for x, letter, name in [(.006, 'o', 'MBON anatomy'), (.337, 'p', 'Input accessibility'),
                            (.570, 'q', 'Direct input convergence'), (.805, 'r', 'Impact of MBON removal')]:
        row.title(fig, x, letter, name)
    ax = fig.add_axes([.001, .14, .306, .68])
    identities = row.draw_arbors(ax, neurons, rasterized=False, alpha=1.0)
    assert len(identities) == 2*N_PER_GROUP
    for i, collection in enumerate(ax.collections):
        collection.set_gid(f'MBON_Arbor_{i}')
    fig.legend(handles=row.legend(neurons), loc='lower left', bbox_to_anchor=(.017, .065),
               frameon=False, fontsize=8, ncol=2, columnspacing=1, handlelength=1.2)
    fig.text(.153, .035, f'Top {N_PER_GROUP} per group by early–late selection score',
             ha='center', fontsize=7.5, color='#586574')

    ax = fig.add_axes([.382, .20, .142, .55])
    values = samples(data, 'olfactory', 'harmonic_in', ids)
    cell_bars(ax, values, bootstrap_by_side=bootstrap_by_side)
    ax.set_ylabel('Incoming harmonic centrality', fontsize=9)
    test = tests.loc[('olfactory', 'harmonic_in')]
    bracket(ax, test.get('display_label', '{}  q = {:.3g}'.format(stars(test.q_joint_scopes), test.q_joint_scopes)))
    ax.text(.5, -.30, 'Olfactory network · each dot is one MBON',
            transform=ax.transAxes, ha='center', fontsize=7.2, color='#586574')

    ax = fig.add_axes([.624, .20, .142, .55])
    values = samples(data, 'olfactory', 'in_degree', ids)
    cell_bars(ax, values, bootstrap_by_side=bootstrap_by_side)
    ax.set_ylabel('Presynaptic partners per MBON', fontsize=9)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    test = tests.loc[('olfactory', 'in_degree')]
    bracket(ax, test.get('display_label', '{}  q = {:.3g}'.format(stars(test.q_joint_scopes), test.q_joint_scopes)))
    ax.text(.5, -.30, 'Early / late mean: {:.2f}×'.format(
            test.early_mean/test.late_mean), transform=ax.transAxes,
            ha='center', fontsize=7.5, color='#586574')

    ax = fig.add_axes([.850, .20, .140, .55])
    test = tests.loc[('wholebrain', 'lesion_orn')]
    row.loss_quant(ax, data[data.scope.eq('wholebrain')].set_index('node_index'), test, *ids,
                   swap_axes=SWAP_R_AXES)
    name = f'figure4_second_row_top{N_PER_GROUP}_examples'
    row.save(fig, name)
    vector_results = []
    def compact_arbors(path):
        result = row.compact.compact(path, identities, tolerance=.035, collection_prefix='MBON_Arbor_')
        (OUT/result['file']).replace(path)
        result['file'] = path.name
        vector_results.append(result)
    compact_arbors(OUT/(name+'.svg'))
    width, height = fig.get_size_inches()
    for i, (letter, left, right) in enumerate([('o', 0, .32), ('p', .32, .555),
                                               ('q', .555, .79), ('r', .79, 1.01)]):
        for j, axis in enumerate(fig.axes):
            axis.set_visible(i == j)
        for j, text in enumerate(fig.texts):
            text.set_visible(j in [2*i, 2*i+1] or (i == 0 and j == 8))
        for item in fig.legends:
            item.set_visible(i == 0)
        for ext in ['png', 'svg', 'pdf']:
            fig.savefig(OUT/f'panel_{letter}.{ext}', dpi=320,
                        bbox_inches=Bbox.from_extents(left*width, 0, right*width, height), pad_inches=0)
        if letter == 'o':
            compact_arbors(OUT/'panel_o.svg')
    plt.close(fig)
    return vector_results
