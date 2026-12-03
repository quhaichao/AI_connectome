"""Matched 20/20 MBON panels with unstratified Mann–Whitney U tests."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import plot_figure4_second_row_v2 as plot
from analyze_figure4_biology20 import fdr
from analyze_figure4_network_importance import LABELS

OUT = plot.B/'figure4_structure'


def calculate_tests(data, early, late):
    rows = []
    for scope in ['wholebrain', 'olfactory']:
        frame = data[data.scope.eq(scope)].set_index('node_index')
        for feature in LABELS:
            x = frame.loc[early, feature].to_numpy()
            y = frame.loc[late, feature].to_numpy()
            result = mannwhitneyu(x, y, alternative='two-sided', method='asymptotic', use_continuity=True)
            rows.append(dict(scope=scope, feature=feature, n_early=len(x), n_late=len(y),
                             early_mean=x.mean(), late_mean=y.mean(), early_median=np.median(x),
                             late_median=np.median(y), U_early=result.statistic, p=result.pvalue,
                             invariant=np.std(np.r_[x, y]) == 0))
    tests = pd.DataFrame(rows)
    tests['q_joint_scopes'] = 1.
    valid = ~tests.invariant
    tests.loc[valid, 'q_joint_scopes'] = fdr(tests.loc[valid, 'p'])
    tests['display_label'] = tests.q_joint_scopes.map(lambda q: '{}  MWU q = {:.3g}'.format(plot.stars(q), q))
    assert int(valid.sum()) == 32
    return tests


def main():
    OUT.mkdir(exist_ok=True)
    plot.OUT = plot.row.OUT = plot.row.compact.OUT = plot.row.morph.OUT = OUT
    plot.N_PER_GROUP = 20
    plot.SWAP_R_AXES = False
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9, 'svg.fonttype':'none',
                         'pdf.fonttype':42, 'path.simplify':False,
                         'axes.spines.top':False, 'axes.spines.right':False})
    ranks_path = plot.B/'cell_membership/individual_neuron_ranking20.csv'
    data_path = plot.SOURCE/'network_importance_all_cells.csv'
    ranks = pd.read_csv(ranks_path)
    early, late = plot.groups(ranks, n=20)
    member = ranks[['node_index', 'net_selections']].copy()
    member['panel_position'] = np.arange(len(member))
    member['timing_bias'] = member.net_selections/20
    member['group'] = np.where(member.node_index.isin(early), 'early',
                               np.where(member.node_index.isin(late), 'late', 'other'))
    plot.row.morph.MEMBERS = OUT/'morphology_top20_members.csv'
    member.to_csv(plot.row.morph.MEMBERS, index=False)
    neurons = plot.row.morph.load(expected_n_group=20, group_filename='morphology_top20_annotation_mapping.csv')
    selected = ranks[ranks.node_index.isin(early+late)].copy()
    selected['group'] = np.where(selected.node_index.isin(early), 'early', 'late')
    selected.to_csv(OUT/'selected_cells.csv', index=False)
    data = pd.read_csv(data_path)
    tests = calculate_tests(data, early, late)
    tests.to_csv(OUT/'mwu_tests_all_metrics.csv', index=False)
    displayed = tests[(tests.scope.eq('olfactory') & tests.feature.isin(['harmonic_in', 'in_degree'])) |
                      (tests.scope.eq('wholebrain') & tests.feature.eq('lesion_orn'))]
    displayed.to_csv(OUT/'displayed_tests.csv', index=False)
    data[data.node_index.isin(early+late)].to_csv(OUT/'quantified_cells.csv', index=False)
    vectors = plot.main_row(neurons, data, tests.set_index(['scope','feature']), [early, late], bootstrap_by_side=False)
    intervals = []
    for panel, feature in [('p','harmonic_in'), ('q','in_degree')]:
        for role, (v, _) in zip(['early','late'], plot.samples(data, 'olfactory', feature, [early,late])):
            lo, hi = plot.mean_interval(v)
            intervals.append(dict(panel=panel, group=role, n=len(v), mean=v.mean(), lower95=lo, upper95=hi))
    pd.DataFrame(intervals).to_csv(OUT/'pq_unstratified_mean_intervals.csv', index=False)
    vectors.extend(plot.row.morphology_assets(neurons, 'top20', alpha=1.0))
    report = dict(status='PASS', group_counts=[20,20], all_panels_use_same_cells=True,
                  hemisphere_control=False, bootstrap_stratified=False,
                  test='Two-sided Mann–Whitney U, asymptotic tie correction, continuity correction',
                  correction='BH across 32 noninvariant metrics jointly over two network scopes',
                  shown_statistics=displayed[['scope','feature','U_early','p','q_joint_scopes']].to_dict('records'),
                  morphology_alpha=1., morphology_other_cells=False, r_axes_swapped=False,
                  r_xlabel='Propagation lost (%)', r_ylabel='Cumulative cells (%)', vector_assets=vectors,
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 [ranks_path,data_path,Path(__file__),Path(plot.__file__),Path(plot.row.__file__),Path(plot.row.compact.__file__)]})
    (OUT/'validation.json').write_text(json.dumps(report, indent=2))
    with ZipFile(OUT/'figure4_top20_mwu_assets.zip', 'w', ZIP_DEFLATED) as archive:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.suffix != '.zip':
                archive.write(path, path.name)
        for path in [Path(__file__), Path(plot.__file__), Path(plot.row.__file__), Path(plot.row.compact.__file__)]:
            archive.write(path, 'scripts/'+path.name)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
