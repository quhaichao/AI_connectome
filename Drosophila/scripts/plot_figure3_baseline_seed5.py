"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import hashlib,json
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from analyze_calibrated_mbon_replication import bootstrap_fc,sustained
from numeric_helpers import correlation,upper
ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'results'
RUN=ROOT/'runs/fc-ramp20-replication20-20261031-baseline-seed5/baseline-seed5'
OUT=BATCH/'_work/figure3_selection'


def prepare():
    manifest = json.loads((RUN / 'manifest.json').read_text())
    assert manifest['status'] == 'COMPLETED'
    times = np.array(manifest['steps'])
    assert len(times) == 113 and times[0] == 0 and times[-1] == 1000
    raw = {k: [] for k in ['signal_fc', 'all_is', 'split_a_fc', 'split_b_fc']}
    cubes, records, provenance = [], [], []
    for t in times:
        path = RUN / f'connectome_step_{t:08d}.npz'
        with np.load(path) as z:
            for key in raw:
                raw[key].append(upper(z[key]))
            values = z['activity'][:, 6:14].astype(float).mean(1)
            cube = np.stack([values[z['odor_ids'] == odor] for odor in range(16)])
            np.testing.assert_allclose(correlation(cube.mean(1)), z['signal_fc'], atol=1e-12, equal_nan=True)
            cubes.append(cube)
            records.append(dict(step=int(t), loss=float(z['loss']), accuracy=float(z['accuracy'])))
            nodes = z['node_indices']
        provenance.append(dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    raw = {k: np.asarray(v) for k, v in raw.items()}
    fc, similarity = raw['signal_fc'], raw['all_is']
    full = np.isfinite(fc).all(0) & np.isfinite(similarity).all(0)
    independent = []
    for path in sorted(RUN.glob('independent_step_*.npz')):
        with np.load(path) as z:
            full &= np.isfinite(upper(z['signal_fc']))
            independent.append(dict(step=int(path.stem.rsplit('_', 1)[1]), loss=float(z['loss']), accuracy=float(z['accuracy'])))
        provenance.append(dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for k, record in enumerate(records):
        record.update(mean_abs_fc=float(abs(fc[k, full]).mean()),
                      mean_abs_is=float(abs(similarity[k, full]).mean()),
                      fc_is_pearson_r=float(np.corrcoef(fc[k, full], similarity[k, full])[0, 1]))
    curve = pd.DataFrame(records)
    curve.to_csv(OUT / 'training_source.csv', index=False)
    pd.DataFrame(independent).to_csv(OUT / 'independent_probe_source.csv', index=False)

    mask = full & np.isfinite(raw['split_a_fc']).all(0) & np.isfinite(raw['split_b_fc']).all(0)
    print(f'Bootstrap: {mask.sum()} candidate pairs, {len(times)} snapshots, 200 resamples', flush=True)
    boot = bootstrap_fc(np.asarray(cubes), mask, 5)
    estimable = np.isfinite(boot).all(axis=(0, 1))
    excluded = int((~estimable).sum())
    mask[np.flatnonzero(mask)[~estimable]] = False
    boot = boot[:, :, estimable]
    assert mask.any() and np.isfinite(boot).all()
    delta = boot - boot[0]
    lo, hi = np.quantile(delta, [.025, .975], axis=1)
    f, s = fc[:, mask], similarity[:, mask]
    late = times >= 750
    ref_f, ref_i = (f - f[0])[late].mean(0), (s - s[0])[late].mean(0)
    ref_lo, ref_hi = np.quantile(delta[late].mean(0), [.025, .975], axis=0)
    sign_f, sign_i = np.sign(ref_f), np.sign(ref_i)
    eligible_f = ((abs(ref_f) >= .02)
                  & (np.mean((f-f[0])[late] * sign_f > 0, axis=0) >= .8)
                  & (np.where(sign_f > 0, ref_lo, -ref_hi) > 0))
    eligible_i = ((abs(ref_i) >= .02)
                  & (np.mean((s-s[0])[late] * sign_i > 0, axis=0) >= .8))
    tf, pf = sustained(times, np.where(sign_f > 0, lo, -hi) >= np.maximum(.02, .5*abs(ref_f)), 100)
    ti, pi = sustained(times, (s-s[0])*sign_i >= np.maximum(.02, .5*abs(ref_i)), 100)
    tf[~eligible_f], ti[~eligible_i] = np.nan, np.nan
    both = np.isfinite(tf) & np.isfinite(ti)
    first_f, first_i = both & (tf <= pi), both & (ti <= pf)
    overlap = both & ~first_f & ~first_i
    table = pd.DataFrame(dict(pair_index=np.flatnonzero(mask), late_fc_change=ref_f,
        late_is_change=ref_i, eligible_fc=eligible_f, eligible_is=eligible_i,
        fc_time=tf, fc_previous_time=pf, is_time=ti, is_previous_time=pi,
        both_detected=both, fc_first=first_f, is_first=first_i, overlapping_brackets=overlap))
    table['delay'] = table.is_time - table.fc_time
    table.to_csv(OUT / 'all_pair_timing.csv', index=False)
    joint = table[table.both_detected]
    assert len(joint) and int(first_f.sum()+first_i.sum()+overlap.sum()) == len(joint)
    joint.to_csv(OUT / 'joint_timing.csv', index=False)
    bins = np.arange(-1000, 1050, 50)
    counts, _ = np.histogram(joint.delay, bins)
    assert counts.sum() == len(joint)
    pd.DataFrame(dict(bin_left=bins[:-1], bin_right=bins[1:], count=counts,
        percent=100*counts/len(joint))).to_csv(OUT / 'histogram_source.csv', index=False)

    gains = similarity[-1] - similarity[0]
    selected = table.assign(final_is_increase=gains[table.pair_index.to_numpy(int)]).sort_values(
        ['final_is_increase', 'pair_index'], ascending=[False, True], kind='stable').head(1000).copy()
    ids = selected.pair_index.to_numpy(int)
    assert len(ids) == 1000 and (selected.final_is_increase > 0).all()
    edges = np.r_[0, (times[1:]+times[:-1])/2, 1000]
    kernel = sum(np.exp(-.5*((times[:, None]-centers[None, :])/20)**2)
                 for centers in (times, -times, 2000-times))
    weights = kernel*np.diff(edges)[None, :]
    weights /= weights.sum(1, keepdims=True)
    np.testing.assert_allclose(weights.sum(1), 1)
    smooth = [weights @ a[:, ids] for a in (fc, similarity)]
    normalized = [(a-a.min(0))/np.ptp(a, axis=0) for a in smooth]
    assert all(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1 for a in normalized)
    slope = np.diff(smooth[0], axis=0)/np.diff(times)[:, None]
    rise = times[slope.argmax(0)+1].astype(float)
    rise[slope.max(0) <= 0] = np.nan
    order = np.lexsort((ids, np.where(np.isfinite(rise), rise, np.inf)))
    selected['display_row'] = np.argsort(order)
    selected['display_fc_max_slope_step'] = rise
    tri = np.triu_indices(len(nodes), 1)
    selected['node_i'], selected['node_j'] = nodes[tri[0][ids]], nodes[tri[1][ids]]
    selected.sort_values('display_row').to_csv(OUT / 'heatmap_rows.csv', index=False)
    np.savez_compressed(OUT / 'heatmap_source.npz', steps=times, pair_indices=ids,
        order=order, fc_max_positive_slope_step=rise, normalized_fc=normalized[0],
        normalized_is=normalized[1], raw_fc=fc[:, ids], raw_is=similarity[:, ids],
        smooth_fc=smooth[0], smooth_is=smooth[1], smoothing_weights=weights)
    np.savez_compressed(OUT / 'measurement_intervals.npz', steps=times,
        pair_indices=np.flatnonzero(mask), delta_fc_lower=lo, delta_fc_upper=hi)
    np.savez_compressed(OUT / 'cohort_masks.npz', curve_pairs=full, timing_pairs=mask)
    summary = dict(seed=5, condition='baseline', new_training=False, steps=1000,
        measured_snapshots=len(times), curve_pairs=int(full.sum()), reliable_pairs=int(mask.sum()),
        excluded_bootstrap_undefined_pairs=excluded, jointly_detected=len(joint),
        fc_first=int(first_f.sum()), is_first=int(first_i.sum()), overlap=int(overlap.sum()),
        fc_first_percent=float(100*first_f.sum()/len(joint)), median_delay=float(joint.delay.median()),
        heatmap_pairs=len(ids), heatmap_without_positive_slope=int((~np.isfinite(rise)).sum()),
        final_primary_accuracy=float(curve.accuracy.iloc[-1]),
        final_independent_accuracy=float(independent[-1]['accuracy']),
        source_hashes=provenance)
    (OUT / 'analysis_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'source_hashes'}, indent=2), flush=True)

def curves(fig, area):
    left, bottom, width, height = area
    curve = pd.read_csv(OUT / 'training_source.csv')
    specs = [('loss', 'Classification loss', 'Loss', '#e41a1c'),
             ('accuracy', 'Odor classification accuracy', 'Accuracy (%)', '#9467bd'),
             ('fc_is_pearson_r', 'FC–IS Pearson correlation', 'Pearson r', '#2878b5'),
             ('mean_abs_fc', 'Mean absolute FC', 'Mean |FC|', '#238b57'),
             ('mean_abs_is', 'Mean absolute IS', 'Mean |IS|', '#ff7f0e')]
    gap = .047
    h = (height-4*gap)/5
    for i, (key, title, ylabel, color) in enumerate(specs):
        ax = fig.add_axes([left, bottom+(4-i)*(h+gap), width, h])
        ax.plot(curve.step, curve[key]*(100 if key == 'accuracy' else 1), color=color, lw=1.15)
        ax.set(title=title, ylabel=ylabel, xlim=(0, 1000), xticks=[0, 250, 500, 750, 1000])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.margins(y=.12)
        if key == 'accuracy':
            ax.set(ylim=(0, 102), yticks=[0, 50, 100])
        if i < 4:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('Training steps')

def heatmaps(fig, area, max_step=1000, colorbar_label='Normalized signed value'):
    left, bottom, width, height = area
    with np.load(OUT / 'heatmap_source.npz') as z:
        times, order, boundary = z['steps'], z['order'], z['fc_max_positive_slope_step']
        arrays = [z['normalized_fc'], z['normalized_is']]
    n_pairs = len(order)
    edges = np.r_[times[0], (times[1:]+times[:-1])/2, times[-1]]
    gap, cb_space = .045, .055
    w = (width-gap-cb_space)/2
    for i, (values, title) in enumerate(zip(arrays, ['Functional correlation', 'Input similarity'])):
        ax = fig.add_axes([left+i*(w+gap), bottom, w, height])
        mesh = ax.pcolormesh(edges, np.arange(n_pairs+1), values[:, order].T,
            cmap='RdYlBu_r', vmin=0, vmax=1, rasterized=True, antialiased=False)
        visible_boundary = np.where(boundary[order] <= max_step, boundary[order], np.nan)
        ax.plot(visible_boundary, np.arange(n_pairs)+.5, color='k', lw=.85)
        ax.set(xlim=(0, max_step), ylim=(0, n_pairs),
               xticks=np.arange(0, max_step+1, 50 if max_step <= 350 else (100 if max_step <= 500 else 250)),
               yticks=[0, n_pairs//2, n_pairs], title=title, xlabel='Training steps')
        if i == 0:
            ax.set_ylabel('Selected MBON pairs')
        else:
            ax.tick_params(labelleft=False)
    cax = fig.add_axes([left+2*w+gap+.012, bottom, .012, height])
    cb = fig.colorbar(mesh, cax=cax, ticks=[0, .5, 1])
    cb.solids.set_rasterized(False)
    cb.set_label(colorbar_label, labelpad=3)

def histogram(fig, area, display_range=None):
    ax = fig.add_axes(area)
    h = pd.read_csv(OUT / 'histogram_source.csv')
    stats = json.loads((OUT / 'analysis_summary.json').read_text())
    ax.bar(h.bin_left, h.percent, width=h.bin_right-h.bin_left, align='edge',
           color='#2878b5', edgecolor='white', linewidth=.25)
    ax.axvline(0, color='k', ls='--', lw=.8)
    ax.axvline(stats['median_delay'], color='#e68632', lw=1)
    ax.set(title='FC–IS change timing', xlabel='IS onset − FC onset (steps)',
           ylabel='Jointly detected pairs (%)', xlim=(-1000, 1000), xticks=[-1000, -500, 0, 500, 1000])
    ax.set_ylim(0, h.percent.max()*1.36)
    if display_range is not None:
        delays = pd.read_csv(OUT / 'joint_timing.csv').delay.to_numpy()
        lo, hi = display_range
        left, right = 100*np.mean(delays < lo), 100*np.mean(delays >= hi)
        ax.set(xlim=display_range, xticks=np.arange(np.ceil(lo/200)*200, hi+1, 200))
        ax.set_ylim(0, h.percent.max()*1.48)
        ax.text(.02, .96, f'Outside view: {left+right:.1f}%\n'
                f'Left: {left:.1f}% · Right: {right:.1f}%',
                ha='left', va='top', transform=ax.transAxes, fontsize=6.5, color='.35')
    ax.text(.98, .96, f"FC earlier: {stats['fc_first_percent']:.1f}%\n"
        f"Median: {stats['median_delay']:g} steps\n"
        f"n = {stats['jointly_detected']:,} / {stats['reliable_pairs']:,}",
        ha='right', va='top', transform=ax.transAxes, fontsize=7)

def save(fig, name, expected_images=0):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=400, facecolor='white')
    plt.close(fig)
    tree = ET.parse(OUT / f'{name}.svg')
    ns = '{http://www.w3.org/2000/svg}'
    assert len(tree.findall('.//'+ns+'image')) == expected_images
    assert len(tree.findall('.//'+ns+'text')) > 0
