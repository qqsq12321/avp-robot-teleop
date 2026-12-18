"""Plot AVP wrist and actual robot flange translation and rotation from JSONL."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt


def vectors(samples, field):
    return np.array([sample[field] if sample.get(field) is not None else [np.nan] * 3
                     for sample in samples], dtype=float)


def has_data(trace):
    return np.isfinite(trace).all(axis=1).any()


def relative_position(samples, segments, flange_xyz):
    wrist = vectors(samples, 'wrist_delta_m_in_base')
    if not any('wrist_delta_m_in_base' in sample for sample in samples):
        # Older logs retain the scaled target, from which the base axes can be recovered.
        scale = np.array([sample.get('position_scale', np.nan) for sample in samples], dtype=float)[:, None]
        np.divide(vectors(samples, 'target_tcp_delta_m'), scale, out=wrist, where=scale > 0)
    if not has_data(wrist):
        return wrist, vectors(samples, 'actual_flange_delta_m')

    flange = vectors(samples, 'actual_flange_delta_m')
    if not any('actual_flange_delta_m' in sample for sample in samples):
        # Legacy feedback has no exact alignment pose; use the first paired sample.
        for segment in segments:
            wrist_part = wrist[segment]
            flange_part = flange_xyz[segment]
            valid = np.flatnonzero(np.isfinite(wrist_part).all(axis=1)
                                   & np.isfinite(flange_part).all(axis=1))
            if valid.size:
                start = segment.start + valid[0]
                flange[start:segment.stop] = flange_xyz[start:segment.stop] - flange_xyz[start]
    return wrist, flange


def plot_comparison(output, title, times, traces, labels, unit, segments, paused_edges):
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, layout='constrained')
    fig.suptitle(title)
    for trace, label, style, color in zip(traces, labels, ('--', '-'), ('#2563b5', '#d05a17')):
        components = np.column_stack((trace, np.linalg.norm(trace, axis=1)))
        for component, ax in enumerate(axes):
            for i, segment in enumerate(segments):
                ax.plot(times[segment], components[segment, component], style, color=color,
                        label=label if i == 0 else None)
    for axis, label in zip(axes, ('X', 'Y', 'Z', 'Magnitude')):
        for i, (begin, end) in enumerate(paused_edges):
            axis.axvspan(times[begin], times[min(end, len(times) - 1)], color='#a9aeb6', alpha=.25,
                         label='Paused' if i == 0 else None)
        axis.set_ylabel(f'{label} ({unit})')
        axis.grid(alpha=.25)
    axes[0].legend(loc='lower center', bbox_to_anchor=(.5, 1), ncols=3)
    axes[-1].set_xlabel('Time since recording start (s)')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='Motion JSONL from --record-motion')
    parser.add_argument('--arm-side', choices=('left', 'right'), help='Choose a side from a dual-arm log')
    parser.add_argument('--output-dir', type=Path, help='Defaults to the directory beside the log')
    args = parser.parse_args()
    with args.log.open(encoding='utf-8') as stream:
        samples = [json.loads(line) for line in stream if line.strip()]
    if not samples:
        parser.error('The motion log is empty')
    if args.arm_side is not None:
        samples = [sample for sample in samples if sample.get('arm_side') == args.arm_side]
        if not samples:
            parser.error(f'The log has no samples for the {args.arm_side} arm')
    elif any('arm_side' in sample for sample in samples):
        parser.error('Dual-arm logs require --arm-side left or --arm-side right')
    stem = args.log.stem if args.arm_side is None else f'{args.log.stem}_{args.arm_side}'

    times = np.array([sample['t'] - samples[0]['t'] for sample in samples])
    splits = [0] + [i for i, sample in enumerate(samples[1:], 1) if sample.get('aligned')]
    segments = [slice(start, end) for start, end in zip(splits, splits[1:] + [len(samples)])]
    pauses = [sample.get('state') == 'paused' for sample in samples]
    paused_edges = np.flatnonzero(np.diff([False, *pauses, False])).reshape(-1, 2)
    absolute = (vectors(samples, 'wrist_xyz_m'), vectors(samples, 'actual_flange_xyz_m'))
    relative = relative_position(samples, segments, absolute[1])
    rotation = (vectors(samples, 'wrist_delta_rotvec_deg_in_base'),
                vectors(samples, 'actual_flange_delta_rotvec_deg'))
    output_dir = args.output_dir or args.log.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = (
        ('absolute', 'Absolute position in each source frame', absolute,
         ('AVP wrist (AVP world)', 'Actual flange (robot base)'), 'm', [slice(0, len(samples))]),
        ('relative', 'Displacement from alignment in robot base axes', tuple(100 * v for v in relative),
         ('AVP wrist (unscaled)', 'Actual flange'), 'cm', segments),
        ('rotation', 'Relative rotation vector in robot base axes', rotation,
         ('AVP wrist (unscaled)', 'Actual flange'), 'deg', segments),
    )
    for suffix, title, traces, labels, unit, slices in plots:
        if all(has_data(trace) for trace in traces):
            path = output_dir / f'{stem}_wrist_{suffix}.png'
            plot_comparison(path, title, times, traces, labels, unit, slices, paused_edges)
        else:
            print(f'Skipped {suffix}: motion log has no usable input/feedback pair')


if __name__ == '__main__':
    main()
