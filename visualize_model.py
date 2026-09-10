"""Visualize a saved model: learned policy (phase planes) + weight matrices.

Usage:
    uv run python visualize_model.py 45kGOLD
    uv run python visualize_model.py 45kGOLD --out /tmp/gold.png
"""
import argparse
import datetime
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from Genetics.birdnetclass import INV_8, INV_144, INV_200, sigmoid
from main_flappy_bird import MAX_FALL_SPEED, PIPE_SPACING, load_model, models_dir

# Diverging ramp: blue <-> red poles, neutral gray midpoint, lightness-matched arms
# (OKLCH L mirrors to within 0.01 per step, monotone through the midpoint).
DIVERGING = LinearSegmentedColormap.from_list('fbml_div', [
    '#0d366b', '#1c5cab', '#3987e5', '#86b6ef', '#cde2fb',
    '#f0efec',
    '#fbd5d4', '#f0908e', '#e34948', '#a82322', '#6b1211',
])

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED = '#898781'
AXIS = '#c3c2b7'

DY_RANGE = 1.0 / INV_200          # dy saturates the input encoding beyond +/-200
DX_SLICES = [240, 140, 40]        # far -> near, in pixels to the pipe
GRID = 240                        # samples per phase-plane axis
ANNOTATE_MAX_CELLS = 60           # annotate weight cells only while they stay readable

INPUT_LABELS = {
    3: ['dx', 'dy', 'vel'],
    5: ['dx1', 'dy1', 'dx2', 'dy2', 'vel'],
}


def forward(tensors, X):
    """Batched forward pass. X is (n_inputs, n_samples); returns (n_samples,)."""
    for tensor in tensors:
        X = sigmoid(tensor.dot(X))
    return X[0]


def policy_grid(tensors, n_inputs, dx1):
    """Flap probability over the (dy, velocity) state plane at a fixed pipe distance."""
    vel = np.linspace(-MAX_FALL_SPEED, MAX_FALL_SPEED, GRID)
    dy = np.linspace(-DY_RANGE, DY_RANGE, GRID)
    VEL, DY = np.meshgrid(vel, dy)

    rows = [
        np.full(VEL.size, (dx1 - 144) * INV_144),
        DY.ravel() * INV_200,
    ]
    if n_inputs == 5:
        # Second pipe sits one spacing further out, its gap assumed centered.
        rows.append(np.full(VEL.size, (dx1 + PIPE_SPACING - 144) * INV_144))
        rows.append(np.zeros(VEL.size))
    rows.append(VEL.ravel() * INV_8)

    return vel, dy, forward(tensors, np.array(rows)).reshape(VEL.shape)


def sort_by_influence(tensors):
    """Order hidden units by outgoing weight, so the output's drivers read first.

    Returns the reordered tensors and the original unit indices, so labels keep
    pointing at the rows as they are stored in the .npz.
    """
    if len(tensors) != 2:
        return tensors, [list(range(t.shape[0])) for t in tensors]
    order = np.argsort(tensors[1][0])[::-1]
    return [tensors[0][order], tensors[1][:, order]], [list(order), [0]]


def draw_phase_plane(ax, grid, dx1, norm, show_ylabels):
    vel, dy, Z = grid
    im = ax.imshow(Z, extent=[vel[0], vel[-1], dy[0], dy[-1]], origin='lower',
                   aspect='auto', cmap=DIVERGING, norm=norm, interpolation='bilinear')
    ax.contour(vel, dy, Z, levels=[0.5], colors=[INK], linewidths=1.4)

    ax.invert_yaxis()  # dy > 0 means the bird sits below the gap -> draw it low
    ax.set_title(f'{dx1} px to pipe', fontsize=10, color=INK, pad=8)
    ax.set_xlabel('velocity  (up \u2190  \u2192 falling)', fontsize=9, color=INK_SECONDARY)
    ax.set_yticks([-DY_RANGE, 0, DY_RANGE])
    # Only the leftmost panel carries y labels; repeating them collides with the x ticks.
    ax.set_yticklabels(['above gap', 'centred', 'below gap'] if show_ylabels else [],
                       fontsize=8)
    style_axes(ax)
    return im


def draw_weights(ax, matrix, xlabels, ylabels, cmap, norm, title):
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect='auto')
    ax.set_title(title, fontsize=10, color=INK, pad=8)
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)

    if matrix.size <= ANNOTATE_MAX_CELLS:
        for (row, col), value in np.ndenumerate(matrix):
            # White ink on the dark ends of the ramp, primary ink through the middle.
            shade = INK if abs(norm(value) - 0.5) < 0.32 else '#ffffff'
            ax.text(col, row, f'{value:.2f}', ha='center', va='center',
                    fontsize=7, color=shade)
    style_axes(ax)
    return im


def style_axes(ax):
    for spine in ax.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.6)
    ax.tick_params(colors=INK_MUTED, length=0, labelcolor=INK_SECONDARY)


def build_figure(name, tensors, n_inputs, structure):
    fig = plt.figure(figsize=(13, 8.4), facecolor=SURFACE)
    gs = fig.add_gridspec(
        2, len(DX_SLICES) + 1,
        height_ratios=[1, 0.95], width_ratios=[1] * len(DX_SLICES) + [0.05],
        hspace=0.42, wspace=0.28, left=0.10, right=0.93, top=0.86, bottom=0.08,
    )

    fig.suptitle(f'{name}    {"→".join(str(n) for n in structure)}',
                 fontsize=15, color=INK, x=0.06, ha='left', y=0.955)
    fig.text(0.06, 0.905, 'Learned policy over the (offset, velocity) state plane, '
             'and the weights behind it', fontsize=10, color=INK_SECONDARY, ha='left')

    grids = [policy_grid(tensors, n_inputs, dx1) for dx1 in DX_SLICES]
    # A bias-free all-sigmoid net rides close to 0.5, so a flat 0-1 ramp renders blank.
    # Stretch to the observed range, keeping 0.5 on the neutral midpoint.
    low = min(Z.min() for _, _, Z in grids)
    high = max(Z.max() for _, _, Z in grids)
    low, high = min(low, 0.5 - 1e-3), max(high, 0.5 + 1e-3)
    norm = TwoSlopeNorm(vcenter=0.5, vmin=low, vmax=high)

    for i, (grid, dx1) in enumerate(zip(grids, DX_SLICES)):
        ax = fig.add_subplot(gs[0, i])
        im = draw_phase_plane(ax, grid, dx1, norm, show_ylabels=(i == 0))
        if i == 0:
            ax.set_ylabel('offset to gap centre', fontsize=9, color=INK_SECONDARY)
    cbar = fig.colorbar(im, cax=fig.add_subplot(gs[0, -1]), ticks=[low, 0.5, high])
    cbar.ax.set_yticklabels([f'glide\n{low:.3f}', 'boundary\n0.500', f'flap\n{high:.3f}'],
                            fontsize=8)
    cbar.set_label('network output', fontsize=9, color=INK_SECONDARY)
    style_colorbar(cbar)

    sorted_tensors, unit_order = sort_by_influence(tensors)
    limit = max(abs(t).max() for t in sorted_tensors)
    norm = Normalize(-limit, limit)
    widths = [t.shape[1] if t.shape[0] > 1 else 1 for t in sorted_tensors]
    inner = gs[1, :-1].subgridspec(1, len(sorted_tensors), width_ratios=widths, wspace=0.22)

    for i, tensor in enumerate(sorted_tensors):
        ax = fig.add_subplot(inner[0, i])
        # Labels carry the unit's index in the .npz, not its sorted position.
        rows = [f'h{j}' for j in unit_order[i]]
        xlabels = INPUT_LABELS[n_inputs] if i == 0 else [f'h{j}' for j in unit_order[i - 1]]

        if tensor.shape[0] == 1:  # final layer reads as a column beside its inputs
            im = draw_weights(ax, tensor.T, ['out'], xlabels, DIVERGING, norm,
                              f'layer {i + 1} → output')
        else:
            im = draw_weights(ax, tensor, xlabels, rows, DIVERGING, norm,
                              f'layer {i + 1}' if i else 'inputs → hidden')

    cbar = fig.colorbar(im, cax=fig.add_subplot(gs[1, -1]), ticks=[-limit, 0, limit])
    cbar.ax.set_yticklabels([f'{-limit:.1f}', '0', f'{limit:.1f}'], fontsize=8)
    cbar.set_label('weight', fontsize=9, color=INK_SECONDARY)
    style_colorbar(cbar)
    return fig


def style_colorbar(cbar):
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_MUTED, length=0, labelcolor=INK_SECONDARY)


def print_table(name, tensors, n_inputs, structure):
    """Every value in the figure, reachable without reading colour."""
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print(f'{name}  structure {"->".join(str(n) for n in structure)}  '
          f'({sum(t.size for t in tensors)} weights, no biases)')
    for i, tensor in enumerate(tensors):
        print(f'\nlayer {i + 1}  {tensor.shape}  (rows = outputs, cols = inputs)')
        if i == 0:
            print('  cols:', '  '.join(INPUT_LABELS[n_inputs]))
        print(tensor)

    for dx1 in DX_SLICES:
        _, dy, Z = policy_grid(tensors, n_inputs, dx1)
        print(f'\noutput range [{Z.min():.3f}, {Z.max():.3f}] '
              f'- margin {max(Z.max() - 0.5, 0.5 - Z.min()):.3f} either side of the threshold')
        flapping = Z > 0.5
        print(f'\ndx={dx1}px: flaps over {flapping.mean():>6.1%} of the state plane', end='')
        if flapping.any() and not flapping.all():
            # Where the boundary sits at zero velocity, in pixels of offset.
            column = Z[:, Z.shape[1] // 2]
            crossings = np.where(np.diff(column > 0.5))[0]
            if crossings.size:
                print(f', boundary at offset {dy[crossings[0]]:+.0f}px (at zero velocity)', end='')
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='model name, without the .npz extension')
    parser.add_argument('--out', help='output PNG path (default: outputs/YYYY-MM-DD/<model>_weights.png)')
    args = parser.parse_args()

    try:
        tensors = load_model(args.model).tensors
    except FileNotFoundError:
        raise SystemExit(f'No model named {args.model!r} in {models_dir}/')
    except KeyError:
        raise SystemExit(f'{args.model}: not a saved model - no arr_N layer tensors '
                         f'(raw recovery dumps like EXTRACTED_* are not supported)')
    if any(t.ndim != 2 for t in tensors):
        raise SystemExit(f'{args.model}: not a layer-tensor model '
                         f'(shapes {[t.shape for t in tensors]})')

    n_inputs = tensors[0].shape[1]
    if n_inputs not in INPUT_LABELS:
        raise SystemExit(f'{args.model}: unsupported input size {n_inputs}')
    structure = [n_inputs] + [t.shape[0] for t in tensors]

    print_table(args.model, tensors, n_inputs, structure)

    # Matches the outputs/YYYY-MM-DD/ layout the training run already writes into.
    out = args.out or os.path.join(
        os.path.dirname(__file__), 'outputs',
        datetime.datetime.now().strftime('%Y-%m-%d'), f'{args.model}_weights.png')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    fig = build_figure(args.model, tensors, n_inputs, structure)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()
