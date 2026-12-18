"""
Hierarchical Split Violin Plot Generator
=========================================
Creates a custom violin plot with nested splits with outlines and styled inner marks.

Author: Custom implementation (with outlines and styled quartiles)
Date: 2026

Note: This was generated using Perplexity and verified by [ollie-d]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde


class HierarchicalSplitViolin:
    """Custom violin plot generator with hierarchical splits."""

    def __init__(
        self,
        data,
        x,
        y,
        hue,
        split_by,
        ax=None,
        gap=0.1,
        pair_gap=0.05,
        width=0.35,
        colors=None,
        outline_colors=None,
        alpha=0.9,
        inner='quart',
        cut=0.0,
        gridsize=100,
        bw_method='scott',
        bw_adjust=1.0,
        clip_to_data=True,
        legend_labels=None,
    ):
        """
        Parameters
        ----------
        colors : dict, optional
            Fill color mapping as {(split_value, hue_value): color_string}
        outline_colors : dict, optional
            Outline color mapping as {(split_value, hue_value): color_string}
            If None, uses colors dict.
        legend_labels : dict, optional
            Custom legend labels as {(hue_value, split_value): label_string}
        """
        self.data = data
        self.x = x
        self.y = y
        self.hue = hue
        self.split_by = split_by
        self.ax = ax if ax is not None else plt.gca()
        self.gap = gap
        self.pair_gap = pair_gap
        self.width = width
        self.alpha = alpha
        self.inner = inner
        self.cut = cut
        self.gridsize = gridsize
        self.bw_method = bw_method
        self.bw_adjust = bw_adjust
        self.clip_to_data = clip_to_data
        self.legend_labels = legend_labels if legend_labels is not None else {}

        self.x_levels = sorted(data[x].unique())
        self.hue_levels = sorted(data[hue].unique())
        self.split_levels = sorted(data[split_by].unique())

        self.n_x = len(self.x_levels)
        self.n_hue = len(self.hue_levels)
        self.n_split = len(self.split_levels)

        if colors is None:
            default_hue_colors = {
                self.hue_levels[0]: '#1f77b4',
                self.hue_levels[1]: '#ff7f0e' if len(self.hue_levels) > 1 else '#1f77b4',
            }
            colors = {}
            for split_val in self.split_levels:
                for hue_val in self.hue_levels:
                    colors[(split_val, hue_val)] = default_hue_colors[hue_val]
        
        self.colors = colors

        # Outline colors: default to colors if not specified
        if outline_colors is None:
            outline_colors = colors.copy()
        self.outline_colors = outline_colors

    def get_kde(self, values):
        values = values.dropna().values
        if len(values) < 2:
            return np.zeros(self.gridsize), np.linspace(0, 1, self.gridsize)

        kde = gaussian_kde(values, bw_method=self.bw_method)
        kde.set_bandwidth(kde.factor * self.bw_adjust)

        data_min, data_max = values.min(), values.max()
        data_range = data_max - data_min if data_max > data_min else 1.0

        extension = self.cut * kde.factor * data_range

        y_low = data_min - extension
        y_high = data_max + extension
        y_grid = np.linspace(y_low, y_high, self.gridsize)
        density = kde(y_grid)

        if self.clip_to_data:
            mask = (y_grid >= data_min) & (y_grid <= data_max)
            y_grid = y_grid[mask]
            density = density[mask]

        return density, y_grid

    def plot(self):
        legend_handles = {}

        for i, x_val in enumerate(self.x_levels):
            main_pos = i

            split_positions = [
                main_pos - (self.gap / 2 + self.width / 2),
                main_pos + (self.gap / 2 + self.width / 2),
            ]

            for split_idx, (split_pos, split_val) in enumerate(
                zip(split_positions, self.split_levels)
            ):
                for hue_idx, hue_val in enumerate(self.hue_levels):
                    side = -1 if hue_idx == 0 else 1

                    mask = (
                        (self.data[self.x] == x_val)
                        & (self.data[self.hue] == hue_val)
                        & (self.data[self.split_by] == split_val)
                    )
                    subset = self.data[mask][self.y]

                    density, y_grid = self.get_kde(subset)
                    if density.max() <= 0 or len(y_grid) == 0:
                        continue

                    density = density / density.max() * (self.width / 2)

                    if side == -1:
                        x_edge = split_pos - density
                        x_center = np.full_like(y_grid, split_pos)
                    else:
                        x_edge = split_pos + density
                        x_center = np.full_like(y_grid, split_pos)

                    fill_color = self.colors[(split_val, hue_val)]
                    outline_color = self.outline_colors[(split_val, hue_val)]
                    
                    if split_idx == 0:
                        alpha_use = self.alpha
                        label_suffix = '_dark'
                    else:
                        alpha_use = self.alpha * 0.6
                        label_suffix = '_light'

                    # Filled violin with outline
                    self.ax.fill_betweenx(
                        y_grid,
                        x_center,
                        x_edge,
                        facecolor=fill_color,
                        edgecolor=outline_color,
                        linewidth=1.5,
                        alpha=alpha_use,
                    )

                    label_key = f"{hue_val}_{split_val}{label_suffix}"
                    if label_key not in legend_handles:
                        custom_key = (hue_val, split_val)
                        if custom_key in self.legend_labels:
                            label_text = self.legend_labels[custom_key]
                        else:
                            label_text = f"{hue_val} ({self.split_by}={split_val})"
                        
                        legend_handles[label_key] = mpatches.Patch(
                            facecolor=fill_color,
                            alpha=alpha_use,
                            label=label_text,
                        )

                    if self.inner and len(subset) > 0:
                        self._add_inner(subset, split_pos, side, y_grid, outline_color)

        self._configure_axes()
        self._add_legend(legend_handles)

    def _add_inner(self, values, position, side, y_grid, outline_color):
        values = values.dropna().values
        if len(values) == 0:
            return

        linewidth = 1.5

        if self.inner == 'quart':
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            qs = [q1, median, q3]
            inner_width = self.width / 4
            
            for idx, q in enumerate(qs):
                # Median = dashed, Q1/Q3 = dotted
                if idx == 1:  # median
                    linestyle = '--'
                else:  # Q1, Q3
                    linestyle = ':'
                
                if side == -1:
                    self.ax.plot(
                        [position - inner_width, position],
                        [q, q],
                        color=outline_color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        zorder=10,
                    )
                else:
                    self.ax.plot(
                        [position, position + inner_width],
                        [q, q],
                        color=outline_color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        zorder=10,
                    )

        elif self.inner == 'box':
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            iqr = q3 - q1
            whisker_low = max(values.min(), q1 - 1.5 * iqr)
            whisker_high = min(values.max(), q3 + 1.5 * iqr)
            box_width = self.width / 6

            if side == -1:
                self.ax.plot(
                    [position - box_width, position],
                    [whisker_low, whisker_low],
                    color=outline_color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position - box_width, position],
                    [whisker_high, whisker_high],
                    color=outline_color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position - box_width / 2, position - box_width / 2],
                    [whisker_low, whisker_high],
                    color=outline_color,
                    linewidth=linewidth,
                )
                rect = mpatches.Rectangle(
                    (position - box_width, q1),
                    box_width,
                    q3 - q1,
                    fill=False,
                    edgecolor=outline_color,
                    linewidth=linewidth,
                )
                self.ax.add_patch(rect)
                self.ax.plot(
                    [position - box_width, position],
                    [median, median],
                    color=outline_color,
                    linewidth=linewidth * 2,
                    linestyle='--',
                )
            else:
                self.ax.plot(
                    [position, position + box_width],
                    [whisker_low, whisker_low],
                    color=outline_color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position, position + box_width],
                    [whisker_high, whisker_high],
                    color=outline_color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position + box_width / 2, position + box_width / 2],
                    [whisker_low, whisker_high],
                    color=outline_color,
                    linewidth=linewidth,
                )
                rect = mpatches.Rectangle(
                    (position, q1),
                    box_width,
                    q3 - q1,
                    fill=False,
                    edgecolor=outline_color,
                    linewidth=linewidth,
                )
                self.ax.add_patch(rect)
                self.ax.plot(
                    [position, position + box_width],
                    [median, median],
                    color=outline_color,
                    linewidth=linewidth * 2,
                    linestyle='--',
                )

    def _configure_axes(self):
        self.ax.set_xticks(range(self.n_x))
        self.ax.set_xticklabels([str(x) for x in self.x_levels])
        self.ax.yaxis.grid(True, alpha=0.3)
        self.ax.set_axisbelow(True)
        self.ax.set_xlabel(self.x)
        self.ax.set_ylabel(self.y)

    def _add_legend(self, handles_dict):
        handles = list(handles_dict.values())
        if handles:
            self.ax.legend(handles=handles, loc='best', framealpha=0.9)


def create_hierarchical_split_violin(
    data,
    x,
    y,
    hue,
    split_by,
    ax=None,
    figsize=None,
    gap=0.1,
    width=0.35,
    colors=None,
    outline_colors=None,
    cut=0.0,
    bw_adjust=1.0,
    clip_to_data=True,
    legend_labels=None,
    **kwargs,
):
    """
    Convenience function to create a hierarchical split violin plot.
    
    Parameters
    ----------
    figsize : tuple or list, optional
        Figure size as (width, height). Only used if ax=None.
    colors : dict, optional
        Fill color mapping as {(split_value, hue_value): color_string}
    outline_colors : dict, optional
        Outline color mapping as {(split_value, hue_value): color_string}
        If None, uses colors dict.
    legend_labels : dict, optional
        Custom legend labels as {(hue_value, split_value): label_string}
    """
    if ax is None:
        if figsize is None:
            figsize = (12, 6)
        fig, ax = plt.subplots(figsize=figsize)

    plotter = HierarchicalSplitViolin(
        data,
        x,
        y,
        hue,
        split_by,
        ax=ax,
        gap=gap,
        width=width,
        colors=colors,
        outline_colors=outline_colors,
        cut=cut,
        bw_adjust=bw_adjust,
        clip_to_data=clip_to_data,
        legend_labels=legend_labels,
        **kwargs,
    )
    plotter.plot()
    return ax


if __name__ == '__main__':
    np.random.seed(42)

    subjects = [f'S{i}' for i in range(1, 4)]
    amps = ['bv', 'cy']
    bin_vals = [1, 2]

    records = []
    for sid in subjects:
        for amp in amps:
            for bin_val in bin_vals:
                n_samples = 50
                base_mean = 100 + (0 if amp == 'bv' else 20)
                base_mean += 5 if bin_val == 2 else 0
                values = np.random.normal(base_mean, 15, n_samples)
                for val in values:
                    records.append(
                        {'sid': sid, 'amp': amp, 'bin': bin_val, 'wm': val}
                    )

    df = pd.DataFrame(records)

    colors = {
        (1, 'bv'): '#1f77b4',
        (1, 'cy'): '#ff0000',
        (2, 'bv'): '#20b2aa',
        (2, 'cy'): '#ffc0cb',
    }

    outline_colors = {
        (1, 'bv'): '#000080',      # dark blue
        (1, 'cy'): '#8b0000',      # dark red
        (2, 'bv'): '#008b8b',      # dark teal
        (2, 'cy'): '#8b0a50',      # dark pink
    }

    legend_labels = {
        ('bv', 1): 'BV Bin 1',
        ('cy', 1): 'CY Bin 1',
        ('bv', 2): 'BV Bin 2',
        ('cy', 2): 'CY Bin 2',
    }

    create_hierarchical_split_violin(
        df,
        x='sid',
        y='wm',
        hue='amp',
        split_by='bin',
        gap=0.05,
        figsize=[16, 8],
        colors=colors,
        outline_colors=outline_colors,
        legend_labels=legend_labels,
        inner='quart',
        cut=-3.6,
        bw_adjust=0.8,
        clip_to_data=False,
    )

    plt.tight_layout()
    plt.show()