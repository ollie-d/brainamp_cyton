"""
Hierarchical Split Violin Plot Generator
=========================================
Creates a custom violin plot with nested splits:
  [bv_false|cy_false]  [bv_true|cy_true]
  [subtick1_sid1]      [subtick2_sid1]
         [tick_sid1]

Author: Custom implementation (original layout + fill fix)
Date: 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde


class HierarchicalSplitViolin:
    """
    A custom violin plot generator that creates hierarchical splits
    for nested categorical variables.
    """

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
        alpha=0.7,
        inner="quart",
        cut=2.0,
        gridsize=100,
        bw_method="scott",
        bw_adjust=1.0,
    ):
        """
        Parameters
        ----------
        data : DataFrame
            Long-form dataframe
        x : str
            Column name for subject/grouping variable (e.g., 'sid')
        y : str
            Column name for the measurement variable (e.g., 'wm')
        hue : str
            Column name for the primary hue variable (e.g., 'amp')
        split_by : str
            Column name for the secondary split variable (e.g., 'detrended')
        ax : matplotlib Axes, optional
            Axes to draw on. If None, uses current axes.
        gap : float
            Gap between the two sub-groups (detrended False vs True)
        pair_gap : float
            Gap within each split pair (between left and right halves) [currently unused]
        width : float
            Width of each violin pair
        colors : dict, optional
            Color mapping for hue levels. If None, uses blue/orange.
            Expected format: {hue_value: color_string}
        alpha : float
            Transparency of violin patches
        inner : str
            Type of inner plot: 'quart' (quartiles), 'box', or None
        cut : float
            Distance in bandwidth units to extend KDE past extremes
        gridsize : int
            Number of points for KDE evaluation
        bw_method : str
            Bandwidth method ('scott' or 'silverman')
        bw_adjust : float
            Bandwidth adjustment factor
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

        # Default colors: blue for first hue level, orange for second
        if colors is None:
            hue_levels = sorted(data[hue].unique())
            colors = {
                hue_levels[0]: "#1f77b4",  # blue
                hue_levels[1]: "#ff7f0e" if len(hue_levels) > 1 else "#1f77b4",
            }
        self.colors = colors

        # Get unique levels
        self.x_levels = sorted(data[x].unique())
        self.hue_levels = sorted(data[hue].unique())
        self.split_levels = sorted(data[split_by].unique())

        self.n_x = len(self.x_levels)
        self.n_hue = len(self.hue_levels)
        self.n_split = len(self.split_levels)

    def get_kde(self, values):
        """
        Compute KDE for a dataset.
        """
        values = values.dropna().values
        if len(values) < 2:
            return np.zeros(self.gridsize), np.linspace(0, 1, self.gridsize)

        kde = gaussian_kde(values, bw_method=self.bw_method)
        # Adjust bandwidth
        kde.set_bandwidth(kde.factor * self.bw_adjust)

        data_min, data_max = values.min(), values.max()
        data_range = data_max - data_min if data_max > data_min else 1
        extension = self.cut * kde.factor * data_range

        y_grid = np.linspace(data_min - extension, data_max + extension, self.gridsize)
        y_eval = kde(y_grid)

        return y_eval, y_grid

    def plot(self):
        """
        Generate the hierarchical split violin plot.
        """
        legend_handles = {}

        for i, x_val in enumerate(self.x_levels):
            # Position of this subject group
            main_pos = i

            # Two sub-positions: one for each split level
            split_positions = [
                main_pos - (self.gap / 2 + self.width / 2),
                main_pos + (self.gap / 2 + self.width / 2),
            ]

            for split_idx, (split_pos, split_val) in enumerate(
                zip(split_positions, self.split_levels)
            ):
                # Within each split position, place two violins side-by-side (left/right halves)
                for hue_idx, hue_val in enumerate(self.hue_levels):
                    # Determine which side (left = negative, right = positive)
                    side = -1 if hue_idx == 0 else 1

                    # Get data for this group
                    mask = (
                        (self.data[self.x] == x_val)
                        & (self.data[self.hue] == hue_val)
                        & (self.data[self.split_by] == split_val)
                    )
                    subset = self.data[mask][self.y]

                    # Get KDE
                    density, y_grid = self.get_kde(subset)

                    # Normalize density
                    if density.max() > 0:
                        density = density / density.max() * (self.width / 2)

                    # Create x coordinates for the violin
                    if side == -1:  # Left half
                        x_edge = split_pos - density
                        x_center = np.full_like(y_grid, split_pos)
                    else:  # Right half
                        x_edge = split_pos + density
                        x_center = np.full_like(y_grid, split_pos)

                    # Get color
                    color = self.colors[hue_val]
                    # Adjust saturation: darker for False, lighter for True
                    if split_val in (False, "False", 0):
                        alpha_use = self.alpha
                        label_suffix = "_dark"
                        split_label = "False"
                    else:
                        alpha_use = self.alpha * 0.6
                        label_suffix = "_light"
                        split_label = "True"

                    # FILLED HALF-VIOLIN via fill_betweenx
                    self.ax.fill_betweenx(
                        y_grid,
                        x_center,
                        x_edge,
                        facecolor=color,
                        edgecolor=color,
                        linewidth=0.5,
                        alpha=alpha_use,
                    )

                    # Store for legend (only one entry per hue+split tone)
                    label_key = f"{hue_val}{label_suffix}"
                    if label_key not in legend_handles:
                        legend_handles[label_key] = mpatches.Patch(
                            facecolor=color,
                            alpha=alpha_use,
                            label=f"{hue_val} (detrended={split_label})",
                        )

                    # Add inner representation (quartiles, etc.)
                    if self.inner and len(subset) > 0:
                        self._add_inner(subset, split_pos, side, y_grid, hue_val, split_val)

        # Set up axes
        self._configure_axes()

        # Add legend
        self._add_legend(legend_handles)

    def _add_inner(self, values, position, side, y_grid, hue_val, split_val):
        """
        Add inner representation (quartiles, etc.) to the violin.
        """
        values = values.dropna().values
        if len(values) == 0:
            return

        color = self.colors[hue_val]
        linewidth = 1.0

        if self.inner == "quart":
            # Plot quartiles
            quartiles = np.percentile(values, [25, 50, 75])
            for q in quartiles:
                width_at_q = self.width / 4  # small width for lines
                if side == -1:
                    self.ax.plot(
                        [position - width_at_q, position],
                        [q, q],
                        color=color,
                        linewidth=linewidth,
                        zorder=10,
                    )
                else:
                    self.ax.plot(
                        [position, position + width_at_q],
                        [q, q],
                        color=color,
                        linewidth=linewidth,
                        zorder=10,
                    )

        elif self.inner == "box":
            # Mini box plot
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            iqr = q3 - q1
            whisker_low = max(values.min(), q1 - 1.5 * iqr)
            whisker_high = min(values.max(), q3 + 1.5 * iqr)

            box_width = self.width / 6

            if side == -1:
                # Left side
                self.ax.plot(
                    [position - box_width, position],
                    [whisker_low, whisker_low],
                    color=color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position - box_width, position],
                    [whisker_high, whisker_high],
                    color=color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position - box_width / 2, position - box_width / 2],
                    [whisker_low, whisker_high],
                    color=color,
                    linewidth=linewidth,
                )
                rect = mpatches.Rectangle(
                    (position - box_width, q1),
                    box_width,
                    q3 - q1,
                    fill=False,
                    edgecolor=color,
                    linewidth=linewidth,
                )
                self.ax.add_patch(rect)
                self.ax.plot(
                    [position - box_width, position],
                    [median, median],
                    color=color,
                    linewidth=linewidth * 2,
                )
            else:
                # Right side
                self.ax.plot(
                    [position, position + box_width],
                    [whisker_low, whisker_low],
                    color=color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position, position + box_width],
                    [whisker_high, whisker_high],
                    color=color,
                    linewidth=linewidth,
                )
                self.ax.plot(
                    [position + box_width / 2, position + box_width / 2],
                    [whisker_low, whisker_high],
                    color=color,
                    linewidth=linewidth,
                )
                rect = mpatches.Rectangle(
                    (position, q1),
                    box_width,
                    q3 - q1,
                    fill=False,
                    edgecolor=color,
                    linewidth=linewidth,
                )
                self.ax.add_patch(rect)
                self.ax.plot(
                    [position, position + box_width],
                    [median, median],
                    color=color,
                    linewidth=linewidth * 2,
                )

    def _configure_axes(self):
        """
        Configure axis ticks and labels.
        """
        self.ax.set_xticks(range(self.n_x))
        self.ax.set_xticklabels([str(x) for x in self.x_levels])

        # Add grid
        self.ax.yaxis.grid(True, alpha=0.3)
        self.ax.set_axisbelow(True)

        # Labels
        self.ax.set_xlabel(self.x)
        self.ax.set_ylabel(self.y)

    def _add_legend(self, handles_dict):
        """
        Add legend with hue and split information.
        """
        handles = list(handles_dict.values())
        if handles:
            self.ax.legend(handles=handles, loc="best", framealpha=0.9)


def create_hierarchical_split_violin(
    data,
    x,
    y,
    hue,
    split_by,
    ax=None,
    gap=0.1,
    width=0.35,
    colors=None,
    figsize=(12,4),
    **kwargs,
):
    """
    Convenience function to create a hierarchical split violin plot.
    """
    if ax is None:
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
        **kwargs,
    )
    plotter.plot()

    return ax
