"""
Hierarchical Split Violin Plot Generator
=========================================
Creates a custom violin plot with nested splits:
  [bv_false|cy_false]  [bv_true|cy_true]
  [subtick1_sid1]      [subtick2_sid1]
         [tick_sid1]

Author: Custom implementation (layout + fill fix + tighter tails)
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
        cut=0.0,
        gridsize=100,
        bw_method="scott",
        bw_adjust=1.0,
        clip_to_data=True,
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
            (Reserved for future) gap within each split pair
        width : float
            Width of each violin pair
        colors : dict, optional
            Color mapping for hue levels. If None, uses blue/orange.
            Expected format: {hue_value: color_string}
        alpha : float
            Transparency of violin patches
        inner : str
            Type of inner plot: 'quart', 'box', or None
        cut : float
            Distance in units of bandwidth to extend KDE past extremes.
            Set to 0 for seaborn-style truncation at data min/max.[web:2][web:26]
        gridsize : int
            Number of points for KDE evaluation
        bw_method : str
            Bandwidth method ('scott' or 'silverman')[web:56]
        bw_adjust : float
            Bandwidth adjustment factor (scales bw_method result).[web:2][web:56]
        clip_to_data : bool
            If True, clip y_grid to [data_min, data_max] after computing KDE.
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

        # Default colors: blue for first hue level, orange for second
        if colors is None:
            hue_levels = sorted(data[hue].unique())
            colors = {
                hue_levels[0]: "#1f77b4",  # blue
                hue_levels[1]: "#ff7f0e" if len(hue_levels) > 1 else "#1f77b4",
            }
        self.colors = colors

        # Unique levels
        self.x_levels = sorted(data[x].unique())
        self.hue_levels = sorted(data[hue].unique())
        self.split_levels = sorted(data[split_by].unique())

        self.n_x = len(self.x_levels)
        self.n_hue = len(self.hue_levels)
        self.n_split = len(self.split_levels)

    def get_kde(self, values):
        """
        Compute KDE for a dataset with seaborn-like controls on tails.[web:2][web:26]
        """
        values = values.dropna().values
        if len(values) < 2:
            return np.zeros(self.gridsize), np.linspace(0, 1, self.gridsize)

        kde = gaussian_kde(values, bw_method=self.bw_method)
        kde.set_bandwidth(kde.factor * self.bw_adjust)

        data_min, data_max = values.min(), values.max()
        data_range = data_max - data_min if data_max > 0 else 1.0

        # Extension in data units: cut * bandwidth * data_range
        # Matches seaborn idea: distance in bandwidth units.[web:2][web:26]
        extension = self.cut * kde.factor * data_range

        y_low = data_min - extension
        y_high = data_max + extension
        y_grid = np.linspace(y_low, y_high, self.gridsize)
        density = kde(y_grid)

        # Optional: clip displayed support strictly to observed data range
        if self.clip_to_data:
            mask = (y_grid >= data_min) & (y_grid <= data_max)
            y_grid = y_grid[mask]
            density = density[mask]

        return density, y_grid

    def plot(self):
        """
        Generate the hierarchical split violin plot.
        """
        legend_handles = {}

        for i, x_val in enumerate(self.x_levels):
            main_pos = i

            # Two sub-positions for split_by levels (e.g., False, True)
            split_positions = [
                main_pos - (self.gap / 2 + self.width / 2),
                main_pos + (self.gap / 2 + self.width / 2),
            ]

            for split_idx, (split_pos, split_val) in enumerate(
                zip(split_positions, self.split_levels)
            ):
                for hue_idx, hue_val in enumerate(self.hue_levels):
                    side = -1 if hue_idx == 0 else 1  # left/right half

                    mask = (
                        (self.data[self.x] == x_val)
                        & (self.data[self.hue] == hue_val)
                        & (self.data[self.split_by] == split_val)
                    )
                    subset = self.data[mask][self.y]

                    density, y_grid = self.get_kde(subset)
                    if density.max() <= 0 or len(y_grid) == 0:
                        continue

                    # Normalize density to half-width
                    density = density / density.max() * (self.width / 2)

                    # Half-violin coordinates
                    if side == -1:
                        x_edge = split_pos - density
                        x_center = np.full_like(y_grid, split_pos)
                    else:
                        x_edge = split_pos + density
                        x_center = np.full_like(y_grid, split_pos)

                    color = self.colors[hue_val]
                    if split_val in (False, "False", 0):
                        alpha_use = self.alpha      # darker for False
                        label_suffix = "_dark"
                        split_label = "False"
                    else:
                        alpha_use = self.alpha * 0.6  # lighter for True
                        label_suffix = "_light"
                        split_label = "True"

                    # Draw filled half-violin
                    self.ax.fill_betweenx(
                        y_grid,
                        x_center,
                        x_edge,
                        facecolor=color,
                        edgecolor=color,
                        linewidth=0.5,
                        alpha=alpha_use,
                    )

                    # Legend handle
                    label_key = f"{hue_val}{label_suffix}"
                    if label_key not in legend_handles:
                        legend_handles[label_key] = mpatches.Patch(
                            facecolor=color,
                            alpha=alpha_use,
                            label=f"{hue_val} (detrended={split_label})",
                        )

                    # Inner marks
                    if self.inner and len(subset) > 0:
                        self._add_inner(subset, split_pos, side, y_grid, hue_val)

        self._configure_axes()
        self._add_legend(legend_handles)

    def _add_inner(self, values, position, side, y_grid, hue_val):
        """
        Add inner representation (quartiles or box) to the violin.
        """
        values = values.dropna().values
        if len(values) == 0:
            return

        color = self.colors[hue_val]
        linewidth = 1.0

        if self.inner == "quart":
            qs = np.percentile(values, [25, 50, 75])
            inner_width = self.width / 4
            for q in qs:
                if side == -1:
                    self.ax.plot(
                        [position - inner_width, position],
                        [q, q],
                        color=color,
                        linewidth=linewidth,
                        zorder=10,
                    )
                else:
                    self.ax.plot(
                        [position, position + inner_width],
                        [q, q],
                        color=color,
                        linewidth=linewidth,
                        zorder=10,
                    )

        elif self.inner == "box":
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            iqr = q3 - q1
            whisker_low = max(values.min(), q1 - 1.5 * iqr)
            whisker_high = min(values.max(), q3 + 1.5 * iqr)
            box_width = self.width / 6

            if side == -1:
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
        self.ax.yaxis.grid(True, alpha=0.3)
        self.ax.set_axisbelow(True)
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
    cut=0.0,
    bw_adjust=1.0,
    clip_to_data=True,
    **kwargs,
):
    """
    Convenience function to create a hierarchical split violin plot.
    Defaults to cut=0 (no extra tails) and clip_to_data=True for tight tails,
    similar to seaborn violinplot with cut=0.[web:2][web:26]
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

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
        cut=cut,
        bw_adjust=bw_adjust,
        clip_to_data=clip_to_data,
        **kwargs,
    )
    plotter.plot()
    return ax


if __name__ == "__main__":
    # Example usage with synthetic data
    np.random.seed(42)

    subjects = [f"S{i}" for i in range(1, 4)]
    amps = ["bv", "cy"]
    detrended_vals = [False, True]

    records = []
    for sid in subjects:
        for amp in amps:
            for detrended in detrended_vals:
                n_samples = 50
                base_mean = 100 + (0 if amp == "bv" else 20)
                base_mean += 5 if detrended else 0
                values = np.random.normal(base_mean, 15, n_samples)
                for val in values:
                    records.append(
                        {"sid": sid, "amp": amp, "detrended": detrended, "wm": val}
                    )

    df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = {"bv": "#1f77b4", "cy": "#ff7f0e"}

    create_hierarchical_split_violin(
        df,
        x="sid",
        y="wm",
        hue="amp",
        split_by="detrended",
        ax=ax,
        gap=0.1,
        width=0.35,
        colors=colors,
        inner="quart",
        cut=0.0,          # hard truncate at data range
        bw_adjust=1.0,    # match seaborn default smoothing[web:2]
        clip_to_data=True,
    )

    ax.set_title(
        "Hierarchical Split Violin Plot: WM by Subject, Amplifier, and Detrending (tight tails)"
    )
    plt.tight_layout()
    plt.show()
