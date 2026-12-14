from __future__ import annotations

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Tuple, Union, List, Optional, TYPE_CHECKING

from ..backends import _configure_dask_backends

if TYPE_CHECKING:
    from pandas import DataFrame


def plot_global_ancestry(
        g_anc: DataFrame, title: str = "Global Ancestry Proportions",
        palette: Union[str,List[str]] = 'tab10', figsize: Tuple[int,int] = (16,6),
        save_path: Optional[str] = "global_ancestry",
        show_labels: bool = False, sort_by: Optional[str] = None, **kwargs
) -> None:
    r"""
    Plot global ancestry proportions across all individuals.

    One stacked bar per individual, from the per-chromosome rows of
    ``g_anc`` averaged per ``sample_id``.

    Parameters
    ----------
    g_anc : DataFrame
        Long global-ancestry table as returned by ``ds.la.global_ancestry``:
        ``sample_id``, one column per ancestry, ``chrom``.
    title : str, optional
        Plot title (default: "Global Ancestry Proportions").
    palette : str or list of str, optional
        Matplotlib colormap name or a list of colours (default: ``'tab10'``).
    figsize : tuple of int, optional
        Figure size in inches, ``(width, height)`` (default: ``(16, 6)``).
    save_path : str or None, optional
        Base filename without extension; with the default formats
        ``<save_path>.png`` and ``<save_path>.pdf`` are written.  ``None``
        shows the plot interactively instead (default: ``"global_ancestry"``).
    show_labels : bool, optional
        Show individual IDs on the x-axis (default: ``False``).
    sort_by : str, optional
        Ancestry column to sort individuals by (default: no sorting).
    \*\*kwargs : dict
        Passed to :func:`save_multi_format` and from there to
        :func:`matplotlib.pyplot.savefig` (``dpi``, ``bbox_inches``, ...).

    Examples
    --------
    >>> ds = open_rfmix("two_pops/out/", cache_dir="la_cache/")
    >>> plot_global_ancestry(ds.la.global_ancestry, dpi=300, bbox_inches="tight")
    """
    _configure_dask_backends()
    from pandas import Series
    from numpy import arange

    ancestry_df = _get_global_ancestry(g_anc)
    if hasattr(ancestry_df, "to_pandas"):
        ancestry_df = ancestry_df.to_pandas()

    if sort_by and sort_by in ancestry_df.columns:
        ancestry_df = ancestry_df.sort_values(by=sort_by, ascending=False)

    plt.close('all')  # Clear previous figures
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=figsize)

    # Dynamic width adjustment
    bar_width = 0.8 if len(ancestry_df) < 500 else 1.0

    # Universe color extractor method
    npop = len(ancestry_df.columns)
    if isinstance(palette, str):
        cmap = plt.get_cmap(palette)
        colors = cmap.colors[:npop]
    else:
        colors = palette # Use provided list

    # Stacked bars with optimized drawing
    bottom = Series([0] * len(ancestry_df), index=ancestry_df.index)
    x = arange(len(ancestry_df))

    for i, ancestry in enumerate(ancestry_df.columns):
        ax.bar(x, ancestry_df[ancestry], bottom=bottom,
               color=colors[i % len(colors)], label=ancestry,
               width=bar_width, edgecolor="none")
        bottom += ancestry_df[ancestry]

    # Axis formatting
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Ancestry Proportion", fontsize=12)
    ax.set_xlabel("Individuals", fontsize=12)

    # X-axis label handling
    if not show_labels:
        ax.set_xticks([])
    else:
        ax.set_xticks(x[::max(1, len(ancestry_df)//100)]) # Show every Nth label
        ax.set_xticklabels(
            ancestry_df.index[::max(1, len(ancestry_df)//100)],
            rotation=90, fontsize=6
        )

    # Legend placement
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left',
              title='Ancestry', frameon=False)

    # Layout adjustment
    plt.tight_layout()

    # Save/show handling
    if save_path:
        save_multi_format(save_path, **kwargs)
        plt.close("all")
    else:
        plt.show()


def plot_ancestry_by_chromosome(
        g_anc: DataFrame, figsize: Tuple[int,int] = (14,6), palette: str = 'Set1',
        save_path: Optional[str] = "chromosome_summary", **kwargs) -> None:
    r"""
    Plot chromosome-wise ancestry distribution using boxplots.

    One box per chromosome and ancestry, over individuals.

    Parameters
    ----------
    g_anc : DataFrame
        Long global-ancestry table as returned by ``ds.la.global_ancestry``.
    figsize : tuple of int, optional
        Figure size in inches, ``(width, height)`` (default: ``(14, 6)``).
    palette : str, optional
        Seaborn palette name (default: ``'Set1'``).
    save_path : str or None, optional
        Base filename without extension; ``None`` shows the plot
        interactively instead (default: ``"chromosome_summary"``).
    \*\*kwargs : dict
        Passed to :func:`save_multi_format` and from there to
        :func:`matplotlib.pyplot.savefig`.

    Examples
    --------
    >>> ds = open_rfmix("two_pops/out/", cache_dir="la_cache/")
    >>> plot_ancestry_by_chromosome(ds.la.global_ancestry, dpi=300, bbox_inches="tight")
    """
    # Melt to long-form for Seaborn
    df_long = g_anc.melt(id_vars=['sample_id', 'chrom'], var_name='Ancestry',
                        value_name='Proportion')
    df_long = df_long.to_pandas() if hasattr(df_long, "to_pandas") else df_long
    plt.figure(figsize=figsize)
    sns.boxplot(data=df_long, x='chrom', y='Proportion', hue='Ancestry',
                palette=palette)
    plt.title('Ancestry Proportion per Chromosome')
    plt.ylabel('Ancestry Proportion')
    plt.xlabel('Chromosome')
    plt.legend(title='Ancestry', bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
    plt.tight_layout()
    if save_path:
        save_multi_format(save_path, **kwargs)
    else:
        plt.show()


def save_multi_format(filename: str, formats: Tuple[str, ...] = ('png', 'pdf'),
                      **kwargs) -> None:
    r"""
    Save current figure to multiple file formats.

    Parameters
    ----------
    filename : str
        Base filename without extension.
    formats : tuple of str, optional
        File extensions to write (default: ``('png', 'pdf')``).
    \*\*kwargs : dict
        Passed to :func:`matplotlib.pyplot.savefig`.
    """
    for fmt in formats:
        plt.savefig(f"{filename}.{fmt}", format=fmt, **kwargs)


def _get_global_ancestry(g_anc: DataFrame) -> DataFrame:
    """
    Process raw ancestry data into global proportions.

    Parameters
    ----------
    g_anc : DataFrame

    Returns
    -------
    DataFrame
        Processed data with individuals as rows and ancestry proportions as columns
    """
    # Remove chromosome column and group by sample
    return g_anc.drop(columns=['chrom']).groupby('sample_id').mean()


def _annotate_tagore(df: DataFrame, sample_cols: List[str], pops: List[str],
                     palette: str = "tab10") -> DataFrame:
    """
    Annotate a DataFrame with additional columns for visualization purposes.

    This function expands the input DataFrame, adds annotation columns such as
    'feature', 'size', 'color', and 'chrCopy', and renames some columns for
    compatibility with visualization tools.

    Parameters
    ----------
    df : DataFrame
        The input DataFrame to be annotated.
    sample_cols : List(str)
        The name of the column containing sample data.
    pops : List(str)
        List of admixed populations
    palette : str, optional
        Colormap name (matplotlib colormap) Default: 'tab10'.

    Returns
    -------
    DataFrame: The annotated DataFrame with additional columns.
    """
    # Define a color dictionary to map sample values to palette
    colormap = plt.get_cmap(palette) # Can updated or user defined
    color_dict = {pop: mcolors.to_hex(colormap(i % 10)) for i, pop in enumerate(pops)}
    # Expand the DataFrame using the _expand_dataframe function
    expanded_df = _expand_dataframe(df, sample_cols, pops)
    # Initialize columns for feature and size
    expanded_df["feature"] = 0; expanded_df["size"] = 1
    # Map the sample_cols column to colors using the color_dict
    expanded_df["color"] = expanded_df["sample_name"].map(color_dict)
    # Generate a repeating sequence of 1 and 2
    import numpy as np
    repeating_sequence = np.tile(np.array([1, 2]),
                                 int(np.ceil(len(expanded_df) / 2)))[:len(expanded_df)]
    # Add the repeating sequence as a new column
    expanded_df['chrCopy'] = repeating_sequence
    # Drop the sample_cols column and rename columns for compatibility
    return expanded_df.drop(["sample_name"], axis=1)\
                      .rename(columns={"chromosome": "#chr", "end": "stop"})


def _expand_dataframe(df: DataFrame, sample_cols: List[str],
                      pops: Optional[List[str]] = None) -> DataFrame:
    """
    Expands a dataframe by duplicating rows based on a specified sample name
    column.

    For rows where the value in the sample name column is greater than 1, the
    function creates two sets of rows:
    1. The original rows with the sample name value decremented by 1.
    2. Rows with the sample name value set to either 1 or 0 based on the
       condition.

    The resulting dataframe is then sorted by 'chromosome', 'start', and the
    sample name column.

    Parameters
    ----------
        df (DataFrame): The input dataframe to be expanded.
        sample_cols (list of str): Columns ``<sample>_<pop>`` to expand.
        pops (list of str, optional): Population labels; used to split the
            ancestry label off the column name.  When omitted, the text after
            the last underscore is used.

    Returns
    -------
        DataFrame: The expanded and sorted dataframe.
    """
    # Convert to long format
    melted_df = df.melt(id_vars=["chromosome", "start", "end"],
                         value_vars=sample_cols, var_name="sample_ids",
                         value_name="allele_count")
    # Filter non-zero alleles
    melted_df = melted_df[melted_df["allele_count"] > 0]
    # Extract ancestry label from the column name
    if pops is not None and len(pops) > 0:
        import re
        alternatives = "|".join(re.escape(str(p)) for p in
                                sorted(pops, key=len, reverse=True))
        pattern = rf"_({alternatives})$"
    else:
        pattern = r"_([^_]+)$"
    melted_df["sample_name"] = melted_df["sample_ids"].str.extract(pattern)
    # Repeat rows based on allele count
    melted_df = melted_df.loc[melted_df.index.repeat(melted_df['allele_count'])]\
                         .reset_index(drop=True)
    # Select and sort
    result = melted_df[["chromosome", "start", "end", "sample_name"]]
    return result.sort_values(by=['chromosome', 'start', 'sample_name'])\
                 .reset_index(drop=True)
