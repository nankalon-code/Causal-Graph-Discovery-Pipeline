"""
visualizer.py
=============
Interactive and publication-quality DAG visualization engine.
Renders causal graphs using Plotly (interactive) and Matplotlib (static).

Author: Causal Discovery Engine (FAANG-grade ML Engineering)
"""

import json
import math
import warnings
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── Color palette ────────────────────────────────────────────────────────────
PALETTE = {
    "PC":       "#6C63FF",
    "GES":      "#FF6584",
    "FCI":      "#43CBFF",
    "ENSEMBLE": "#FFD700",
    "bg":       "#0D1117",
    "surface":  "#161B22",
    "text":     "#E6EDF3",
    "muted":    "#8B949E",
    "edge":     "#58A6FF",
    "node":     "#1F6FEB",
    "causal":   "#3FB950",
    "bidirect": "#FF7B72",
}

# ── Variable descriptions for tooltips ───────────────────────────────────────
VAR_DESCRIPTIONS = {
    "GDP_GROWTH":         "GDP Growth (annual %)",
    "INFLATION_CPI":      "Inflation / CPI (annual %)",
    "UNEMPLOYMENT":       "Unemployment Rate (%)",
    "TRADE_OPENNESS":     "Trade Openness (% of GDP)",
    "GOVT_EXPENDITURE":   "Government Expenditure (% of GDP)",
    "FDI_INFLOWS":        "FDI Net Inflows (% of GDP)",
    "CURRENT_ACCOUNT":    "Current Account Balance (% of GDP)",
    "GROSS_SAVINGS":      "Gross Savings (% of GDP)",
    "INTEREST_RATE":      "Lending Interest Rate (%)",
    "BROAD_MONEY_GROWTH": "Broad Money Growth (annual %)",
}


def _layout_hierarchical(g: nx.DiGraph, col_names: list) -> dict:
    """
    Hierarchical layout respecting causal flow (left→right / top→bottom).
    Falls back to spring layout for non-DAGs.
    """
    try:
        layers = list(nx.topological_generations(g))
        pos = {}
        for depth, layer in enumerate(layers):
            nodes = list(layer)
            for i, node in enumerate(nodes):
                x = depth * 2.5
                y = i * 2.0 - (len(nodes) - 1)
                pos[node] = (x, y)
        # Add isolated nodes
        for node in col_names:
            if node not in pos:
                pos[node] = (len(layers) * 2.5, hash(node) % 10)
        return pos
    except Exception:
        return nx.spring_layout(g, seed=42, k=2.5)


def _layout_circular_causal(g: nx.DiGraph, col_names: list) -> dict:
    """Circular layout with high-degree nodes in center."""
    try:
        centrality = nx.eigenvector_centrality_numpy(g)
    except Exception:
        centrality = {n: g.degree(n) for n in g.nodes}

    sorted_nodes = sorted(col_names, key=lambda n: -centrality.get(n, 0))
    n = len(sorted_nodes)
    pos = {}
    # Inner ring (top-3) + outer ring
    inner = sorted_nodes[:3]
    outer = sorted_nodes[3:]

    for i, node in enumerate(inner):
        angle = 2 * math.pi * i / max(len(inner), 1)
        pos[node] = (0.6 * math.cos(angle), 0.6 * math.sin(angle))

    for i, node in enumerate(outer):
        angle = 2 * math.pi * i / max(len(outer), 1)
        pos[node] = (2.0 * math.cos(angle), 2.0 * math.sin(angle))

    return pos


def build_plotly_dag(result, col_names: list, layout: str = "hierarchical") -> str:
    """
    Build a fully interactive Plotly DAG visualization.
    Returns the figure as an HTML div string.
    """
    g = result.nx_graph

    if layout == "hierarchical":
        pos = _layout_hierarchical(g, col_names)
    elif layout == "circular":
        pos = _layout_circular_causal(g, col_names)
    else:
        pos = nx.spring_layout(g, seed=42, k=2.5)

    # ── Edge traces ────────────────────────────────────────────────────────
    edge_traces = []
    arrow_annotations = []

    for src, dst, data in g.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        conf = data.get("weight", 1.0)

        # Line trace
        edge_traces.append(go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode="lines",
            line=dict(
                width=max(1, conf * 3),
                color=f"rgba(88, 166, 255, {0.3 + 0.7 * conf})",
            ),
            hoverinfo="none",
            showlegend=False,
        ))

        # Arrowhead annotation
        arrow_annotations.append(dict(
            x=x1, y=y1,
            ax=x0, ay=y0,
            xref="x", yref="y",
            axref="x", ayref="y",
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2,
            arrowcolor=f"rgba(88, 166, 255, {0.5 + 0.5 * conf})",
            standoff=18,
        ))

    # ── Node trace ────────────────────────────────────────────────────────
    node_x, node_y, node_text, node_hover, node_colors, node_sizes = [], [], [], [], [], []
    color_algo = PALETTE.get(result.algorithm, "#6C63FF")

    try:
        centrality = nx.betweenness_centrality(g)
    except Exception:
        centrality = {n: 1.0 for n in col_names}

    for node in col_names:
        x, y = pos.get(node, (0, 0))
        node_x.append(x)
        node_y.append(y)
        in_deg  = g.in_degree(node)
        out_deg = g.out_degree(node)
        bc      = centrality.get(node, 0)
        desc    = VAR_DESCRIPTIONS.get(node, node)

        node_text.append(node.replace("_", " ").replace("GOVT", "GOV"))
        node_hover.append(
            f"<b>{desc}</b><br>"
            f"In-degree: {in_deg}<br>"
            f"Out-degree: {out_deg}<br>"
            f"Betweenness: {bc:.3f}"
        )
        # Color by in-degree (cause vs. effect gradient)
        ratio = in_deg / max(1, in_deg + out_deg)
        r = int(31 + ratio * 180)
        gb = int(111 - ratio * 50)
        node_colors.append(f"rgb({r},{gb},{gb})")
        node_sizes.append(30 + bc * 120)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=2, color="#E6EDF3"),
            opacity=0.95,
        ),
        text=node_text,
        textposition="top center",
        textfont=dict(size=11, color="#E6EDF3", family="Inter, sans-serif"),
        hovertext=node_hover,
        hovertemplate="%{hovertext}<extra></extra>",
        showlegend=False,
    )

    # ── Assemble figure ────────────────────────────────────────────────────
    fig = go.Figure(
        data=[*edge_traces, node_trace],
        layout=go.Layout(
            title=dict(
                text=f"Causal Graph — {result.algorithm} Algorithm<br>"
                     f"<sup>{result.n_nodes} variables · {result.n_edges} edges · "
                     f"{result.runtime_s:.2f}s</sup>",
                font=dict(size=18, color=PALETTE["text"], family="Inter, sans-serif"),
                x=0.5,
            ),
            paper_bgcolor=PALETTE["bg"],
            plot_bgcolor=PALETTE["surface"],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            annotations=arrow_annotations,
            hovermode="closest",
            margin=dict(l=20, r=20, t=80, b=20),
            height=620,
        ),
    )

    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_correlation_heatmap(df, col_names: list) -> str:
    """Interactive Plotly correlation heatmap."""
    corr = df[col_names].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    corr_masked = corr.where(~mask)

    labels = [VAR_DESCRIPTIONS.get(c, c).replace(" (", "<br>(") for c in col_names]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale="RdBu_r",
        zmid=0,
        zmin=-1, zmax=1,
        hovertemplate="<b>%{y}</b><br>vs<br><b>%{x}</b><br>r = %{z:.3f}<extra></extra>",
        colorbar=dict(title="Pearson r", tickfont=dict(color=PALETTE["text"])),
    ))

    fig.update_layout(
        title=dict(
            text="Pairwise Correlation Matrix",
            font=dict(size=16, color=PALETTE["text"], family="Inter, sans-serif"),
            x=0.5,
        ),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text"], family="Inter, sans-serif"),
        xaxis=dict(tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9)),
        margin=dict(l=20, r=20, t=60, b=20),
        height=520,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_degree_chart(results: list, col_names: list) -> str:
    """Bar chart comparing in/out degrees across algorithms."""
    algo_data = []
    for result in results:
        g = result.nx_graph
        for node in col_names:
            algo_data.append({
                "Algorithm": result.algorithm,
                "Variable":  VAR_DESCRIPTIONS.get(node, node).split(" (")[0],
                "In-degree":  g.in_degree(node),
                "Out-degree": g.out_degree(node),
            })

    if not algo_data:
        return "<p>No data</p>"

    import pandas as pd
    df = pd.DataFrame(algo_data)

    fig = make_subplots(
        rows=1, cols=len(results),
        subplot_titles=[r.algorithm for r in results],
        shared_yaxes=True,
    )

    colors = [PALETTE["PC"], PALETTE["GES"], PALETTE["FCI"], PALETTE["ENSEMBLE"]]
    for idx, result in enumerate(results):
        sub = df[df["Algorithm"] == result.algorithm]
        col_color = colors[idx % len(colors)]

        fig.add_trace(go.Bar(
            x=sub["Variable"],
            y=sub["Out-degree"],
            name=f"{result.algorithm} Out",
            marker_color=col_color,
            opacity=0.85,
        ), row=1, col=idx + 1)

        fig.add_trace(go.Bar(
            x=sub["Variable"],
            y=sub["In-degree"],
            name=f"{result.algorithm} In",
            marker_color=col_color,
            opacity=0.45,
        ), row=1, col=idx + 1)

    fig.update_layout(
        title=dict(
            text="Node Degree Analysis by Algorithm",
            font=dict(size=16, color=PALETTE["text"], family="Inter, sans-serif"),
            x=0.5,
        ),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text"], family="Inter, sans-serif"),
        barmode="group",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        margin=dict(l=20, r=20, t=60, b=80),
        height=420,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def build_edge_agreement_heatmap(results: list, col_names: list) -> str:
    """Show inter-algorithm edge agreement as a matrix heatmap."""
    n = len(col_names)
    vote = np.zeros((n, n))
    for res in results:
        for (src, dst, _) in res.edge_list:
            try:
                i, j = col_names.index(src), col_names.index(dst)
                vote[i, j] += 1
            except ValueError:
                pass

    short_names = [VAR_DESCRIPTIONS.get(c, c).split(" (")[0][:12] for c in col_names]

    fig = go.Figure(go.Heatmap(
        z=vote,
        x=short_names,
        y=short_names,
        colorscale=[[0, PALETTE["surface"]], [0.5, "#1F6FEB"], [1, "#FFD700"]],
        zmin=0, zmax=len(results),
        hovertemplate="<b>%{y} → %{x}</b><br>Algorithms: %{z}<extra></extra>",
        colorbar=dict(title="# Algorithms", tickfont=dict(color=PALETTE["text"])),
    ))

    fig.update_layout(
        title=dict(
            text="Edge Agreement Across Algorithms",
            font=dict(size=16, color=PALETTE["text"], family="Inter, sans-serif"),
            x=0.5,
        ),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text"], family="Inter, sans-serif"),
        xaxis=dict(tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9)),
        margin=dict(l=20, r=20, t=60, b=20),
        height=480,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def save_static_dag(result, col_names: list, output_path: Path) -> None:
    """Save a publication-quality static DAG as PNG."""
    g = result.nx_graph
    if len(g.nodes) == 0:
        return

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")

    pos = _layout_hierarchical(g, col_names)
    if not pos:
        pos = nx.spring_layout(g, seed=42)

    # Node colors by betweenness
    try:
        bc = nx.betweenness_centrality(g)
        node_color = [plt.cm.plasma(bc.get(n, 0)) for n in col_names if n in g.nodes]
    except Exception:
        node_color = ["#1F6FEB"] * len(col_names)

    nodes_in_g = [n for n in col_names if n in g.nodes]
    nx.draw_networkx_nodes(
        g, pos, nodelist=nodes_in_g,
        node_color=node_color,
        node_size=1800, ax=ax, alpha=0.9,
    )
    nx.draw_networkx_labels(
        g, pos,
        labels={n: n.replace("_", "\n") for n in nodes_in_g},
        font_size=7, font_color="#E6EDF3", ax=ax,
    )
    nx.draw_networkx_edges(
        g, pos,
        edge_color="#58A6FF",
        width=2, alpha=0.7,
        arrows=True, arrowsize=20,
        connectionstyle="arc3,rad=0.1",
        ax=ax,
    )

    ax.set_title(
        f"Causal DAG — {result.algorithm}  ({result.n_edges} edges)",
        color="#E6EDF3", fontsize=14, pad=15,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
