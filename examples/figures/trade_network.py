"""Figure: the world trade network, one year, top economies.

The graph the relation store actually holds: countries as nodes, bilateral
goods flows as directed edges. Node area tracks total trade, colour is the
trade community the greedy-modularity partition finds, and only the strongest
edges are drawn -- a network figure that draws every edge is a hairball, and
a hairball is a chart that cannot be read.

    python examples/figures/trade_network.py [--mode dark] [--year 2022]

Edit this file to change this figure. Edit src/macrodiscovery/viz/theme.py to
change every figure.
"""

from __future__ import annotations

import argparse
import warnings

warnings.simplefilter("ignore")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from macrodiscovery.graph.relations import RelationStore
from macrodiscovery.viz import footnote, save, theme, titles

TOP_NODES = 32     # By total trade; enough for structure, few enough to label
TOP_EDGES = 60     # Strongest flows among those nodes


def build(mode: str = "light", year: int = 2022):  # type: ignore[no-untyped-def]
    th = theme(mode)
    th.apply()
    p, t = th.palette, th.typography

    rel = RelationStore("data/relations")
    adj = rel.adjacency("trades_with", year, reconcile="reporter")
    if adj.empty:
        raise SystemExit(f"no trade edges for {year}")

    total = adj.sum(axis=1).add(adj.sum(axis=0), fill_value=0.0)
    keep = list(total.nlargest(TOP_NODES).index)
    sub = adj.reindex(index=keep, columns=keep).fillna(0.0)

    graph = nx.DiGraph()
    for src in keep:
        for dst in keep:
            v = float(sub.at[src, dst])
            if v > 0:
                graph.add_edge(src, dst, weight=v)

    # Communities on the undirected view, largest first. Three get hues --
    # the palette validates all-pairs at three -- and the rest fold into a
    # muted "other" rather than acquiring a fourth colour.
    found = nx.community.greedy_modularity_communities(
        graph.to_undirected(), weight="weight"
    )
    colour_of: dict[str, str] = {}
    anchors: list[str] = []
    for i, community in enumerate(found):
        members = sorted(community, key=lambda n: -float(total[n]))
        if i < 3:
            anchors.append(members[0])
            for n in community:
                colour_of[n] = p.series[i]
        else:
            for n in community:
                colour_of[n] = p.muted

    # Deterministic layout: seeded spring on dampened weights. Raw values span
    # three orders of magnitude, and springs that strong collapse USA-CHN-KOR
    # into one blob; the quarter power keeps ordering while letting the
    # repulsion term breathe.
    undirected = graph.to_undirected()
    for _, _, d in undirected.edges(data=True):
        d["spring"] = d["weight"] ** 0.25
    pos = nx.spring_layout(
        undirected, weight="spring", seed=3, k=3.4, iterations=400,
    )

    flows = sorted(graph.edges(data=True), key=lambda e: -e[2]["weight"])[:TOP_EDGES]
    max_w = flows[0][2]["weight"]

    fig, ax = plt.subplots(figsize=(th.layout.width, 6.0))
    ax.set_axis_off()

    for src, dst, d in flows:
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        width = 0.6 + 4.5 * (d["weight"] / max_w) ** 0.7
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-", "color": p.text_muted,
                "alpha": 0.16 + 0.30 * (d["weight"] / max_w),
                "linewidth": width,
                "connectionstyle": "arc3,rad=0.12",
            },
            zorder=1,
        )

    sizes = np.array([float(total[n]) for n in graph.nodes()])
    sizes = 40 + 1500 * (sizes / sizes.max()) ** 0.85
    ax.scatter(
        [pos[n][0] for n in graph.nodes()],
        [pos[n][1] for n in graph.nodes()],
        s=sizes,
        c=[colour_of.get(n, p.muted) for n in graph.nodes()],
        edgecolor=p.surface, linewidth=1.4, zorder=3,
    )
    for n in graph.nodes():
        big = float(total[n]) > 0.25 * float(total[keep[0]])
        ax.text(
            pos[n][0], pos[n][1], n,
            fontsize=t.annotation if not big else t.label,
            fontweight="600" if big else "normal",
            color=p.surface if big else p.text_primary,
            ha="center", va="center", zorder=4,
        )

    # Identity never rides on colour alone: the legend names each community
    # by its largest member. It lives BELOW the axes in figure space -- the
    # force layout moves with the data (the store grows), so no in-plot
    # corner is reliably empty.
    for i, anchor in enumerate(anchors):
        ax.scatter([], [], s=90, color=p.series[i],
                   label=f"community around {anchor}")
    ax.scatter([], [], s=90, color=p.muted, label="other communities")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.015), ncols=4,
               fontsize=t.annotation, frameon=False, handletextpad=0.3,
               columnspacing=1.1)
    fig.subplots_adjust(bottom=0.10)

    titles(
        ax,
        "Three trading worlds, one network",
        f"Top {TOP_NODES} economies by goods trade in {year} · node area = total "
        f"trade · {TOP_EDGES} strongest flows drawn · greedy-modularity communities",
        theme=th,
    )
    footnote(
        fig,
        f"Source: UN Comtrade bilateral flows (reporter's own figure per edge). "
        f"Layout is force-directed: distances are suggestive, not metric.\n"
        f"Dataset {rel.dataset_version()}.",
        theme=th,
    )
    return fig, th


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    ap.add_argument("--year", type=int, default=2022)
    args = ap.parse_args()
    fig, _ = build(args.mode, args.year)
    print(f"wrote {save(fig, 'trade-network', mode=args.mode)}")


if __name__ == "__main__":
    main()
