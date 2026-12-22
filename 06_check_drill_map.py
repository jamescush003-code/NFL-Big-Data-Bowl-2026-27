"""Plot every route: each game route type next to every Combine drill mapped to it (data/drill_route_map.csv).

Usage: python3 src/06_check_drill_map.py "<path to attempt 2>"   (needs matplotlib, which .venv does not have)
Writes figures/all_routes.png (overview) and figures/routes/<ROUTE>.png (one row each, larger).
Game routes run snap -> throw (blue). Combine attempts: dark = first 3.5 s (about when a throw comes), light = the rest.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N = 30  # random routes / attempts drawn per panel
CUT_S = 3.5

root = Path(sys.argv[1])
c = pd.read_parquet(root / "data/processed/combine_routes.parquet")
g = pd.read_parquet(root / "data/processed/game_routes.parquet")
m = pd.read_csv(root / "data/drill_route_map.csv")
rows = [(rt, list(m.loc[m.game_route == rt, "drill_name"])) for rt in m.game_route.dropna().unique()]
rows.append(("NO GAME MATCH", list(m.loc[m.game_route.isna(), "drill_name"])))
ncol = 1 + max(len(d) for _, d in rows)
rng = np.random.default_rng(0)


def sample(d):
    uids = d.route_uid.unique()
    return d[d.route_uid.isin(rng.choice(uids, min(N, len(uids)), replace=False))]


def draw_row(axes, route, drills):
    panels = [] if route == "NO GAME MATCH" else [("game", route, sample(g[g.route_ran == route]))]
    panels += [("combine", dn, sample(c[c.drill_name == dn])) for dn in drills]
    top = max(np.percentile(p.x, 99) for *_, p in panels) + 2
    for ax in axes:
        ax.axis("off")
    for ax, (src, name, d) in zip(axes, panels):
        ax.axis("on")
        for _, p in d.groupby("route_uid"):
            if src == "game":
                ax.plot(p.y, p.x, color="tab:blue", lw=0.8, alpha=0.7)
            else:
                ax.plot(p.y, p.x, color="0.8", lw=0.7)
                early = p[p.t <= CUT_S]
                ax.plot(early.y, early.x, color="0.25", lw=0.8)
        label = f"game {name}\n{N} of {g[g.route_ran == name].route_uid.nunique()} routes" if src == "game" \
            else f"Combine {name}\n{d.route_uid.nunique()} of {c[c.drill_name == name].route_uid.nunique()} attempts"
        ax.set_title(label, fontsize=10)
        ax.axvline(0, color="k", lw=0.4)
        ax.set_xlim(-12, 30); ax.set_ylim(-3, top); ax.set_aspect("equal")
        ax.set_xlabel("yards toward expected break"); ax.set_ylabel("yards downfield")


# overview: one row per game route
fig, axes = plt.subplots(len(rows), ncol, figsize=(4.5 * ncol, 5 * len(rows)))
for r, (route, drills) in enumerate(rows):
    draw_row(axes[r], route, drills)
fig.suptitle("Every route: NFL game routes (blue, snap to throw) vs mapped Combine drills "
             f"(dark = first {CUT_S} s, light = rest of attempt)", fontsize=14, y=1.0)
fig.tight_layout()
(root / "figures").mkdir(exist_ok=True)
fig.savefig(root / "figures/all_routes.png", dpi=70, bbox_inches="tight")
plt.close(fig)

# one bigger file per route
(root / "figures/routes").mkdir(exist_ok=True)
for route, drills in rows:
    fig, axes = plt.subplots(1, ncol, figsize=(5.5 * ncol, 7))
    draw_row(axes, route, drills)
    fig.tight_layout()
    fig.savefig(root / f"figures/routes/{route.replace(' ', '_')}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


# depth (x) where the route first turns 35+ degrees off vertical, after 2 yards of stem, at speed
def brk(d, key):
    d = d[(d.x > 2) & (d.s_smooth > 2) & (d.t <= CUT_S)]
    b = d[d.heading.abs() > 35].groupby("route_uid").head(1)
    end = d.groupby("route_uid").tail(1)
    return pd.DataFrame({"break_depth": b.groupby(key).x.median(),
                         "pct_with_break": b.groupby(key).size() / d.groupby(key).route_uid.nunique(),
                         f"heading_at_{CUT_S}s_or_throw": end.groupby(key).heading.median()}).round(2)


print(brk(g, "route_ran")); print(brk(c, "drill_name"))
