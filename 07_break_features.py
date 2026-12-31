"""Step 4: break-quality features for every Combine attempt and every game route, then per-player summaries.

Uses find_break.py (step 3) unchanged on both sources, and the aligned routes from 06_prep_tracking.py.
Outputs (data/processed/):
  combine_features.csv  one row per Combine attempt
  game_features.csv     one row per game route
  player_features.csv   one row per player x family: Combine mean and best attempt, game median, counts
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from find_break import find_break  # noqa: E402

OUT = ROOT / "data" / "processed"
HZ = 10
WIN = 0.5  # seconds before / after the break
GET_OFF_YARDS = 5
REACCEL_SHARE = 0.9
GROUPS = {"SLANT": "sharp", "OUT": "sharp", "IN": "sharp", "HITCH": "sharp", "GO": "speed", "CORNER": "speed"}
# which way is better, for picking a player's best Combine attempt
HIGHER_IS_BETTER = {"entry_speed": True, "decel_peak": False, "speed_retention": True, "turn_sharpness": True,
                    "reaccel_time": False, "exit_burst": True, "get_off": False}
FEATURES = list(HIGHER_IS_BETTER)


def route_features(g, route):
    """The 7 features for one route (rows in time order). NaN where the window runs off either end."""
    t, s, a = g.t.to_numpy(), g.s_smooth.to_numpy(), g.a_long.to_numpy()
    h, dist = g.heading.to_numpy(), np.hypot(g.x.to_numpy(), g.y.to_numpy())
    out = dict.fromkeys(FEATURES, np.nan)
    reached = np.flatnonzero(dist >= GET_OFF_YARDS)
    out["get_off"] = t[reached[0]] if len(reached) else np.nan
    b = find_break(g, route)
    out.update(found=b["found"], method=b["method"], break_time=b["break_time"], break_yards=b["break_yards"],
               turn_deg=b["turn_deg"], n_breaks=b["n_breaks"], reaccel_censored=False)
    if not b["found"]:
        return out
    i, k = int(b["break_pos"]), round(WIN * HZ)
    release = b["method"] == "release"  # go/fade: the "break" is the 10-yd mark, so nothing to retain or regain
    before, after = i - k >= 0, i + k < len(g)
    if before:
        out["entry_speed"] = entry = s[i - k]
        out["decel_peak"] = a[i - k:i + 1].min()  # most negative = hardest braking
    if after:
        out["exit_burst"] = a[i:i + k + 1].mean()
    if before and after and not release:
        out["speed_retention"] = s[i - k:i + k + 1].min() / entry if entry > 0 else np.nan
        if b["method"] == "turn":  # a stop or a straight release has no direction change to time
            out["turn_sharpness"] = abs((h[i + k] - h[i - k] + 180) % 360 - 180) / (2 * WIN)
    if before and not release:
        back = np.flatnonzero(s[i:] >= REACCEL_SHARE * entry)
        back = back[back > 0]  # must dip below and come back, not just stay above
        if len(back) and (s[i:i + back[0]] < REACCEL_SHARE * entry).any():
            out["reaccel_time"] = t[i + back[0]] - t[i]
        elif not (s[i:] < REACCEL_SHARE * entry).any():
            out["reaccel_time"] = 0.0  # never dropped below 90%: no time lost
        else:
            out["reaccel_censored"] = True  # still slow when the route data ends (caught, or ball arrived)
    return out


def all_features(d, route_col, keep):
    rows = []
    for uid, g in d.groupby("route_uid", sort=False):
        first = g.iloc[0]
        rows.append({"route_uid": uid, **{c: first[c] for c in keep}, **route_features(g, first[route_col])})
    return pd.DataFrame(rows)


def summarize(combine, game):
    """One row per player x family. Families are the 6 game routes plus the two groups (sharp, speed)."""
    def with_groups(df, fam):
        return pd.concat([df.assign(family=df[fam]), df.assign(family=df[fam].map(GROUPS))]).dropna(subset=["family"])

    c = with_groups(combine[combine.found], "game_route")
    g = with_groups(game[game.found], "route_ran")
    cg = c.groupby(["nfl_id", "family"])
    best = {f: cg[f].max() if up else cg[f].min() for f, up in HIGHER_IS_BETTER.items()}
    parts = [cg.size().rename("combine_attempts"),
             cg[FEATURES].mean().add_prefix("combine_mean_"),
             pd.DataFrame(best).add_prefix("combine_best_")]
    gg = g.groupby(["nfl_id", "family"])
    parts += [gg.size().rename("game_routes"), gg[FEATURES].median().add_prefix("game_median_")]
    return pd.concat(parts, axis=1).reset_index()


def self_check(combine, game):
    rate = lambda d, k: d.groupby(k).found.mean().round(2).to_dict()
    print("  breaks found, Combine:", rate(combine, "drill_name"))
    print("  breaks found, game:   ", rate(game, "route_ran"))
    for name, d in [("combine", combine), ("game", game)]:
        f = d[d.found]
        assert f.speed_retention.dropna().between(0, 1.0001).all(), f"{name}: retention is a share of entry speed"
        assert (f.get_off.dropna() > 0).all()
    # a hand-made route: 5 yds/s straight for 2 s, slows to 2 yds/s for a 90-degree cut, back to 5 yds/s
    t = np.arange(0, 4, 0.1)
    s = np.interp(t, [0, 1.5, 2.0, 2.5, 4], [5, 5, 2, 5, 5])
    h = np.where(t < 2.0, 0.0, 90.0)
    x, y = np.cumsum(s * np.cos(np.radians(h))) / HZ, np.cumsum(s * np.sin(np.radians(h))) / HZ
    toy = pd.DataFrame({"t": t, "x": x - x[0], "y": y - y[0], "s": s, "s_smooth": s, "a_long": np.gradient(s, 0.1),
                        "heading": h, "dir": (90 - h) % 360})
    f = route_features(toy, "OUT")
    assert f["found"] and abs(f["break_time"] - 2.0) <= 0.3, f
    assert 0.3 < f["speed_retention"] < 0.5 and f["decel_peak"] < -4 and f["exit_burst"] > 2, f  # window starts 1 frame before the cut
    assert abs(f["get_off"] - 1.0) <= 0.15, f


if __name__ == "__main__":
    combine = pd.read_parquet(OUT / "combine_routes.parquet")
    game = pd.read_parquet(OUT / "game_routes.parquet")
    cf = all_features(combine, "game_route", ["nfl_id", "draft_year", "drill_name", "game_route", "attempt", "ended_by"])
    cf = cf.merge(combine.groupby("route_uid").time.first().rename("start_time"), on="route_uid")
    print(f"Combine: {len(cf)} attempts")
    gf = all_features(game, "route_ran", ["nfl_id", "game_id", "play_id", "season", "route_ran", "t_throw",
                                          "separation_at_pass_forward", "team_coverage_man_zone", "cushion"])
    gf["break_before_throw"] = gf.break_time <= gf.t_throw
    print(f"Game: {len(gf)} routes")
    self_check(cf, gf)
    pf = summarize(cf, gf)
    cf.to_csv(OUT / "combine_features.csv", index=False)
    gf.to_csv(OUT / "game_features.csv", index=False)
    pf.to_csv(OUT / "player_features.csv", index=False)

    print("\nMedian feature by Combine drill:")
    print(cf[cf.found].groupby("drill_name")[FEATURES].median().round(2).to_string())
    print("\nMedian feature by game route:")
    print(gf[gf.found].groupby("route_ran")[FEATURES].median().round(2).to_string())
    print("\nGame routes whose break came before the throw:", gf[gf.found].groupby("route_ran")
          .break_before_throw.mean().round(2).to_dict())
    print("Re-acceleration still unfinished when data ends:",
          gf[gf.found].groupby("route_ran").reaccel_censored.mean().round(2).to_dict())
    print(f"\nplayer_features.csv: {len(pf)} player x family rows, {pf.nfl_id.nunique()} players")
