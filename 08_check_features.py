"""Step 5: is each break feature real? Run after 07_break_features.py.

1. Stability. Combine, two ways, with each drill's values turned into z-scores first:
   - same drill: attempt 1 vs attempt 2 of the same drill (only ~100 player-drills have two), pooled over drills
   - same family: first vs second attempt in a route family (e.g. curl vs comeback), per family
   Verdicts use the family test, or the same-drill test where a family has one drill (IN, SLANT). Game: each player's routes
   split into two random halves, median per half. Pearson r across players. Keep if r >= MIN_R.
2. Not just a stopwatch: r between each player's Combine mean and his 40, 3-cone and short shuttle.
   Drop if |r| > MAX_STOPWATCH_R: the feature is that drill time again.
Output: data/processed/feature_checks.csv (one row per feature x family) and a printed verdict table.
"""
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "data" / "raw"
OUT = ROOT / "data" / "processed"
FEATURES = ["entry_speed", "decel_peak", "speed_retention", "turn_sharpness", "reaccel_time", "exit_burst", "get_off"]
STOPWATCH = ["forty", "three_cone", "short_shuttle"]
MIN_R, MAX_STOPWATCH_R = 0.3, 0.8
MIN_PLAYERS = 15  # fewer pairs than this and r is too noisy to judge: the check is "untested"
MIN_HALF = 5  # game routes per half
SEED = 0


def corr(a, b):
    ok = a.notna() & b.notna()
    return (a[ok].corr(b[ok]) if ok.sum() >= MIN_PLAYERS else np.nan), int(ok.sum())


def zscored(cf):
    c = cf[cf.found].copy()
    for f in FEATURES:
        c[f] = c.groupby("drill_name")[f].transform(lambda v: (v - v.mean()) / v.std())
    return c.sort_values("start_time")


def combine_same_drill(cf):
    """Attempt 1 vs 2 of the same drill, pooled over every drill (so one r per feature)."""
    c = zscored(cf)
    c["n"] = c.groupby(["nfl_id", "drill_name"]).cumcount()
    w = c[c.n < 2].set_index(["nfl_id", "drill_name", "n"])[FEATURES].unstack()
    rows = [dict(zip(["same_drill_r", "same_drill_pairs"], corr(w[(f, 0)], w[(f, 1)])), feature=f) for f in FEATURES]
    return pd.DataFrame(rows)


def combine_stability(cf):
    """First vs second attempt of each player in each route family, values z-scored within drill."""
    c = zscored(cf[cf.game_route.notna()])
    c["n"] = c.groupby(["nfl_id", "game_route"]).cumcount()
    rows = []
    for fam, g in c[c.n < 2].groupby("game_route"):
        w = g.set_index(["nfl_id", "n"])[FEATURES].unstack().reindex(
            columns=pd.MultiIndex.from_product([FEATURES, [0, 1]]))
        for f in FEATURES:
            r, n = corr(w[(f, 0)], w[(f, 1)])
            rows.append({"family": fam, "feature": f, "combine_r": r, "combine_pairs": n})
    return pd.DataFrame(rows)


def game_stability(gf):
    g = gf[gf.found].sample(frac=1, random_state=SEED)
    g["half"] = g.groupby(["nfl_id", "route_ran"]).cumcount() % 2
    rows = []
    for fam, d in g.groupby("route_ran"):
        size = d.groupby(["nfl_id", "half"]).size().unstack()
        enough = size.index[(size >= MIN_HALF).all(axis=1)]
        med = d[d.nfl_id.isin(enough)].groupby(["nfl_id", "half"])[FEATURES].median().unstack()
        for f in FEATURES:
            r, n = corr(med[(f, 0)], med[(f, 1)])
            rows.append({"family": fam, "feature": f, "game_r": r, "game_players": n})
    return pd.DataFrame(rows)


def stopwatch(pf):
    times = pd.read_csv(RAW / "combine_results.csv", usecols=["nfl_id", *STOPWATCH])
    p = pf.merge(times, on="nfl_id")
    rows = []
    for fam, d in p.groupby("family"):
        for f in FEATURES:
            row = {"family": fam, "feature": f}
            for sw in STOPWATCH:
                row[f"r_{sw}"], row[f"n_{sw}"] = corr(d[f"combine_mean_{f}"], d[sw])
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(row):
    # a family with one Combine drill (IN, SLANT) has no family pair, so use the same-drill repeat instead
    combine = row["combine_r"] if not row.get("single_drill") else row.get("same_drill_r", np.nan)
    stab = [r for r in (combine, row["game_r"]) if pd.notna(r)]
    if not stab:
        return "untested"
    if min(stab) < MIN_R:
        return "drop: unstable"
    if any(abs(row[f"r_{sw}"]) > MAX_STOPWATCH_R for sw in STOPWATCH if pd.notna(row[f"r_{sw}"])):
        return "drop: stopwatch"
    return "keep" if pd.notna(combine) and pd.notna(row["game_r"]) else "keep (one side tested)"


def self_check():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=200))
    assert corr(x, x + rng.normal(scale=0.1, size=200))[0] > 0.9
    assert np.isnan(corr(x[:10], x[:10])[0])  # below MIN_PLAYERS: untested, not "perfect"
    row = dict(combine_r=0.5, game_r=0.6, r_forty=0.9, r_three_cone=np.nan, r_short_shuttle=0.1)
    assert verdict(row) == "drop: stopwatch"
    assert verdict({**row, "r_forty": 0.2}) == "keep" and verdict({**row, "game_r": 0.1}) == "drop: unstable"
    assert verdict({**row, "r_forty": 0.2, "combine_r": np.nan}) == "keep (one side tested)"
    one = {**row, "r_forty": 0.2, "combine_r": np.nan, "single_drill": True}
    assert verdict({**one, "same_drill_r": 0.1}) == "drop: unstable" and verdict({**one, "same_drill_r": 0.4}) == "keep"


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "invalid value encountered", RuntimeWarning)  # r of a constant column
    self_check()
    cf = pd.read_csv(OUT / "combine_features.csv", parse_dates=["start_time"])
    gf = pd.read_csv(OUT / "game_features.csv")
    pf = pd.read_csv(OUT / "player_features.csv")
    fams = sorted(gf.route_ran.unique())
    checks = (pd.MultiIndex.from_product([fams, FEATURES], names=["family", "feature"]).to_frame(index=False)
              .merge(combine_stability(cf), how="left").merge(game_stability(gf), how="left")
              .merge(stopwatch(pf[pf.family.isin(fams)]), how="left").merge(combine_same_drill(cf), how="left"))
    drills = cf[cf.game_route.notna()].groupby("game_route").drill_name.nunique()
    checks["single_drill"] = checks.family.map(drills).eq(1)
    checks["verdict"] = checks.apply(verdict, axis=1)
    checks.round(3).to_csv(OUT / "feature_checks.csv", index=False)

    pd.set_option("display.width", 200)
    show = checks.assign(**{c: checks[c].round(2) for c in ["combine_r", "game_r", "r_forty", "r_three_cone",
                                                            "r_short_shuttle", "same_drill_r"]})
    print("Combine same-drill repeat (attempt 1 vs 2, pooled over drills):")
    print(show.drop_duplicates("feature")[["feature", "same_drill_r", "same_drill_pairs"]].to_string(index=False))
    for fam, d in show.groupby("family"):
        print(f"\n{fam}  (Combine pairs {d.combine_pairs.max():.0f}, game players {d.game_players.max():.0f}, "
              f"WRs with 40 / 3-cone / shuttle: {d.n_forty.max():.0f} / {d.n_three_cone.max():.0f} / "
              f"{d.n_short_shuttle.max():.0f})")
        print(d[["feature", "combine_r", "game_r", "r_forty", "r_three_cone", "r_short_shuttle", "verdict"]]
              .to_string(index=False))
    print("\nVerdicts:", checks.verdict.value_counts().to_dict())
