"""Step 7: line up Combine route drills and NFL game routes in one frame of reference.

Every route ends up starting at (0, 0), running downfield along +x, with its break toward +y.
Combine: +y = the side of the attempt's farthest point (drills are clean, so that is the break).
Game: +y = the side each route type is expected to break to (BREAK_SIDE): inside for SLANT/IN, sideline for the rest.
A game route that broke the "wrong" way keeps negative y instead of being flipped to look like the others.
Outputs (data/processed/): combine_routes.parquet, game_routes.parquet (one row per frame), route_counts.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
from scipy.signal import savgol_filter

# ---- config: edit these -------------------------------------------------------------
HZ = 10  # both sources are 10 frames/s (checked: every frame-to-frame gap is 0.1 s)
SMOOTH_WINDOW, SMOOTH_POLY = 7, 2  # savgol: 0.7 s window
HEADING_YARDS = 3  # Combine paths are rotated so the start -> first point 3+ yds away points along +x
GROUPS = {"sharp": ["SLANT", "OUT", "IN", "HITCH"], "speed": ["GO", "CORNER", "POST"]}
MIN_ROUTES = 15  # per player per family: below this, a family is too thin to score
CATCH_YARDS = 1.5  # Combine: ball this close to the player (after 3+ yds) counts as the catch
RUN_SPEED, STILL_SPEED = 4.0, 0.5  # Combine: the run starts at the last still frame before he first hits 4 yd/s
GAME_END_EVENTS = ["pass_arrived", "pass_outcome_caught", "pass_outcome_incomplete", "pass_outcome_touchdown",
                   "pass_outcome_interception", "pass_tipped"]  # game routes run until the ball gets there
FIELD_MID_Y = 53.3 / 2  # field width in yards; used to tell inside (toward the middle) from the sideline
BREAK_SIDE = {"SLANT": 1, "IN": 1, "OUT": -1, "CORNER": -1, "HITCH": -1, "GO": -1}  # +1 inside, -1 sideline
# --------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]  # the "attempt 2" folder: map, outputs and figures live here
RAW = ROOT.parent / "data" / "raw"  # raw competition data stays in the main project
OUT = ROOT / "data" / "processed"
KEY = ["route_uid"]


def load_map():
    return pd.read_csv(ROOT / "data" / "drill_route_map.csv")


def combine_wr_ids():
    r = pd.read_csv(RAW / "combine_results.csv", usecols=["nfl_id", "combine_position"])
    return set(r.loc[r.combine_position == "WR", "nfl_id"])


def finish(d):
    """Shared by both sources (already oriented): smoothed speed, signed acceleration, heading."""
    d = d.sort_values(KEY + ["t"]).reset_index(drop=True)

    def smooth(g):
        f = dict(window_length=SMOOTH_WINDOW, polyorder=SMOOTH_POLY, delta=1 / HZ)
        vx, vy = savgol_filter(g.x, deriv=1, **f), savgol_filter(g.y, deriv=1, **f)
        heading = np.degrees(np.arctan2(vy, vx))  # 0 = straight downfield, + = toward break
        return pd.DataFrame({"s_smooth": savgol_filter(g.s, **f),
                             "a_long": savgol_filter(g.s, deriv=1, **f),  # signed: negative = slowing down
                             "heading": heading,
                             # compass-style (0 = +y, clockwise) for find_break.py, which reads s*sin(dir), s*cos(dir)
                             "dir": (90 - heading) % 360},
                            index=g.index)

    n = d.groupby("route_uid").t.transform("size")
    d = d[n >= SMOOTH_WINDOW].copy()  # too short to smooth (a throw within 0.7 s of the snap)
    return d.join(d.groupby("route_uid", group_keys=False)[["x", "y", "s"]].apply(smooth))


def trim_attempt(p, ball):
    """Cut one attempt from the start of the run to the catch (same rule as step3_find_break.ipynb).

    Returns (rows, ended_by): ended_by is 'catch', 'no_ball', 'ball_never_close' or 'never_ran'.
    Without a catch the attempt is kept whole here and cut at the drill's typical catch time later.
    """
    s = p.s.to_numpy()
    running = np.flatnonzero(s >= RUN_SPEED)
    if not len(running):
        return p.iloc[:0], "never_ran"
    still = np.flatnonzero(s[:running[0]] < STILL_SPEED)
    p = p.iloc[still[-1] if len(still) else 0:]
    if ball is None or ball.empty:
        return p, "no_ball"
    b = ball.drop_duplicates("time").set_index("time")[["x", "y"]].reindex(p.time)
    gap = np.hypot(p.x.to_numpy() - b.x.to_numpy(), p.y.to_numpy() - b.y.to_numpy())
    dist = np.hypot(p.x - p.x.iloc[0], p.y - p.y.iloc[0]).to_numpy()
    caught = np.flatnonzero((gap < CATCH_YARDS) & (dist >= 3))
    return (p.iloc[:caught[0] + 1], "catch") if len(caught) else (p, "ball_never_close")


def prep_combine(drills):
    raw = pd.read_csv(RAW / "combine_tracking.csv")
    raw = raw[raw.drill_name.isin(drills.drill_name)]
    # one event_id = one player's attempt; rows are not always in time order
    raw = raw.assign(time=pd.to_datetime(raw.time)).sort_values(["event_id", "time"])
    balls = dict(list(raw[raw.entity_type == "BALL"].groupby("event_id")))
    parts = []
    for eid, p in raw[raw.entity_type == "PLAYER"].drop_duplicates(["event_id", "time"]).groupby("event_id"):
        run, ended = trim_attempt(p, balls.get(eid))
        parts.append(run.assign(ended_by=ended))
    t = pd.concat(parts)
    t["t"] = (t.time - t.groupby("event_id").time.transform("first")).dt.total_seconds()
    t = t.merge(drills[["drill_name", "game_route"]], on="drill_name")
    # shortcut: attempts with no catch found (ball missing or never close) are cut at the drill's median
    # catch time, or the route family's when a drill never has one (POST_CORNER_ROUTE_LEFT, SPEED_OUT_LEFT);
    # upgrade if the ball data gets fixed or a better end-of-route signal turns up
    end = t[t.ended_by == "catch"].groupby("event_id").agg(drill_name=("drill_name", "first"),
                                                           family=("game_route", "first"), t=("t", "max"))
    cap = t.drill_name.map(end.groupby("drill_name").t.median())
    cap = cap.fillna(t.game_route.map(end.groupby("family").t.median())).fillna(np.inf)
    t = t[(t.ended_by == "catch") | (t.t <= cap)]
    t["route_uid"] = t.event_id
    dx = t.x - t.groupby("event_id").x.transform("first")
    dy = t.y - t.groupby("event_id").y.transform("first")
    far = t[np.hypot(dx, dy) >= HEADING_YARDS].groupby("event_id").head(1)
    theta = t.event_id.map(pd.Series(np.arctan2(dy[far.index], dx[far.index]).values, far.event_id))
    t = t[theta.notna()]  # never ran 3 yards: not a usable attempt
    th, dx, dy = theta[t.index], dx[t.index], dy[t.index]
    t = t.assign(x=dx * np.cos(th) + dy * np.sin(th), y=-dx * np.sin(th) + dy * np.cos(th))
    # each attempt's farthest point picks a side; the drill's majority side flips every attempt of that drill,
    # so an attempt that went the other way stays visible as an outlier instead of being forced to match
    far = t.loc[t.y.abs().groupby(t.event_id).idxmax()].set_index("event_id")
    majority = np.sign(far.y).groupby(far.drill_name).mean()
    t["y"] *= t.drill_name.map(majority.lt(0).map({True: -1, False: 1}))
    cols = ["route_uid", "nfl_id", "draft_year", "drill_name", "game_route", "attempt", "ended_by", "time",
            "t", "x", "y", "s", "a"]
    return finish(t[cols])


def load_game_routes(drills, ids):
    """One row per (game, play, prospect WR) where his route maps to a Combine drill; regular season only."""
    cols = ["game_id", "play_id", "nfl_id", "route_ran", "lined_up_position", "play_direction",
            "play_nullified_by_penalty", "separation_at_pass_forward", "team_coverage_man_zone", "cushion", "target",
            "in_motion_at_ball_snap"]
    pp = pd.read_csv(RAW / "player_play.csv", usecols=cols, low_memory=False)
    games = pd.read_csv(RAW / "games.csv", usecols=["game_id", "season", "season_type"])
    pp = pp.merge(games, on="game_id")
    pp = pp[pp.nfl_id.isin(ids) & (pp.season_type == "REG") & (pp.play_nullified_by_penalty != "Y")
            & pp.route_ran.isin(drills.game_route)
            # moving at the snap (~5% of routes, median 5.5 yd/s): not comparable to a Combine start from a stance
            & (pp.in_motion_at_ball_snap == False)]  # noqa: E712 (column is object dtype with NaN)
    return pp.drop(columns=["season_type", "play_nullified_by_penalty", "in_motion_at_ball_snap"])


def prep_game(routes):
    ids = pa.array(sorted(routes.nfl_id.unique()), pa.int64())
    keys = routes[["game_id", "play_id", "nfl_id"]]
    parts = []
    for csv in sorted(RAW.glob("game_tracking_*.csv")):
        reader = pv.open_csv(csv, read_options=pv.ReadOptions(block_size=64 << 20),
                             convert_options=pv.ConvertOptions(
                                 include_columns=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "event"],
                                 null_values=["NA", ""]))
        for batch in reader:
            batch = batch.filter(pc.is_in(batch["nfl_id"], value_set=ids))
            if batch.num_rows:
                parts.append(batch.to_pandas().merge(keys, on=["game_id", "play_id", "nfl_id"]))
        print(f"  streamed {csv.name}")
    g = pd.concat(parts, ignore_index=True)
    g = g.assign(time=pd.to_datetime(g.time)).sort_values(["game_id", "play_id", "nfl_id", "time"])
    g["route_uid"] = g.game_id.astype(str) + "_" + g.play_id.astype(str) + "_" + g.nfl_id.astype(str)

    # cut each route from the snap to when the ball gets there (many breaks finish after the throw);
    # plays without a snap and a throw (sacks, scrambles) are dropped
    first = lambda ev: g[g.event.isin(ev)].groupby("route_uid").time.first()
    snap, throw = g.route_uid.map(first(["ball_snap"])), g.route_uid.map(first(["pass_forward"]))
    arrive = g.route_uid.map(first(GAME_END_EVENTS)).fillna(throw)
    g = g[(g.time >= snap) & (g.time <= arrive.where(arrive >= throw, throw))].copy()
    g["t"] = (g.time - g.groupby("route_uid").time.transform("first")).dt.total_seconds()
    g["t_throw"] = (throw[g.index] - snap[g.index]).dt.total_seconds()  # separation is measured here

    g = g.merge(routes, on=["game_id", "play_id", "nfl_id"])
    sign = g.play_direction.map({"right": 1, "left": -1})
    assert sign.notna().all(), g.play_direction.unique()
    # downfield = +x; a 180-degree turn for plays going left keeps the field's handedness
    y0 = g.groupby("route_uid").y.transform("first")
    g["x"] = sign * (g.x - g.groupby("route_uid").x.transform("first"))
    g["y"] = sign * (g.y - y0)
    # turn +y into "toward the middle of the field", then into "toward this route's expected break"
    inside = np.where(y0 <= FIELD_MID_Y, 1, -1) * sign
    g["y"] *= inside * g.route_ran.map(BREAK_SIDE)
    cols = ["route_uid", "game_id", "play_id", "nfl_id", "season", "route_ran", "lined_up_position",
            "separation_at_pass_forward", "team_coverage_man_zone", "cushion", "target", "t_throw",
            "t", "x", "y", "s", "a"]
    return finish(g[cols])


def route_counts(game, ids):
    """Usable game routes per prospect WR, per single route and per two-group family."""
    r = game.drop_duplicates("route_uid")
    group = {rt: grp for grp, rts in GROUPS.items() for rt in rts}
    per_route = r.pivot_table(index="nfl_id", columns="route_ran", values="route_uid", aggfunc="size", fill_value=0)
    per_group = r.assign(g=r.route_ran.map(group)).pivot_table(index="nfl_id", columns="g", values="route_uid",
                                                               aggfunc="size", fill_value=0)
    out = per_route.join(per_group.add_prefix("group_")).reindex(sorted(ids), fill_value=0)
    return out.reset_index()


def self_check(combine, game):
    for name, d in [("combine", combine), ("game", game)]:
        first = d.groupby("route_uid").head(1)
        assert np.allclose(first[["x", "y"]], 0), f"{name}: routes must start at the origin"
        gaps = d.groupby("route_uid").t.diff().dropna().round(2)
        print(f"  {name}: {d.route_uid.nunique()} routes, {len(d)} frames, "
              f"{(gaps == 1 / HZ).mean():.1%} of frame gaps are {1 / HZ:.1f} s")
    # Combine stems were rotated onto +x; game stems point downfield, so most should also run +x early
    far = combine.loc[combine.y.abs().groupby(combine.route_uid).idxmax(), ["drill_name", "y"]]
    on_side = far.y.ge(0).groupby(far.drill_name).mean()
    print("  combine: share of attempts breaking to the drill's side:", on_side.round(2).to_dict())
    # go/fade have no break, so their side is a coin flip; post-corner is a double move whose farthest point
    # can be the post fake. Every other drill should agree.
    broke = on_side.drop(combine.loc[combine.game_route.isin(["GO", "CORNER"]), "drill_name"].unique())
    assert (broke >= 0.8).all(), broke
    # game routes are oriented by expected break side, so at the throw most should sit on +y
    end = game[game.t <= game.t_throw].groupby("route_uid").tail(1)
    share = (end.y > 0).groupby(end.route_ran).mean()
    print("  game: share of routes on the expected break side at the throw:", share.round(2).to_dict())
    assert (share[["SLANT", "IN", "OUT"]] > 0.6).all(), share
    stem = combine[combine.t.between(0.25, 0.35)]
    assert stem.heading.abs().median() < 15, stem.heading.abs().median()


def run():
    drills, ids = load_map(), combine_wr_ids()
    combine = prep_combine(drills)
    game = prep_game(load_game_routes(drills, ids))
    self_check(combine, game)
    return drills, ids, combine, game


if __name__ == "__main__":
    drills, ids, combine, game = run()
    combine.to_parquet(OUT / "combine_routes.parquet", index=False)
    game.to_parquet(OUT / "game_routes.parquet", index=False)
    counts = route_counts(game, ids)
    counts.to_csv(OUT / "route_counts.csv", index=False)

    played = counts[counts.filter(like="group_").sum(axis=1) > 0]
    print(f"\n{len(ids)} Combine WRs; {len(played)} ran at least one matched route in a regular-season game")
    for c in [c for c in counts.columns if c != "nfl_id"]:
        print(f"  {c:13s} median {played[c].median():5.0f}  |  >= {MIN_ROUTES} routes: "
              f"{(played[c] >= MIN_ROUTES).mean():5.1%} of those WRs")
