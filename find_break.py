"""Step 3: find the break point of a route.

One detector, used unchanged on Combine and game routes, so that differences
between the two come from the player and not from the method.

    from find_break import find_break, find_breaks, plot_breaks

    b = find_break(one_route, route="SLANT")          # one route -> dict
    t = find_breaks(tracking, ["event_id", "attempt"], "route_ran")  # many -> table

Input: one route, rows in time order, 10 frames per second, starting at the snap
(or drill start) and ending before the player jogs back. Needs x, y (yards),
s (yards/second) and dir (degrees). Only changes in `dir` are used, so rotating
or mirroring a route does not affect the result.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

FPS = 10
MIN_YARDS = 3.0       # ignore release moves before this distance
RELEASE_YARDS = 10.0  # go/fade routes: the "break" is the end of the release
HALF_WINDOW = 0.4     # seconds averaged on each side when measuring the turn
MIN_PEAK = 10.0       # degrees across that window; below this is steady drift
MIN_TURN = 30.0       # degrees over the whole bend; smaller is not a break
MIN_SPEED_IN = 1.0    # yards/second; slower than this and direction is noise
MIN_SPEED_OUT = 0.5
STOP_FRACTION = 0.4   # stopped = below 40% of the top speed reached so far

RELEASE_ROUTES = {"GO"}      # no break, use the release
STOP_ROUTES = {"HITCH"}      # curl/comeback/hitch: the break is the stop
LAST_BREAK_ROUTES = {"CORNER"}  # post-corner drill breaks twice; compare the last


def turn_angle(s, direction, fps=FPS):
    """Signed degrees between average velocity just before and after each frame.

    This is the change in `dir`, measured with velocity vectors. That avoids the
    359 -> 0 wraparound, and ignores `dir` jitter when the player is nearly still.
    """
    rad = np.radians(np.asarray(direction, float))
    v = np.asarray(s, float)[:, None] * np.c_[np.sin(rad), np.cos(rad)]
    n, k = len(v), max(2, round(HALF_WINDOW * fps))
    out = np.zeros(n)
    for i in range(2, n - 2):
        a, b = v[max(0, i - k):i].mean(0), v[i + 1:i + 1 + k].mean(0)
        if np.hypot(*a) >= MIN_SPEED_IN and np.hypot(*b) >= MIN_SPEED_OUT:
            out[i] = np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
    return out


def whole_bend(turn, heading, pos):
    """Total degrees turned in the bend around a peak.

    Real receivers round their breaks over a second or more, so the angle across
    the short window understates the turn. Extend to where turning fades out.
    """
    if abs(turn[pos]) > 120:  # a reversal: already the full turn
        return abs(turn[pos])
    same = turn * np.sign(turn[pos]) > 0.25 * abs(turn[pos])
    lo = hi = pos
    while lo > 0 and same[lo - 1]:
        lo -= 1
    while hi < len(turn) - 1 and same[hi + 1]:
        hi += 1
    step = (np.diff(heading[lo:hi + 1]) + 180) % 360 - 180
    return max(abs(turn[pos]), abs(step.sum()))


def find_break(df, route=None, min_yards=MIN_YARDS, fps=FPS):
    """Locate the break in one route.

    Returns a dict:
      found        False if there is no usable break
      method       'turn', 'stop', 'release', or 'none'
      break_pos    row position in df (use df.iloc[break_pos])
      break_time   seconds from the first row
      break_yards  distance from the starting spot
      turn_deg     size of the whole turn (nan unless method is 'turn')
      n_breaks     turns that qualified; above 1 means a double move, worth a look
    """
    res = dict(found=False, method="none", break_pos=pd.NA, break_time=np.nan,
               break_yards=np.nan, turn_deg=np.nan, n_breaks=0)
    d = df[["x", "y", "s", "dir"]].astype(float).reset_index(drop=True)
    # Velocity components interpolate safely; raw dir would not (359 -> 1).
    rad = np.radians(d["dir"])
    d["vx"], d["vy"] = d.s * np.sin(rad), d.s * np.cos(rad)
    d = d.interpolate(limit=3, limit_direction="both")
    if len(d) < 5 or d[["x", "y", "vx", "vy"]].isna().any().any():
        return res
    s = np.hypot(d.vx, d.vy).to_numpy()
    heading = np.degrees(np.arctan2(d.vx, d.vy)).to_numpy()
    dist = np.hypot(d.x - d.x[0], d.y - d.y[0]).to_numpy()

    def hit(pos, method, turn=np.nan, n=0):
        pos = int(pos)
        res.update(found=True, method=method, break_pos=pos, break_time=pos / fps,
                   break_yards=float(dist[pos]), turn_deg=float(turn), n_breaks=n)
        return res

    route = None if route is None or pd.isna(route) else str(route).upper()
    if route in RELEASE_ROUTES:
        reached = np.flatnonzero(dist >= RELEASE_YARDS)
        return hit(reached[0], "release") if len(reached) else res

    past = np.maximum.accumulate(dist) >= min_yards

    def stop():
        slow = np.flatnonzero(past & (s < STOP_FRACTION * np.maximum.accumulate(s)))
        if not len(slow):
            return None
        i = slow[0]  # lowest speed within half a second of first slowing down
        return i + np.argmin(s[i:i + round(0.5 * fps) + 1])

    if route in STOP_ROUTES and (pos := stop()) is not None:
        return hit(pos, "stop")

    turn = turn_angle(s, heading, fps)
    peaks, _ = find_peaks(np.abs(turn), height=MIN_PEAK, prominence=MIN_PEAK / 2,
                          distance=max(1, round(HALF_WINDOW * fps)))
    bends = [(p, whole_bend(turn, heading, p)) for p in peaks if past[p]]
    bends = [(p, deg) for p, deg in bends if deg >= MIN_TURN]
    if bends:
        # fastest change of direction, except where the last break is the one we want
        pos, deg = bends[-1] if route in LAST_BREAK_ROUTES else max(
            bends, key=lambda b: abs(turn[b[0]]))
        return hit(pos, "turn", deg, len(bends))
    if (pos := stop()) is not None:
        return hit(pos, "stop")
    return res


def find_breaks(df, group_cols, route_col=None, **kw):
    """Run find_break on every route. df must be in time order within each route."""
    rows = []
    for key, g in df.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        cols = [group_cols] if isinstance(group_cols, str) else group_cols
        route = g[route_col].iloc[0] if route_col else None
        rows.append({**dict(zip(cols, key)), "route": route, "n_frames": len(g),
                     **find_break(g, route, **kw)})
    return pd.DataFrame(rows)


def plot_breaks(routes, path, ncols=4):
    """Check by eye. routes: list of (title, one-route df, route name or None)."""
    import matplotlib.pyplot as plt
    nrows = -(-len(routes) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.flat[len(routes):]:
        ax.axis("off")
    for ax, (title, g, route) in zip(axes.flat, routes):
        b = find_break(g, route)
        ax.plot(g.x, g.y, ".-", color="#8a8f98", ms=4, lw=1)
        ax.plot(g.x.iloc[0], g.y.iloc[0], "s", color="black", ms=6)
        if b["found"]:
            p = g.iloc[b["break_pos"]]
            ax.plot(p.x, p.y, "o", color="#d1495b", ms=9)
        label = f"{b['method']}" + (f" {b['turn_deg']:.0f}°" if b["method"] == "turn" else "")
        ax.set_title(f"{title}\n{label}", fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
