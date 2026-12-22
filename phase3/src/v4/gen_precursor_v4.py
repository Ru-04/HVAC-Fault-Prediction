"""EXPERIMENTAL generator variant "precursor_v4" (additive: src/generate_data.py and src/generate_fleet.py are NOT modified; nothing in data/fleet_v3 is touched).

What differs from the original fleet generator (everything else - sensors, noise, missingness, schedules, severities, disturbances,
false precursors, equipment parameters, load variants A/B - is the same code):
  1. degradation lead (days between the start of degradation and the fault) depends on the fault type instead of one uniform 5-35 d draw:
       mechanical (bearing/wear)    18-40 d     heat_transfer (fouling)   22-45 d     cooling (capacity loss)   10-32 d
     15 % of events (any type) stay ABRUPT: lead 3-8 d, convex shape - these cannot be warned a week ahead by construction.
  2. degradation growth exponent depends on the type (original: 0.6-2.5 for all):
       mechanical 0.8-1.8   heat_transfer 0.6-1.4   cooling 0.8-2.0   abrupt 1.5-2.5
  Still shared hidden health state per event, still the original effect coefficients, severities, partial recoveries and AR(1) wobble.
No time-to-fault feature, no label or timestamp in any sensor, no new sensor, no post-fault information.
Master seeds are new and fixed here before any model was trained on the new data.

    python phase3/src/v4/gen_precursor_v4.py            (writes data/fleet_v4_precursor/<set>/variant_<A|B>/<chiller>/...)
"""
import inspect, json, sys, textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import generate_data as gd, generate_fleet as gf   # noqa: E402

OUT = ROOT / "data" / "fleet_v4_precursor"
LEAD = {"mechanical": (18, 40), "heat_transfer": (22, 45), "cooling": (10, 32)}
SHAPE = {"mechanical": (0.8, 1.8), "heat_transfer": (0.6, 1.4), "cooling": (0.8, 2.0)}
ABRUPT_P, ABRUPT_LEAD, ABRUPT_SHAPE, MIN_LEAD = 0.15, (3, 8), (1.5, 2.5), 3
SETS = {"development": (9101, 24, "uniform"), "holdout_regular": (9102, 12, "uniform"), "holdout_irregular": (9103, 8, "irregular")}
TAG = {"development": "V4D", "holdout_regular": "V4R", "holdout_irregular": "V4I"}


def _draw(rng, typ):
    if rng.uniform() < ABRUPT_P:
        return int(rng.integers(ABRUPT_LEAD[0], ABRUPT_LEAD[1] + 1)), ABRUPT_SHAPE, True
    lo, hi = LEAD[typ]
    return int(rng.integers(lo, hi + 1)), SHAPE[typ], False


def make_events_v4(rng, start, n_days, params, tag, schedule="uniform"):
    """Same lifecycle logic as generate_fleet.make_events, but the fault type is drawn first and decides lead and growth shape."""
    f_lo, f_hi = gf.R["fault_hours"]["range"]
    rec_hi = params["recovery_hours"][1]
    events, types = [], []
    def next_type():
        if not types: types.extend(list(rng.permutation(gf.TYPES)))
        return str(types.pop())
    typ = next_type(); d, shape, abrupt = _draw(rng, typ)
    t = d + 8 + float(rng.uniform(0, 40))
    while t <= n_days - 8:
        fh = int(rng.integers(f_lo, f_hi + 1))
        onset = start + pd.Timedelta(hours=int(round(t * 24)))
        events.append({"id": f"{tag}-E{len(events) + 1:02d}", "type": typ, "onset": onset.strftime("%Y-%m-%d %H:%M"),
                       "degradation_days": d, "fault_hours": fh, "shape_range": list(shape), "abrupt": bool(abrupt)})
        free_from = t + (fh + rec_hi) / 24 + 2
        t_next = t + gf.onset_gap(rng, schedule)
        typ = next_type(); d_next, shape, abrupt = _draw(rng, typ)
        if t_next - d_next < free_from:                      # keep lifecycles from overlapping (as in the original)
            d_next = int(np.floor(t_next - free_from))
            if d_next < MIN_LEAD:
                d_next, t_next = MIN_LEAD, free_from + MIN_LEAD
        t, d = t_next, d_next
    return events


def patch():
    """Idempotent: per-event growth shape in the simulator, event schedule and chiller tags in the fleet wrapper."""
    if getattr(gd, "_v4_patched", False): return
    src = textwrap.dedent(inspect.getsource(gd.simulate_fault_episodes))
    old = 'shape = uniform(rng, settings["shape"])'
    assert src.count(old) == 1
    exec(compile(src.replace(old, 'shape = uniform(rng, event.get("shape_range", settings["shape"]))'), "simulate_fault_episodes_v4", "exec"), gd.__dict__)
    gf.make_events = make_events_v4
    gf.TAGS.update(TAG)
    gd._v4_patched = True


def job(args):
    patch()
    return gf.generate_chiller(args)


def main():
    patch()
    jobs = []
    for name, (master, n, schedule) in SETS.items():
        jobs += [(name, i, v, 18, str(OUT), "standard", master, schedule) for v in ("A", "B") for i in range(n)]
    with ProcessPoolExecutor(3) as ex:
        infos = list(ex.map(job, jobs))
    for name, (master, n, schedule) in SETS.items():
        ch = [i for i in infos if i["set"] == name]
        (OUT / name / "manifest.json").write_text(json.dumps({"set": name, "master_seed": master, "schedule": schedule, "generator": "phase3/src/v4/gen_precursor_v4.py over src/generate_fleet.py",
                                                         "chillers": ch}, indent=1))
        a = [c for c in ch if c["variant"] == "A"]
        print(name, "chillers", len(a), "events", sum(c["fault_events"] for c in a))


if __name__ == "__main__":
    main()
