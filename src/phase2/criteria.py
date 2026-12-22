"""The pre-registered acceptance criteria (docs/improvement/plan.md section 9) as pure functions, shared by the development report,
the final report and the tests. The thresholds are the registered ones, with no tolerance. A missing value never passes."""
import numpy as np

FA_MAX = 0.5            # false alerts per chiller-month of scored time
EARLY_MIN = 0.5         # share of fault events warned at least H/2 before onset
LIFT_MIN = 0.15
STRESS_SHARE = 0.5
FOLD_WINS_MIN = 3


def _num(x):
    return x is not None and bool(np.isfinite(x))


def lift(model_lift):
    return bool(_num(model_lift) and model_lift >= LIFT_MIN)


def interval(diff_p5):
    return bool(_num(diff_p5) and diff_p5 > 0)


def early_warning(model, rule):
    """model / rule: mappings with early_share, fa_per_chiller_month, alerts. Returns (passed, reasons for failure)."""
    share, fa, alerts, rule_share = model.get("early_share"), model.get("fa_per_chiller_month"), model.get("alerts"), rule.get("early_share")
    why = []
    if not (_num(alerts) and alerts > 0):
        why.append("no alerts raised")
    if not (_num(fa) and fa <= FA_MAX):
        why.append(f"false alerts above {FA_MAX} per chiller-month")
    if not (_num(share) and share >= EARLY_MIN):
        why.append("fewer than half of the faults warned early")
    if not (_num(share) and _num(rule_share) and share > rule_share):
        why.append("not more early warnings than the simple rule")
    return not why, why


def folds_and_pilot(fold_wins, pilot_model_ap, pilot_rule_ap):
    return bool(_num(fold_wins) and fold_wins >= FOLD_WINS_MIN and _num(pilot_model_ap) and _num(pilot_rule_ap) and pilot_model_ap > pilot_rule_ap)


def stress(stress_lift, reference_lift):
    return bool(_num(stress_lift) and _num(reference_lift) and reference_lift > 0 and stress_lift >= STRESS_SHARE * reference_lift)


def calibration(brier, constant_brier):
    return bool(_num(brier) and _num(constant_brier) and brier <= constant_brier)


def verdict(development, final):
    """Both arguments map criterion name -> bool. An advantage needs every criterion on development AND on the final test."""
    if final is None:
        return "final test not run"
    ok = bool(development) and bool(final) and all(v is True for v in development.values()) and all(v is True for v in final.values())
    return "meaningful advantage" if ok else "no demonstrated meaningful advantage"
