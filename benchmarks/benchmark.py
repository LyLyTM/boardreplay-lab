"""Eight exact tables for differential replay against rule mutants."""
import os
import random
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from boardreplay import (  # noqa: E402
    MUTANTS, RULES, compound_config, detection_by_kind, detection_curve,
    detection_probability, directed_suite, divergence, fired_rules,
    histories_needed, minimise, mutant_config, random_history,
    reachable_states, rule_fire_probability, shortest_witness,
    suite_detection,
)


def table(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()

    table("1. Mutant census: shortest witness (<=6 plies) and exact "
          "random-play detection")
    census = {}
    print(f"{'mutant':22s} {'rule':15s} {'wit':>4s} {'witS':>5s} "
          f"{'d6':>7s} {'d9':>7s} {'d12':>7s}")
    for name, (rule, _, _) in MUTANTS.items():
        cfg = mutant_config(name)
        wit = shortest_witness(cfg, max_depth=6)
        wit_s = shortest_witness(cfg, legal_sets=False, max_depth=6)
        curve = detection_curve(cfg, [6, 9, 12])
        census[name] = curve
        fmt = lambda w: "-" if w is None else str(len(w))  # noqa: E731
        print(f"{name:22s} {rule:15s} {fmt(wit):>4s} {fmt(wit_s):>5s} "
              f"{float(curve[6]):7.4f} {float(curve[9]):7.4f} "
              f"{float(curve[12]):7.4f}")

    table("2. Rule coverage: exact P(rule fires in 12 random plies) vs "
          "detection of its mutant")
    for rule in RULES:
        fire = rule_fire_probability(rule, 12)
        mutants = [n for n, (r, _, _) in MUTANTS.items() if r == rule]
        det = ", ".join(f"{n}={float(census[n][12]):.4f}" for n in mutants)
        print(f"{rule:15s} fire={float(fire):.4f}  {det}")
    rng = random.Random(42)
    coverages = [len(fired_rules(random_history(rng, 12)))
                 for _ in range(2000)]
    print(f"random 12-ply history coverage: mean "
          f"{sum(coverages) / len(coverages):.2f}/{len(RULES)} rules, "
          f"max {max(coverages)} (dead rule caps it at {len(RULES) - 1})")

    table("3. Observable projection (state-only, depth 10): what the "
          "test harness can see decides what it can catch")
    selected = ["dash_free", "energy_cap_3", "no_lap_bonus",
                "coins_worth_2", "no_capture", "shield_not_consumed",
                "end_threshold_6", "no_extra_turn"]
    print(f"{'mutant':22s} {'full':>7s} {'board':>7s} {'score':>7s} "
          f"{'winner':>7s}")
    for name in selected:
        cfg = mutant_config(name)
        vals = [float(detection_probability(cfg, 10, projection=p,
                                             legal_sets=False))
                for p in ("full", "board", "score", "winner")]
        print(f"{name:22s} " + " ".join(f"{v:7.4f}" for v in vals))

    table("4. First-divergence kind at depth 12 (full observable)")
    for name in ["wall_open", "no_cooldown", "dash_free", "no_portal",
                 "end_threshold_6"]:
        kinds = detection_by_kind(mutant_config(name), 12)
        state_only = detection_probability(mutant_config(name), 12,
                                           legal_sets=False)
        print(f"{name:22s} legal_set={float(kinds['legal_set']):.4f} "
              f"illegal={float(kinds['illegal']):.4f} "
              f"state={float(kinds['state']):.4f} "
              f"state-only-total={float(state_only):.4f}")

    table("5. Rule-directed suite vs random histories (same ply budget)")
    suite = directed_suite()
    histories = list(suite.values())
    total_plies = sum(len(h) for h in histories)
    detected = [n for n in MUTANTS
                if suite_detection(histories, mutant_config(n))]
    detected_state = [n for n in MUTANTS
                      if suite_detection(histories, mutant_config(n),
                                         legal_sets=False)]
    print(f"directed suite: {len(histories)} histories, {total_plies} "
          f"plies, detects {len(detected)}/{len(MUTANTS)} mutants "
          f"(state-only {len(detected_state)}); misses "
          f"{[n for n in MUTANTS if n not in detected]}")
    for k in (1, 2, 3, 5, 10):
        expected = sum(1 - float(1 - census[n][12]) ** k for n in MUTANTS)
        print(f"random: {k} histories x 12 plies = {12 * k} plies, "
              f"expected mutants detected {expected:.2f}/{len(MUTANTS)}")

    table("6. Per-history fidelity vs full-suite pass (12-ply histories)")
    passes = [1 - census[n][12] for n in MUTANTS]
    fidelity = sum(passes, Fraction(0)) / len(passes)
    print(f"mean per-history pass (fidelity analogue): "
          f"{float(fidelity):.4f}")
    for k in (1, 3, 10, 30, 100):
        full = sum(float(q) ** k for q in passes) / len(passes)
        print(f"suite of {k:3d} histories: expected fraction of mutants "
              f"passing the whole suite {full:.4f}")

    table("7. Compound mutants (depth 9): masking and subsumption")
    pairs = [("no_portal", "coin_before_portal"),
             ("no_capture", "no_extra_turn"),
             ("shield_ignored", "shield_not_consumed"),
             ("capture_no_score", "end_threshold_6"),
             ("energy_cap_3", "wait_no_regen"),
             ("dash_free", "no_cooldown"),
             ("coins_worth_2", "gold_not_double"),
             ("no_trap", "portal_wrong_dest")]
    for a, b in pairs:
        da = float(detection_probability(mutant_config(a), 9))
        db = float(detection_probability(mutant_config(b), 9))
        dab = float(detection_probability(compound_config([a, b]), 9))
        print(f"{a} + {b}: {da:.4f}, {db:.4f} -> {dab:.4f} "
              f"(independent would be {1 - (1 - da) * (1 - db):.4f})")

    table("8. Minimising failing histories; histories for 95% detection")
    rng = random.Random(123)
    for name in ["no_portal", "shield_not_consumed", "energy_cap_3",
                 "end_threshold_6"]:
        cfg = mutant_config(name)
        lens, shrunk, tries = [], [], 0
        while len(lens) < 30 and tries < 5000:
            tries += 1
            history = random_history(rng, 16)
            if divergence(history, cfg) is not None:
                lens.append(len(history))
                shrunk.append(len(minimise(history, cfg)))
        needed = histories_needed(1 - census[name][12])
        print(f"{name:22s} failing length {sum(lens) / len(lens):.2f} -> "
              f"minimised {sum(shrunk) / len(shrunk):.2f} "
              f"(max {max(shrunk)}); random 12-ply histories for 95% "
              f"detection: {needed}")
    for name in ["shield_ignored", "end_threshold_6", "dead_rule_dropped"]:
        needed = histories_needed(1 - census[name][12])
        print(f"{name:22s} histories for 95% detection: {needed}")

    reach = reachable_states()
    print(f"\nreachable reference states: {len(reach)} "
          f"(terminal {sum(1 for s in reach if s[12] != -1)}, "
          f"on wall cell {sum(1 for s in reach if 5 in (s[0], s[1]))})")
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
