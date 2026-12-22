import random
import unittest
from fractions import Fraction

from boardreplay import (
    INITIAL, MUTANTS, REFERENCE, RULES, compound_config, detection_by_kind,
    detection_curve, detection_probability, directed_suite, divergence,
    fired_rules, histories_needed, legal_actions, make_state, minimise,
    mutant_config, random_history, replay, rule_fire_probability,
    shortest_rule_history, shortest_witness, step, suite_detection,
    transition,
)


def brute_detection(cfg, depth):
    """Enumerate every random-play history; exact detection probability."""
    total = Fraction(0)

    def rec(state, history, prob):
        nonlocal total
        actions = legal_actions(state)
        if len(history) == depth or not actions:
            if divergence(history, cfg) is not None:
                total += prob
            return
        for action in actions:
            rec(transition(state, action), history + (action,),
                prob / len(actions))

    rec(INITIAL, (), Fraction(1))
    return total


class EngineTest(unittest.TestCase):
    def test_initial_legal_actions(self):
        self.assertEqual(legal_actions(INITIAL), (-1, 0, 1, 2, 3))

    def test_portal_collects_gold(self):
        state, fired = step(INITIAL, 2)
        self.assertEqual(state[0], 6)
        self.assertEqual(state[2], 2)
        self.assertEqual(fired, {"portal", "coin_pickup", "gold_double"})

    def test_coin_before_portal_misses_gold(self):
        cfg = mutant_config("coin_before_portal")
        state, _ = step(INITIAL, 2, cfg)
        self.assertEqual((state[0], state[2]), (6, 0))

    def test_trap_and_wrap(self):
        state, fired = step(INITIAL, -1)
        self.assertEqual((state[0], state[4]), (7, 0))
        self.assertIn("trap", fired)
        self.assertIn("wrap_move", fired)

    def test_wall_cannot_be_landed_on_but_dash_jumps_it(self):
        state = make_state(pos=(3, 4))
        self.assertNotIn(2, legal_actions(state))       # 3+2 = wall
        self.assertIn(3, legal_actions(state))          # dash over it
        landed, _ = step(state, 3)
        self.assertEqual(landed[0], 6)

    def test_dash_cost_and_cooldown(self):
        state, _ = step(INITIAL, 3)                     # dash to shield
        self.assertEqual((state[0], state[4], state[6], state[8]),
                         (3, 0, 1, 1))
        state, _ = step(state, 0)                       # opponent waits
        self.assertNotIn(3, legal_actions(state))       # cooldown + energy
        state = make_state(pos=(0, 4), energy=(2, 1), cooldown=(1, 0))
        self.assertNotIn(3, legal_actions(state))       # cooldown alone
        cfg = mutant_config("no_cooldown")
        self.assertIn(3, legal_actions(state, cfg))

    def test_capture_extra_turn_and_shield_block(self):
        state, fired = replay((-1, 3), REFERENCE)[0][-1], None
        states, events = replay((-1, 3), REFERENCE)
        state = states[-1]
        # P0 traps to 7, P1 dashes 4->7 capturing: +2, P0 home, P1 again
        self.assertEqual((state[0], state[1], state[3], state[11]),
                         (0, 7, 2, 1))
        self.assertIn("capture", events[-1])
        self.assertIn("extra_turn", events[-1])
        states, events = replay((3, -1), REFERENCE)
        state = states[-1]
        # P0 dashes to shield at 3, P1 steps 4->3: shield blocks, consumed
        self.assertEqual((state[0], state[1], state[6], state[2]),
                         (3, 3, 0, 0))
        self.assertIn("shield_block", events[-1])

    def test_wait_regen_and_energy_cap(self):
        state, fired = step(INITIAL, 0)
        self.assertEqual(state[4], 2)
        self.assertIn("wait_regen", fired)
        state = make_state(energy=(2, 1))
        state, fired = step(state, 0)
        self.assertEqual(state[4], 2)
        self.assertIn("energy_cap", fired)

    def test_game_end(self):
        state = make_state(pos=(0, 4), score=(4, 0))
        state, fired = step(state, 1)                   # coin: 4+1 = 5
        self.assertEqual(state[12], 0)
        self.assertIn("game_end", fired)
        self.assertEqual(legal_actions(state), ())

    def test_illegal_action_raises(self):
        with self.assertRaises(ValueError):
            step(make_state(pos=(3, 4)), 2)


class DivergenceTest(unittest.TestCase):
    def test_reference_never_diverges(self):
        rng = random.Random(7)
        for _ in range(50):
            history = random_history(rng, 16)
            self.assertIsNone(divergence(history, REFERENCE))

    def test_known_divergences(self):
        self.assertEqual(divergence((2,), mutant_config("no_portal")),
                         (1, "state"))
        self.assertEqual(divergence((1,), mutant_config("coins_worth_2")),
                         (1, "state"))
        self.assertIsNone(divergence((0,), mutant_config("no_portal")))

    def test_legal_set_divergence_kind(self):
        # wall_open exposes the wall landing in its legal set before any
        # state difference: from cell 3, action +2 becomes legal.
        cfg = mutant_config("wall_open")
        # After any first action it is P1's turn on cell 4, where +1 lands
        # on the wall: legal for the mutant, illegal for the reference.
        self.assertEqual(divergence((3,), cfg), (1, "legal_set"))
        self.assertIsNone(divergence((3, 0), cfg, legal_sets=False))
        self.assertEqual(detection_probability(cfg, 1), 1)
        self.assertEqual(
            detection_probability(cfg, 8, legal_sets=False), 0)

    def test_projection_hides_energy_difference(self):
        cfg = mutant_config("dash_free")
        self.assertIsNotNone(divergence((3,), cfg))
        self.assertIsNone(divergence((3,), cfg, projection="board"))
        self.assertIsNone(divergence((3,), cfg, projection="score"))


class ExactAnalysisTest(unittest.TestCase):
    def test_detection_matches_brute_force(self):
        for name in ("no_portal", "shield_not_consumed", "energy_cap_3",
                     "no_cooldown", "wall_open"):
            cfg = mutant_config(name)
            self.assertEqual(detection_probability(cfg, 6),
                             brute_detection(cfg, 6), name)

    def test_detection_curve_monotone_and_consistent(self):
        cfg = mutant_config("no_capture")
        curve = detection_curve(cfg, [4, 8, 10])
        self.assertEqual(curve[8], detection_probability(cfg, 8))
        self.assertLessEqual(curve[4], curve[8])
        self.assertLessEqual(curve[8], curve[10])

    def test_detection_by_kind_sums_to_total(self):
        cfg = mutant_config("wall_open")
        kinds = detection_by_kind(cfg, 8)
        self.assertEqual(sum(kinds.values()),
                         detection_probability(cfg, 8))
        self.assertGreater(kinds["legal_set"], 0)

    def test_equivalent_mutants_have_no_witness(self):
        # Dead rule: wall landing is illegal, so the bonus never fires.
        # Coin/trap order: coin cells {1,6} and trap {7} are disjoint.
        for name in ("dead_rule_dropped", "coin_trap_order"):
            cfg = mutant_config(name)
            self.assertIsNone(shortest_witness(cfg, max_depth=7), name)
            self.assertEqual(detection_probability(cfg, 8), 0, name)

    def test_every_other_mutant_has_short_witness(self):
        for name in MUTANTS:
            if name in ("dead_rule_dropped", "coin_trap_order"):
                continue
            witness = shortest_witness(mutant_config(name), max_depth=6)
            self.assertIsNotNone(witness, name)
            self.assertIsNotNone(
                divergence(witness, mutant_config(name)), name)

    def test_witness_is_minimal_for_portal(self):
        witness = shortest_witness(mutant_config("no_portal"))
        self.assertEqual(len(witness), 1)

    def test_rule_histories_and_dead_rule(self):
        for rule in RULES:
            history = shortest_rule_history(rule)
            if rule == "wall_bonus":
                self.assertIsNone(history)
            else:
                self.assertIn(rule, fired_rules(history), rule)

    def test_rule_fire_probability_bounds(self):
        self.assertEqual(rule_fire_probability("wall_bonus", 8), 0)
        p = rule_fire_probability("portal", 8)
        self.assertGreater(p, Fraction(1, 2))
        self.assertLess(p, 1)

    def test_directed_suite_covers_all_fireable_rules(self):
        suite = directed_suite()
        self.assertEqual(set(suite), set(RULES) - {"wall_bonus"})
        covered = set()
        for history in suite.values():
            covered |= fired_rules(history)
        self.assertEqual(covered, set(RULES) - {"wall_bonus"})

    def test_directed_suite_detects_most_mutants(self):
        suite = list(directed_suite().values())
        detected = {name for name in MUTANTS
                    if suite_detection(suite, mutant_config(name))}
        self.assertNotIn("dead_rule_dropped", detected)
        self.assertNotIn("coin_trap_order", detected)
        self.assertGreaterEqual(len(detected), len(MUTANTS) - 4)

    def test_histories_needed(self):
        self.assertEqual(histories_needed(Fraction(1, 2)), 5)
        self.assertEqual(histories_needed(Fraction(0)), 1)
        self.assertIsNone(histories_needed(Fraction(1)))

    def test_compound_mutant_config(self):
        cfg = compound_config(["no_portal", "no_trap"])
        self.assertFalse(cfg.portal)
        self.assertFalse(cfg.trap)
        self.assertIsNotNone(divergence((2,), cfg))


class MinimiseTest(unittest.TestCase):
    def test_minimise_shrinks_and_stays_failing(self):
        cfg = mutant_config("no_portal")
        rng = random.Random(11)
        history = None
        for _ in range(200):
            candidate = random_history(rng, 14)
            if divergence(candidate, cfg) is not None:
                history = candidate
                break
        self.assertIsNotNone(history)
        shrunk = minimise(history, cfg)
        self.assertLessEqual(len(shrunk), len(history))
        self.assertIsNotNone(divergence(shrunk, cfg))
        # 1-minimal: deleting any single action breaks the failure
        for i in range(len(shrunk)):
            candidate = shrunk[:i] + shrunk[i + 1:]
            try:
                replay(candidate, REFERENCE)
            except ValueError:
                continue
            self.assertIsNone(divergence(candidate, cfg))

    def test_minimise_rejects_passing_history(self):
        with self.assertRaises(ValueError):
            minimise((0, 0), mutant_config("no_portal"))


if __name__ == "__main__":
    unittest.main()
