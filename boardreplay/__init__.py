"""Differential replay of a digitised board game against rule mutants."""
from .core import (  # noqa: F401
    ACTIONS, DEAD_RULES, INITIAL, MUTANTS, REFERENCE, RULES, Config,
    compound_config, detection_by_kind, detection_curve,
    detection_probability,
    directed_suite, divergence, fired_rules, histories_needed,
    legal_actions, make_state, minimise, mutant_config, project,
    random_history, reachable_states, replay, rule_fire_probability,
    shortest_rule_history, shortest_witness, step, suite_detection,
    transition,
)

__version__ = "0.1.0"
