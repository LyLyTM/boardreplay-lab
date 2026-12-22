"""Differential replay of a digitised board game against single-rule mutants.

A small two-player ring-board game is implemented as a reference engine.
Each *mutant* engine drops or alters exactly one rule, mimicking the kind
of mistake an LLM (or a human) makes when digitising board-game rules into
code.  Test histories are generated on the reference engine and replayed
on a mutant; a mutant is *detected* when the replay diverges.

Everything is exact: detection probabilities under a uniform random legal
policy are computed by dynamic programming over paired (reference, mutant)
states with ``Fraction`` arithmetic, shortest distinguishing histories by
breadth-first search over the paired graph, and equivalence of mutants by
exhausting the reachable paired graph.  Standard library only.
"""
from collections import deque
from fractions import Fraction
from typing import NamedTuple

# --------------------------------------------------------------------------
# Board layout (ring of 8 cells)
#   0 start P0 / lap line    4 start P1
#   1 coin (+1)              5 wall (cannot land; dash may jump over)
#   2 portal -> 6            6 gold coin (+2), portal destination
#   3 shield pickup          7 trap (-1 energy, -1 score)
# Actions are steps -1, 0 (wait, +1 energy), +1, +2 and 3 (dash: +3
# cells, costs 1 energy, cannot dash on two of your turns in a row).
# Landing on the opponent captures: +2 score, opponent returns to its
# start, and the capturer takes another turn -- unless the opponent holds
# a shield, which is consumed instead.  Crossing the lap line forwards
# grants +1 energy.  Energy is capped at 2.  First to 5 points wins.
# Resolution order on landing: portal, then shield, then coin, then trap,
# then capture.  The rulebook also promises a +3 "wall bonus" for landing
# on cell 5, which the wall rule makes unreachable: a dead rule.
# --------------------------------------------------------------------------

N_CELLS = 8
WALL = 5
PORTAL_FROM, PORTAL_TO = 2, 6
TRAP = 7
SHIELD_CELL = 3
COIN_CELLS = (1, 6)                 # bit i of the mask is COIN_CELLS[i]
GOLD_CELL = 6
STARTS = (0, 4)
ACTIONS = (-1, 0, 1, 2, 3)
DASH = 3
SCORE_CAP = 8

RULES = (
    "wrap_move", "portal", "coin_pickup", "gold_double", "shield_pickup",
    "shield_block", "capture", "extra_turn", "trap", "dash",
    "cooldown_block", "wait_regen", "lap_bonus", "wall_block",
    "energy_cap", "game_end", "wall_bonus",
)
DEAD_RULES = ("wall_bonus",)


class Config(NamedTuple):
    wrap: bool = True
    portal: bool = True
    portal_to: int = PORTAL_TO
    coin_before_portal: bool = False
    coin_trap_order: bool = False
    coin_value: int = 1
    gold_value: int = 2
    coins_removed: bool = True
    capture: bool = True
    capture_score: int = 2
    capture_home: str = "victim"      # or "attacker"
    shield_blocks: bool = True
    shield_consumed: bool = True
    trap: bool = True
    dash_cost: int = 1
    dash_needs_energy: bool = True
    cooldown: bool = True
    wait_regen: bool = True
    lap_bonus: bool = True
    wall_blocks: bool = True
    wall_bonus: bool = True
    energy_cap: int = 2
    end_threshold: int = 5
    extra_turn: bool = True


REFERENCE = Config()

# name -> (rule it breaks, config overrides, description)
MUTANTS = {
    "no_wrap": ("wrap_move", {"wrap": False},
                "clamp at board edges instead of wrapping"),
    "no_portal": ("portal", {"portal": False}, "portal does nothing"),
    "portal_wrong_dest": ("portal", {"portal_to": 7},
                          "portal sends you to the trap, not the gold"),
    "coins_worth_2": ("coin_pickup", {"coin_value": 2},
                      "ordinary coins are worth 2, like gold"),
    "gold_not_double": ("gold_double", {"gold_value": 1},
                        "gold coin worth 1 like the rest"),
    "coins_not_removed": ("coin_pickup", {"coins_removed": False},
                          "coins stay on the board after pickup"),
    "no_capture": ("capture", {"capture": False},
                   "landing on the opponent does nothing"),
    "capture_no_score": ("capture", {"capture_score": 0},
                         "capture sends home but scores nothing"),
    "capture_wrong_home": ("capture", {"capture_home": "attacker"},
                           "victim returns to the attacker's start"),
    "shield_ignored": ("shield_block", {"shield_blocks": False},
                       "capture works through a shield"),
    "shield_not_consumed": ("shield_block", {"shield_consumed": False},
                            "shield blocks forever, never consumed"),
    "no_trap": ("trap", {"trap": False}, "trap cell is harmless"),
    "dash_free": ("dash", {"dash_cost": 0, "dash_needs_energy": False},
                  "dash costs no energy and needs none"),
    "no_cooldown": ("cooldown_block", {"cooldown": False},
                    "dash allowed on consecutive turns"),
    "wait_no_regen": ("wait_regen", {"wait_regen": False},
                      "waiting grants no energy"),
    "no_lap_bonus": ("lap_bonus", {"lap_bonus": False},
                     "crossing the lap line grants nothing"),
    "wall_open": ("wall_block", {"wall_blocks": False},
                  "the wall cell can be landed on"),
    "energy_cap_3": ("energy_cap", {"energy_cap": 3},
                     "energy cap is 3, not 2"),
    "end_threshold_6": ("game_end", {"end_threshold": 6},
                         "game ends at 6 points, not 5"),
    "no_extra_turn": ("extra_turn", {"extra_turn": False},
                      "capture grants no extra turn"),
    "dead_rule_dropped": ("wall_bonus", {"wall_bonus": False},
                          "the unreachable wall bonus is omitted"),
    "coin_before_portal": ("portal", {"coin_before_portal": True},
                           "coins checked before the portal resolves, "
                           "so the gold beyond it is missed"),
    "coin_trap_order": ("trap", {"coin_trap_order": True},
                        "trap resolves before coins (cells are disjoint)"),
}


def mutant_config(name):
    return REFERENCE._replace(**MUTANTS[name][1])


def compound_config(names):
    cfg = REFERENCE
    for name in names:
        cfg = cfg._replace(**MUTANTS[name][1])
    return cfg


# State: (pos0, pos1, score0, score1, energy0, energy1, shield0, shield1,
#         cooldown0, cooldown1, coin_mask, turn, winner)  winner -1 = none
INITIAL = (0, 4, 0, 0, 1, 1, 0, 0, 0, 0, 0b11, 0, -1)


def make_state(pos=(0, 4), score=(0, 0), energy=(1, 1), shield=(0, 0),
               cooldown=(0, 0), coins=0b11, turn=0, winner=-1):
    return (pos[0], pos[1], score[0], score[1], energy[0], energy[1],
            shield[0], shield[1], cooldown[0], cooldown[1], coins, turn,
            winner)


def _dest(pos, action, cfg):
    raw = pos + action
    if cfg.wrap:
        return raw % N_CELLS, raw
    return max(0, min(N_CELLS - 1, raw)), raw


_CFG_IDS = {}
_LEGAL_CACHE = {}
_APPLY_CACHE = {}


def _cfg_id(cfg):
    cid = _CFG_IDS.get(cfg)
    if cid is None:
        cid = len(_CFG_IDS)
        _CFG_IDS[cfg] = cid
    return cid


def legal_actions(state, cfg=REFERENCE):
    key = (state, _cfg_id(cfg))
    out = _LEGAL_CACHE.get(key)
    if out is not None:
        return out
    if state[12] != -1:
        out = ()
    else:
        a = state[11]
        acts = []
        for action in ACTIONS:
            if action == DASH:
                if cfg.dash_needs_energy and state[4 + a] < cfg.dash_cost:
                    continue
                if cfg.cooldown and state[8 + a]:
                    continue
            dest, _ = _dest(state[a], action, cfg)
            if cfg.wall_blocks and dest == WALL:
                continue
            acts.append(action)
        out = tuple(acts)
    _LEGAL_CACHE[key] = out
    return out


class _NullSet:
    """Event sink for transitions that do not collect fired rules."""
    def add(self, _item):
        pass

    def __iter__(self):
        return iter(())


def step(state, action, cfg=REFERENCE):
    """Apply a legal action; return (new_state, frozenset of rules fired)."""
    if action not in legal_actions(state, cfg):
        raise ValueError(f"illegal action {action} in state {state}")
    return _apply(state, action, cfg, True)


def transition(state, action, cfg=REFERENCE):
    """Next state only (action must be legal); faster than ``step``."""
    return _apply(state, action, cfg, False)[0]


def _apply(state, action, cfg, collect):
    key = (state, action, _cfg_id(cfg), collect)
    out = _APPLY_CACHE.get(key)
    if out is None:
        out = _apply_uncached(state, action, cfg, collect)
        _APPLY_CACHE[key] = out
    return out


def _apply_uncached(state, action, cfg, collect):
    pos = [state[0], state[1]]
    score = [state[2], state[3]]
    energy = [state[4], state[5]]
    shield = [state[6], state[7]]
    cooldown = [state[8], state[9]]
    coins = state[10]
    a, b = state[11], 1 - state[11]
    events = set() if collect else _NullSet()

    # legal-set rules observable at the start of the turn
    if collect:
        if cfg.wall_blocks and any(
                _dest(pos[a], act, cfg)[0] == WALL for act in ACTIONS):
            events.add("wall_block")
        if cooldown[a] and energy[a] >= cfg.dash_cost:
            events.add("cooldown_block")

    def gain_energy(rule):
        if energy[a] >= cfg.energy_cap:
            events.add("energy_cap")
        else:
            energy[a] += 1
        events.add(rule)

    extra_turn = False
    if action == 0:                                   # wait
        if cfg.wait_regen:
            gain_energy("wait_regen")
        cooldown[a] = 0
    else:
        if action == DASH:
            energy[a] -= cfg.dash_cost
            cooldown[a] = 1
            events.add("dash")
        else:
            cooldown[a] = 0
        dest, raw = _dest(pos[a], action, cfg)
        if cfg.wrap and not (0 <= raw < N_CELLS):
            events.add("wrap_move")
        if cfg.wrap and raw >= N_CELLS and cfg.lap_bonus:
            gain_energy("lap_bonus")
        pos[a] = dest

        # landing resolution order: [coin] portal wall-bonus shield
        # coin/trap (order configurable) capture
        coin_done = trap_done = False
        for stage in range(3):
            if stage == 0 and not cfg.coin_before_portal:
                continue
            if stage == 1:
                if dest == PORTAL_FROM and cfg.portal:
                    dest = cfg.portal_to
                    pos[a] = dest
                    events.add("portal")
                if dest == WALL and cfg.wall_bonus:   # unreachable in ref
                    score[a] = min(SCORE_CAP, score[a] + 3)
                    events.add("wall_bonus")
                if dest == SHIELD_CELL and not shield[a]:
                    shield[a] = 1
                    events.add("shield_pickup")
                if cfg.coin_before_portal:
                    continue
            # coin and trap stages (stage 0 only if coin_before_portal)
            order = ("trap", "coin") if cfg.coin_trap_order \
                else ("coin", "trap")
            for what in order:
                if what == "coin" and not coin_done:
                    coin_done = True
                    if dest in COIN_CELLS:
                        bit = 1 << COIN_CELLS.index(dest)
                        if coins & bit:
                            value = (cfg.gold_value if dest == GOLD_CELL
                                     else cfg.coin_value)
                            score[a] = min(SCORE_CAP, score[a] + value)
                            if cfg.coins_removed:
                                coins &= ~bit
                            events.add("coin_pickup")
                            if dest == GOLD_CELL:
                                events.add("gold_double")
                elif what == "trap" and not trap_done and \
                        (stage == 2 or cfg.coin_trap_order):
                    trap_done = True
                    if dest == TRAP and cfg.trap:
                        energy[a] = max(0, energy[a] - 1)
                        score[a] = max(0, score[a] - 1)
                        events.add("trap")
        if dest == pos[b]:
            if shield[b] and cfg.shield_blocks:
                if cfg.shield_consumed:
                    shield[b] = 0
                events.add("shield_block")
            elif cfg.capture:
                score[a] = min(SCORE_CAP, score[a] + cfg.capture_score)
                pos[b] = STARTS[b] if cfg.capture_home == "victim" \
                    else STARTS[a]
                events.add("capture")
                if cfg.extra_turn:
                    extra_turn = True
                    events.add("extra_turn")

    winner = -1
    if score[a] >= cfg.end_threshold:
        winner = a
        events.add("game_end")
    turn = a if (extra_turn and winner == -1) else b
    if winner != -1:
        turn = a
    new_state = (pos[0], pos[1], score[0], score[1], energy[0], energy[1],
                 shield[0], shield[1], cooldown[0], cooldown[1], coins,
                 turn, winner)
    return new_state, frozenset(events) if collect else None


# --------------------------------------------------------------------------
# Replay and divergence
# --------------------------------------------------------------------------

PROJECTIONS = ("full", "board", "score", "winner")


def project(state, projection):
    if projection == "full":
        return state
    if projection == "board":
        return (state[0], state[1], state[10], state[11])
    if projection == "score":
        return (state[2], state[3], state[12])
    if projection == "winner":
        return (state[12],)
    raise ValueError(projection)


def replay(history, cfg):
    """Replay a history; return (states, events_per_step).

    Raises ValueError if an action is illegal under ``cfg``.
    """
    state = INITIAL
    states, events = [state], []
    for action in history:
        state, fired = step(state, action, cfg)
        states.append(state)
        events.append(fired)
    return states, events


def divergence(history, cfg, projection="full", legal_sets=True):
    """First divergence of mutant ``cfg`` replaying ``history``.

    Returns (ply, kind) or None.  ``ply`` counts actions already taken when
    the divergence is observed (0 = before any action).  Kinds:
    ``legal_set`` (exposed legal moves differ), ``illegal`` (the history's
    next action is illegal for the mutant), ``state`` (projected states
    differ).  The history must be legal on the reference engine.
    """
    ref = mut = INITIAL
    for ply, action in enumerate(history):
        if legal_sets and legal_actions(ref) != legal_actions(mut, cfg):
            return ply, "legal_set"
        ref = transition(ref, action)
        if action not in legal_actions(mut, cfg):
            return ply, "illegal"
        mut = transition(mut, action, cfg)
        if project(ref, projection) != project(mut, projection):
            return ply + 1, "state"
    if legal_sets and legal_actions(ref) != legal_actions(mut, cfg):
        return len(history), "legal_set"
    return None


def fired_rules(history):
    _, events = replay(history, REFERENCE)
    out = set()
    for fired in events:
        out |= fired
    return out


# --------------------------------------------------------------------------
# Exact reachability, witnesses, equivalence
# --------------------------------------------------------------------------

def reachable_states(cfg=REFERENCE):
    seen = {INITIAL}
    queue = deque([INITIAL])
    while queue:
        state = queue.popleft()
        for action in legal_actions(state, cfg):
            nxt = transition(state, action, cfg)
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def shortest_witness(cfg, projection="full", legal_sets=True,
                     max_depth=None):
    """Shortest reference history whose replay diverges on ``cfg``.

    BFS over paired (reference, mutant) states that have not diverged yet.
    Returns the history as a tuple, or None if no witness exists within
    ``max_depth`` (None with max_depth=None proves equivalence under the
    chosen observable).
    """
    if legal_sets and legal_actions(INITIAL) != legal_actions(INITIAL, cfg):
        return ()
    if projection == "full":
        # Non-diverged pairs lie on the diagonal (states are equal), so
        # BFS over single reference states is exact and far smaller.
        parent = {INITIAL: None}
        queue = deque([(INITIAL, 0)])
        while queue:
            state, depth = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            mut_legal = legal_actions(state, cfg)
            for action in legal_actions(state):
                if action not in mut_legal:
                    return _reconstruct(parent, state) + (action,)
                ref2 = transition(state, action)
                mut2 = transition(state, action, cfg)
                if ref2 != mut2:
                    return _reconstruct(parent, state) + (action,)
                if legal_sets and legal_actions(ref2) != \
                        legal_actions(ref2, cfg):
                    return _reconstruct(parent, state) + (action,)
                if ref2 not in parent:
                    parent[ref2] = (state, action)
                    queue.append((ref2, depth + 1))
        return None
    start = (INITIAL, INITIAL)
    parent = {start: None}
    queue = deque([(start, 0)])
    while queue:
        (ref, mut), depth = queue.popleft()
        if max_depth is not None and depth >= max_depth:
            continue
        for action in legal_actions(ref):
            if action not in legal_actions(mut, cfg):
                return _reconstruct(parent, (ref, mut)) + (action,)
            ref2 = transition(ref, action)
            mut2 = transition(mut, action, cfg)
            if project(ref2, projection) != project(mut2, projection):
                return _reconstruct(parent, (ref, mut)) + (action,)
            if legal_sets and legal_actions(ref2) != legal_actions(mut2, cfg):
                return _reconstruct(parent, (ref, mut)) + (action,)
            pair = (ref2, mut2)
            if pair not in parent:
                parent[pair] = ((ref, mut), action)
                queue.append((pair, depth + 1))
    return None


def _reconstruct(parent, pair):
    actions = []
    while parent[pair] is not None:
        pair, action = parent[pair]
        actions.append(action)
    return tuple(reversed(actions))


_RULE_HISTORY_CACHE = {}


def shortest_rule_history(rule):
    """Shortest reference history in which ``rule`` fires, or None."""
    if rule in _RULE_HISTORY_CACHE:
        return _RULE_HISTORY_CACHE[rule]
    result = _shortest_rule_history(rule)
    _RULE_HISTORY_CACHE[rule] = result
    return result


def _shortest_rule_history(rule):
    parent = {INITIAL: None}
    queue = deque([INITIAL])
    while queue:
        state = queue.popleft()
        for action in legal_actions(state):
            nxt, fired = step(state, action)
            if rule in fired:
                return _reconstruct(parent, state) + (action,)
            if nxt not in parent:
                parent[nxt] = (state, action)
                queue.append(nxt)
    return None


# --------------------------------------------------------------------------
# Exact detection probability under uniform random legal play
# --------------------------------------------------------------------------

_SCALE = 60          # lcm of possible legal-action counts (1..5)


def detection_curve(cfg, depths, projection="full", legal_sets=True):
    """Exact detection probabilities at each depth in ``depths``.

    One integer DP pass: masses are integers over the common denominator
    ``60**ply`` (terminal histories are scaled up each ply), so results
    are exact Fractions without per-step gcd reductions.
    """
    depths = sorted(depths)
    out = {}
    if legal_sets and legal_actions(INITIAL) != legal_actions(INITIAL, cfg):
        return {d: Fraction(1) for d in depths}
    diagonal = projection == "full"
    dist = {INITIAL: 1} if diagonal else {(INITIAL, INITIAL): 1}
    detected = 0
    ply = 0
    for target in depths:
        while ply < target:
            detected *= _SCALE      # rescale earlier detections
            nxt = {}
            for key, mass in dist.items():
                ref = key if diagonal else key[0]
                mut = key if diagonal else key[1]
                actions = legal_actions(ref)
                if not actions:                # terminal: history ended
                    nxt[key] = nxt.get(key, 0) + mass * _SCALE
                    continue
                share = mass * (_SCALE // len(actions))
                mut_legal = legal_actions(mut, cfg)
                for action in actions:
                    if action not in mut_legal:
                        detected += share
                        continue
                    ref2 = transition(ref, action)
                    mut2 = transition(mut, action, cfg)
                    if project(ref2, projection) != project(mut2, projection):
                        detected += share
                    elif legal_sets and legal_actions(ref2) != \
                            legal_actions(mut2, cfg):
                        detected += share
                    else:
                        pair = ref2 if diagonal else (ref2, mut2)
                        nxt[pair] = nxt.get(pair, 0) + share
            dist = nxt
            ply += 1
            if not dist:
                detected *= _SCALE ** (target - ply)
                ply = target
                break
        out[target] = Fraction(detected, _SCALE ** target)
    return out


def detection_probability(cfg, depth, projection="full", legal_sets=True):
    """Exact P(replay diverges within ``depth`` plies) as a Fraction.

    The history is generated by uniform random legal play on the reference
    engine (stopping at a terminal state).  DP over non-diverged paired
    states; diverged mass is absorbing.
    """
    return detection_curve(cfg, [depth], projection, legal_sets)[depth]


def rule_fire_probability(rule, depth):
    """Exact P(``rule`` fires within ``depth`` plies of random play)."""
    dist = {INITIAL: 1}
    fired = 0
    for _ in range(depth):
        fired *= _SCALE
        nxt = {}
        for state, mass in dist.items():
            actions = legal_actions(state)
            if not actions:
                nxt[state] = nxt.get(state, 0) + mass * _SCALE
                continue
            share = mass * (_SCALE // len(actions))
            for action in actions:
                state2, events = step(state, action)
                if rule in events:
                    fired += share
                else:
                    nxt[state2] = nxt.get(state2, 0) + share
        dist = nxt
    return Fraction(fired, _SCALE ** depth)


def detection_by_kind(cfg, depth):
    """Exact first-divergence mass split by kind, within ``depth`` plies."""
    kinds = {"legal_set": 0, "illegal": 0, "state": 0}
    if legal_actions(INITIAL) != legal_actions(INITIAL, cfg):
        kinds["legal_set"] = _SCALE ** depth
        return {k: Fraction(v, _SCALE ** depth) for k, v in kinds.items()}
    dist = {INITIAL: 1}          # diagonal: non-diverged states are equal
    for _ in range(depth):
        for kind in kinds:
            kinds[kind] *= _SCALE
        nxt = {}
        for state, mass in dist.items():
            actions = legal_actions(state)
            if not actions:
                nxt[state] = nxt.get(state, 0) + mass * _SCALE
                continue
            share = mass * (_SCALE // len(actions))
            mut_legal = legal_actions(state, cfg)
            for action in actions:
                if action not in mut_legal:
                    kinds["illegal"] += share
                    continue
                ref2 = transition(state, action)
                mut2 = transition(state, action, cfg)
                if ref2 != mut2:
                    kinds["state"] += share
                elif legal_actions(ref2) != legal_actions(ref2, cfg):
                    kinds["legal_set"] += share
                else:
                    nxt[ref2] = nxt.get(ref2, 0) + share
        dist = nxt
    return {k: Fraction(v, _SCALE ** depth) for k, v in kinds.items()}


# --------------------------------------------------------------------------
# Suites, minimisation, random histories
# --------------------------------------------------------------------------

def directed_suite():
    """One shortest history per fireable rule (rule-directed generation)."""
    suite = {}
    for rule in RULES:
        history = shortest_rule_history(rule)
        if history is not None:
            suite[rule] = history
    return suite


def suite_detection(suite, cfg, projection="full", legal_sets=True):
    return any(divergence(h, cfg, projection, legal_sets) is not None
               for h in suite)


def random_history(rng, depth):
    state, history = INITIAL, []
    for _ in range(depth):
        actions = legal_actions(state)
        if not actions:
            break
        action = rng.choice(actions)
        history.append(action)
        state = transition(state, action)
    return tuple(history)


def minimise(history, cfg):
    """Greedy 1-minimisation of a failing history by action deletion.

    A deletion is kept only if the shortened history is still legal on the
    reference engine and still diverges on the mutant.
    """
    if divergence(history, cfg) is None:
        raise ValueError("history does not diverge")
    history = list(history)
    changed = True
    while changed:
        changed = False
        for i in range(len(history)):
            candidate = tuple(history[:i] + history[i + 1:])
            try:
                replay(candidate, REFERENCE)
            except ValueError:
                continue
            if divergence(candidate, cfg) is not None:
                history = list(candidate)
                changed = True
                break
    return tuple(history)


def histories_needed(pass_prob, confidence=Fraction(19, 20)):
    """Random histories for ``confidence`` detection, given per-history
    pass probability ``pass_prob`` (exact Fraction); None if undetectable."""
    if pass_prob >= 1:
        return None
    if pass_prob == 0:
        return 1
    import math
    return math.ceil(math.log(1 - float(confidence)) /
                     math.log(float(pass_prob)))
