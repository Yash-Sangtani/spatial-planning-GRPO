import pytest

from spatial_planning.families import sokoban
from spatial_planning.families.sokoban import Level, solve, verify

# One box, one push to the right solves it.
ONE_PUSH = """\
#####
#@$.#
#####"""

# Player is right of the box; one push left solves it.
WALK_AROUND = """\
######
#____#
#_.$@#
#____#
######"""


def test_render_parse_roundtrip():
    lvl = Level.parse(WALK_AROUND)
    assert lvl.render() == WALK_AROUND


def test_parse_rejects_bad_levels():
    with pytest.raises(ValueError):
        Level.parse("###\n#$#\n###")          # no player
    with pytest.raises(ValueError):
        Level.parse("####\n#@$#\n####")       # box without goal


def test_verify_solution():
    lvl = Level.parse(ONE_PUSH)
    r = verify(lvl, ["R"])
    assert r.legal and r.solved and r.n_moves == 1


def test_verify_wall_is_illegal():
    lvl = Level.parse(ONE_PUSH)
    r = verify(lvl, ["U"])
    assert not r.legal and not r.solved and r.illegal_step == 0


def test_verify_push_into_wall_is_illegal():
    lvl = Level.parse(ONE_PUSH)
    r = verify(lvl, ["R", "R"])   # second push moves box into the wall
    assert not r.legal and r.illegal_step == 1


def test_verify_double_box_push_is_illegal():
    lvl = Level.parse("######\n#@$$.#\n#___.#\n######")
    r = verify(lvl, ["R"])
    assert not r.legal


def test_verify_legal_but_unsolved():
    lvl = Level.parse(WALK_AROUND)
    r = verify(lvl, ["U"])
    assert r.legal and not r.solved


def test_verify_solved_then_extra_moves_must_end_solved():
    lvl = Level.parse(WALK_AROUND)
    # Push the box onto the goal, then push it off again.
    r = verify(lvl, ["L", "L"])
    assert r.legal and not r.solved


def test_solver_is_optimal_on_known_levels():
    assert solve(Level.parse(ONE_PUSH)) == ["R"]
    plan = solve(Level.parse(WALK_AROUND))
    assert plan == ["L"]


def test_solver_finds_longer_optimal_plan():
    lvl = Level.parse("""\
#######
#_____#
#_$_._#
#@____#
#######""")
    plan = solve(lvl)
    assert plan is not None and verify(lvl, plan).solved
    # Step up beside the box, then push right twice: U R R.
    assert len(plan) == 3


def test_solver_returns_none_on_unsolvable():
    # Box in a non-goal corner cannot move.
    lvl = Level.parse("#####\n#$_.#\n#@__#\n#####")
    assert solve(lvl) is None


@pytest.mark.parametrize("difficulty", sorted(sokoban.DIFFICULTIES))
def test_generator_is_deterministic(difficulty):
    a = sokoban.generate(7, difficulty)
    b = sokoban.generate(7, difficulty)
    assert a.level == b.level and a.optimal == b.optimal


@pytest.mark.parametrize("difficulty", sorted(sokoban.DIFFICULTIES))
def test_generated_levels_are_valid(difficulty):
    cfg = sokoban.DIFFICULTIES[difficulty]
    for seed in range(5):
        p = sokoban.generate(seed, difficulty)
        assert not p.level.solved
        assert len(p.level.boxes) == cfg.n_boxes
        assert cfg.min_moves <= len(p.optimal) <= cfg.max_moves
        assert verify(p.level, list(p.optimal)).solved
        # The solver is optimal, so a one-move-shorter prefix must not solve it.
        assert not verify(p.level, list(p.optimal[:-1])).solved
        # Rendered grid parses back to the same level.
        assert Level.parse(p.level.render()) == p.level


def test_prompt_contains_grid():
    p = sokoban.generate(0, 1)
    assert p.level.render() in sokoban.prompt(p)
