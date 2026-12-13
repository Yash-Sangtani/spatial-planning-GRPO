"""Sokoban family: generator, optimal solver, exact verifier, prompt renderer.

Terms:
- Level: one puzzle state (walls, goals, boxes, player).
- Plan: a list of moves, each one of "U", "D", "L", "R".
- Optimal length: the fewest moves that solve the level, found by BFS.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

WALL, FLOOR, GOAL, BOX, BOX_ON_GOAL, PLAYER, PLAYER_ON_GOAL = "#", "_", ".", "$", "*", "@", "+"
DIRS: dict[str, tuple[int, int]] = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

Cell = tuple[int, int]


@dataclass(frozen=True)
class Level:
    height: int
    width: int
    walls: frozenset[Cell]
    goals: frozenset[Cell]
    boxes: frozenset[Cell]
    player: Cell

    def render(self) -> str:
        rows = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                p = (r, c)
                if p in self.walls:
                    ch = WALL
                elif p == self.player:
                    ch = PLAYER_ON_GOAL if p in self.goals else PLAYER
                elif p in self.boxes:
                    ch = BOX_ON_GOAL if p in self.goals else BOX
                elif p in self.goals:
                    ch = GOAL
                else:
                    ch = FLOOR
                row.append(ch)
            rows.append("".join(row))
        return "\n".join(rows)

    @classmethod
    def parse(cls, text: str) -> Level:
        rows = text.strip("\n").split("\n")
        walls, goals, boxes, player = set(), set(), set(), None
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                p = (r, c)
                if ch == WALL:
                    walls.add(p)
                if ch in (GOAL, BOX_ON_GOAL, PLAYER_ON_GOAL):
                    goals.add(p)
                if ch in (BOX, BOX_ON_GOAL):
                    boxes.add(p)
                if ch in (PLAYER, PLAYER_ON_GOAL):
                    if player is not None:
                        raise ValueError("more than one player")
                    player = p
        if player is None:
            raise ValueError("no player")
        if len(boxes) != len(goals):
            raise ValueError("box count must equal goal count")
        return cls(len(rows), max(len(r) for r in rows), frozenset(walls),
                   frozenset(goals), frozenset(boxes), player)

    @property
    def solved(self) -> bool:
        return self.boxes == self.goals


def apply_move(walls: frozenset[Cell], boxes: frozenset[Cell], player: Cell,
               move: str) -> tuple[Cell, frozenset[Cell]] | None:
    """Apply one move. Return the new (player, boxes), or None if the move is illegal."""
    dr, dc = DIRS[move]
    nxt = (player[0] + dr, player[1] + dc)
    if nxt in walls:
        return None
    if nxt in boxes:
        beyond = (nxt[0] + dr, nxt[1] + dc)
        if beyond in walls or beyond in boxes:
            return None
        return nxt, (boxes - {nxt}) | {beyond}
    return nxt, boxes


@dataclass(frozen=True)
class VerifyResult:
    legal: bool                  # every move was legal
    solved: bool                 # legal, and all boxes end on goals
    n_moves: int                 # length of the submitted plan
    illegal_step: int | None     # 0-based index of the first illegal move


def verify(level: Level, moves: list[str]) -> VerifyResult:
    """Exact check of a plan. An illegal move ends the simulation."""
    player, boxes = level.player, level.boxes
    for i, m in enumerate(moves):
        if m not in DIRS:
            return VerifyResult(False, False, len(moves), i)
        out = apply_move(level.walls, boxes, player, m)
        if out is None:
            return VerifyResult(False, False, len(moves), i)
        player, boxes = out
    return VerifyResult(True, boxes == level.goals, len(moves), None)


def _dead_corners(level: Level, floor: set[Cell]) -> frozenset[Cell]:
    """Non-goal floor cells with walls on two orthogonal sides. A box there can never move."""
    dead = set()
    for (r, c) in floor:
        if (r, c) in level.goals:
            continue
        up, down = (r - 1, c) in level.walls, (r + 1, c) in level.walls
        left, right = (r, c - 1) in level.walls, (r, c + 1) in level.walls
        if (up or down) and (left or right):
            dead.add((r, c))
    return frozenset(dead)


def solve(level: Level, max_states: int = 500_000) -> list[str] | None:
    """BFS over (player, boxes). Returns an optimal plan in moves, or None if not found."""
    if level.solved:
        return []
    floor = {(r, c) for r in range(level.height) for c in range(level.width)} - level.walls
    dead = _dead_corners(level, floor)
    start = (level.player, level.boxes)
    parent: dict = {start: None}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        player, boxes = state
        for m in "UDLR":
            out = apply_move(level.walls, boxes, player, m)
            if out is None or out in parent:
                continue
            if out[1] is not boxes and out[1] & dead:
                continue
            parent[out] = (state, m)
            if out[1] == level.goals:
                plan, cur = [], out
                while parent[cur] is not None:
                    cur, mv = parent[cur]
                    plan.append(mv)
                return plan[::-1]
            if len(parent) > max_states:
                return None
            queue.append(out)
    return None


@dataclass(frozen=True)
class Difficulty:
    size: int           # grid side, border walls included
    n_boxes: int
    min_moves: int      # optimal plan length band (inclusive)
    max_moves: int
    wall_density: float  # chance an interior cell starts as a wall
    reverse_steps: int   # length of the reverse random walk that scrambles boxes


DIFFICULTIES: dict[int, Difficulty] = {
    1: Difficulty(6, 1, 3, 8, 0.10, 30),
    2: Difficulty(7, 2, 6, 16, 0.12, 60),
    3: Difficulty(8, 2, 12, 26, 0.12, 100),
    4: Difficulty(8, 3, 16, 40, 0.10, 150),
}


def _make_floor(rng: random.Random, cfg: Difficulty) -> set[Cell]:
    """Random interior walls, then keep the largest 4-connected floor region."""
    cells = [(r, c) for r in range(1, cfg.size - 1) for c in range(1, cfg.size - 1)]
    open_cells = {p for p in cells if rng.random() >= cfg.wall_density}
    best: set[Cell] = set()
    seen: set[Cell] = set()
    for p in sorted(open_cells):
        if p in seen:
            continue
        comp, stack = set(), [p]
        while stack:
            q = stack.pop()
            if q in comp:
                continue
            comp.add(q)
            for dr, dc in DIRS.values():
                n = (q[0] + dr, q[1] + dc)
                if n in open_cells and n not in comp:
                    stack.append(n)
        seen |= comp
        if len(comp) > len(best):
            best = comp
    return best


@dataclass(frozen=True)
class Puzzle:
    family: str
    difficulty: int
    seed: int
    level: Level
    optimal: tuple[str, ...]

    @property
    def id(self) -> str:
        return f"{self.family}-d{self.difficulty}-s{self.seed}"


def generate(seed: int, difficulty: int, max_tries: int = 2000) -> Puzzle:
    """Deterministic: the same (seed, difficulty) always gives the same puzzle.

    Method: put boxes on goals, then walk the player backwards with random pulls.
    Every state reached this way is solvable. BFS then gives the optimal length,
    and we keep the level only if that length is inside the difficulty band.
    """
    cfg = DIFFICULTIES[difficulty]
    rng = random.Random(f"sokoban-{difficulty}-{seed}")
    for _ in range(max_tries):
        floor = _make_floor(rng, cfg)
        if len(floor) < 2 * cfg.n_boxes + 4:
            continue
        floor_list = sorted(floor)
        goals = frozenset(rng.sample(floor_list, cfg.n_boxes))
        boxes = set(goals)
        player = rng.choice([p for p in floor_list if p not in boxes])
        for _ in range(cfg.reverse_steps):
            dr, dc = DIRS[rng.choice("UDLR")]
            nxt = (player[0] + dr, player[1] + dc)
            if nxt not in floor or nxt in boxes:
                continue
            behind = (player[0] - dr, player[1] - dc)
            if behind in boxes and rng.random() < 0.7:
                boxes.remove(behind)
                boxes.add(player)
            player = nxt
        if boxes == goals:
            continue
        walls = frozenset((r, c) for r in range(cfg.size) for c in range(cfg.size)
                          if (r, c) not in floor)
        level = Level(cfg.size, cfg.size, walls, goals, frozenset(boxes), player)
        plan = solve(level)
        if plan is None or not (cfg.min_moves <= len(plan) <= cfg.max_moves):
            continue
        return Puzzle("sokoban", difficulty, seed, level, tuple(plan))
    raise RuntimeError(f"no level found for seed={seed} difficulty={difficulty}")


PROMPT_TEMPLATE = """You are solving a Sokoban puzzle on a grid.

Legend:
# wall
_ floor
. goal
$ box
* box on a goal
@ player
+ player on a goal

Rules:
- Moves are U (up), D (down), L (left), R (right).
- The player moves one cell per move and cannot enter a wall.
- Moving into a box pushes it one cell in the same direction.
- A push fails if the cell behind the box is a wall or another box.
- The player cannot pull boxes.
- The puzzle is solved when every box is on a goal.

Grid (row 0 is the top row):
{grid}

Give the full move sequence inside <answer></answer> tags, for example <answer>R R U L</answer>."""


def prompt(puzzle: Puzzle) -> str:
    return PROMPT_TEMPLATE.format(grid=puzzle.level.render())
