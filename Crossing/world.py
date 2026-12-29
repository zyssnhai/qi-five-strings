"""Standalone public runner for the sealed Crossing exam. Python 3.12 stdlib only."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from math import exp2, isfinite
from pathlib import Path
from random import Random

TURNS = 288
ROUTES = ("X1", "X2", "X3")
_LIMIT = .72


def _clip(x):
    return max(-1., min(1., x))


@lru_cache(maxsize=1)
def _factory():
    location = Path(__file__).resolve().parent / "separate" / "bank.py"
    spec = spec_from_file_location("_crossing_sealed", location)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make


def _stream(seed, name):
    return Random("crossing/1/" + name + "/" + str(seed))


def _piece(rng):
    targets = []
    for _ in range(TURNS):
        if targets and rng.random() < .30:
            x = targets[-1] + rng.uniform(-.21, .21)
            if abs(x) > _LIMIT:
                x = (2 * _LIMIT if x > 0 else -2 * _LIMIT) - x
        else:
            x = rng.uniform(-_LIMIT, _LIMIT)
        targets.append(x)
    return tuple(targets)


def _channel(rng, miss, enter, leave, noise):
    data = []
    late = False
    for _ in range(TURNS):
        late = rng.random() < (1. - leave if late else enter)
        data.append((rng.random() < miss, late, rng.uniform(-noise, noise)))
    return tuple(data)


def _observe(spec, now, last):
    missing, late, noise = spec
    value = last if late else now
    return None if missing or value is None else value + noise


class World:
    """Owned by the evaluation harness. Give the player cue(), then its own action and obs."""
    def __init__(self, seed, route):
        if type(seed) is not int or not seed or seed >= 2**48:
            raise ValueError("negative diagnostic seed or positive 48-bit seed required")
        if route not in ROUTES:
            raise ValueError("unknown route")
        self._targets = _piece(_stream(seed, "score"))
        self._eye = _channel(_stream(seed, "eye"), .14, .06, .42, .007)
        self._ear = _channel(_stream(seed, "ear"), .15, .09, .32, .004)
        rng = _stream(seed, "common")
        self._start = rng.randint(42, 57)
        self._stop = rng.randint(232, 247)
        self._centre = rng.uniform(-.18, .18)
        self._width = rng.uniform(.31, .39)
        self._bias = rng.uniform(-.040, .040)
        self._gain = rng.uniform(.985, 1.015)
        self._inertia = rng.uniform(.045, .095)
        self._effect = _factory()(route, _stream(seed, "private"), self._centre, self._width)
        self._hand = 0.
        self._note = None
        self._i = 0

    def cue(self):
        if self._i >= TURNS:
            raise StopIteration
        return self._targets[self._i]

    def hit(self, action):
        target = self.cue()
        if action is not None and (type(action) not in (int, float) or
                                   not -1 <= action <= 1 or not isfinite(action)):
            raise ValueError("a finite number in [-1,1] or None is required")
        i = self._i
        phase = 0 if i < self._start else 1 if i < self._stop else 2
        before = self._hand
        pos = before
        if action is not None:
            pos = _clip(self._bias + self._gain * action + self._inertia * (before - action))
        note = pos if action is not None else None
        if phase == 1:
            pos, note = self._effect(before, pos, action)
        cursor = _observe(self._eye[i], pos, before)
        heard = _observe(self._ear[i], note, self._note)
        obs = {"cursor": None if cursor is None else _clip(cursor),
               "hz": None if heard is None else 220. * exp2(heard)}
        error = None if note is None else 1200. * abs(note - target)
        judge = {"target": target, "action": action, "position": pos, "note": note,
                 "error_cents": error, "correct": error is not None and error <= 30.,
                 "sounded": note is not None, "phase": phase,
                 "zone": abs(target - self._centre) < self._width}
        self._i += 1
        self._hand = pos
        self._note = note
        return obs, judge
