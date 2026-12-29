"""Withheld routes. Only physical positions and the current command enter the plant."""
from math import exp, pi, sin


def make(route, rng, centre, width):
    orientation = rng.choice((-1., 1.))
    sag = orientation * rng.uniform(.072, .092)
    reach = rng.uniform(.17, .25)
    decay = rng.uniform(.69, .78)
    marks = []
    switches = rng.randint(46, 62), rng.randint(105, 127)
    setting = orientation * rng.uniform(.046, .064)
    slope = rng.uniform(.025, .053)
    gap = rng.uniform(.044, .057)
    curve = orientation * rng.uniform(.028, .042)
    age = 0

    def step(before, nominal, action):
        nonlocal marks, age
        n = age
        age += 1
        if route == "X1":
            # Local imprints on a yielding strip, shared across overlapping contact patches.
            if action is None:
                marks = [None] + marks[:9]
                return before, None
            mass = sum(decay ** j * exp(-((nominal - old) / reach) ** 2)
                       for j, old in enumerate(marks) if old is not None)
            marks = [nominal] + marks[:9]
            return nominal, nominal + sag * (1. - exp(-.90 * mass))
        if action is None:
            return before, None
        if route == "X2":
            # Interchangeable graduations: an insert, a second insert, then the first again.
            side = -1. if switches[0] <= n < switches[1] else 1.
            return nominal, nominal + side * (setting + slope * (nominal - centre))
        if route == "X3":
            # Backlash acts on the drive before the non-uniform scale acts on the note.
            low, high = nominal - gap, nominal + gap
            position = min(high, max(low, before))
            warped = curve * sin(pi * (position - centre) / (2. * width))
            return position, position + warped
        raise ValueError("invalid route")

    return step
