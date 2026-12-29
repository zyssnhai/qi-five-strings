"""Open after the score is frozen. No target, clock, strategy or grade enters a mechanism."""
from math import exp, tanh


def make(route, rng, centre, width):
    amplitude = rng.choice((-1., 1.)) * rng.uniform(.068, .084)
    retain = rng.uniform(.63, .72)
    gate = rng.uniform(.72, .88)
    heat = 0.
    detent = 0.

    def apply(previous, position, action):
        nonlocal heat, detent
        x = (position - centre) / width
        if route == "f1":
            # A moving contact warms a tensioner. Heat from this stroke arrives after its note.
            normalized = max(0., min(1., (heat - .12) / .54))
            drift = normalized * normalized * (3. - 2. * normalized)
            offset = amplitude * drift * (.80 + .20 * exp(-.4 * x * x))
            work = 1. - exp(-((position - previous) / .46) ** 2)
            heat = retain * heat + (1. - retain) * work
        elif route == "f2":
            # A fixed, warped scale. Opposite signs at the two shoulders, no state.
            offset = amplitude * tanh(2.05 * x) * exp(-.36 * x * x)
        elif route == "f3":
            # A bistable catch is moved only by a stroke past a shoulder.
            offset = amplitude * .88 * detent * exp(-.58 * x * x)
            if action is not None:
                if x >= gate:
                    detent = 1.
                elif x <= -gate:
                    detent = -1.
        else:
            raise ValueError("invalid arm")
        return position, None if action is None else position + offset

    return apply
