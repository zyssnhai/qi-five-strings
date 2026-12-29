"""Continuous online control from action, observed cursor and heard pitch only.

The nominal hand is a robust linear fit. Local deviations of the hand and
of the string have distinct sparse fits. No controller state is shared.
"""
from math import exp, log2

NAMES = ('independent',)


def _clip(x, bound=1.):
    return min(bound, max(-bound, x))


class _Hand:
    """Recursive least squares on bias, gain error and motion residue."""

    def __init__(self):
        self.theta = [0., 0., .065]
        self.p = [[32., 0., 0.], [0., 7., 0.], [0., 0., 16.]]

    def forward(self, a, before):
        b, g, h = self.theta
        return _clip(a + b + g*a + h*(before-a))

    def inverse(self, x, before):
        b, g, h = self.theta
        return _clip((x-b-h*before) / max(.5, 1.+g-h))

    def learn(self, a, before, y, noise):
        p = self.p
        d = before - a
        v = [r[0] + r[1]*a + r[2]*d for r in p]
        variance = v[0] + v[1]*a + v[2]*d
        residual = y - self.forward(a, before)
        # A large innovation on a well measured hand belongs to the local
        # model until further evidence supports a global change.
        if abs(residual) > .010 + .011*(variance+noise)**.5:
            return False
        for i in range(3):
            k = v[i] / (variance + noise)
            self.theta[i] += k*residual
            for j in range(3):
                p[i][j] = (p[i][j] - k*v[j])*1.003
        return True


def _kernel(r):
    return exp(-28.*r*r)


class _Field:
    """Kernel ridge regression on at most ten local observations."""

    def __init__(self):
        self.data = []
        self.coef = []
        self.lower = self.upper = 0.

    def __call__(self, u):
        total = 0.
        for x, w in self.coef:
            total += w*_kernel(x-u)
        return min(max(total, self.lower), self.upper)

    def learn(self, u, y):
        if abs(y) > .175:
            return
        # Quiet observations count as counterevidence near an existing
        # deviation. Elsewhere they need not occupy any dictionary space.
        if abs(y) < .015 and not any(abs(x-u) < .32 and abs(v) > .014
                                    for x, v in self.data):
            return
        y = 0. if abs(y) < .011 else y
        conflict = any(abs(y-v) > .017 + .75*abs(u-x) for x, v in self.data)
        if not y and abs(self(u)) > .050:
            conflict |= any(abs(u-x) < .12 and abs(v) > .030 for x, v in self.data)
        # Contract a contradicted neighborhood, leave distant samples intact.
        radius = .34 if conflict else .029
        self.data = [(x, v) for x, v in self.data if abs(x-u) > radius][-9:]
        if abs(y) > .014 or any(abs(v) > .014 for x, v in self.data):
            self.data.append((u, y))
        else:
            self.data.clear()
        values = [0.] + [v for x, v in self.data]
        self.lower, self.upper = min(values)-.015, max(values)+.015
        self._fit()

    def _fit(self):
        # Solve (kernel + .02 I) c = y by LDL' without external libraries.
        rows, weights = [], []
        for i, (x, v) in enumerate(self.data):
            row = [_kernel(x-z) for z, _ in self.data[:i]] + [1.020]
            for k, prev in enumerate(rows):
                factor = row[k] / prev[k]
                v -= factor * weights[k]
                for j in range(k+1, i):
                    row[j] -= row[k] * rows[j][k]
                row[i] -= factor * row[k]
                row[k] = factor
            rows.append(row)
            weights.append(v)
        for i in range(len(rows)-1, -1, -1):
            weights[i] /= rows[i][i]
            for j in range(i+1, len(rows)):
                weights[i] -= rows[j][i] * weights[j]
        self.coef = [(x, w) for (x, _), w in zip(self.data, weights)]


class _Pitch:
    """Use a common tuning shift only after evidence at separated positions."""

    def __init__(self):
        self.local = _Field()
        self.recent = []
        self.uniform = None
        self.trend = 0.

    def __call__(self, u):
        return self.local(u) if self.uniform is None else self.uniform + self.trend

    def learn(self, u, y):
        if abs(y) > .18:
            return
        if self.uniform is not None:
            if abs(y-self.uniform) < .035 and abs(y) > .006:
                e = y - self.uniform
                self.uniform += .76*e
                self.trend = .5*self.trend + .5*_clip(e, .006)
                return
            self.uniform = None
            self.recent.clear()
            self.trend = 0.
        if self.recent:
            last = self.recent[-1][1]
            if abs(y) < .010 or abs(y-last) > .027 or y*last < 0.:
                self.recent.clear()
        if abs(y) >= .010:
            self.recent.append((u, y))
            self.recent = self.recent[-5:]
            us = [x for x, v in self.recent]
            if max(us)-min(us) > (.29 if abs(y) < .035 else .40):
                self.uniform = y
                self.trend = _clip(.5*(y-self.recent[-2][1]), .005)
                self.local = _Field()
                return
        self.local.learn(u, y)


def _ramp(motion):
    return min(1., max(0., (abs(motion)-.02)/.13))


class _Frame:
    """Observation ownership is inferred independently for the two sensors."""

    def __init__(self, a, before, u, p, note):
        self.action, self.before = a, before
        self.u, self.hand, self.note = u, p, note
        self.eye = self.ear = self.unpaired = False


def _late(value, now, prior, seen, last):
    a, b = abs(value-now), abs(value-prior)
    if seen and b > .015:
        return False
    return b + (.001 if last or b < .011 else .012) < a and b < .135


class _Independent:
    def __init__(self):
        self.hand = _Hand()
        self.slip = (_Field(), _Field())
        self.pitch = _Pitch()
        self.last = None
        self.late_eye = self.late_ear = False
        self.responses = []

    def _position(self, u, a, before):
        return _clip(u + self.slip[a > before](u)*_ramp(a-before))

    def _audibility(self, u):
        # Lack of a sensor reading alone is not proof of silence. Only with
        # repeated local absences, nudge toward a better supported neighbor.
        miss = sound = gradient = 0.
        for p, heard in self.responses:
            d = (p-u)/.081
            if abs(d) < 3.:
                w = exp(-.5*d*d)
                if heard:
                    sound += w
                    gradient += d*w
                else:
                    miss += w
                    gradient -= d*w
        if miss < 1.80 or miss < 1.25*sound:
            return 0.
        return .020*_clip(gradient)

    def choose(self, x):
        before = 0. if self.last is None else self.last.hand
        if (self.pitch.uniform is None and not self.pitch.local.data
                and not any(s.data for s in self.slip)):
            return self.hand.inverse(x+self._audibility(x), before)
        # Approximate the inverse by damped continuous fixed point iterations.
        u = x
        for _ in range(5):
            a = self.hand.inverse(u, before)
            p = self._position(u, a, before)
            u += .84*(x-p-self.pitch(p))
        return self.hand.inverse(u, before)

    def _eye(self, f, y):
        if f.eye or abs(y) > .98 or abs(f.u-y) > .18:
            return
        f.eye = True
        f.hand = y
        a, b = f.action, f.before
        slip, z = self.slip[a > b], _ramp(a-b)
        if abs(slip(f.u)*z) < .013 or abs(f.u-y) < .011:
            self.hand.learn(a, b, y, 1.)
        f.u = self.hand.forward(a, b)
        if z > .51:
            slip.learn(f.u, (y-f.u)/z)
        if not f.ear:
            f.note = y + self.pitch(y)
        elif f.unpaired:
            self.pitch.learn(y, f.note-y)

    def _ear(self, f, y):
        if f.ear or abs(f.hand-y) > .18:
            return
        f.ear = True
        f.note = y
        if not f.eye and self.pitch.uniform is None and not self.pitch.local.data:
            # When no tuning deviation is known, an isolated pitch is a
            # weaker hand reading. Keep it available for a delayed cursor.
            a, b = f.action, f.before
            if not self.slip[a > b].data and self.hand.learn(a, b, y, 1.2):
                f.hand = f.u = self.hand.forward(a, b)
            f.unpaired = True
            return
        self.pitch.learn(f.hand, y-f.hand)

    def _frame(self, action, before):
        u = self.hand.forward(action, before)
        p = self._position(u, action, before)
        return _Frame(action, before, u, p, p+self.pitch(p))

    def observe(self, action, obs):
        prev = self.last
        f = self._frame(action, 0. if prev is None else prev.hand)
        eye = obs['cursor']
        ear = None if obs['hz'] is None else log2(obs['hz']/220.)
        if eye is not None:
            self.late_eye = prev is not None and _late(
                eye, f.hand, prev.hand, prev.eye, self.late_eye)
            if self.late_eye:
                self._eye(prev, eye)
                f = self._frame(action, prev.hand)
            else:
                self._eye(f, eye)
        if ear is not None:
            self.late_ear = prev is not None and _late(
                ear, f.note, prev.note, prev.ear, self.late_ear)
            self._ear(prev if self.late_ear else f, ear)
        if prev is not None:
            if prev.unpaired and not prev.eye and self.pitch.uniform is None and not self.pitch.local.data:
                a, b = prev.action, prev.before
                slip, z = self.slip[a > b], _ramp(a-b)
                if slip.data and z > .45:
                    slip.learn(prev.u, (prev.note-prev.u)/z)
            self.responses.append((prev.hand, prev.ear))
            self.responses = self.responses[-40:]
        self.last = f


def make(name):
    return {'independent': _Independent}[name]()
