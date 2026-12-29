"""A causal online ensemble for memory-dependent instruments.

The hand, slip and audibility estimators originate in my earlier independent
controller. No player imports a world, clock, file, evaluator or seed.
"""
from bisect import bisect_left
from math import exp, log2

NAMES = ('solo',)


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


def _ramp(motion):
    return min(1., max(0., (abs(motion)-.02)/.13))


def _late(value, now, prior, seen, last):
    a, b = abs(value-now), abs(value-prior)
    if seen and b > .015:
        return False
    return b + (.001 if last or b < .011 else .012) < a and b < .135


# Uniform spatial basis. Adjacent parameters start correlated, and can
# subsequently diverge where the performer has actually sampled the string.
_N = 13
_DX = .15
_XS = tuple((i - _N//2)*_DX for i in range(_N))
_LOCS = tuple(range(_N))


def _span(x):
    t = x/_DX + _N//2
    i = max(0, min(_N-2, int(t)))
    return i, min(1., max(0., t-i))


class _Curve:
    """Two-node linear basis with an online covariance and optional amplitude."""
    def __init__(self, amplitude=False):
        self.y = [0.]*_N
        self.amplitude = [0.]*_N if amplitude else None
        self.p = [[42.*exp(-.55*(i-j)**2) for j in _LOCS] for i in _LOCS]

    def fit(self, i, a, b, y):
        p = self.p
        cov = [r[i]*a + r[i+1]*b for r in p]
        div = 1./(1. + cov[i]*a + cov[i+1]*b)
        coeff, mag = self.y, self.amplitude
        delta = y-a*coeff[i]-b*coeff[i+1]
        if mag is not None:
            amp = abs(y)-a*mag[i]-b*mag[i+1]
        for j in _LOCS:
            gain = cov[j]*div
            coeff[j] += gain*delta
            if mag is not None:
                mag[j] += gain*amp
            row = p[j]
            for k in range(j+1):
                p[k][j] = row[k] = (row[k]-gain*cov[k])*1.008


class _Regression:
    """Dense regression for a few competing summaries of the recent path."""
    def __init__(self, n):
        self.indices = range(n)
        self.w = [0.]*n
        self.p = [[(20. if j==i else 0.) for j in self.indices] for i in self.indices]

    def predict(self, x):
        return sum(a*b for a, b in zip(self.w, x))

    def fit(self, x, y, estimate):
        v = [sum(a*b for a, b in zip(r, x)) for r in self.p]
        div = 1./(1.+sum(a*b for a, b in zip(v, x)))
        for j in self.indices:
            gain = v[j]*div
            self.w[j] += gain*(y-estimate)
            r = self.p[j]
            for k in range(j+1):
                self.p[k][j] = r[k] = (r[k]-gain*v[k])*1.02


# Directional crossing memories. Each pair of ordered landmarks casts one
# vote about the most recent excursion outside its interval. Both polarities
# compete. Integers simply pack these bits; no sampled path is looked up.
_RADIUS = 32
_GRID = .75/_RADIUS
_LEVELS = tuple(i*_GRID for i in range(-_RADIUS, _RADIUS+1))
_PAIRS = tuple((a,b) for a in _LEVELS for b in _LEVELS if a < b)
_WIDTH = len(_PAIRS)
_ONES = (1 << _WIDTH)-1
_BOTH = (1 << (2*_WIDTH))-1
_SWITCH = tuple((sum(1 << j for j,(a,b) in enumerate(_PAIRS) if a < u),
                 sum(1 << j for j,(a,b) in enumerate(_PAIRS) if b < u))
                for u in ((i-_RADIUS-.5)*_GRID for i in range(len(_LEVELS)+1)))


class _Cross:
    def __init__(self):
        # Group by sign mistakes relative to the leading hypothesis.
        # The last group holds every overflow, so hypotheses can recover.
        self.bins = [_BOTH, 0, 0, 0, 0, 0]

    def predict(self, positive):
        pos = total = 0
        for weight, group in zip((100000,10000,1000,100,10,1), self.bins):
            pos += weight*(positive & group).bit_count()
            total += weight*group.bit_count()
        return _clip(1.55*(2.*pos/total-1.))

    def fit(self, positive, y):
        if abs(y) < .013:
            return
        right = positive if y > 0. else _BOTH ^ positive
        wrong = _BOTH ^ right
        groups = self.bins
        groups[-1] |= groups[-2] & wrong
        for j in range(len(groups)-2, 0, -1):
            groups[j] = (groups[j] & right) | (groups[j-1] & wrong)
        groups[0] &= right
        if not groups[0]:
            self.bins = groups[1:]+[0]


class _Past:
    """Causal state *before* the action being predicted."""
    def __init__(self):
        self.cross = 0
        self.approach = self.visits = (0.,)*_N
        self.fast = self.slow = self.level = 0.
        self.energy = (1.,0.,0.,0.,0.)
        self.mixed = (1.,)+(0.,)*6

    def move(self, prior, pos, sound):
        new = _Past()
        delta = pos-prior
        keep, set_high = _SWITCH[bisect_left(_LEVELS, pos)]
        new.cross = (self.cross & keep) | set_high
        # The same trajectory can leave a different trace of occupancy
        # and approach near each knot. Motion energy is unsigned.
        new.approach = tuple(.5*old + .5*_clip(5.*(pos-x)) for old,x in zip(self.approach,_XS))
        new.visits = tuple(.8*old + .2*max(0.,1.-abs(pos-x)*4.)
                           for old,x in zip(self.visits,_XS))
        work = min(1., 1.35*delta*delta/(.125+delta*delta))
        new.fast = .5*self.fast + .5*work
        new.slow = .75*self.slow + .25*work
        new.level = .625*self.level + .375*pos
        new.energy = (1., new.fast-.5, new.slow-.5, work-.5, _clip(4.*(new.slow-.5)))
        new.mixed = (1., pos, new.level, delta, work-.5, new.slow-.5, sound*10.)
        return new

    def positive(self):
        return self.cross | ((_ONES ^ self.cross) << _WIDTH)


class _Tuning:
    """Experts compete on next-observation errors, never on action scores."""
    def __init__(self):
        self.fixed = _Curve(True)
        self.oriented = _Curve()
        self.travel = _Regression(5)
        self.broad = _Regression(11)
        self.cross = _Cross()
        self.bias = 0.
        # Start with the simpler spatial explanation. A recent run of
        # better predictions can override it without any schedule.
        self.losses = [1.25, 2.15, 0., 1.75, 1.25, 1.5, 2.3]
        self.weights = [.4,.1,.1,.1,.1,.1,.1]
        self.surprises = 0
        self.focus, self.signal = 0., 0.
        self.magnitude = self.support = 0.
        self.damp = 1.

    def central(self, past):
        # Locate the strongest mismatch from past evidence, not a known
        # instrument center, and read approach around that location.
        i, b = _span(self.focus/max(.00001,self.signal))
        return (1.-b)*past.approach[i]+b*past.approach[i+1]

    def _context(self, pos, past, i, a, b):
        last = past.mixed[1]
        visit = a*past.visits[i] + b*past.visits[i+1]
        side = a*past.approach[i] + b*past.approach[i+1]
        return past.mixed + (pos, pos*last, 3.*visit, side)

    def factors(self, past):
        return (self.travel.predict(past.energy),
                self.cross.predict(past.positive()), self.central(past))

    def votes(self, pos, past, factors):
        i, b = _span(pos)
        a = 1.-b
        slope = self.oriented.y
        fixed, amp = self.fixed.y, self.fixed.amplitude
        approach = past.approach
        travel, crossing, center = factors
        broad = self.broad.predict(self._context(pos, past, i, a, b))
        oriented = a*(.2*approach[i]+.8*center)*slope[i] + b*(.2*approach[i+1]+.8*center)*slope[i+1]
        p = self.fixed.p
        uncertainty = (a*a*p[i][i]+2*a*b*p[i][i+1]+b*b*p[i+1][i+1])/42.
        size = a*amp[i]+b*amp[i+1]+.85*min(1.,uncertainty)*self.magnitude/max(.01,self.support)
        # No correction, recent offset, location, travel, approach,
        # learned crossing polarity, and the combined linear predictor.
        return (0., self.bias, a*fixed[i]+b*fixed[i+1], travel, oriented,
                crossing*max(0.,size), broad)

    def estimate(self, votes):
        return self.damp*_clip(sum(w*y for w,y in zip(self.weights, votes)), .16)

    def learn(self, pos, y, past):
        # Each error is evaluated before incorporating this outcome.
        votes = self.votes(pos, past, self.factors(past))
        self.damp = .20 if self.surprises else 1.
        if abs(y)<.008:
            if abs(self.estimate(votes)) > .028*self.damp:
                self.damp = .25
                self.surprises += 1
            if self.surprises >= 2:
                return False
        elif abs(y)>.013:
            self.surprises = 0
            self.damp = 1.
        costs = self.losses
        for i, guess in enumerate(votes):
            costs[i] = .94*costs[i] + min(8., (1.+((y-guess)/.014)**2)**.5-1.)
        floor = min(costs)
        weights = [exp(-1.18*(v-floor)) for v in costs]
        total = sum(weights)
        self.weights = [v/total for v in weights]
        self.magnitude = .95*self.magnitude + abs(y)
        self.support = .95*self.support + 1.
        self.bias = .25*self.bias + .75*y
        i, b = _span(pos)
        self.fixed.fit(i, 1.-b, b, y)
        strength = max(0.,abs(y)-.008)
        self.focus = .96*self.focus + strength*pos
        self.signal = .96*self.signal + strength
        center = self.central(past)
        self.oriented.fit(i, (1.-b)*(.2*past.approach[i]+.8*center),
                          b*(.2*past.approach[i+1]+.8*center), y)
        self.travel.fit(past.energy, y, votes[3])
        self.broad.fit(self._context(pos, past, i, 1.-b, b), y, votes[6])
        self.cross.fit(past.positive(), y)
        return True


class _Frame:
    def __init__(self, a, before, u, p, note, past):
        self.action, self.before = a, before
        self.u, self.hand, self.note = u, p, note
        self.eye = self.ear = self.unpaired = False
        self.past = past


class _Solo:
    def __init__(self):
        self.hand = _Hand()
        self.slip = (_Field(), _Field())
        self.pitch = None
        self.last = None
        self.late_eye = self.late_ear = False
        self.responses = []
        self.past = _Past()
        self.recent_sound = 0.

    def _position(self, u, a, before):
        return _clip(u + self.slip[a > before](u)*_ramp(a-before))

    def _audibility(self, u):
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
        tuning, past = self.pitch, self.past
        if tuning is None and not any(s.data for s in self.slip):
            return self.hand.inverse(x+self._audibility(x), before)
        factors = tuning.factors(past) if tuning else None
        u = x
        for _ in range(4):
            a = self.hand.inverse(u, before)
            p = self._position(u, a, before)
            y = tuning.estimate(tuning.votes(p, past, factors)) if tuning else 0.
            step = x-p-y
            u += .88*step
            if abs(step)<.0008:
                break
        return self.hand.inverse(u, before)

    def _guess(self, x, past):
        t = self.pitch
        return x + (t.estimate(t.votes(x, past, t.factors(past))) if t else 0.)

    def _learn(self, f):
        y = f.note - f.hand
        if abs(y)>.165:
            return
        self.recent_sound = y
        if self.pitch is None:
            if abs(y) < .014:
                return
            self.pitch = _Tuning()
        if not self.pitch.learn(f.hand, y, f.past):
            self.pitch = None

    def _eye(self, f, y):
        if f.eye or abs(y)>.98 or abs(f.u-y)>.18:
            return
        f.eye = True
        a, b = f.action, f.before
        slip, z = self.slip[a > b], _ramp(a-b)
        if abs(slip(f.u)*z)<.013 or abs(f.u-y)<.011:
            self.hand.learn(a, b, y, 1.)
        f.u = self.hand.forward(a, b)
        if z>.51:
            slip.learn(f.u, (y-f.u)/z)
        f.hand = y if abs(y-f.u)>.012 else .65*f.u+.35*y
        if not f.ear:
            f.note = self._guess(f.hand, f.past)
        elif f.unpaired:
            self._learn(f)

    def _ear(self, f, y):
        if f.ear or abs(f.hand-y)>.18:
            return
        f.ear = True
        f.note = y
        if not f.eye and self.pitch is None:
            a, b = f.action, f.before
            if not self.slip[a>b].data and self.hand.learn(a, b, y, 1.2):
                f.hand = f.u = self.hand.forward(a,b)
            f.unpaired = True
            return
        self._learn(f)

    def _frame(self, action, before):
        u = self.hand.forward(action, before)
        p = self._position(u, action, before)
        return _Frame(action, before, u, p, self._guess(p, self.past), self.past)

    def observe(self, action, obs):
        prev = self.last
        f = self._frame(action, 0. if prev is None else prev.hand)
        eye = obs['cursor']
        ear = None if obs['hz'] is None else log2(obs['hz']/220.)
        if eye is not None:
            # At rest a near-zero cursor may still describe the old hand.
            # Avoid using it to lock the initial affine offset.
            self.late_eye = (_late(eye, f.hand, prev.hand, prev.eye, self.late_eye)
                if prev is not None else abs(eye)<.011 and abs(f.u)>.012)
            if self.late_eye and prev is not None:
                self._eye(prev, eye)
                self.past = prev.past.move(prev.before, prev.hand, self.recent_sound)
                f = self._frame(action, prev.hand)
            elif not self.late_eye:
                self._eye(f, eye)
        if ear is not None:
            self.late_ear = prev is not None and _late(
                ear, f.note, prev.note, prev.ear, self.late_ear)
            self._ear(prev if self.late_ear else f, ear)
        if prev is not None:
            if prev.unpaired and not prev.eye and self.pitch is None:
                a, b = prev.action, prev.before
                slip, z = self.slip[a>b], _ramp(a-b)
                if slip.data and z > .45:
                    slip.learn(prev.u, (prev.note-prev.u)/z)
            self.responses.append((prev.hand, prev.ear))
            self.responses = self.responses[-40:]
        self.last = f
        self.past = f.past.move(f.before, f.hand, self.recent_sound)


def make(name):
    return {'solo': _Solo}[name]()
