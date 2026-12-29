"""A continuous string in normalized log-pitch coordinates. Python 3.12 stdlib."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from math import exp2, isfinite
from pathlib import Path
from random import Random

TURNS = 144
ROUTES = ('steady','drift','spot','oneway','mute')
_LIMIT = .72


def _clip(x):
    return max(-1.,min(1.,x))


def _region(x,centre,width):
    t = (x-centre)/width
    return max(0.,1.-t*t)**2


def _smooth(x):
    t = min(1.,max(0.,x))
    return t*t*(3.-2.*t)


@lru_cache(maxsize=1)
def _reserved():
    # The public worlds never evaluate or read the separate module.
    f = Path(__file__).resolve().parent/'separate/mechanism.py'
    spec = spec_from_file_location('_continuum_reserved',f)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.effect


def _piece(rng):
    targets = []
    while len(targets)<TURNS:
        if targets and rng.random()<.30:
            x = targets[-1]+rng.uniform(-.21,.21)
            if abs(x)>_LIMIT:
                x = (2*_LIMIT if x>0 else -2*_LIMIT)-x
        else:
            x = rng.uniform(-_LIMIT,_LIMIT)
        targets.append(x)
    return tuple(targets)


def _channel(rng,miss,enter,leave,noise):
    # A delayed read is a sample of the previous physical beat. No packet is
    # sent to the player to announce a lag or a mode change.
    data = []
    late = False
    for _ in range(TURNS):
        late = rng.random()<(1.-leave if late else enter)
        data.append((rng.random()<miss,late,rng.uniform(-noise,noise)))
    return tuple(data)


def _observe(spec,now,last):
    missing,late,noise = spec
    value = last if late else now
    return None if missing or value is None else value+noise


class World:
    """The harness owns this object. A controller receives only cue() and obs."""
    def __init__(self,seed,route):
        if type(seed) is not int or seed==0 or seed>=2**48:
            raise ValueError('use a negative development seed or a positive 48-bit integer')
        if route not in ROUTES+('unknown',):
            raise ValueError('unknown condition name')
        self._route = route
        self._special = _reserved() if route=='unknown' else None
        self._targets = _piece(Random('music/'+str(seed)))
        self._eye = _channel(Random('eye/'+str(seed)),.14,.06,.42,.007)
        self._ear = _channel(Random('ear/'+str(seed)),.15,.09,.32,.004)
        rng = Random('instrument/'+str(seed))
        self._start = rng.randint(31,49)
        self._stop = rng.randint(101,117)
        self._centre = rng.uniform(-.36,.36)
        self._width = rng.uniform(.23,.31)
        self._sign = rng.choice((-1.,1.))
        self._size = rng.uniform(.085,.120)
        self._bias = rng.uniform(-.040,.040)
        self._gain = rng.uniform(.985,1.015)
        self._inertia = rng.uniform(.045,.095)
        self._state = 0.
        self._hand = 0.
        self._note = None
        self._i = 0

    def cue(self):
        if self._i>=TURNS:
            raise StopIteration
        return self._targets[self._i]

    def hit(self,action):
        target = self.cue()
        if action is not None and (type(action) not in (int,float) or not -1<=action<=1 or not isfinite(action)):
            raise ValueError('expected a real action in [-1,1] or None')
        i = self._i
        phase = 0 if i<self._start else 1 if i<self._stop else 2
        centre,width,sign,size = self._centre,self._width,self._sign,self._size
        before = self._hand
        offset = 0.
        position = before
        muted = action is None
        if action is not None:
            # Control stays continuous, including the effect of the previous
            # actual position. Mechanical travel ends at +/-1.
            position = _clip(self._bias+self._gain*action+self._inertia*(before-action))
            if phase==1:
                r = self._route
                if r=='drift':
                    offset = sign*size*_smooth((i-self._start+1)/32.)
                elif r=='spot':
                    offset = sign*size*_region(position,centre,width)
                elif r=='oneway':
                    slip = _smooth(sign*(action-before)/.17)
                    position = _clip(position-sign*size*_region(position,centre,width)*slip)
                elif r=='mute':
                    muted = abs(position-centre)<.42*width
                elif self._special is not None:
                    position,offset,muted,self._state = self._special(
                        position,before,action,centre,width,sign,size,self._state)
            else:
                self._state = 0.
        note = None if muted else position+offset
        cursor = _observe(self._eye[i],position,before)
        heard = _observe(self._ear[i],note,self._note)
        obs = dict(cursor=None if cursor is None else _clip(cursor),
                   hz=None if heard is None else 220.*exp2(heard))
        err = None if note is None else 1200.*abs(note-target)
        judge = dict(target=target,action=action,position=position,note=note,
                     error_cents=err,correct=err is not None and err<=30.,sounded=note is not None,
                     phase=phase,zone=abs(target-centre)<width)
        self._i += 1
        self._hand = position
        self._note = note
        return obs,judge
