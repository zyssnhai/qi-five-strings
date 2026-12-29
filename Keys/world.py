"""A synthetic five-string instrument. The learner receives only cue, action and observation."""
from functools import lru_cache
from math import exp, sin, tau
from random import Random
from struct import Struct

ROUTES = ('steady','mirror','ear','both','return','veil','unknown')
KEYS = (0,1,2,3,4)
FREQUENCIES = (392.,440.,493.88,587.33,659.25)
REVERSE = KEYS[::-1]
SAMPLES = 800
RATE = 8000
N = 96
_PACK = Struct('<800h')
_BLANK = bytes(32*16)
_SILENCE = bytes(2*SAMPLES)
_BIT = 1 << 64


def _rotation(d):
    return tuple((k+d)%5 for k in KEYS)


def _pluck(key, start):
    if key is None:
        return (0,)*SAMPLES
    w = tau*FREQUENCIES[key]/RATE
    def sample(i):
        env = 11700*min(1.,i/24)*exp(-i/280)
        return round(env*(sin(i*w)+.16*sin(i*2*w)+.06*sin(i*3*w)))
    return (0,)*start + tuple(sample(i) for i in range(SAMPLES-start))


_NOTES = {(k,a):_pluck(k,a) for k in (*KEYS,None) for a in (32,200,384)}


@lru_cache(maxsize=8)
def _room(i):
    rng = Random(921387+i)
    return tuple(rng.randint(-120,120) for _ in range(SAMPLES))


@lru_cache(maxsize=640)
def _mix(own, other, pooled, room):
    a = _NOTES[own,200 if pooled else 32]
    b = _NOTES[other,200 if pooled else 384]
    return _PACK.pack(*(x+y+n for x,y,n in zip(a,b,_room(room))))


@lru_cache(maxsize=4)
def _board(style):
    image = bytearray(_BLANK)
    for y in range(16):
        for x in range(32):
            c = 8+(x*11+y*7+style)%8
            if y in (0,15):
                c += 12
            if (x-4)%6==0:
                c += 33
            image[32*y+x]=c
    return bytes(image)


@lru_cache(maxsize=320)
def _frame(own, other, pooled, style):
    pixels = bytearray(_board(style))
    for k,line in ((own,4),(other,10)):
        if k is None:
            continue
        cy = 7 if pooled else line
        x = 4+6*k
        peak = 205+10*style
        for dx in range(-2,3):
            for dy in range(-3,4):
                pos = (cy+dy)*32+x+dx
                value = round(peak*exp(-.75*dx*dx-.32*dy*dy))
                pixels[pos]=max(pixels[pos],value)
    return bytes(pixels)


def _channel(z):
    return 'absent' if z<.16 else 'pooled' if z<.48 else 'distinct'


def _pair(a,b,pooled):
    if pooled and (a is None or (b is not None and a>b)):
        return b,a
    return a,b


def _view(a,b,kind,tint):
    if kind=='absent':
        return _BLANK
    pooled = kind=='pooled'
    x,y = _pair(a,b,pooled)
    return _frame(x,y,pooled,tint)


def _audio(a,b,kind,room):
    if kind=='absent':
        return _SILENCE
    pooled = kind=='pooled'
    x,y = _pair(a,b,pooled)
    return _mix(x,y,pooled,room)


def _unknown(seed):
    r = Random('keys-different/%d'%seed)
    first,second = r.randint(20,29),r.randint(55,70)
    excluded = {REVERSE,*(_rotation(i) for i in KEYS)}
    while True:
        p = tuple(r.sample(KEYS,5))
        if p not in excluded and sum(a!=b for a,b in zip(p,KEYS))>=4:
            break
    while True:
        q = list(p)
        i,j = r.sample(KEYS,2)
        q[i],q[j] = q[j],q[i]
        if tuple(q) not in excluded:
            break
    return tuple((KEYS if t<first else p if t<second else tuple(q),first+4<=t<second+4)
                 for t in range(N))


def _mechanics(seed,ambient,route):
    if route=='unknown':
        return _unknown(seed)
    hand = Random('keys-configuration/%d'%ambient)
    shift = _rotation(hand.randint(1,4))
    private = hand.getrandbits(1)^bool(seed&_BIT)
    phases = [(KEYS,False)]*3
    if route=='mirror':
        phases[1:] = [(REVERSE,False),(shift,False)]
    elif route=='ear':
        phases[1] = (KEYS,True)
    elif route=='both':
        phases[1:] = [(REVERSE,True),(shift,True)]
    elif route=='return':
        phases[1] = (REVERSE,True)
    elif route=='veil':
        phases[1:] = [(REVERSE if private else KEYS,False),(KEYS if private else REVERSE,False)]
    return tuple(phases[t//32] for t in range(N))


class World:
    """Each call to hit advances one 100 ms beat, including intentional rests."""

    def __init__(self,seed:int,route:str):
        if type(seed) is not int or route not in ROUTES:
            raise ValueError('integer seed and a supported route required')
        ambient = (seed & ~_BIT) if route=='veil' else seed
        self._mechanics = _mechanics(seed,ambient,route)
        self._veil = route=='veil'
        self._rng = Random('keys-studio/%d'%ambient)
        melody = Random('keys-score/%d'%ambient)
        self._targets = tuple(melody.randrange(5) for _ in range(N))
        self._i = 0
        self._pending = None

    def cue(self):
        if self._i>=N:
            raise StopIteration
        return {'key':self._targets[self._i]}

    def hit(self,action):
        t=self._i
        if t>=N:
            raise StopIteration
        if action is not None and (type(action) is not int or action not in KEYS):
            raise ValueError('hit expects 0..4 or None')
        mapping,delay = self._mechanics[t]
        target = self._targets[t]
        actual = None if action is None else mapping[action]
        old = self._pending
        heard = old if delay else actual
        self._pending = actual if delay else None
        # Fixed number of random draws regardless of action, so pausing cannot redraw the next cue.
        r = self._rng
        which,free = r.random(),r.randrange(5)
        picture,sound = _channel(r.random()),_channel(r.random())
        tint,room = r.randrange(4),r.randrange(8)
        if self._veil and t>=32:
            other = None if actual is None else 4-actual
            if picture!='absent':
                picture='pooled'
            if sound!='absent':
                sound='pooled'
        else:
            other = None if which<.20 else 4-actual if which<.60 and actual is not None else free
        obs = {'frame':_view(actual,other,picture,tint),'pcm':_audio(heard,other,sound,room)}
        judge = {'actual':actual,'correct':actual==target,'target':target,
                 'beat':t,'mapping':list(mapping),'delayed':delay,'other':other,
                 'picture':picture,'sound':sound,'heard':heard if sound!='absent' else None,
                 'heard_from':(t-int(delay)) if heard is not None and sound!='absent' else None,
                 'discarded':old if not delay else None}
        self._i=t+1
        return obs,judge
