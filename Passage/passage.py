"""Portable, one-transfer-at-a-time continuation of the frozen Solo player."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isfinite, sqrt
import os
from pathlib import Path
import re
import sqlite3
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / 'Solo'
SOURCES = {
    'solo.py': '0ff6b38dd5338035c13c2dd1d13a77fd852a7556dd68f55e88b12a8566a48d58',
    'variants.py': 'f74c3d574af58516a988bc3c3170fd749456468029a048e6ec3e961d899e7bab',
}
MAX_PACKET = 65536
MAX_RECORD = 2048
MAX_LOG = 8*1024*1024
FORMAT = 'passage/1'
BUILD = sha256(''.join(SOURCES.values()).encode('ascii')).hexdigest()


def digest(raw):
    return sha256(raw).hexdigest()


def _load_frozen():
    for file, fingerprint in SOURCES.items():
        if digest((CODE/file).read_bytes()) != fingerprint:
            raise RuntimeError('Frozen Solo files do not match')
    spec = spec_from_file_location('_passage_variants', CODE/'variants.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


variants = _load_frozen()


class Rejected(ValueError):
    """No action or authorization is returned for rejected data."""


def require(condition, why='invalid data'):
    if not condition:
        raise Rejected(why)


def number(v, lo=-1e10, hi=1e10):
    require(type(v) in (float, int) and isfinite(v) and lo <= v <= hi, 'number')
    return v


def integer(v, lo=0, hi=2**31-1):
    require(type(v) is int and lo <= v <= hi, 'integer')
    return v


def boolean(v):
    require(type(v) is bool, 'boolean')
    return v


def keys(v, names):
    require(type(v) is dict and v.keys() == set(names.split()), 'fields')
    return v


def array(v, n):
    require(type(v) is list and len(v) == n, 'array')
    return v


def vector(v, n, lo=-1e10, hi=1e10):
    return [number(x, lo, hi) for x in array(v, n)]


def bits(v, digits):
    require(type(v) is str and len(v) == digits and
            re.fullmatch('[a-f0-9]+', v) is not None, 'bit string')
    return int(v, 16)


def hexmap(v, digits):
    require(type(v) is int and 0 <= v < (1 << (4*digits)), 'bitmap')
    return format(v, '0'+str(digits)+'x')


def _pairs(items):
    value = {}
    for k, v in items:
        require(k not in value, 'duplicate field')
        value[k] = v
    return value


def _bad_constant(_):
    raise Rejected('non-finite')


def _int(text):
    require(len(text) <= 12, 'integer length')
    return int(text)


def _float(text):
    require(len(text) <= 40, 'float length')
    return number(float(text))


def parse(raw, cap=MAX_PACKET):
    require(type(raw) is bytes and 0 < len(raw) <= cap, 'size')
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_int=_int,
                          parse_float=_float, parse_constant=_bad_constant)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise Rejected('malformed JSON') from exc


def encode(obj, cap=MAX_PACKET):
    try:
        data = json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False,
                          separators=(',', ':')).encode('ascii')
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise Rejected('not JSON data') from exc
    require(len(data) <= cap, 'size')
    return data


def observation(obs):
    keys(obs, 'cursor hz')
    if obs['cursor'] is not None:
        number(obs['cursor'], -1., 1.)
    if obs['hz'] is not None:
        number(obs['hz'], .1, 1e6)
    return obs


def _triangle(matrix):
    return [x for i, row in enumerate(matrix) for x in row[:i+1]]


def _matrix(values, n, *, full=False):
    nums = vector(values, n*n if full else n*(n+1)//2)
    result = [[0.]*n for _ in range(n)]
    if full:
        result = [nums[i:i+n] for i in range(0, n*n, n)]
    else:
        it = iter(nums)
        for i in range(n):
            for j in range(i+1):
                result[i][j] = result[j][i] = next(it)
    # Reject malformed covariances before a regression can divide by zero.
    factor = [[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            value = result[i][j]
            require(abs(value-result[j][i]) <= 1e-7, 'asymmetry')
            value -= sum(factor[i][k]*factor[j][k] for k in range(j))
            if i == j:
                require(value > 0., 'covariance')
                factor[i][j] = sqrt(value)
            else:
                factor[i][j] = value/factor[j][j]
    return result


def _past_out(h):
    return dict(side=hexmap(h.cross, 520), approach=h.approach, visits=h.visits,
                filters=[h.fast, h.slow, h.level], energy=h.energy, mixed=h.mixed)


def _past_in(model, v):
    keys(v, 'side approach visits filters energy mixed')
    h = model._Past()
    h.cross = bits(v['side'], 520)
    h.approach = tuple(vector(v['approach'], 13, -1.01, 1.01))
    h.visits = tuple(vector(v['visits'], 13, 0., 1.01))
    h.fast, h.slow, h.level = vector(v['filters'], 3, -1.01, 1.01)
    h.energy = tuple(vector(v['energy'], 5, -1.01, 1.01))
    h.mixed = tuple(vector(v['mixed'], 7, -2.1, 2.1))
    require(h.energy[0] == h.mixed[0] == 1., 'path')
    return h


def _tune_out(t):
    if t is None:
        return None
    # Six disjoint sign-error groups. Encode three bit planes instead of
    # six integer masks. Every one of the 4160 sign hypotheses has one group.
    planes = [hexmap(sum(group for j, group in enumerate(t.cross.bins) if j & bit), 1040)
              for bit in (1, 2, 4)]
    return dict(fixed=[t.fixed.y, t.fixed.amplitude, _triangle(t.fixed.p)],
                oriented=[t.oriented.y, _triangle(t.oriented.p)],
                travel=[t.travel.w, _triangle(t.travel.p)],
                broad=[t.broad.w, _triangle(t.broad.p)], planes=planes,
                losses=t.losses, weights=t.weights, strikes=t.surprises,
                other=[t.bias, t.focus, t.signal, t.magnitude, t.support, t.damp])


def _tune_in(model, v):
    if v is None:
        return None
    keys(v, 'fixed oriented travel broad planes losses weights strikes other')
    t = model._Tuning()
    y, amp, mat = array(v['fixed'], 3)
    t.fixed.y = vector(y, 13)
    t.fixed.amplitude = vector(amp, 13)
    t.fixed.p = _matrix(mat, 13)
    y, mat = array(v['oriented'], 2)
    t.oriented.y = vector(y, 13)
    t.oriented.p = _matrix(mat, 13)
    for name, estimator, n in (('travel', t.travel, 5), ('broad', t.broad, 11)):
        w, mat = array(v[name], 2)
        estimator.w = vector(w, n)
        estimator.p = _matrix(mat, n)
    planes = [bits(x, 1040) for x in array(v['planes'], 3)]
    require(not planes[2] & planes[1], 'invalid group')
    groups = []
    for j in range(6):
        group = model._BOTH
        for bit, plane in zip((1,2,4), planes):
            group &= plane if j & bit else ~plane
        groups.append(group)
    require(groups[0] and sum(groups) == model._BOTH, 'incomplete groups')
    t.cross.bins = groups
    t.losses = vector(v['losses'], 7, 0., 200.)
    t.weights = vector(v['weights'], 7, 0., 1.000001)
    require(abs(sum(t.weights)-1.) < 1e-9, 'weights')
    t.surprises = integer(v['strikes'], 0, 1)
    t.bias, t.focus, t.signal, t.magnitude, t.support, t.damp = vector(v['other'], 6, -64., 64.)
    require(t.damp in (.2, .25, 1.) and min(t.signal, t.magnitude, t.support) >= 0., 'tuning')
    return t


def _state_out(p):
    f = p.last
    last = None if f is None else dict(values=[f.action, f.before, f.u, f.hand, f.note],
                                       seen=[f.eye, f.ear, f.unpaired], prior=_past_out(f.past))
    acknowledgments = sum(1 << i for i, (_, heard) in enumerate(p.responses) if heard)
    return dict(hand=[p.hand.theta, [x for row in p.hand.p for x in row]],
                slip=[[s.data, s.lower, s.upper] for s in p.slip],
                hearing=[[pos for pos, _ in p.responses], hexmap(acknowledgments, 10)],
                latest=last, late=[p.late_eye, p.late_ear], sound=p.recent_sound,
                tuning=_tune_out(p.pitch))


def _state_in(method, steps, state):
    require(type(method) is str and method in variants.NAMES, 'method')
    integer(steps)
    keys(state, 'hand slip hearing latest late sound tuning')
    model = variants._MODELS[method]
    p = variants.make(method)
    theta, mat = array(state['hand'], 2)
    p.hand.theta = vector(theta, 3, -2., 2.)
    p.hand.p = _matrix(mat, 3, full=True)
    for field, wire in zip(p.slip, array(state['slip'], 2)):
        data, below, above = array(wire, 3)
        require(type(data) is list and len(data) <= 10, 'slip')
        field.data = [tuple(vector(r, 2, -1., 1.)) for r in data]
        field.lower = number(below, -.25, 0.)
        field.upper = number(above, 0., .25)
        field._fit()
    positions, flags = array(state['hearing'], 2)
    count = min(40, max(0, steps-1))
    seen = bits(flags, 10)
    require(seen >> count == 0, 'hearing flags')
    p.responses = [(x, bool(seen & (1 << i)))
                   for i, x in enumerate(vector(positions, count, -1., 1.))]
    p.late_eye, p.late_ear = map(boolean, array(state['late'], 2))
    p.recent_sound = number(state['sound'], -.17, .17)
    p.pitch = _tune_in(model, state['tuning'])
    last = state['latest']
    require((last is None) == (steps == 0), 'frontier')
    if last is not None:
        keys(last, 'values seen prior')
        a, before, u, hand, note = vector(last['values'], 5, -1.25, 1.25)
        require(max(map(abs, (a, before, u, hand))) <= 1., 'position')
        f = model._Frame(a, before, u, hand, note, _past_in(model, last['prior']))
        f.eye, f.ear, f.unpaired = map(boolean, array(last['seen'], 3))
        require(not f.unpaired or f.ear, 'late measurement')
        p.last = f
        # The live path is derived exactly by the frozen final assignment
        # in observe. The prior path must remain for a delayed cursor/ear.
        p.past = f.past.move(f.before, f.hand, p.recent_sound)
    else:
        require(encode(state) == encode(_state_out(variants.make(method))), 'initial state')
    return p


def _dump(player, method, steps, lineage, transfer):
    return encode(dict(format=FORMAT, code=BUILD, method=method, steps=steps,
                       lineage=lineage, transfer=transfer, state=_state_out(player)))


def _read(raw, method, steps, lineage):
    doc = keys(parse(raw), 'format code method steps lineage transfer state')
    require(doc['format'] == FORMAT and doc['code'] == BUILD, 'incompatible build')
    require(doc['method'] == method and integer(doc['steps']) == steps and
            doc['lineage'] == lineage, 'scope')
    bits(doc['lineage'], 32)
    bits(doc['transfer'], 32)
    p = _state_in(method, steps, doc['state'])
    require(_dump(p, method, steps, lineage, doc['transfer']) == raw, 'noncanonical state')
    return p


def _bounded(path, cap):
    with Path(path).open('rb') as stream:
        data = stream.read(cap+1)
    require(len(data) <= cap, 'size')
    return data


def _fingerprint(player):
    return digest(encode(_state_out(player)))


def _replay(method, raw, steps):
    """Re-enact one separately approved, complete sequence, never skip a row."""
    require(type(raw) is bytes and len(raw) <= MAX_LOG, 'log size')
    player = variants.make(method)
    import io
    stream = io.BytesIO(raw)
    for serial in range(1, steps+1):
        row = keys(parse(stream.readline(MAX_RECORD+1), MAX_RECORD), 'id goal action obs')
        require(integer(row['id']) == serial, 'incomplete history')
        goal = number(row['goal'], -1., 1.)
        action = number(row['action'], -1., 1.)
        chosen = player.choose(goal)
        require(float(action).hex() == float(chosen).hex(), 'different action')
        player.observe(chosen, observation(row['obs']))
    require(not stream.read(1), 'extra history')
    return player


def _connect(book):
    # Trusted host selects this live file. No path is accepted from a packet.
    uri = Path(book).resolve(strict=True).as_uri() + '?mode=rw'
    db = sqlite3.connect(uri, uri=True, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA temp_store = MEMORY')
    db.execute('PRAGMA synchronous = FULL')
    return db


@contextmanager
def _hold(db):
    db.execute('BEGIN IMMEDIATE')
    try:
        row = db.execute("SELECT * FROM permit WHERE id=1").fetchone()
        require(row is not None and row['build'] == BUILD, 'no current approval')
        yield row
        db.execute('COMMIT')
    except BaseException:
        if db.in_transaction:
            db.execute('ROLLBACK')
        raise


def withdraw(book):
    """Trusted host invalidates the whole dependent lineage, including in RAM."""
    db = _connect(book)
    try:
        with _hold(db):
            db.execute("""UPDATE permit SET status='withdrawn', owner=NULL,
                       packet=NULL, state=NULL, approved=NULL WHERE id=1""")
    finally:
        db.close()


class Session:
    """One owner at a time, at a completed beat boundary for transfer."""

    def __init__(self, db, owner, method, steps, player):
        self._db = db
        self._owner = owner
        self._player = player
        self.method = method
        self.steps = steps
        self._pending = None

    @classmethod
    def create(cls, book, method='solo'):
        require(method in variants.NAMES, 'method')
        player = variants.make(method)
        fd = os.open(book, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        db = _connect(book)
        try:
            db.execute("""CREATE TABLE permit (
                id INTEGER PRIMARY KEY CHECK (id=1), build TEXT NOT NULL,
                lineage TEXT NOT NULL, method TEXT NOT NULL,
                status TEXT NOT NULL, owner TEXT, steps INTEGER NOT NULL,
                packet TEXT, state TEXT, approved TEXT)""")
            owner = uuid4().hex
            db.execute("INSERT INTO permit VALUES(1,?,?,?,'live',?,0,NULL,NULL,NULL)",
                       (BUILD, uuid4().hex, method, owner))
            return cls(db, owner, method, 0, player)
        except BaseException:
            db.close()
            raise

    @classmethod
    def _claim(cls, book, source, replay):
        db = _connect(book)
        try:
            with _hold(db) as row:
                require(row['status'] == 'ready', 'not transferable')
                expected = row['approved' if replay else 'packet']
                require(expected is not None, 'not approved')
                raw = _bounded(source, MAX_LOG if replay else MAX_PACKET)
                require(digest(raw) == expected, 'source changed')
                method, steps = row['method'], row['steps']
                if replay:
                    player = _replay(method, raw, steps)
                else:
                    player = _read(raw, method, steps, row['lineage'])
                require(_fingerprint(player) == row['state'], 'state mismatch')
                owner = uuid4().hex
                db.execute("""UPDATE permit SET status='live', owner=?, packet=NULL,
                           state=NULL, approved=NULL WHERE id=1""", (owner,))
            return cls(db, owner, method, steps, player)
        except BaseException:
            db.close()
            raise

    @classmethod
    def resume(cls, book, snapshot):
        return cls._claim(book, snapshot, False)

    @classmethod
    def rebuild(cls, book, approved_history):
        return cls._claim(book, approved_history, True)

    def _active(self, row):
        require(row['status'] == 'live' and row['owner'] == self._owner
                and row['method'] == self.method, 'not the current owner')

    def choose(self, goal):
        with _hold(self._db) as row:
            self._active(row)
            require(self._pending is None, 'observation outstanding')
            action = self._player.choose(number(goal, -1., 1.))
            self._pending = number(action, -1., 1.)
            return action

    def observe(self, action, obs):
        with _hold(self._db) as row:
            self._active(row)
            require(self._pending is not None and
                    float(number(action, -1., 1.)).hex() == float(self._pending).hex(),
                    'different or missing action')
            self._player.observe(self._pending, observation(obs))
            self._pending = None
            self.steps += 1

    def handoff(self, snapshot, approved_history=None):
        with _hold(self._db) as row:
            self._active(row)
            require(self._pending is None, 'incomplete beat')
            blob = _dump(self._player, self.method, self.steps, row['lineage'], uuid4().hex)
            _read(blob, self.method, self.steps, row['lineage'])
            fingerprint = _fingerprint(self._player)
            history = None
            if approved_history is not None:
                raw = _bounded(approved_history, MAX_LOG)
                replay = _replay(self.method, raw, self.steps)
                require(_fingerprint(replay) == fingerprint, 'history not reproducible')
                history = digest(raw)
            with Path(snapshot).open('xb') as out:
                out.write(blob)
                out.flush()
                os.fsync(out.fileno())
            self._db.execute("""UPDATE permit SET status='ready', owner=NULL,
                             steps=?, packet=?, state=?, approved=? WHERE id=1""",
                             (self.steps, digest(blob), fingerprint, history))
        return dict(steps=self.steps, bytes=len(blob), state=fingerprint)

    def finish(self):
        with _hold(self._db) as row:
            self._active(row)
            require(self._pending is None, 'incomplete beat')
            fingerprint = _fingerprint(self._player)
            self._db.execute("UPDATE permit SET status='done', owner=NULL, steps=? WHERE id=1",
                             (self.steps,))
        return dict(steps=self.steps, state=fingerprint)

    def close(self):
        self._db.close()
        self._player = None
        self._owner = None
        self._pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _send(reply):
    sys.stdout.buffer.write(encode(reply, MAX_RECORD-1) + b'\n')
    sys.stdout.buffer.flush()


def main():
    import argparse
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('mode', choices=['new', 'resume', 'rebuild', 'withdraw'])
    arg.add_argument('--book', required=True, type=Path)
    arg.add_argument('--input', type=Path)
    arg.add_argument('--output', type=Path)
    arg.add_argument('--history', type=Path)
    arg.add_argument('--method', choices=variants.NAMES)
    args = arg.parse_args()
    require((args.input is not None) == (args.mode in ('resume', 'rebuild')), 'input')
    require(args.method is None or args.mode == 'new', 'method only on new')
    require(args.history is None or args.output is not None, 'history only on save')
    if args.mode == 'withdraw':
        require(args.output is None, 'withdraw has no output file')
        withdraw(args.book)
        _send(dict(withdrawn=True))
        return
    if args.mode == 'new':
        current = Session.create(args.book, args.method or 'solo')
    elif args.mode == 'resume':
        current = Session.resume(args.book, args.input)
    else:
        current = Session.rebuild(args.book, args.input)
    with current:
        _send(dict(ready=True, steps=current.steps))
        while True:
            raw = sys.stdin.buffer.readline(MAX_RECORD+1)
            require(raw.endswith(b'\n'), 'expected one command per line')
            req = parse(raw, MAX_RECORD)
            require(type(req) is dict, 'object')
            op = req.get('op')
            if op == 'choose':
                keys(req, 'op goal')
                _send(dict(action=current.choose(req['goal'])))
            elif op == 'observe':
                keys(req, 'op action obs')
                current.observe(req['action'], req['obs'])
                _send(dict(ok=True))
            elif op == 'save':
                keys(req, 'op')
                require(args.output is not None, 'missing --output')
                _send(current.handoff(args.output, args.history))
                return
            elif op == 'finish':
                keys(req, 'op')
                _send(current.finish())
                return
            else:
                raise Rejected('operation')


if __name__ == '__main__':
    try:
        main()
    except (Rejected, sqlite3.Error, OSError) as exc:
        _send(dict(error=str(exc) if isinstance(exc, Rejected) else 'file or ledger unavailable'))
        sys.exit(2)

