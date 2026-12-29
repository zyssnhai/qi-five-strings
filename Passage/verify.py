"""Offline differential checks for Passage. No CLI accepts a test seed or route."""
from collections import Counter
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from math import log2
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock
import json
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def local(name, file):
    spec = spec_from_file_location(name, file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p = local('_passage', HERE/'passage.py')
SEEDS = (-4811, -4812)
FIRST = 24


def check(value, message='verification failed'):
    if not value:
        raise AssertionError(message)


def same(a, b):
    return float(a).hex() == float(b).hex()


def reject(name, attempts, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except p.Rejected:
        attempts.append(name)
    else:
        raise AssertionError('unexpectedly accepted '+name)


def stats(sequence, denominator=1):
    return {name: round(fn(sequence)/denominator, 3)
            for name, fn in [('min', min), ('median', median), ('max', max)]}


def command(mode, book, source=None, output=None, history=None):
    args = [sys.executable, '-I', '-B', '-S', '-X', 'utf8', str(HERE/'passage.py'),
            mode, '--book', str(book)]
    for flag, value in (('--input', source), ('--output', output), ('--history', history)):
        if value is not None:
            args.extend([flag, str(value)])
    return args


@contextmanager
def child(mode, book, source=None, output=None, history=None, steps=0, timing=None):
    started = clock()
    job = subprocess.Popen(command(mode, book, source, output, history),
                           cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        def receive():
            raw = job.stdout.readline(p.MAX_RECORD+1)
            if not raw:
                raise RuntimeError(job.stderr.read(4096).decode('utf-8', 'replace'))
            return p.parse(raw, p.MAX_RECORD)

        def send(op, **fields):
            job.stdin.write(p.encode(dict(op=op, **fields), p.MAX_RECORD-1)+b'\n')
            job.stdin.flush()
            return receive()

        ready = receive()
        check(ready == dict(ready=True, steps=steps), str(ready))
        if timing is not None:
            timing.append(clock()-started)
        yield send
        job.stdin.close()
        check(job.wait(timeout=10) == 0, 'worker exited unsuccessfully')
        check(not job.stdout.read(1) and not job.stderr.read(1))
    finally:
        if job.poll() is None:
            job.kill()
            job.wait()
        job.stdin.close()
        job.stdout.close()
        job.stderr.close()


def delayed_channels(obs, judge, previous):
    if previous is None:
        return False, False
    eye = obs['cursor']
    ear = None if obs['hz'] is None else log2(obs['hz']/220.)
    return (
        eye is not None and abs(eye-previous['position']) <= .007000001
        and abs(eye-judge['position']) > .012,
        ear is not None and previous['note'] is not None and judge['note'] is not None
        and abs(ear-previous['note']) <= .004000001 and abs(ear-judge['note']) > .009)


def reference(module, route, seed, timing):
    world = module.World(seed, route)
    ref = p.variants.make('solo')
    rows = []
    candidates = {'eye': [], 'ear': []}
    counts = Counter()
    for k in range(module.TURNS+1):
        start = clock()
        packet = p._dump(ref, 'solo', k, '0'*32, '1'*32)
        mid = clock()
        rebuilt = p._read(packet, 'solo', k, '0'*32)
        stop = clock()
        timing['pack'].append(mid-start)
        timing['unpack'].append(stop-mid)
        timing['bytes'].append(len(packet))
        if k == module.TURNS:
            check(p._fingerprint(ref) == p._fingerprint(rebuilt))
            break
        target = world.cue()
        action = ref.choose(target)
        check(same(action, rebuilt.choose(target)), 'round trip next action')
        obs, judge = world.hit(action)
        eye, ear = delayed_channels(obs, judge, rows[-1][3] if rows else None)
        prev = ref.last
        awaiting_eye = prev and not prev.eye
        awaiting_ear = prev and not prev.ear
        ref.observe(action, obs)
        rebuilt.observe(action, obs)
        check(p._fingerprint(ref) == p._fingerprint(rebuilt), 'round trip observation')
        if eye:
            counts['eye'] += 1
        if ear:
            counts['ear'] += 1
        if eye and ear:
            counts['both'] += 1
        if judge['phase'] == 1:
            if eye and awaiting_eye and ref.late_eye and prev.eye:
                candidates['eye'].append(k)
            if ear and awaiting_ear and ref.late_ear and prev.ear:
                candidates['ear'].append(k)
        rows.append((target, action, obs, judge))
    # Select by distance to two predetermined beats among actual delayed,
    # previously unfilled measurements. Neither score nor cold outcome is used.
    cuts = {}
    for channel, anchor in [('eye', 108), ('ear', 182)]:
        choices = [k for k in candidates[channel] if k not in cuts.values()]
        check(choices, 'no delayed '+channel+' for '+route+' / '+str(seed))
        cuts[channel] = min(choices, key=lambda k: (abs(k-anchor), k))
    return rows, cuts, p._fingerprint(ref), counts


def row_bytes(j, goal, action, obs):
    return p.encode(dict(id=j+1, goal=goal, action=action, obs=obs), p.MAX_RECORD-1)+b'\n'


def advance_prefix(module, route, seed, rows, cut, player=None, record=False):
    world = module.World(seed, route)
    journal = bytearray()
    for j in range(cut):
        goal, action, obs, judge = rows[j]
        check(goal == world.cue())
        if player is not None:
            check(same(action, player.choose(goal)))
        actual_obs, actual_judge = world.hit(action)
        check((actual_obs, actual_judge) == (obs, judge), 'different prefix')
        if player is not None:
            player.observe(action, actual_obs)
        if record:
            journal.extend(row_bytes(j, goal, action, actual_obs))
    return world, bytes(journal)


def compare(module, route, seed, rows, cut, channel, expected, folder, timing):
    book = folder/'current.db'
    packet = folder/'snapshot.json'
    with p.Session.create(book) as before:
        warm_world, _ = advance_prefix(module, route, seed, rows, cut, before)
        start = clock()
        receipt = before.handoff(packet)
        timing['handoff'].append(clock()-start)
        check(receipt['steps'] == cut and packet.stat().st_size == receipt['bytes'])
    cold_world, _ = advance_prefix(module, route, seed, rows, cut)
    cold = p.variants.make('solo')
    totals = Counter({name: 0 for name in
                      ('warm', 'cold', 'warm_first', 'cold_first', 'warm_only', 'cold_only',
                       'both_hit', 'both_miss', 'cold_same_action', 'warm_same_action')})
    with child('resume', book, packet, steps=cut, timing=timing['spawn']) as ask:
        for i in range(cut, module.TURNS):
            goal, action, obs, judge = rows[i]
            check(warm_world.cue() == cold_world.cue() == goal)
            start = clock()
            reply = p.keys(ask('choose', goal=goal), 'action')
            warm_a = reply['action']
            mid = clock()
            check(same(warm_a, action), 'changed action at '+str(i))
            warm_obs, warm_j = warm_world.hit(warm_a)
            check((warm_obs, warm_j) == (obs, judge), 'changed observation or outcome')
            obs_start = clock()
            check(ask('observe', action=warm_a, obs=warm_obs) == {'ok': True})
            timing['exchange'].append(mid-start+clock()-obs_start)
            cold_a = cold.choose(goal)
            cold_obs, cold_j = cold_world.hit(cold_a)
            cold.observe(cold_a, cold_obs)
            warm_hit, cold_hit = warm_j['correct'], cold_j['correct']
            totals['warm_same_action'] += 1
            totals['cold_same_action'] += same(cold_a, action)
            totals['warm'] += warm_hit
            totals['cold'] += cold_hit
            if i-cut < FIRST:
                totals['warm_first'] += warm_hit
                totals['cold_first'] += cold_hit
            if warm_hit and cold_hit:
                totals['both_hit'] += 1
            elif warm_hit or cold_hit:
                totals['warm_only' if warm_hit else 'cold_only'] += 1
            else:
                totals['both_miss'] += 1
        check(ask('finish') == dict(steps=module.TURNS, state=expected), 'final state')
    return dict(route=route, seed=seed, delayed=channel, completed=cut,
                suffix=module.TURNS-cut, bytes=receipt['bytes'], **totals)



def run_withdraw(book):
    job = subprocess.run(command('withdraw', book), cwd=HERE, capture_output=True,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    check(job.returncode == 0 and p.parse(job.stdout) == {'withdrawn': True})


def exercise(player, world, count):
    log = bytearray()
    for _ in range(count):
        target = world.cue()
        u = player.choose(target)
        obs, _ = world.hit(u)
        log.extend(row_bytes(player.steps, target, u, obs))
        player.observe(u, obs)
    return bytes(log)


def controls(cross, far, folder):
    failures = []
    reject('duplicate key', failures, p.parse, b'{"x":0,"x":0}')
    reject('NaN', failures, p.parse, b'[NaN]')
    reject('infinity by overflow', failures, p.parse, b'[1e999]')
    reject('65,537 bytes', failures, p.parse, b' '*p.MAX_PACKET+b'0')
    reject('oversized command', failures, p.parse, b' '*p.MAX_RECORD+b'0', p.MAX_RECORD)
    reject('boolean sensor', failures, p.observation, {'hz': None, 'cursor': True})
    reject('score field', failures, p.observation, {'hz': None, 'cursor': .5, 'correct': True})
    # Track A. Keep the human-approved prefix separate. Log A's later observed
    # facts as their own file, without pretending the actions were independent.
    book = folder/'a.db'
    packet1, packet2 = folder/'a1.json', folder/'a2.json'
    log1, log2, local = folder/'approved1.jsonl', folder/'approved2.jsonl', folder/'facts.jsonl'
    aworld = cross.World(-4827, 'X1')
    with p.Session.create(book) as a:
        goal = aworld.cue()
        action = a.choose(goal)
        reject('unfinished beat', failures, a.handoff, packet1)
        reject('second action before feedback', failures, a.choose, goal)
        obs, _ = aworld.hit(action)
        reject('wrong action', failures, a.observe, .97 if action != .97 else -.97, obs)
        a.observe(action, obs)
        prefix = row_bytes(0, goal, action, obs)+exercise(a, aworld, 97)
        log1.write_bytes(prefix)
        bad = folder/'bad.jsonl'
        bad.write_bytes(prefix.split(b'\n', 1)[1])
        reject('gap at approval', failures, a.handoff, packet1, bad)
        a.handoff(packet1, log1)
        reject('retired sender', failures, a.choose, .2)
    raw = packet1.read_bytes()
    wire = p.parse(raw)
    for name, edit in (
            ('unknown field', lambda d: d.update(extra=0)),
            ('wrong code', lambda d: d.update(code='0'*64)),
            ('wrong method', lambda d: d.update(method='zero')),
            ('incorrect path width', lambda d: d['state']['latest']['prior'].update(side='0')),
            ('invalid frontier', lambda d: d['state'].update(latest=None)),
            ('41 positions', lambda d: d['state']['hearing'][0].append(.1)),
            ('negative covariance', lambda d: d['state']['hand'][1].__setitem__(0, -1.)),
            ('bool in vector', lambda d: d['state']['hand'][0].__setitem__(0, True))):
        copy = p.parse(raw)
        edit(copy)
        reject(name, failures, p._read, p.encode(copy), 'solo', 98, wire['lineage'])
    altered = folder/'changed.json'
    wire['state']['hand'][0][0] += 1e-6
    altered.write_bytes(p.encode(wire))
    reject('modified packet', failures, p.Session.resume, book, altered)
    with p.Session.resume(book, packet1) as a:
        reject('used packet', failures, p.Session.resume, book, packet1)
        reject('used replay permit', failures, p.Session.rebuild, book, log1)
        tail = exercise(a, aworld, 20)
        local.write_bytes(tail)
        local_digest = p.digest(tail)
        # Even with 1-based numbering restored, the first action needs its
        # previous calibration. Test the distinction before withdrawal.
        renumbered = b''.join(p.encode(dict(p.parse(row), id=i))+b'\n'
                             for i, row in enumerate(tail.splitlines(), 1))
        reject('dependent tail from blank', failures, p._replay, 'solo', renumbered, 20)
        first = p.parse(tail.splitlines()[0])
        blank = p.variants.make('solo').choose(first['goal'])
        check(not same(blank, first['action']))
        delta = abs(blank-first['action'])
        log2.write_bytes(prefix+tail)
        a.handoff(packet2, log2)
    reject('previous generation', failures, p.Session.resume, book, packet1)

    # Track B. A new instrument, independent initial conditions, no state from
    # A, independent choices, its own complete approved record and live ledger.
    bb, bpacket, blog = folder/'b.db', folder/'b.json', folder/'b.jsonl'
    b = far.World(-4839, 'f2')
    oracle = p.variants.make('solo')
    bsteps = 76
    with child('new', bb, output=bpacket, history=blog) as ask:
        with blog.open('xb') as out:
            for j in range(bsteps):
                goal = b.cue()
                action = ask('choose', goal=goal)['action']
                check(same(action, oracle.choose(goal)))
                obs, _ = b.hit(action)
                oracle.observe(action, obs)
                check(ask('observe', action=action, obs=obs) == {'ok': True})
                out.write(row_bytes(j, goal, action, obs))
        bsave = ask('save')
        check(bsave['steps'] == bsteps and bsave['state'] == p._fingerprint(oracle))
    original_b = p.digest(blog.read_bytes())
    run_withdraw(book)
    reject('withdrawn packet', failures, p.Session.resume, book, packet2)
    reject('withdrawn full replay', failures, p.Session.rebuild, book, log2)
    check(p.digest(local.read_bytes()) == local_digest)
    check([p.parse(r)['id'] for r in local.read_bytes().splitlines()] == list(range(99,119)))
    check(p.digest(blog.read_bytes()) == original_b)
    check([p.parse(r)['id'] for r in blog.read_bytes().splitlines()] == list(range(1,bsteps+1)))
    reject('different lineage', failures, p.Session.resume, bb, packet2)
    bad.write_bytes(blog.read_bytes().split(b'\n', 1)[1])
    reject('incomplete independent record', failures, p.Session.rebuild, bb, bad)
    with child('rebuild', bb, blog, steps=bsteps) as ask:
        for j in range(bsteps, far.TURNS):
            goal = b.cue()
            action = ask('choose', goal=goal)['action']
            check(same(action, oracle.choose(goal)), 'independent replay')
            obs, _ = b.hit(action)
            oracle.observe(action, obs)
            check(ask('observe', action=action, obs=obs) == {'ok': True})
        check(ask('finish') == dict(steps=far.TURNS, state=p._fingerprint(oracle)))
    reject('packet consumed by replay', failures, p.Session.resume, bb, bpacket)

    # Track C. Withdrawal takes effect even if a previous receiver has already
    # consumed its copy before the separate withdrawal process starts.
    cc, cpacket = folder/'c.db', folder/'c.json'
    with p.Session.create(cc) as c:
        exercise(c, cross.World(-4855, 'X3'), 40)
        c.handoff(cpacket)
    reject('unapproved replay', failures, p.Session.rebuild, cc, blog)
    with p.Session.resume(cc, cpacket) as c:
        run_withdraw(cc)
        reject('loaded live holder', failures, c.choose, .15)
        reject('loaded holder re-export', failures, c.handoff, folder/'denied.json')
    return dict(rejected=failures, count=len(failures), local_facts_preserved=20,
                local_ids=[99,118], first_action_difference=delta,
                independent_history_preserved=bsteps, independent_ids=[1,bsteps],
                independent_suffix_exact=far.TURNS-bsteps,
                independent_history_sha256=original_b, local_facts_sha256=local_digest)



def main():
    start = clock()
    cross = local('_public_crossing', HERE.parent/'Crossing'/'world.py')
    far = local('_public_farbank', HERE.parent/'FarBank'/'world.py')
    timing = {key: [] for key in ['pack', 'unpack', 'bytes', 'handoff', 'spawn', 'exchange']}
    scenarios = []
    totals = Counter()
    delayed = Counter()
    with TemporaryDirectory(dir=HERE) as d:
        audit = controls(cross, far, Path(d))
    print('Controls verified', audit['count'], flush=True)
    for module in [cross, far]:
        for route in module.ROUTES:
            for seed in SEEDS:
                rows, cuts, expected, counts = reference(module, route, seed, timing)
                delayed.update(counts)
                for channel, cut in cuts.items():
                    with TemporaryDirectory(dir=HERE) as d:
                        one = compare(module, route, seed, rows, cut, channel, expected,
                                      Path(d), timing)
                    scenarios.append(one)
                    totals.update({k: v for k, v in one.items() if k not in
                                   ('seed','route','delayed','completed','bytes')})
                print(route, seed, cuts, flush=True)
    totals.update(restarts=len(scenarios), first_beats=len(scenarios)*FIRST,
                  net_better=sum(s['warm'] > s['cold'] for s in scenarios),
                  net_worse=sum(s['warm'] < s['cold'] for s in scenarios),
                  tied=sum(s['warm'] == s['cold'] for s in scenarios))
    check(totals['warm_same_action'] == totals['suffix'] == len(timing['exchange']))
    check(totals['warm']-totals['cold'] == totals['warm_only']-totals['cold_only'])
    timing_summary = dict(pack_us=stats(timing['pack'], 1e3),
                          read_validate_us=stats(timing['unpack'], 1e3),
                          handoff_ms=stats(timing['handoff'], 1e6),
                          start_and_claim_ms=stats(timing['spawn'], 1e6),
                          two_roundtrips_per_beat_us=stats(timing['exchange'], 1e3),
                          verification_seconds=round((clock()-start)/1e9, 3))
    hashes = {f: p.digest((HERE/f).read_bytes()) for f in
              ['passage.py', 'verify.py', '../Solo/solo.py', '../Solo/variants.py',
               '../Crossing/world.py', '../Crossing/separate/bank.py',
               '../FarBank/world.py', '../FarBank/separate/bank.py']}
    result = dict(format=1, python=sys.version.split()[0], hashes=hashes,
                  seeds=SEEDS, boundary_roundtrips=len(timing['bytes']),
                  boundary_actions=len(timing['bytes'])-len(SEEDS)*6,
                  unambiguous_late=delayed, packet_bytes=stats(timing['bytes']),
                  totals=totals, times=timing_summary, withdrawal_and_checks=audit,
                  scenarios=scenarios)
    target = HERE/'summary.json'
    target.write_text(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False)+'\n',
                      encoding='ascii', newline='\n')
    print('Boundary roundtrips:', result['boundary_roundtrips'])
    print('Packet bytes:', result['packet_bytes'])
    print('Totals:', dict(totals))
    print('Times:', timing_summary)


if __name__ == '__main__':
    main()

