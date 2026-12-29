"""Paired public development worlds. Scores remain entirely outside the player."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter_ns
import sys

HERE = Path(__file__).resolve().parent
FROZEN = '0ff6b38dd5338035c13c2dd1d13a77fd852a7556dd68f55e88b12a8566a48d58'
EARLIER = 'c13c1a83d9335ce912be866a45a533ab90a44f306b3f41e58d7e24a9694c1a53'
assert sha256((HERE/'solo.py').read_bytes()).hexdigest() == FROZEN
assert sha256((HERE/'../AdaptControl/control.py').read_bytes()).hexdigest() == EARLIER
FIRST = -271001
COUNT = 8 if '--quick' in sys.argv else 64
SEEDS = range(FIRST, FIRST-COUNT, -1)
NAMES = ('solo', 'one', 'zero', 'independent')
VOTES = ('zero_adjust', 'recent', 'spatial', 'motion', 'approach', 'crossings', 'combined', 'off')


def module(name, filename):
    spec = spec_from_file_location(name, HERE/filename)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


far = module('far', '../FarBank/world.py')
prior = module('prior', '../Continuum/world.py')
old = module('independent', '../AdaptControl/control.py')
full = module('complete', 'solo.py')


def ablation(keep_transition):
    # Experiment-only replacements on a separate import. Never modify the
    # original or any other player's state. Keep the most recent audio residual.
    m = module('ablation', 'solo.py')
    base = m._Past

    class Short(base):
        def move(self, prior, pos, sound):
            if keep_transition:
                return base.move(Short(), prior, pos, sound)
            blank = Short()
            blank.mixed = blank.mixed[:-1] + (sound*10.,)
            return blank

    m._Past = Short
    return m


PLAYERS = {'solo':full, 'one':ablation(True), 'zero':ablation(False), 'independent':old}


def check():
    # A direct loop over continuous landmarks should agree with every
    # individual packed bit, independently of the statistical testing.
    rng = Random(-8123)
    h, cross = full._Past(), full._Cross()
    manual = [False]*len(full._PAIRS)
    for _ in range(300):
        x = rng.uniform(-.9, .9)
        h = h.move(0., x, 0.)
        manual = [True if x > b else False if x < a else v
                  for v, (a, b) in zip(manual, full._PAIRS)]
        assert sum(1 << k for k, v in enumerate(manual) if v) == h.cross
        cross.fit(h.positive(), rng.uniform(-.12,.12))
        seen = 0
        for g in cross.bins:
            assert not seen & g
            seen |= g
        assert seen == full._BOTH and cross.bins[0]
    # The controller's repeated choose is read-only. Check two independent
    # instances against the same incoming sequence, including delayed channels.
    for w0, route in ((far, 'f3'), (prior, 'unknown'), (prior, 'steady')):
        w = w0.World(-100164, route)
        p, q = full.make('solo'), full.make('solo')
        for _ in range(w0.TURNS):
            x = w.cue()
            a = p.choose(x)
            assert a == p.choose(x) == q.choose(x)
            feedback, _ = w.hit(a)
            p.observe(a, feedback)
            q.observe(a, feedback)


def evaluate(name, w0, route):
    stats = [[0,0,0,0.] for _ in range(6)]
    wins = [0]*len(VOTES)
    latency, episodes = [], []
    for seed in SEEDS:
        assert seed < 0
        w = w0.World(seed, route)
        player = PLAYERS[name].make('independent' if name == 'independent' else 'solo')
        correct = n = total = 0
        for _ in range(w0.TURNS):
            x = w.cue()
            leader = -1
            if name == 'solo' and player.pitch:
                leader = max(range(7), key=player.pitch.weights.__getitem__)
            t0 = perf_counter_ns()
            a = player.choose(x)
            t1 = perf_counter_ns()
            assert type(a) is float and isfinite(a) and -1. <= a <= 1.
            obs, judge = w.hit(a)
            t2 = perf_counter_ns()
            player.observe(a, obs)
            total += perf_counter_ns()-t2+t1-t0
            phase = judge['phase']
            categories = [phase, 3]
            if phase == 1:
                correct += judge['correct']
                n += 1
                wins[leader] += 1
                categories.append(4 if judge['zone'] else 5)
            for index in categories:
                record = stats[index]
                record[0] += 1
                record[1] += judge['correct']
                record[2] += judge['sounded']
                record[3] += judge['error_cents'] or 0.
        episodes.append((correct, n))
        latency.append(total/w0.TURNS/1e3)
    source = {}
    for label, (n, ok, sounded, err) in zip(('start','mid','after','all','inside','outside'), stats):
        source[label] = dict(n=n, correct=ok, pct=round(100*ok/n,4), silent=n-sounded,
                             sounded_mae=round(err/sounded,4) if sounded else None)
    if name == 'solo':
        source['leading_pct'] = {k:round(100*v/sum(wins),3) for k,v in zip(VOTES,wins)}
    source['episode_mean_us'] = dict(avg=round(mean(latency),2), p95=round(sorted(latency)[int(.95*len(latency))],2),
                                    maximum=round(max(latency),2), over_200=sum(t>200 for t in latency))
    source['mid_counts'] = episodes
    return source


def paired(a, b):
    assert [n for _,n in a] == [n for _,n in b]
    points = [100*(x-y)/n for (x,n),(y,_) in zip(a,b)]
    return dict(mean_pp=round(mean(points),4), twice_se=round(2*stdev(points)/sqrt(len(points)),4),
                wins=sum(x>0 for x in points), ties=points.count(0), losses=sum(x<0 for x in points))


def main():
    check()
    print('Frozen method and paired controls, development seeds',SEEDS[0],'through',SEEDS[-1])
    result = dict(solo_sha256=FROZEN, earlier_sha256=EARLIER, seeds=[SEEDS[0],SEEDS[-1]],
                  python=sys.version.split()[0], routes={})
    for w0, routes in ((far, far.ROUTES), (prior, ('unknown',)+prior.ROUTES)):
        for route in routes:
            data = {k:evaluate(k,w0,route) for k in NAMES}
            data['paired'] = {k:paired(data['solo']['mid_counts'], data[k]['mid_counts']) for k in NAMES[1:]}
            result['routes'][route] = data
            rates = [data[k]['mid']['pct'] for k in NAMES]
            print(route,'middle solo/one/zero/old', *rates,'after',data['solo']['after']['pct'],
                  'latency',data['solo']['episode_mean_us'], flush=True)
    if '--quick' not in sys.argv:
        (HERE/'public.json').write_text(json.dumps(result, indent=2)+'\n',encoding='utf8')



def totals():
    data = json.loads((HERE/'public.json').read_text(encoding='utf8'))
    routes = data['routes']
    print('Equally weighted FarBank public development routes')
    for name in NAMES:
        print(name, mean(100*routes[r][name]['mid']['correct']/routes[r][name]['mid']['n']
                         for r in far.ROUTES))
    for name in NAMES[1:]:
        gains = []
        for i in range(len(routes['f1'][name]['mid_counts'])):
            paired_gain = []
            for r in far.ROUTES:
                x, n = routes[r]['solo']['mid_counts'][i]
                y, other_n = routes[r][name]['mid_counts'][i]
                assert n == other_n
                paired_gain.append(100*(x-y)/n)
            gains.append(mean(paired_gain))
        print('solo vs', name, 'mean pp', mean(gains), 'two SE', 2*stdev(gains)/sqrt(len(gains)),
              'wins', sum(d > 0 for d in gains), 'ties', gains.count(0))


def repeat_timing():
    data = json.loads((HERE/'public.json').read_text(encoding='utf8'))
    assert data['seeds'] == [SEEDS[0], SEEDS[-1]]
    results = {}
    for route, original in data['routes'].items():
        w0 = far if route in far.ROUTES else prior
        proof = evaluate('solo', w0, route)
        assert [list(r) for r in proof['mid_counts']] == original['solo']['mid_counts']
        for key in ('start', 'mid', 'after', 'all', 'inside', 'outside', 'leading_pct'):
            assert proof[key] == original['solo'][key]
        results[route] = proof['episode_mean_us']
        print(route, results[route], flush=True)
    (HERE/'timing.json').write_text(json.dumps(results, indent=2)+chr(10), encoding='utf8')


if __name__ == '__main__':
    if '--totals' in sys.argv:
        totals()
    elif '--timing' in sys.argv:
        repeat_timing()
    else:
        main()
