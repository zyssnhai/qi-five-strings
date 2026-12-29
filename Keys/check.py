"""Dry checks on fixed synthetic fixtures only. No learning code, no formal keys."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
from time import perf_counter

if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError('Use python -I -B -X utf8 check.py')
ROOT=Path(__file__).resolve().parent
sealed=(ROOT/'seal.json').read_bytes()
assert sha256(sealed).hexdigest()=='2e466f15d839c94102acc3b93f6b878124644e70496544f0dfbbf4f3c74061e0'
for name,digest in json.loads(sealed).items():
    assert sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
sys.path.insert(0,str(ROOT))
start=perf_counter()
from world import World, ROUTES

CELLS=struct.Struct('<800h')
DEV=17


def fail(fn,error):
    try:
        fn()
    except error:
        return
    raise AssertionError('operation unexpectedly accepted')


def speed(count):
    for j in range(count):
        w=World(-61-j,ROUTES[j%len(ROUTES)])
        for i in range(96):
            key=w.cue()['key']
            w.hit(key if i%7 else None)


def point(pitch,j):
    if pitch is None or j<0:
        return 0
    theta=j*math.tau*(392.,440.,493.88,587.33,659.25)[pitch]/8000
    waves=[math.sin(theta*n)*coef for n,coef in ((1,1),(2,.16),(3,.06))]
    return round(11700*min(j/24,1)*math.exp(-j/280)*sum(waves))


def dry(seed,masks):
    fixed=[]
    seen=set()
    for route in ROUTES:
        w=World(seed,route)
        again=World(seed,route)
        early=[]
        for bad in (True,False,5,-1,1.0,'2'):
            fail(lambda:w.hit(bad),ValueError)
        last=None
        for t in range(96):
            key=w.cue()
            assert key==w.cue()==again.cue() and set(key)=={'key'}
            key['key']=-1
            command=None if t%8==7 else (3*t+1)%5
            target=w.cue()['key']
            inputs,j=w.hit(command)
            assert (inputs,j)==again.hit(command)
            if t<32:
                early.append((target,inputs))
            assert set(inputs)=={'frame','pcm'}
            f,p=inputs['frame'],inputs['pcm']
            assert type(f)==type(p)==bytes and len(f)==512 and len(p)==1600
            assert sorted(j['mapping'])==list(range(5))
            actual=j['mapping'][command] if command is not None else None
            assert j['actual']==actual and j['correct']==(target==actual) and j['target']==target
            v,a=j['picture'],j['sound']
            masks.add((v,a))
            other=j['other']
            if v=='absent':
                assert f==bytes(512)
            else:
                cells={(i%32,i//32) for i,c in enumerate(f) if c>=185}
                expected={(4+6*k,7 if v=='pooled' else y) for k,y in ((actual,4),(other,10)) if k is not None}
                assert cells==expected
            heard=last if j['delayed'] else actual
            if a=='absent':
                assert p==bytes(1600) and j['heard'] is None
            else:
                assert heard==j['heard']
                if heard is not None:
                    assert j['heard_from']==t-int(j['delayed'])
                samples=CELLS.unpack(p)
                for n in (0,31,37,50,83,199,203,238,305,383,387,499,651,799):
                    u=point(heard,n-(200 if a=='pooled' else 32))
                    b=point(other,n-(200 if a=='pooled' else 384))
                    assert abs(samples[n]-u-b)<=120
                if j['delayed'] and command is None and heard is not None:
                    seen.add('restWithDelayedSound')
            if command is None and other is not None:
                seen.add('restWithPeer')
            last=actual if j['delayed'] else None
        fail(w.cue,StopIteration)
        fail(lambda:w.hit(1),StopIteration)
        if route!='unknown':
            fixed.append(early)
    assert all(x==fixed[0] for x in fixed)
    assert len(seen)==2
    return dict(seed=seed,steps=len(ROUTES)*96,regularIdenticalPracticeBeats=32,examples=sorted(seen))


def twins():
    differing,score,checks=0,0,0
    proof=None
    for action in (None,0,1,2,3,4):
        one,two=World(DEV,'veil'),World(DEV^(1<<64),'veil')
        for t in range(96):
            assert one.cue()==two.cue()
            a,j=one.hit(action)
            b,k=two.hit(action)
            assert a==b
            if t>=32:
                checks+=1
                different=action not in (None,2)
                assert different==(j['actual']!=k['actual'])
                differing+=different
                score+=j['correct']!=k['correct']
                if not proof and j['correct']!=k['correct']:
                    proof=dict(beat=t,target=j['target'],action=action,actual=[j['actual'],k['actual']],
                               correct=[j['correct'],k['correct']],
                               frameHash=sha256(a['frame']).hexdigest(),pcmHash=sha256(a['pcm']).hexdigest())
    assert proof and checks==384 and differing==256
    return dict(sameObservation=checks,differentString=differing,differentScore=score,example=proof)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    speed(7)
    cold=7*96/(perf_counter()-start)
    tick=perf_counter()
    speed(140)
    warm=140*96/(perf_counter()-tick)
    print('Beats per second, including startup and then warmed:',round(cold),round(warm))
    masks=set()
    runs=[dry(s,masks) for s in (DEV,DEV+1)]
    assert len(masks)==9
    report=dict(world=sha256((ROOT/'world.py').read_bytes()).hexdigest(),dry=runs,channelPairs=len(masks),veil=twins())
    data=(json.dumps(report,indent=2)+'\n').encode()
    path=ROOT/'dry.json'
    if args.record:
        with path.open('xb') as out:
            out.write(data)
    assert path.read_bytes()==data
    print('Dry run verified',sha256(data).hexdigest())
