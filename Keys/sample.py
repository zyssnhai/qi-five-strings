"""Render the dry instrument's native grayscale frames and unmodified PCM without dependencies."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
import sys
import wave

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from world import World


def example():
    w=World(-17,'ear')
    pattern=[0,1,2,3,4,3,2,1,0,None,0,2,4,3,2,None]
    rows=[w.hit(pattern[t%16]) for t in range(56)]
    chosen=rows[32:35]
    assert [(r['actual'],r['heard'],r['other']) for _,r in chosen]==[(0,None,None),(1,0,4),(2,1,2)]
    pcm=BytesIO()
    with wave.open(pcm,'wb') as f:
        f.setparams((1,2,8000,0,'NONE',''))
        f.writeframes(b''.join(o['pcm'] for o,_ in rows[24:56]))
    return pcm.getvalue(),chosen


def picture(rows):
    elements=['''<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="558" viewBox="0 0 1152 558" role="img" aria-labelledby="title description">
<title id="title">迟了一拍</title>
<desc id="description">连续三帧原始灰度图与同拍录到的波形。第一拍按第一弦，耳边还没有它。下一拍按第二弦，才听到第一弦和搭档的第五弦。再下一拍听见第二和第三弦一起响。</desc>
<defs>
 <linearGradient id="sky" x2="1" y2="1"><stop stop-color="#0c2933"/><stop offset=".8" stop-color="#0d1928"/></linearGradient>
 <linearGradient id="sound"><stop stop-color="#89e1d2"/><stop offset="1" stop-color="#79badc"/></linearGradient>
</defs>
<rect width="1152" height="558" fill="url(#sky)"/>
<g font-family="Microsoft YaHei, PingFang SC, sans-serif">
<text x="42" y="59" font-size="34" font-weight="600" fill="#ffefce">迟了一拍</text>
<text x="43" y="95" font-size="18" fill="#bdd4d6">手指已经换弦，耳边才传来上一拍。下面三幅取自同一段练习。</text>
<text x="1110" y="58" text-anchor="end" font-size="15" letter-spacing="3" fill="#8eb3bd">五弦小琴</text>
<path d="M42 119H1110 M397 146V467 M755 146V467" fill="none" stroke="#35525e" stroke-width="1"/>
''']
    for idx,(obs,j) in enumerate(rows):
        # Preserve the exact 32x16 intensities by grouping equal gray squares.
        x=58+358*idx
        elements.append(f'<g transform="translate({x} 0)">')
        elements.append(f'<text x="0" y="157" fill="#99d7ce" font-size="18">{(8+idx)/10:.2f} 秒</text>')
        elements.append(f'<text x="320" y="157" text-anchor="end" fill="#e8f3ed" font-size="20">按第{"一二三"[idx]}弦</text>')
        for k in range(5):
            colour='#ffd495' if k==j['actual'] else '#89a7b3'
            elements.append(f'<text x="{45+60*k}" y="190" text-anchor="middle" fill="{colour}" font-size="15">{k+1}</text>')
        groups=defaultdict(list)
        for p,g in enumerate(obs['frame']):
            groups[g].append(f'M{p%32} {p//32}h1v1h-1z')
        elements.append('<g transform="translate(0 201) scale(10)" shape-rendering="crispEdges">')
        for g,commands in groups.items():
            elements.append(f'<path fill="#{g:02x}{g:02x}{g:02x}" d="{"".join(commands)}"/>')
        elements.append('</g><path stroke="#315461" d="M0 409H320"/>')
        samples=struct.unpack('<800h',obs['pcm'])
        bars=[]
        for i in range(320):
            segment=samples[800*i//320:800*(i+1)//320]
            y1=409-round(max(0,*segment)/650)
            y2=409-round(min(0,*segment)/650)
            if y1!=y2:
                bars.append(f'M{i} {y1}V{y2}')
        if bars:
            elements.append(f'<path stroke="url(#sound)" fill="none" stroke-width="1" d="{"".join(bars)}"/>')
        text=('耳边只有底噪','第一弦与搭档的第五弦','第二弦与第三弦混在一起')[idx]
        elements.append(f'<text x="160" y="462" text-anchor="middle" fill="#edf5f3" font-size="19">{text}</text></g>')
    elements.append('''<path d="M42 488H1110" stroke="#35525e"/>
<text x="42" y="526" fill="#9dbbc4" font-size="16">每幅为 100 毫秒。上方是原始亮度，下方是同一拍的波形。弦号从一开始数，说明来自试验记录。</text>
</g></svg>''')
    return ('\n'.join(elements)+'\n').encode()


if __name__=='__main__':
    assert sys.argv[1:] in ([],['--record'])
    pcm,images=example()
    for name,data in [('strings.wav',pcm),('strings.svg',picture(images))]:
        path=ROOT/name
        if sys.argv[1:]:
            with path.open('xb') as f:
                f.write(data)
        assert path.read_bytes()==data
        print(name,sha256(data).hexdigest())
