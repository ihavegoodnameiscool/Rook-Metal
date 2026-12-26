from pathlib import Path
import torch,json,numpy as np,csv
import sovereign,accord,pivot,monitor
from safetensors.torch import load_file
from scoring import Engine,chess,puzzle_accuracy
from recipe import write
H=Path(__file__).resolve().parent
R=H/'results'
OPENINGS=(H/'openings.txt').read_text().splitlines()
ADVANTAGES=[r['fen'] for r in json.loads((H/'advantages.json').read_text())]
def start(line):
    b=chess.Board()
    for m in line.split():b.push_san(m)
    return b
def finish(b,initial=6):
    outcome=b.outcome()
    if outcome:return outcome.result(),outcome.termination.name
    if b.is_repetition(3):return '1/2-1/2','REPETITION'
    if b.halfmove_clock>=100:return '1/2-1/2','FIFTY'
    if len(b.move_stack)>=initial+240:return '1/2-1/2','CAP'
    return None
@torch.inference_mode()
def play(seed,device='cuda',lines=OPENINGS,models=None,opponent='tempo',conversion=False,offset=0,mode='plain'):
    if mode not in ('plain','priority','coordination','fixed') or offset not in range(3):raise ValueError('Unknown fixture')
    other=(seed+offset)%3
    def player(kind):
        net=models[kind].to(device).eval()
        def predict(b,a):
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                return net(b.to(device),a.to(device))
        return Engine(predict,batch=100)
    engines=[player(k) for k in (opponent,'pivot')]
    records=[]
    for white in (0,1):
        initial=0 if conversion else 6
        boards=[chess.Board(line) if conversion else start(line) for line in lines]
        if not all(b.turn for b in boards):raise ValueError('Expected white to move')

        while True:
            if (H/'STOP').exists():raise InterruptedError()
            active=[i for i,b in enumerate(boards) if not finish(b,initial)]
            batch=[boards[i] for i in active]
            if not batch:break
            side=white if batch[0].turn else 1-white
            choices=engines[side].best_moves(batch)
            for i,m in zip(active,choices):boards[i].push(m)
        for i,b in enumerate(boards):
            result,end=finish(b,initial)
            records.append(dict(seed=seed,tempo_seed=other,mode=mode,opening=i,pivot_white=white,moves=[m.uci() for m in b.move_stack],result=result,end=end))
    return records
def score(records):
    scores=[.5 if r['result']=='1/2-1/2' else float((r['result']=='1-0')==r["left_white"]) for r in records]
    pairs={}
    for row,value in zip(records,scores):
        group=pairs.setdefault(row['opening'],{})
        if row['left_white'] in group:raise ValueError('Repeated color')
        group[row['left_white']]=value
    if not pairs or any(set(p)!={0,1} for p in pairs.values()):raise ValueError('Incomplete pairs')
    points=np.array([.5*(p[0]+p[1]) for p in pairs.values()])
    rng=np.random.default_rng(2102)
    ci=np.quantile(rng.choice(points,(5000,len(points))).mean(1),[.025,.975]).tolist()
    return dict(wins=scores.count(1),draws=scores.count(.5),losses=scores.count(0),
                score=float(points.mean()),paired_ci95=ci,starts=len(points),
                as_white=float(np.mean([p[1] for p in pairs.values()])),
                as_black=float(np.mean([p[0] for p in pairs.values()])),
                repetitions=sum(r['end']=='REPETITION' for r in records))
@torch.inference_mode()
def run(metrics,note):
    torch.set_num_threads(2)
    models={}
    for name in metrics:
        model=sovereign.build(name)
        path=R/'seed0'/name/'model.safetensors'
        model.load_state_dict(load_file(str(path)))
        models[name]=model.cuda().eval()
    comparison=dict(metrics=metrics,games={},fresh={})
    for k,m in models.items():
        if (H/'STOP').exists():raise InterruptedError()
        note('Scoring held-out puzzles '+k)
        def predict(b,a):
            with torch.autocast('cuda',dtype=torch.bfloat16):return m(b.cuda(),a.cuda())
        comparison['fresh'][k]=puzzle_accuracy(Engine(predict,batch=100),str(H/'fresh.csv'),None,R/(k+'-fresh.json'))[0]
    import itertools
    for left,right in itertools.combinations(models,2):
        suites={'opening':OPENINGS,**json.loads((H/'fixtures.json').read_text()),'conversion':ADVANTAGES}
        for tag,lines in suites.items():
            key=left+'-'+right+'-'+tag
            note('Playing '+key)
            monitor.publish('Playing '+key)
            rows=play(0,models={'pivot':models[left],'tempo':models[right]},conversion=tag!='opening',lines=lines)
            for r in rows:r['left_white']=r.pop('pivot_white');r.pop('tempo_seed')
            comparison['games'][key]=score(rows)
            write(R/(key+'.json'),rows)
            write(H/'comparison.json',comparison)
