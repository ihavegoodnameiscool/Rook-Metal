"""Shared contract for architecture deployment. No code or paths in job files."""
import json, re, time, uuid

MAX_POSITIONS=None
OPS=('carry','reset','forget','anchor','save','merge','experts')
def budget(n):
    return type(n)==int and 10000<=n and n%1000==0

def check(spec):
    if type(spec)==dict and set(spec)=={'builtin'} and spec['builtin'] in ('pawn','rook','v2'):
        return spec
    if type(spec)!=dict or set(spec)!={'name','layers','width'}:
        raise ValueError('Expected name, layers, width')
    if not re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,39}',str(spec['name'])) or type(spec['name']) is not str:
        raise ValueError('Invalid experiment name')
    if type(spec['width'])!=int or spec['width'] not in (96,128,160,192,224,256):
        raise ValueError('Invalid feed-forward width')
    seq=spec['layers']
    if type(seq)!=list or not 2<=len(seq)<=24:
        raise ValueError('Expected 2–24 operations')
    ids=[i for i in seq if type(i)==int]
    if not 2<=len(ids)<=14 or set(ids)!=set(range(len(set(ids)))) or max(ids)>7:
        raise ValueError('Use 2–14 block calls numbered consecutively from 0, up to 7')
    for op in seq:
        if type(op)!=int and op not in OPS:
            raise ValueError('Unknown operation')
    if type(seq[0])!=int or type(seq[-1])!=int:
        raise ValueError('Start and end with a transformer')
    if 'merge' in seq and ('save' not in seq or seq.index('merge')<seq.index('save')):
        raise ValueError('Save a residual before merging')
    if seq.count('experts')>4:raise ValueError('At most four expert passes')
    return spec

def replace_file(tmp,path,attempts=40,delay=.15):
    # A Windows scanner or reader can temporarily hold a handle without
    # FILE_SHARE_DELETE. Keep the last good file in place on failure.
    for retry in range(attempts):
        try:
            tmp.replace(path)
            return
        except OSError as exc:
            if not isinstance(exc,PermissionError) and getattr(exc,'winerror',None) not in (5,32,33):raise
            if retry+1==attempts:raise
            time.sleep(min(.75,delay*(1+retry//4)))

def write(path,data):
    tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf8')
    try:replace_file(tmp,path)
    except PermissionError:
        if path.name!='parallel.json':raise
        tmp.unlink(missing_ok=True)

def claim(folder):
    for path in sorted(folder.glob('queue-*.json')):
        if not re.fullmatch(r'queue-[0-9]{13}-[a-f0-9]{32}\.json',path.name):
            continue
        job=path.stem[6:]
        out=folder/job
        if out.exists():
            continue
        try:
            if path.stat().st_size>8192:raise ValueError('Job too large')
            j=json.loads(path.read_text(encoding='utf8'))
            if type(j)!=dict:raise ValueError('Invalid job')
            j.setdefault('epochs',1)
            j.setdefault('resume',True)
            if type(j['epochs'])!=int or j['epochs']<0 or type(j['resume'])!=bool:
                raise ValueError('Invalid schedule')
            if set(j)!={'architecture','positions','micro','epochs','resume'}:raise ValueError('Malformed job')
            check(j['architecture'])
            if not budget(j['positions']):
                raise ValueError('Invalid position count')
            if type(j['micro'])!=int or j['micro'] not in (25,50,100,125,200,250):
                raise ValueError('Invalid microbatch')
            # A preceding multi-day run must not expire later jobs.
        except (TypeError,KeyError,ValueError,RecursionError) as error:
            out.mkdir()
            (out/'error.txt').write_text(str(error),encoding='utf8')
            path.replace(out/'rejected.json')
            continue
        out.mkdir()
        path.replace(out/'request.json')
        return job,j
