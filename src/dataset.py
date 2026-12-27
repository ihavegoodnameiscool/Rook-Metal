from control_data import ROOT,digest
import json,stream180 as stream
TOTAL=180_000_000
def plan():
    p=json.loads((ROOT/'plan.json').read_bytes())
    if (p['version'],p['total'],p['batch'],p['micro'],p['seed'],p['arms'],p['examples'])!=('Rook-1.0',TOTAL,500,200,0,['flagship'],[TOTAL]):
        raise ValueError('Unexpected flagship plan')
    if p.get('backend','stock') not in ('stock','faithful','metal13'):raise ValueError('Unqualified flagship backend')
    if p['sealed'] is not True:raise ValueError('Unsealed dataset')
    from population import POPULATION as pop
    if pop['rows']!=TOTAL or pop['middle']!=p['competitive_middle'] or not 0<pop['middle']<TOTAL or abs(pop['regular']*(TOTAL+.5466*pop['middle'])/TOTAL-1)>1e-10:
        raise ValueError('Recalibrate phase weights on final data')
    return p
def metadata():
    p=plan()
    d=stream.catalog(ROOT/'shards',TOTAL,p['pin'])
    if (d['shard'],d['embedded_from']) not in ((50000,0),(50000,200)):raise ValueError('Wrong shard layout')
    if p.get('curriculum'):
        file=ROOT/'curriculum.json'
        if digest(file)!=p['curriculum']:raise ValueError('Curriculum mismatch')
        c=json.loads(file.read_bytes())
        if c['index']!=p['pin'] or c['order']!=p['order']:raise ValueError('Curriculum source mismatch')
        d['_balanced']=c['groups']
    return d
def verify_order(seed=0):
    p=plan()
    h=stream.order_digest(metadata(),seed)
    if h!=p['order']:raise ValueError('Order changed')
    return h
def shard_root(p):
    # A signed Windows release may use the completed PC archive in place.
    # The small local index and its external copy must agree byte for byte.
    if 'archive_report' not in p:
        return ROOT/'shards'
    if ROOT.parent.name!='signed-runs' or ROOT.parents[1].name!='.runtime':
        raise ValueError('Expected the Rook Desk signed-runs location')
    archive=ROOT.parents[3]/'RookBridge'/'Rook100Data'
    receipt=archive/'report.json'
    if digest(receipt)!=p['archive_report'] or digest(archive/'shards'/'index.json')!=p['pin']:
        raise ValueError('Archive pin mismatch')
    r=json.loads(receipt.read_bytes())
    if r['training_enabled'] is not False or r['total']['n']!=TOTAL or r['ranking']['pin']!=p['pin']:
        raise ValueError('Invalid data completion receipt')
    return archive/'shards'
def open_data(total,seed):
    p=plan()
    if total!=TOTAL or seed!=0:raise ValueError('Budget or seed')
    d=metadata()
    verify_order(seed)
    if (d['embedded_from'] and digest(ROOT/'routes.npz')!=d['routes']) or digest(ROOT/'supplement.npz')!=p['ranking']:raise ValueError('Sidecar changed')
    folder=shard_root(p)
    def batches(skip=0):
        if type(skip)!=int or not 0<=skip<=TOTAL or skip%500:raise ValueError('Bad resume offset')
        return stream.batches(folder,d,seed,skip)
    def make_loader(trainer,device):
        from fast import host
        return lambda rows:[x.to(device) for x in host(rows,False)]
    return batches,make_loader
