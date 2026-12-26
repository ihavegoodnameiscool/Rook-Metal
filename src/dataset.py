from control_data import ROOT,digest
import json,stream180 as stream
TOTAL=180_000_000
def plan():
    p=json.loads((ROOT/'plan.json').read_bytes())
    if (p['version'],p['total'],p['batch'],p['micro'],p['seed'],p['arms'],p['examples'])!=('Rook-1.0',TOTAL,500,200,0,['flagship'],[TOTAL]):
        raise ValueError('Unexpected flagship plan')
    if p['sealed'] is not True:raise ValueError('Unsealed dataset')
    from population import POPULATION as pop
    if pop['rows']!=TOTAL or pop['middle']!=p['competitive_middle'] or not 0<pop['middle']<TOTAL or abs(pop['regular']*(TOTAL+.5466*pop['middle'])/TOTAL-1)>1e-10:
        raise ValueError('Recalibrate phase weights on final data')
    return p
def metadata():
    d=stream.catalog(ROOT/'shards',TOTAL,plan()['pin'])
    if (d['shard'],d['embedded_from']) not in ((50000,0),(50000,200)):raise ValueError('Wrong shard layout')
    return d
def verify_order(seed=0):
    p=plan()
    h=stream.order_digest(metadata(),seed)
    if h!=p['order']:raise ValueError('Order changed')
    return h
def open_data(total,seed):
    p=plan()
    if total!=TOTAL or seed!=0:raise ValueError('Budget or seed')
    d=metadata()
    verify_order(seed)
    if (d['embedded_from'] and digest(ROOT/'routes.npz')!=d['routes']) or digest(ROOT/'supplement.npz')!=p['ranking']:raise ValueError('Sidecar changed')
    def batches(skip=0):
        if type(skip)!=int or not 0<=skip<=TOTAL or skip%500:raise ValueError('Bad resume offset')
        return stream.batches(ROOT/'shards',d,seed,skip)
    def make_loader(trainer,device):
        from fast import host
        return lambda rows:[x.to(device) for x in host(rows,False)]
    return batches,make_loader
