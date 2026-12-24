"""Recalculate the reported MorphED-Pocket counts from either supplied table."""
import sys, csv, gzip, math, statistics, json
from collections import defaultdict, Counter
from pathlib import Path

def summarize(source):
    by_pocket = defaultdict(list)
    with (gzip.open if source.suffix == '.gz' else open)(source, 'rt') as f:
        for row in csv.DictReader(f):
            if row['model']=='protein_pocket_filtered':
                by_pocket[row['pocket']].append(row)
    assert len(by_pocket)==206
    expected = {r['pocket']:r for r in csv.DictReader(Path(__file__).with_name('shortlist_pocket_counts.csv').open())}
    totals = Counter()
    counts = {}
    for pocket,rows in sorted(by_pocket.items()):
        assert len(rows)==100 and {int(r['attempt']) for r in rows}==set(range(100))
        sets = [set(), set(), set()]
        outcomes = Counter()
        for r in rows:
            def yes(k):
                assert r[k] in ('True','False'), (k, r[k])
                return r[k]=='True'
            eligible = all(yes(k) for k in ['valid','connected','scaffold_changed','geometry3']) and float(r['shape'])>=0.80
            if eligible:
                assert math.isfinite(float(r['phore_f1']))
            hop = eligible and float(r['phore_f1'])>=0.70
            topology = hop and yes('topology_changed')
            assert hop==yes('hop') and topology==yes('topology_hop')
            outcomes.update(dict(attempts=1,eligible=int(eligible),below_f1=int(eligible and not hop),hops=int(hop),topology_hops=int(topology)))
            if hop:
                assert r['smiles'] and r['scaffold']
                sets[0].add(r['smiles'])
                sets[1].add(r['scaffold'])
            if topology:
                assert r['topology']
                sets[2].add(r['topology'])
            if pocket=='2h7l_pocket_1' and int(r['attempt'])==0:
                features={k:int(float(r[k+'_matched'])) for k in ('Donor','Acceptor','Aromatic','Hydrophobe','NegIonizable','PosIonizable')}
                assert features==dict(Donor=2,Acceptor=2,Aromatic=1,Hydrophobe=2,NegIonizable=0,PosIonizable=0)
        for key, values in zip(('molecules','scaffolds','topologies'),sets):
            outcomes[key]=len(values)
            assert int(expected[pocket][key])==len(values)
        counts[pocket]=dict(outcomes)
        totals.update(outcomes)
    dist={}
    for k in ('scaffolds','topologies'):
        v=[r[k] for r in counts.values()]
        dist[k]=dict(quartiles=statistics.quantiles(v,n=4,method='inclusive'),pockets_ge_1_5_10=[sum(x>=a for x in v) for a in (1,5,10)])
    return dict(totals=dict(totals),percent_below_f1=round(100*totals['below_f1']/totals['eligible'],2),distribution=dist,example_features=features,pockets=counts)

if __name__=='__main__':
    report=summarize(Path(__file__).resolve().parents[1]/'04_evaluation/main_206x100/per_candidate.portable.csv.gz')
    assert report==json.loads(Path(__file__).with_name('count_audit.json').read_text())
    if len(sys.argv)>1:
        assert report==summarize(Path(sys.argv[1]))
    print('PASS',report['totals'])
