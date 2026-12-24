"""Retrospective sensitivity of stored MorphED-Pocket scores to donor labels on nitrogen without attached H.
Run after unpacking benchmark, results and structures.
"""
from pathlib import Path
import gzip, csv, sys, json, collections, hashlib
from rdkit import Chem, RDConfig, rdBase
from rdkit.Chem import ChemicalFeatures,rdShapeAlign
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import numpy as np

definition=Path(RDConfig.RDDataDir)/'BaseFeatures.fdef'
factory=ChemicalFeatures.BuildFeatureFactory(str(definition))
families=('Donor','Acceptor','Aromatic','Hydrophobe','PosIonizable','NegIonizable')
def features(m):
    out={k:{} for k in families}
    for f in factory.GetFeaturesForMol(m):
        k=f.GetFamily()
        if k in out:
            indices=tuple(sorted(f.GetAtomIds()))
            out[k][indices]=tuple(f.GetPos())
    def arrays():
        return [np.asarray(list(v.values())).reshape(-1,3) for v in out.values()]
    original=arrays()
    removed=[]
    for ids in list(out['Donor']):
        if len(ids)==1:
            a=m.GetAtomWithIdx(ids[0])
            if a.GetAtomicNum()==7 and a.GetTotalNumHs(includeNeighbors=True)==0:
                del out['Donor'][ids]
                removed.append(ids[0])
    return original,arrays(),removed

def score(a,b):
    matches=0
    for x,y in zip(a,b):
        d=cdist(x,y)
        ok=d<=1.5
        ix=linear_sum_assignment(np.where(ok,d,1.5*(min(d.shape)+1)))
        matches+=int(ok[ix].sum())
    n,m=sum(map(len,a)),sum(map(len,b))
    assert n>0
    return [n,m,matches,2*matches/(n+m)]

here=Path(__file__).resolve().parent
root=here.parent
refs={}
for line in (root/'01_data/test_set.relative.triplets.txt').read_text().splitlines():
    p=root/line.split()[-1]
    refs[p.parts[-4]+'_'+p.parts[-3]]=p
data=collections.defaultdict(list)
examples={(a['pocket'],a['attempt_zero_based']) for a in json.loads((here/'examples.json').read_text())}
for r in csv.DictReader(gzip.open(root/'04_evaluation/main_206x100/per_candidate.portable.csv.gz','rt')):
    if r['model']!='protein_pocket_filtered':
        continue
    if all(r[k]=='True' for k in ['valid','connected','geometry3','scaffold_changed']) and float(r['shape'])>=.80:
        data[r['pocket']].append(r)
details={}
selected={}
for name,rows in sorted(data.items()):
    ref=Chem.SDMolSupplier(str(refs[name]),removeHs=True)[0]
    a,ac,refid=features(ref)
    suppliers={}
    counts=collections.Counter()
    scaffolds=set()
    topologies=set()
    for r in rows:
        i=int(r['attempt'])
        path=root/r['structure_relative']
        if path not in suppliers:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['structure_sha256']
            suppliers[path]=Chem.SDMolSupplier(str(path),removeHs=True)
        m=suppliers[path][int(r['structure_record_index'])]
        shape=rdShapeAlign.AlignMol(ref,m,useColors=False,opt_param=1.)[0]
        assert abs(shape-float(r['shape']))<1e-6,(name,i,shape,r['shape'])
        b,bc,genid=features(m)
        orig=score(a,b)
        assert abs(orig[-1]-float(r['phore_f1']))<1e-9,(name,i,orig,r['phore_f1'])
        alt=score(ac,bc)
        old=orig[-1]>=.70
        new=alt[-1]>=.70
        if new:
            scaffolds.add(r['scaffold'])
            if r['topology_changed']=='True':
                topologies.add(r['topology'])
        counts.update(dict(eligible=1,original=int(old),sensitivity=int(new),lost=int(old and not new),gained=int(new and not old),topology_hops=int(new and r['topology_changed']=='True')))
        if (name,i) in examples:
            selected[name]=dict(original=orig,sensitivity=alt,reference_exclusions=refid,candidate_exclusions=genid)
    counts.update(dict(pockets=int(bool(scaffolds)),pockets_ge10=int(len(scaffolds)>=10),topology_ge10=int(len(topologies)>=10)))
    details[name]=dict(counts)
total=collections.Counter()
for values in details.values():
    total.update(values)
assert total['eligible']==13397 and total['original']==7437 and len(selected)==3
observed=dict(version=rdBase.rdkitVersion,definition_sha256=hashlib.sha256(definition.read_bytes()).hexdigest(),totals=total,examples=selected,example_fields=['reference','candidate','matched','F1'],per_pocket=details)
assert observed==json.loads((here/'feature_audit.json').read_text())
print('PASS',dict(total))
