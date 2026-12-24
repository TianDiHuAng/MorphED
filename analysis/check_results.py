"""Compare every compact row with the archived scores and map all evaluation slots."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
data = root / '04_evaluation'
keys = ['model', 'pocket', 'attempt']
compact = pd.read_csv(root / 'summary/metrics.csv.gz', keep_default_na=False, dtype=str)
cols = list(compact.columns)
cols.remove('molecule_id')
links = ['structure_relative', 'structure_record_index', 'structure_sha256']
main = pd.read_csv(data / 'main_206x100/per_candidate.portable.csv.gz',
                   dtype=str, keep_default_na=False, usecols=cols + ['smiles'] + links)
ids = pd.factorize(main.smiles.replace('', None), sort=False)[0] + 1
main['molecule_id'] = pd.Series(ids).astype(str).where(ids > 0, '')
pd.testing.assert_frame_equal(main[compact.columns], compact)
mapping = pd.read_csv(root / '03_generation/attempt_mapping.final.csv.gz',
                      keep_default_na=False, dtype=str, usecols=keys + links)
mapping['pocket'] = mapping.pocket.str.replace('/', '_', regex=False)
mapping = mapping.set_index(keys, verify_integrity=True)
expected = main.set_index(keys, verify_integrity=True)[links]
pd.testing.assert_frame_equal(mapping.loc[expected.index], expected)
assert len(main) == 206000 and len(mapping) == 214240
valid = main.valid.eq('True')
assert valid.sum() == 174807 and main.loc[valid, 'structure_relative'].ne('').all()
rep = pd.read_csv(data / 'representation_206x10/per_candidate.csv.gz', dtype=str)
rep['model'] = 'representation_' + rep.arm
assert len(rep) == 8240 and rep.arm.nunique() == 4
assert rep.groupby(['arm','pocket']).ngroups == 824
assert rep.groupby(['arm','pocket']).attempt.apply(lambda a: set(a)==set(map(str,range(10)))).all()
indices = rep.set_index(keys, verify_integrity=True).index
assert mapping.index.difference(expected.index).equals(indices.sort_values())
print('PASS  206,000 compact metric rows, 174,807 valid main structures and 8,240 representation slots.')
