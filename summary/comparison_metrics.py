import numpy as np
import pandas as pd

METRICS = ['connected_rate', 'geometry3_rate', 'shape', 'phore_f1', 'qed', 'sa',
           'morgan_similarity', 'joint70_rate', 'joint80_rate',
           'scaffold_hop_rate', 'topology_hop_rate']


def truth(series):
    return series.astype(str).str.lower().isin(['true', '1', '1.0'])


def summarize(frame):
    connected = truth(frame['valid']) & truth(frame['connected'])
    geometry = connected & truth(frame['geometry3'])
    hop = (geometry & frame['shape'].ge(.8) & frame['phore_f1'].ge(.7)
           & truth(frame['scaffold_changed']))
    frame = frame.copy()
    frame['connected_rate'] = connected
    frame['geometry3_rate'] = geometry
    frame['joint70_rate'] = geometry & frame['shape'].ge(.7) & frame['morgan_similarity'].le(.4)
    frame['joint80_rate'] = geometry & frame['shape'].ge(.8) & frame['morgan_similarity'].le(.4)
    frame['scaffold_hop_rate'] = hop
    frame['topology_hop_rate'] = hop & truth(frame['topology_changed'])
    for field in ['shape', 'phore_f1', 'qed', 'sa', 'morgan_similarity']:
        frame.loc[~connected, field] = np.nan
    pockets = frame.groupby(['model', 'pocket'], sort=True)[METRICS].mean()
    pockets['attempts'] = frame.groupby(['model', 'pocket']).size()
    for field in ['joint70_rate', 'joint80_rate', 'scaffold_hop_rate', 'topology_hop_rate']:
        accepted = frame.loc[frame[field]]
        hits = accepted.groupby(['model', 'pocket']).size()
        pockets[field.replace('_rate', '_hits')] = hits.reindex(pockets.index, fill_value=0)
        if field in ['joint80_rate', 'scaffold_hop_rate']:
            unique = accepted.drop_duplicates(['model', 'pocket', 'molecule_id']).groupby(['model', 'pocket']).size()
            pockets[field.replace('_rate', '_unique')] = unique.reindex(pockets.index, fill_value=0)
    result = pockets.groupby('model')[METRICS].mean()
    result['pockets'] = pockets.groupby('model').size()
    result['attempts'] = pockets.groupby('model')['attempts'].sum()
    for field in ['joint70', 'joint80', 'scaffold_hop', 'topology_hop']:
        result[f'{field}_hits'] = pockets.groupby('model')[f'{field}_hits'].sum()
        result[f'{field}_coverage'] = pockets[f'{field}_hits'].gt(0).groupby('model').sum()
    for field in ['joint80', 'scaffold_hop']:
        result[f'{field}_unique'] = pockets.groupby('model')[f'{field}_unique'].sum()
    return result, pockets


