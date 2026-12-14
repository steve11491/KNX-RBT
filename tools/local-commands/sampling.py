"""Hierarchical sampling prevents augmented copies from dominating voice groups."""
from collections import defaultdict
import numpy as np


def balanced_weights(rows):
    """Class-balanced; 80% designed speech / 20% real, then age/sex/profile/parent."""
    result=np.zeros(len(rows),dtype=np.float64)
    def uniform_tree(indices,mass,fields):
        if not fields:
            result[indices]+=mass/len(indices)
            return
        groups=defaultdict(list)
        for i in indices:
            groups[rows[i].get(fields[0])].append(i)
        for items in groups.values():
            uniform_tree(items,mass/len(groups),fields[1:])
    for cid in range(7):
        indices=[i for i,r in enumerate(rows) if r['class_id']==cid]
        if not indices:
            raise ValueError(f'Missing class {cid} in sampling stage')
        families=defaultdict(list)
        for i in indices:
            families[rows[i]['family']].append(i)
        if cid<6:
            expected={'qwen_design':.8,'real':.2}
        else:
            expected={'qwen_design':.8,'noise_only':.2}
        if set(families)-set(expected):
            raise ValueError(f'Unapproved speech family: {set(families)-set(expected)}')
        total=sum(expected[f] for f in families)
        for family,items in families.items():
            mass=expected[family]/total/7
            fields={'qwen_design':['age_style','gender_style','split_group','parent_id'],
                    'real':['split_group','parent_id'],'noise_only':['scene']}[family]
            uniform_tree(items,mass,fields)
    assert np.isclose(result.sum(),1.)
    return result
