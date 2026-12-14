import unittest
from collections import defaultdict
from sampling import balanced_weights


class SamplingTests(unittest.TestCase):
    def test_class_voice_age_and_parent_balance_despite_copy_counts(self):
        rows=[]
        for cid in range(7):
            for age in ('青年','壮年','老年'):
                for gender in ('男','女'):
                    for parent,count in [('a',1),('b',11)]:
                        rows.extend(dict(class_id=cid,family='qwen_design',age_style=age,gender_style=gender,
                            split_group=age+gender,parent_id=age+gender+parent) for _ in range(count))
            if cid<6:
                for speaker in ('real1','real2'):
                    rows.extend(dict(class_id=cid,family='real',split_group=speaker,parent_id=speaker) for _ in range(23 if speaker=='real1' else 2))
            else:
                for scene in ('rain','office'):
                    rows.extend(dict(class_id=cid,family='noise_only',scene=scene) for _ in range(1 if scene=='rain' else 9))
        weights=balanced_weights(rows)
        totals=defaultdict(float)
        for r,w in zip(rows,weights):
            totals[(r['class_id'],r['family'])]+=w
        self.assertAlmostEqual(weights.sum(),1.)
        for cid in range(7):
            self.assertAlmostEqual(totals[(cid,'qwen_design')],.8/7)
            self.assertAlmostEqual(totals[(cid,'real' if cid<6 else 'noise_only')],.2/7)
        age_mass=defaultdict(float)
        parent_mass=defaultdict(float)
        for r,w in zip(rows,weights):
            if r['class_id']==0 and r['family']=='qwen_design':
                age_mass[r['age_style']]+=w
                parent_mass[r['parent_id']]+=w
        self.assertTrue(all(abs(v-.8/21)<1e-8 for v in age_mass.values()))
        self.assertAlmostEqual(parent_mass['青年男a'],parent_mass['青年男b'])

    def test_cloned_family_is_rejected(self):
        rows=[dict(class_id=i,family='cosy_clone') for i in range(7)]
        with self.assertRaises(ValueError):
            balanced_weights(rows)


if __name__=='__main__':
    unittest.main()
