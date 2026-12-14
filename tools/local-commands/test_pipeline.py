"""Meaningful invariants: label routing, test isolation, SNR, and frontend limits."""
import tempfile
import unittest
import numpy as np
import soundfile as sf
from common import *
import augment
from model import prepare_wave, MAX_SECONDS
from synthesize import design_plan, clone_plan


class PipelineTests(unittest.TestCase):
    def test_alias_routing_and_rejection(self):
        self.assertEqual(classify_text('测量血压'),0)
        self.assertEqual(classify_text('帮我测量血压'),0)
        self.assertEqual(classify_text('检测心率'),5)
        self.assertEqual(classify_text('测量心电图'),5)
        self.assertEqual(classify_text('帮我测量体脂'),2)
        self.assertIsNone(classify_text('取消测量'))
        self.assertIsNone(classify_text('我的血压正常吗'))

    def test_plan_coverage_and_test_speaker_exclusion(self):
        plan=design_plan()
        self.assertEqual(len(plan),192)
        for group in {r['split_group'] for r in plan}:
            group_items=[r for r in plan if r['split_group']==group]
            self.assertEqual({r['class_id'] for r in group_items},set(range(7)))
            self.assertEqual(len({r['split'] for r in group_items}),1)
        self.assertFalse(any(r['split_group']=='real3' for r in clone_plan()))

    def test_saved_pcm_snr_and_no_clipping(self):
        rng=np.random.default_rng(42)
        t=np.arange(32000)/SR
        foreground=.07*np.sin(2*np.pi*220*t)
        mask=augment.active_mask(foreground)
        for snr in augment.SNRS:
            noise=rng.normal(size=len(t))
            noise*=np.sqrt(np.mean(foreground[mask]**2)/np.mean(noise[mask]**2))*10**(-snr/20)
            with tempfile.TemporaryDirectory() as temporary:
                old=augment.OUT
                try:
                    augment.OUT=Path(temporary)
                    record=augment.save('snr.wav',foreground+noise,{},foreground,mask,snr)
                    self.assertLess(abs(record['snr_measured_db']-snr),.2)
                    self.assertLess(record['peak'],.999)
                finally:
                    augment.OUT=old

    def test_scene_regions_do_not_overlap(self):
        assets=augment.load_assets()
        regions=[]
        for split in ('train','val','test'):
            _,meta=augment.noise('market',16000,split,np.random.default_rng(9),assets)
            regions.append(meta['split_region'])
        self.assertLessEqual(regions[0][1],regions[1][0])
        self.assertLessEqual(regions[1][1],regions[2][0])

    def test_frontend_preserves_full_command(self):
        y=np.sin(2*np.pi*220*np.arange(3*SR)/SR).astype('float32')*.1
        result,length=prepare_wave(y)
        self.assertEqual(len(result),MAX_SECONDS*SR)
        self.assertEqual(length,150)
        self.assertTrue(np.allclose(result[:len(y)],y))
        with self.assertRaises(ValueError):
            prepare_wave(np.ones((MAX_SECONDS+1)*SR,dtype='float32')*.1)


if __name__=='__main__':
    unittest.main()
