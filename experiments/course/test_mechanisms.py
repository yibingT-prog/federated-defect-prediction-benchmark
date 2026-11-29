"""Compare course rounds against frozen implementation with identical RNG."""
import copy, importlib.util, unittest
from unittest.mock import patch
import numpy as np
import torch
from train import LR, cosine_weights, oversample, FROZEN
from methods import fed_round, teacher_weights
from configs import CONFIGS
from storage import replace
spec=importlib.util.spec_from_file_location('frozen_train',FROZEN/'train.py')
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)

class Mechanisms(unittest.TestCase):
    def test_configurations_change_one_parameter(self):
        self.assertEqual(len(CONFIGS),10)
        self.assertEqual(CONFIGS['base'],{})
        for name, overrides in CONFIGS.items():
            if name!='base': self.assertEqual(len(overrides),1)
        self.assertEqual(CONFIGS['distill_epochs_5'],{'distill_epochs':5})
    def test_transient_windows_replace_retry(self):
        with patch('storage.os.replace',side_effect=[PermissionError('locked'),None]) as mocked, patch('storage.time.sleep'):
            replace('source','destination')
            self.assertEqual(mocked.call_count,2)
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(0)
        rng=np.random.default_rng(0)
        self.clients={str(i):dict(x=rng.random((8,3),dtype=np.float32),y=np.array([0,1]*4)) for i in range(3)}
        for c in self.clients.values(): c['sampled']=oversample(c['x'],c['y'],rng)
        self.public=rng.random((7,3),dtype=np.float32)
        self.model=LR(3)
        self.cfg=dict(local_lr=.001,distill_lr=.0001,local_epochs=2,distill_epochs=2,batch_size=4,temperature=5,public_sample_limit=5,course_method='feddp')
    def test_complete_matches_frozen(self):
        alpha=cosine_weights(self.clients,self.public)
        a,b=copy.deepcopy(self.model),copy.deepcopy(self.model)
        state=torch.get_rng_state()
        ra=frozen.fed_round(a,self.clients,self.public,alpha,self.cfg,np.random.default_rng(4))
        torch.set_rng_state(state)
        rb=fed_round(b,self.clients,self.public,alpha,self.cfg,np.random.default_rng(4))
        self.assertEqual(ra,rb)
        for k,v in a.state_dict().items(): self.assertTrue(torch.equal(v,b.state_dict()[k]))
    def test_uniform_weights(self):
        alpha=teacher_weights('feddp_uniform_teacher',self.clients,self.public,cosine_weights)
        torch.testing.assert_close(alpha,torch.full((3,7),1/3))
        torch.testing.assert_close(alpha.sum(0),torch.ones(7))
    def test_uniform_round_matches_logit_teacher(self):
        self.cfg['course_method']='feddp_uniform_teacher'
        alpha=teacher_weights('feddp_uniform_teacher',self.clients,self.public,cosine_weights)
        a,b=copy.deepcopy(self.model),copy.deepcopy(self.model)
        state=torch.get_rng_state()
        frozen.fed_round(a,self.clients,self.public,alpha,self.cfg,np.random.default_rng(4))
        torch.set_rng_state(state)
        fed_round(b,self.clients,self.public,alpha,self.cfg,np.random.default_rng(4))
        for k,v in a.state_dict().items(): self.assertTrue(torch.equal(v,b.state_dict()[k]))
    def test_fedavg_skips_distillation(self):
        self.cfg['course_method']='fedavg_lr'
        with patch('torch.nn.functional.kl_div',side_effect=AssertionError('distillation called')):
            record=fed_round(self.model,self.clients,self.public,None,self.cfg,np.random.default_rng(0))
        self.assertIsNone(record['kd_loss'])
        self.assertEqual(record['aggregation_sample_counts'],dict.fromkeys(self.clients,8))
    def test_fedavg_equals_frozen_aggregation_without_server_updates(self):
        self.cfg['course_method']='fedavg_lr'
        self.cfg['distill_epochs']=0
        a,b=copy.deepcopy(self.model),copy.deepcopy(self.model)
        alpha=cosine_weights(self.clients,self.public)
        state=torch.get_rng_state()
        frozen.fed_round(a,self.clients,self.public,alpha,self.cfg,np.random.default_rng(4))
        torch.set_rng_state(state)
        fed_round(b,self.clients,self.public,None,self.cfg,np.random.default_rng(4))
        for k,v in a.state_dict().items(): self.assertTrue(torch.equal(v,b.state_dict()[k]))

if __name__=='__main__': unittest.main()
