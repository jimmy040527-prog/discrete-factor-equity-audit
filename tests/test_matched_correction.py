import torch
from models.gru import GRUPredictor
from models.matched_correction import MatchedCorrectionGRU
from training.train_trust_correction import train_episode


def pair():
    torch.manual_seed(12);base=GRUPredictor(8,6);base.eval();x=torch.randn(3,20,8)
    with torch.no_grad():centers=base.encoder(x)[:2]
    args=(base,centers,torch.zeros(6),torch.ones(6))
    return base,x,MatchedCorrectionGRU(*args,'continuous'),MatchedCorrectionGRU(*args,'discrete')


def test_equal_parameters_and_identical_initial_forecasts():
    base,x,continuous,discrete=pair()
    assert sum(p.numel() for p in continuous.parameters() if p.requires_grad)==6
    assert sum(p.numel() for p in discrete.parameters() if p.requires_grad)==6
    with torch.no_grad():
        for model in [continuous,discrete]:
            result=model(x)
            assert torch.equal(result['correction'],torch.zeros_like(result['correction']))
            torch.testing.assert_close(result['prediction'],result['continuous_prediction'],atol=0,rtol=0)
            assert all(torch.equal(value,model.base.state_dict()[name]) for name,value in base.state_dict().items())
            # Different CPU GRU parameter buffers can differ by an ulp despite identical weights.
            torch.testing.assert_close(result['prediction'],base(x),atol=1e-7,rtol=1e-7)


def test_correction_input_is_only_intended_difference():
    _,x,continuous,discrete=pair()
    with torch.no_grad():
        continuous.correction.weight.fill_(.1);discrete.correction.weight.fill_(.1)
        z=continuous.base.encoder(x);normalized=(z-continuous.latent_mean)/continuous.latent_std
        q,_=discrete.assign(z)
    torch.testing.assert_close(continuous(x)['correction'],continuous.correction(normalized))
    torch.testing.assert_close(discrete(x)['correction'],discrete.correction(q))
    assert not torch.equal(normalized,q)


def test_both_modes_update_only_correction_under_same_decision_loss():
    _,x,continuous,discrete=pair()
    cfg=dict(max_weight=.8,risk_aversion=10.,buy_cost=.0005,sell_cost=.0005)
    for model in [continuous,discrete]:
        model.train();assert not model.base.training and not model.reference.training
        before={k:v.clone() for k,v in model.state_dict().items()}
        item=dict(ids=[1,2,3],x=x,root=torch.eye(3,dtype=torch.double)*.1,y=torch.tensor([.02,-.01,.005],dtype=torch.double),entry='2020-01-02')
        opt=torch.optim.AdamW(model.correction.parameters(),lr=.0001,weight_decay=0)
        train_episode(model,[item],None,cfg,opt,1000.)
        assert not torch.equal(before['correction.weight'],model.correction.weight)
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items() if k!='correction.weight')
