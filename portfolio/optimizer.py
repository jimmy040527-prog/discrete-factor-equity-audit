"""Differentiable long-only, capped, cost-aware convex allocation (SCS)."""
import cvxpy as cp
import torch
from cvxpylayers.torch import CvxpyLayer

class CostAwarePortfolio:
    def __init__(self,n,max_weight=.1,risk_aversion=10.,buy_cost=.0005,sell_cost=.0005):
        if n*max_weight < 1 or min(buy_cost,sell_cost,risk_aversion)<0:
            raise ValueError('Infeasible cap or negative coefficient')
        self.n=n;self.cap=max_weight
        w=cp.Variable(n);mu=cp.Parameter(n);root=cp.Parameter((n,n));prior=cp.Parameter(n)
        objective=1000*(risk_aversion/2*cp.sum_squares(root@w)-mu@w+
                       buy_cost*cp.sum(cp.pos(w-prior))+sell_cost*cp.sum(cp.pos(prior-w)))
        problem=cp.Problem(cp.Minimize(objective),[w>=0,w<=max_weight,cp.sum(w)==1])
        assert problem.is_dpp()
        self.layer=CvxpyLayer(problem,parameters=[mu,root,prior],variables=[w])

    def __call__(self,mu,root,prior):
        w,=self.layer(mu.double(),root.double(),prior.double(),solver_args={'solve_method':'SCS','eps':1e-8,'max_iters':50000})
        if not torch.isfinite(w).all() or w.min() < -2e-6 or w.max()>self.cap+2e-6 or abs(w.sum().item()-1)>2e-6:
            raise ValueError('Portfolio solver failed feasibility')
        # Remove solver roundoff only; projection is differentiable away from active-set changes.
        lo=(w-self.cap).min().detach();hi=w.max().detach()
        with torch.no_grad():
            for _ in range(60):
                mid=(lo+hi)/2
                if (w-mid).clamp(0,self.cap).sum()>1:lo=mid
                else:hi=mid
            active=(w-mid>0)&(w-mid<self.cap);upper=w-mid>=self.cap
        if active.any():
            shift=(w[active].sum()+int(upper.sum().item())*self.cap-1)/active.sum()
            return torch.where(upper,torch.full_like(w,self.cap),torch.where(active,w-shift,torch.zeros_like(w)))
        return upper.to(w.dtype)*self.cap
