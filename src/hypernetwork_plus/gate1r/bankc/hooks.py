"""Reversible simultaneous branch hooks, same multiplication as legacy Bank A."""
from contextlib import contextmanager
from .protocol import COORDS, expected_layers

@contextmanager
def apply(solver, action, audit=False, identity_hooks=False):
    import torch
    gains=action['gains']
    if len(gains)!=6 or any(not .75<=g<=1.25 for g in gains): raise ValueError('Invalid gain vector')
    mapping=expected_layers(len(solver.layers)); handles=[]; stats={}
    def hook(key,index,gain):
        def scale(module,args,output):
            d=stats[key]; d['calls_by_layer'][str(index)]+=1
            x=output[0] if isinstance(output,tuple) else output
            if not torch.is_tensor(x): raise TypeError('Unexpected branch output')
            y=x if gain==1 else x*gain
            if audit:
                if not torch.isfinite(x).all() or not torch.isfinite(y).all(): raise RuntimeError('Nonfinite branch')
                d['max_change']=max(d['max_change'],float((y.float()-x.float()).abs().max()))
            return (y,*output[1:]) if isinstance(output,tuple) else y
        return scale
    try:
        for (region,target),gain in zip(COORDS,gains):
            if gain==1 and not identity_hooks: continue
            key=f'{region}/{target}'; indices=mapping[key]
            stats[key]=dict(gain=gain,calls_by_layer={str(i):0 for i in indices},max_change=0.)
            for i in indices:
                layer=solver.layers[i]; mod=layer.self_attn if target=='attention' else layer.mlp
                handles.append(mod.register_forward_hook(hook(key,i,gain)))
        yield stats
    finally:
        for h in handles: h.remove()


def check_counts(stats, action, n_layers, identity_hooks=False):
    mapping=expected_layers(n_layers)
    expected={f'{r}/{t}':g for (r,t),g in zip(COORDS,action['gains']) if g!=1 or identity_hooks}
    if set(stats)!=set(expected): return False
    counts=[]
    for key,gain in expected.items():
        d=stats[key]; c=d['calls_by_layer']
        if d['gain']!=gain or set(c)!={str(i) for i in mapping[key]}: return False
        counts.extend(c.values())
    return not counts or (min(counts)>0 and len(set(counts))==1)
