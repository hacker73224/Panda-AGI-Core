"""Apple-specific preflight before collecting large data."""
import tempfile
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten
from model import Student,Config
from config import guard

def main():
    guard()
    assert mx.metal.is_available(), "Metal unavailable"
    mx.set_default_device(mx.gpu)
    cfg=Config(vocab=512,dim=64,layers=2,heads=4,ff=128,context=64)
    model=Student(cfg); opt=optim.AdamW(learning_rate=.001)
    opt.init(model.trainable_parameters())
    x=mx.array([[1,2,3,4,5,6,7,8]])
    def loss(m): return nn.losses.cross_entropy(m(x),x,reduction="mean")
    lg=nn.value_and_grad(model,loss)
    l,g=lg(model); opt.update(model,g); mx.eval(model.parameters(),opt.state,l)
    before=model(x); mx.eval(before)
    with tempfile.TemporaryDirectory() as d:
        file=Path(d)/"state.safetensors"
        state={"model."+k:v for k,v in tree_flatten(model.parameters())}
        state.update({"optimizer."+k:v if hasattr(v,"dtype") else mx.array(v) for k,v in tree_flatten(opt.state)})
        mx.save_safetensors(str(file),state)
        loaded=mx.load(str(file)); new=Student(cfg); newopt=optim.AdamW(learning_rate=.001)
        newopt.init(new.trainable_parameters())
        new.load_weights([(k[6:],v) for k,v in loaded.items() if k.startswith("model.")])
        newopt.state=tree_unflatten([(k[10:],v) for k,v in loaded.items() if k.startswith("optimizer.")])
        equal=mx.max(mx.abs(new(x)-before)); mx.eval(equal)
        assert equal.item()<1e-5, "Checkpoint output mismatch"
        l2,g2=nn.value_and_grad(new,loss)(new)
        newopt.update(new,g2); mx.eval(new.parameters(),newopt.state,l2)
    print("MLX GPU forward/backward + optimizer save/restore: PASS",flush=True)
if __name__=="__main__": main()
