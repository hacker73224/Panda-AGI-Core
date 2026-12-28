import mlx.core as mx
import mlx.nn as nn
from dataclasses import dataclass
from mlx.utils import tree_flatten

@dataclass
class Config:
    vocab: int=16384
    dim: int=768
    layers: int=12
    heads: int=12
    ff: int=2048
    context: int=2048

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.heads=c.heads; self.head_dim=c.dim//c.heads
        self.norm1=nn.RMSNorm(c.dim); self.norm2=nn.RMSNorm(c.dim)
        self.qkv=nn.Linear(c.dim,c.dim*3,bias=False); self.out=nn.Linear(c.dim,c.dim,bias=False)
        self.rope=nn.RoPE(self.head_dim)
        self.gate=nn.Linear(c.dim,c.ff,bias=False); self.up=nn.Linear(c.dim,c.ff,bias=False); self.down=nn.Linear(c.ff,c.dim,bias=False)
    def __call__(self,x):
        b,t,d=x.shape
        q,k,v=mx.split(self.qkv(self.norm1(x)),3,axis=-1)
        def shape(z): return z.reshape(b,t,self.heads,self.head_dim).transpose(0,2,1,3)
        q,k,v=self.rope(shape(q)),self.rope(shape(k)),shape(v)
        mask=nn.MultiHeadAttention.create_additive_causal_mask(t).astype(q.dtype)
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=self.head_dim**-0.5,mask=mask)
        x=x+self.out(y.transpose(0,2,1,3).reshape(b,t,d))
        z=self.norm2(x)
        return x+self.down(nn.silu(self.gate(z))*self.up(z))

class Student(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.embedding=nn.Embedding(c.vocab,c.dim)
        self.blocks=[Block(c) for _ in range(c.layers)]
        self.norm=nn.RMSNorm(c.dim)
    def __call__(self,tokens):
        x=self.embedding(tokens)
        for block in self.blocks: x=block(x)
        return self.embedding.as_linear(self.norm(x))
    def count(self): return sum(p.size for _,p in tree_flatten(self.parameters()))
