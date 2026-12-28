import argparse, json, math, os, time, hashlib
import numpy as np
import sentencepiece as spm
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten
from config import *
from data import *
from model import Config,Student

def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)); os.replace(tmp,path)

def dataset():
    rows=dedup(records(DATA))
    if len(rows)<100: raise RuntimeError("Collect at least 100 accepted examples first.")
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="validation"]
    if min(len(train),len(val))<5: raise RuntimeError("Insufficient held-out examples.")
    docs={"train":[],"validation":[]}
    # Only public/reference prose from existing V6 corpus, not old generated QA.
    for path in sorted((STORE/"optional_corpus").glob("*.txt")):
        if not (path.name.startswith("wiki_") or path.stem in ["alice_in_wonderland","pride_and_prejudice","sherlock_holmes","frankenstein","the_time_machine","the_jungle_book","the_secret_garden","treasure_island","a_christmas_carol","the_war_of_the_worlds"]): continue
        if path.stat().st_size>10_000_000: continue
        raw=path.read_text(encoding="utf-8",errors="replace")
        docs[split(raw)].append(raw)
    if not TOK.exists():
        corpus=TOK.with_name("v8_tokenizer_training.txt")
        with corpus.open("w",encoding="utf-8") as f:
            for r in train: f.write(f"Question: {r['question']}\nAnswer: {r['answer']}\n")
            for d in docs["train"]: f.write(d+"\n")
        spm.SentencePieceTrainer.train(input=str(corpus),model_prefix=str(TOK.with_suffix("")),vocab_size=16384,model_type="bpe",byte_fallback=True,character_coverage=1.0,hard_vocab_limit=False,pad_id=3,bos_id=1,eos_id=2)
    sp=spm.SentencePieceProcessor(model_file=str(TOK))
    return train,val,docs,sp

def cfg_for(sp):
    # fixed capacity supports a tokenizer whose actual vocabulary is smaller
    return Config()

def qa(sp,r,seq):
    prompt=[sp.bos_id()]+sp.encode("Question: "+r["question"]+"\nAnswer:")
    answer=sp.encode(" "+r["answer"])+[sp.eos_id()]
    if len(prompt)+len(answer)>seq+1: return None
    ids=prompt+answer
    x=np.full(seq,sp.pad_id(),np.int32); y=x.copy(); mask=np.zeros(seq,np.float32)
    n=len(ids)-1; x[:n]=ids[:-1]; y[:n]=ids[1:]
    mask[len(prompt)-1:n]=1
    return x,y,mask

def make_data(phase,rows,docs,sp,seq):
    if phase=="sft":
        examples=[q for r in rows if (q:=qa(sp,r,seq)) is not None]
        if len(examples)<5: raise RuntimeError("Too few complete examples fit sequence length; increase --seq.")
        return tuple(np.stack(v) for v in zip(*examples))
    tokens=[]
    for r in rows:
        tokens.extend([sp.bos_id()]+sp.encode("Question: "+r["question"]+"\nAnswer: "+r["answer"])+[sp.eos_id()])
    for doc in docs: tokens.extend([sp.bos_id()]+sp.encode(doc)+[sp.eos_id()])
    if len(tokens)<=seq+1: raise RuntimeError("Too few tokens")
    return np.array(tokens,np.int32)

def batch(data,phase,seq,b,seed):
    rng=np.random.default_rng(seed)
    if phase=="sft":
        idx=rng.integers(0,len(data[0]),b)
        return tuple(mx.array(v[idx]) for v in data)
    starts=rng.integers(0,len(data)-seq,b)
    x=np.stack([data[i:i+seq] for i in starts]); y=np.stack([data[i+1:i+seq+1] for i in starts])
    return mx.array(x),mx.array(y),mx.ones(x.shape)

def loss_fn(model,x,y,mask):
    logits=model(x).astype(mx.float32)
    losses=nn.losses.cross_entropy(logits,y,reduction="none")
    return mx.sum(losses*mask)/mx.maximum(mx.sum(mask),1)

def save(model,opt,phase,step,best,signature):
    guard()
    tree={ "model."+k:v for k,v in tree_flatten(model.parameters()) }
    tree.update({"optimizer."+k:v if hasattr(v,"dtype") else mx.array(v) for k,v in tree_flatten(opt.state)})
    mx.eval(list(tree.values()))
    path=CHECK/f"{phase}_resume.safetensors"
    # Embed metadata as a tensor so the checkpoint and step always agree.
    meta=json.dumps({"step":step,"best":best,"signature":signature},allow_nan=False).encode()
    tree["metadata"]=mx.array(list(meta),dtype=mx.uint8)
    temp=CHECK/f"{phase}_resume.tmp.safetensors"
    mx.save_safetensors(str(temp),tree)
    os.replace(temp,path)

def restore(model,opt,phase,signature):
    path=CHECK/f"{phase}_resume.safetensors"
    if not path.exists(): return 0,None
    values=mx.load(str(path)); meta=json.loads(bytes(values.pop("metadata").tolist()))
    if meta["signature"]!=signature: raise RuntimeError("Training settings or data changed. Use --new-cycle to archive the old resume and start from its weights.")
    model.load_weights([(k[6:],v) for k,v in values.items() if k.startswith("model.")])
    opt.state=tree_unflatten([(k[10:],v) for k,v in values.items() if k.startswith("optimizer.")])
    mx.eval(model.parameters(),opt.state)
    return int(meta["step"]),float(meta["best"])

def weights(model,path):
    tmp=path.with_name(path.stem+".tmp.safetensors")
    model.save_weights(str(tmp)); os.replace(tmp,path)

def train(a):
    guard(); mx.set_default_device(mx.gpu); mx.random.seed(42)
    tr,va,docs,sp=dataset(); cfg=cfg_for(sp)
    if not 32<=a.seq<=cfg.context or not 1<=a.batch<=4: raise ValueError("Invalid seq/batch")
    data=make_data(a.phase,tr,docs["train"],sp,a.seq)
    val=make_data(a.phase,va,docs["validation"],sp,a.seq)
    signature=digest(json.dumps({"phase":a.phase,"seq":a.seq,"batch":a.batch,"lr":a.lr,"tokenizer":hashlib.sha256(TOK.read_bytes()).hexdigest(),"rows":dedup(records(DATA)),"docs":[digest(d) for group in docs.values() for d in group]},sort_keys=True,ensure_ascii=False))
    model=Student(cfg); mx.eval(model.parameters())
    opt=optim.AdamW(learning_rate=a.lr)
    # Explicitly initialize optimizer state before restore.
    opt.init(model.trainable_parameters())
    resume=CHECK/f"{a.phase}_resume.safetensors"
    latest=CHECK/f"{a.phase}_latest.safetensors"
    bestfile=CHECK/f"{a.phase}_best.safetensors"
    if a.new_cycle and resume.exists():
        if not latest.exists(): raise RuntimeError("No latest weights to start a new cycle")
        archive=CHECK/f"{a.phase}_resume_{time.time_ns()}.safetensors"
        os.replace(resume,archive)
        model.load_weights(str(latest))
    elif not resume.exists() and a.phase=="sft":
        path=CHECK/"pretrain_best.safetensors"
        if not path.exists(): raise RuntimeError("Run pretrain first")
        model.load_weights(str(path))
    step,best=restore(model,opt,a.phase,signature)
    lg=nn.value_and_grad(model,loss_fn)
    def evaluate():
        model.eval(); vals=[]
        for i in range(8):
            v=loss_fn(model,*batch(val,a.phase,a.seq,a.batch,70000+i))
            mx.eval(v); vals.append(v.item())
        model.train(); return float(np.mean(vals))
    baseline=evaluate()
    if not math.isfinite(baseline): raise RuntimeError("Non-finite validation")
    if best is None:
        best=baseline; weights(model,bestfile)
    print(f"{a.phase}: parameters={model.count():,}, vocab={sp.vocab_size()}, train QA={len(tr)}, validation QA={len(va)}, resume step={step}, baseline={baseline:.4f}",flush=True)
    last=step; start=time.time()
    target=step+a.steps
    def checkpoint():
        weights(model,latest); save(model,opt,a.phase,last,best,signature)
    try:
        for s in range(step+1,target+1):
            loss,grads=lg(model,*batch(data,a.phase,a.seq,a.batch,100000+s))
            mx.eval(loss)
            if not math.isfinite(loss.item()): raise RuntimeError("Nonfinite training loss; previous checkpoint preserved")
            opt.update(model,grads); mx.eval(model.parameters(),opt.state)
            last=s
            if s==step+1 or s%20==0:
                mem=mx.get_active_memory()/1024**3
                print(f"{a.phase} {s}/{target} loss={loss.item():.4f} active={mem:.2f}GiB speed={(s-step)*a.batch*a.seq/max(time.time()-start,.001):.0f} tok/s",flush=True)
                if mem>9: raise RuntimeError("MLX memory threshold exceeded; lower batch/sequence")
            if s%100==0 or s==target:
                guard(); v=evaluate()
                if not math.isfinite(v): raise RuntimeError("Nonfinite validation; previous checkpoint preserved")
                if v<best: best=v; weights(model,bestfile)
                append(LOG,{"phase":a.phase,"step":s,"loss":loss.item(),"validation":v,"best":best,"time":time.time(),"active_gib":mx.get_active_memory()/1024**3})
                print("Validation",v,"best",best,flush=True); checkpoint()
    except KeyboardInterrupt:
        print("Interrupted: saving completed step",last,flush=True); checkpoint(); raise SystemExit(130)
    print("Complete. Best validation:",best)

def load_student():
    guard(); mx.set_default_device(mx.gpu)
    sp=spm.SentencePieceProcessor(model_file=str(TOK)); model=Student(cfg_for(sp))
    path=CHECK/"sft_best.safetensors"
    if not path.exists(): path=CHECK/"pretrain_best.safetensors"
    if not path.exists(): raise RuntimeError("No trained student found")
    model.load_weights(str(path)); model.eval(); mx.eval(model.parameters())
    return model,sp

def answer(model,sp,q,limit=100):
    ids=[sp.bos_id()]+sp.encode("Question: "+q+"\nAnswer:")
    out=[]
    for _ in range(limit):
        logits=model(mx.array([ids[-2048:]]))[0,-1,:sp.vocab_size()]
        token=mx.argmax(logits).item()
        if token in (sp.eos_id(),sp.pad_id(),sp.bos_id()): break
        ids.append(token); out.append(token)
        text=sp.decode(out)
        if "Question:" in text: return text.split("Question:")[0].strip()
    return sp.decode(out).strip()

def benchmark():
    model,sp=load_student(); rng=np.random.default_rng(8191); correct=0
    for _ in range(30):
        a,b=map(int,rng.integers(100000,1000000,2))
        q=f"What is {a} + {b}?"; pred=answer(model,sp,q,24)
        passed=pred.strip()==str(a+b); correct+=passed
        print("PASS" if passed else "FAIL",q,repr(pred),a+b,flush=True)
    print(f"Unseen six-digit addition: {correct}/30 (neural only)")
    for q in ["What is electricity?","Explain how a transistor works.","మీ పేరు ఏమిటి?","What is a prime number?"]:
        print(q,":",answer(model,sp,q),flush=True)
    print("Open-ended answers require human review.")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("mode",choices=["train","benchmark","chat"])
    p.add_argument("--phase",choices=["pretrain","sft"],default="pretrain")
    p.add_argument("--steps",type=int,default=100); p.add_argument("--seq",type=int,default=256)
    p.add_argument("--batch",type=int,default=1); p.add_argument("--lr",type=float,default=0.0002)
    p.add_argument("--new-cycle",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=200000 or not 0<a.lr<=.01: p.error("Invalid steps or learning rate")
    if a.mode=="train": train(a)
    elif a.mode=="benchmark": benchmark()
    else:
        model,sp=load_student()
        while True:
            try: q=input("You: ").strip()
            except (EOFError,KeyboardInterrupt): break
            if q.lower() in ["exit","quit"]: break
            if q: print("Panda (experimental):",answer(model,sp,q))
