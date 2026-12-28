import argparse, json, time
from config import *
from data import *

def main():
    p=argparse.ArgumentParser(); p.add_argument("--target",type=int,default=1000); a=p.parse_args()
    if not 1<=a.target<=50000: p.error("target must be 1..50000")
    guard()
    rows=dedup(records(DATA)); seen={key(r["question"]) for r in rows}
    if len(rows)>=a.target: print("Target already reached:",len(rows)); return
    if not (TEACHER/"config.json").exists(): raise RuntimeError("Teacher missing")
    from mlx_lm import load,generate
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    model,tokenizer=load(str(TEACHER))
    completed=[]
    if ATTEMPTS.exists():
        for l in ATTEMPTS.read_text().splitlines():
            try: completed.append(int(json.loads(l)["index"]))
            except (ValueError,KeyError): pass
    i=max(completed,default=-1)+1
    limit=i+max(100,(a.target-len(rows))*4)
    while len(rows)<a.target and i<limit:
        if i%20==0: guard()
        if i%5==0: row=math_example(i)
        else:
            prompt=tokenizer.apply_chat_template([{"role":"system","content":"You are an educational teacher. Be concise; acknowledge uncertainty."},{"role":"user","content":teacher_prompt(i)}],tokenize=False,add_generation_prompt=True)
            answer=generate(model,tokenizer,prompt=prompt,max_tokens=256,verbose=False)
            pair=parse_teacher(answer)
            row={"question":pair[0],"answer":pair[1],"quality":"format_checked_unverified","source":"Qwen2.5-7B-Instruct"} if pair else None
        accepted=False
        if row and key(row["question"]) not in seen:
            row["index"]=i; row["split"]=split(row["question"])
            append(DATA,row); seen.add(key(row["question"])); rows.append(row); accepted=True
        append(ATTEMPTS,{"index":i,"accepted":accepted})
        print(f"Attempt {i}: {'saved' if accepted else 'skipped'} | {len(rows)}/{a.target}",flush=True)
        if mx.get_active_memory()>8*1024**3: raise RuntimeError("Teacher memory above 8 GiB; stop and close other apps.")
        i+=1
    if len(rows)<a.target: raise RuntimeError("Attempt limit reached; rerun to continue.")
if __name__=="__main__": main()
