"""Offline-safe data handling. No model or network imports."""
import json, hashlib, re, random, os
from pathlib import Path

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def key(question):
    return digest(" ".join(question.casefold().split()))

def split(question):
    return "validation" if int(key(question)[:8],16)%10==0 else "train"

def records(path):
    if not path.exists(): return []
    out=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item=json.loads(line)
            if isinstance(item,dict) and "question" in item and "answer" in item:
                out.append(item)
        except (ValueError,TypeError): pass
    return out

def append(path, item):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(item,ensure_ascii=False)+"\n")
        f.flush()
        os.fsync(f.fileno())

def clean(q,a):
    q=q.strip(); a=a.strip()
    if not (5<=len(q)<=500 and 1<=len(a)<=1800): return None
    if re.search(r"(?:^|\n)\s*(?:Question|Answer):",a,re.I): return None
    words=a.casefold().split()
    if len(words)>12 and len(set(words))/len(words)<.20: return None
    if any(ord(c)<32 and c not in "\n\t" for c in q+a): return None
    return q,a

def math_example(i):
    rng=random.Random(314159+i)
    a,b=rng.randrange(100,100000),rng.randrange(1,10000)
    op=i%4
    if op==0: q=f"What is {a} + {b}?"; ans=a+b
    elif op==1: q=f"What is {a} - {b}?"; ans=a-b
    elif op==2: q=f"What is {a} * {b}?"; ans=a*b
    else: q=f"What is {a*b} / {b}?"; ans=a
    return {"question":q,"answer":str(ans),"source":"local arithmetic","quality":"exact_verified"}

TOPICS=["English grammar","daily conversation","Telugu conversation","Telugu grammar","electricity","electronics","semiconductors","physics","algebra","biology","computer science","Python","logic","scientific method","agriculture","dairy farming","mobile repair fundamentals","computer hardware","astronomy","chemistry","general science","task planning"]

def teacher_prompt(i):
    rng=random.Random(9281+i)
    topic=rng.choice(TOPICS)
    style=rng.choice(["define a concept","give a practical example","compare concepts","explain a mechanism","answer a beginner question","explain a common mistake"])
    language="Telugu" if "Telugu" in topic else "English"
    return f"Create one distinct educational question and concise answer in {language} about {topic}. Variation {i}; {style}. Avoid medical, legal or dangerous practical instructions. Use exactly two fields: Question: ... followed by Answer: ... . Answer in at most 90 words. Do not include other questions."

def parse_teacher(text):
    m=re.fullmatch(r"\s*Question:\s*(.*?)\s*Answer:\s*(.*?)\s*",text,re.S|re.I)
    return clean(*m.groups()) if m else None

def dedup(rows):
    seen=set(); result=[]
    for row in rows:
        pair=clean(str(row["question"]),str(row["answer"]))
        if not pair: continue
        q,a=pair; k=key(q)
        if k in seen: continue
        seen.add(k); result.append({**row,"question":q,"answer":a,"split":split(q)})
    return result
