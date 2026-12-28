import unittest,tempfile
from pathlib import Path
from data import *
class Tests(unittest.TestCase):
    def test_math(self):
        for i in range(100):
            row=math_example(i)
            q=row["question"].removeprefix("What is ").removesuffix("?")
            a,op,b=q.split(); a,b=int(a),int(b)
            expected={"+":lambda:a+b,"-":lambda:a-b,"*":lambda:a*b,"/":lambda:a//b}[op]()
            self.assertEqual(int(row["answer"]),expected)
    def test_parser(self):
        self.assertEqual(parse_teacher("Question: Define voltage.\nAnswer: Electric potential difference."),("Define voltage.","Electric potential difference."))
        self.assertIsNone(parse_teacher("No fields"))
        self.assertIsNone(parse_teacher("Question: Example?\nAnswer: yes\nQuestion: More?"))
    def test_dedup(self):
        rows=[{"question":"What is voltage?","answer":"Potential difference."},{"question":" WHAT  IS VOLTAGE? ","answer":"Other"}]
        self.assertEqual(len(dedup(rows)),1)
        self.assertEqual(split(rows[0]["question"]),split(rows[1]["question"]))
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"data.jsonl"; row=math_example(1); append(path,row)
            self.assertEqual(records(path),[row])
            with path.open("a") as f:f.write("bad json\n")
            self.assertEqual(records(path),[row])
    def test_telugu(self):
        q="తెలుగు అంటే ఏమిటి?"; a="తెలుగు ఒక భాష."
        self.assertEqual(parse_teacher(f"Question: {q}\nAnswer: {a}"),(q,a))
    def test_split(self):
        vals={split(math_example(i)["question"]) for i in range(100)}
        self.assertEqual(vals,{"train","validation"})
if __name__=="__main__":unittest.main()
