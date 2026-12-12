import os
import re
import sys
import json
import glob
import time
import shlex
import zlib
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction

import pandas as pd

SEED = 42
GEMMA = "google/gemma-3-4b-it"
MAMAY = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
TEACHER = "Qwen/Qwen3-4B-Instruct-2507"
SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def find_data_dir():
    for root in ["/kaggle/input", "data", "."]:
        hits = sorted(glob.glob(os.path.join(root, "**", "train.csv"), recursive=True))
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("train.csv not found")


def load_data(data_dir=None):
    d = data_dir or find_data_dir()
    train = pd.read_csv(os.path.join(d, "train.csv"), dtype={"id": str, "answer": str})
    test = pd.read_csv(os.path.join(d, "test.csv"), dtype={"id": str})
    sample = pd.read_csv(os.path.join(d, "sample_submission.csv"), dtype={"id": str})
    return train, test, sample


def split_train(train, val_frac=0.2, seed=SEED):
    from sklearn.model_selection import train_test_split
    tr, va = train_test_split(train, test_size=val_frac, stratify=train["skill"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def clean_num_text(s):
    s = str(s).strip()
    for a, b in [("\u2212", "-"), ("\u2013", "-"), ("\u00a0", " "), ("\u202f", " "), ("\u2009", " ")]:
        s = s.replace(a, b)
    s = re.sub(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", s)
    return s


def fmt_fraction(f):
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def canonical_token(tok):
    try:
        if "/" in tok:
            a, b = tok.split("/")
            if int(b) == 0:
                return None
            return fmt_fraction(Fraction(Decimal(a)) / int(b))
        d = Decimal(tok)
        if d == d.to_integral_value():
            return str(int(d))
        digits = -d.normalize().as_tuple().exponent
        if digits >= 9:
            short = d.quantize(Decimal("1e-9")).normalize()
            if -short.as_tuple().exponent <= 7:
                d = short
            else:
                f = Fraction(tok).limit_denominator(1000)
                if abs(float(f) - float(d)) < 1e-8:
                    return fmt_fraction(f)
        if d == d.to_integral_value():
            return str(int(d))
        return format(d.normalize(), "f")
    except Exception:
        return None


def canonical(x):
    if x is None:
        return None
    s = clean_num_text(x).rstrip(".")
    if NUM_RE.fullmatch(s):
        return canonical_token(s)
    found = NUM_RE.findall(s)
    return canonical_token(found[-1]) if found else None


ANS_RE = re.compile(r"Відповідь\s*[:：]?\s*([^\n]*)", re.I)


def extract_text_answer(text):
    if not text:
        return None
    t = text.replace("**", "").replace("$", "").replace("\\boxed{", "").replace("\\(", "").replace("\\)", "")
    hits = ANS_RE.findall(t)
    for line in reversed(hits):
        m = NUM_RE.search(clean_num_text(line))
        if m:
            return canonical_token(m.group(0))
    found = NUM_RE.findall(clean_num_text(t))
    return canonical_token(found[-1]) if found else None


CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
OPEN_CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*)", re.S)


def extract_code(text):
    if not text:
        return None
    blocks = CODE_RE.findall(text)
    if blocks:
        return "\n".join(blocks)
    m = OPEN_CODE_RE.search(text)
    return m.group(1) if m else None


RUNNER = r'''
import sys, json, io, contextlib, math
from fractions import Fraction
from decimal import Decimal
src = sys.stdin.read()
ns = {"Fraction": Fraction, "Decimal": Decimal, "math": math, "__name__": "__main__"}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(src, ns)
    v = ns.get("answer", None)
    if v is None:
        out = buf.getvalue().strip().splitlines()
        v = out[-1] if out else None
    if isinstance(v, (list, tuple)) and v:
        v = v[0]
    if isinstance(v, bool):
        v = int(v)
    if isinstance(v, float):
        v = int(v) if v.is_integer() else repr(round(v, 10))
    elif isinstance(v, Decimal):
        v = format(v.normalize(), "f")
    res = {"ok": v is not None, "value": None if v is None else str(v)}
except BaseException as e:
    res = {"ok": False, "error": type(e).__name__ + ": " + str(e)[:200]}
sys.__stdout__.write("\n__RESULT__" + json.dumps(res, ensure_ascii=False) + "\n")
'''


def run_code(code, timeout=5):
    if not code:
        return {"ok": False, "error": "no code"}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=code, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    out = p.stdout.rsplit("__RESULT__", 1)
    if len(out) < 2:
        return {"ok": False, "error": (p.stderr or "crash")[-200:]}
    try:
        return json.loads(out[1].strip())
    except Exception:
        return {"ok": False, "error": "bad result"}


def run_codes(codes, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_code, codes))


def answers_from_texts(texts, mode):
    if mode != "tool":
        return [{"pred": extract_text_answer(t), "source": "text", "error": None} for t in texts]
    codes = [extract_code(t) for t in texts]
    results = run_codes(codes)
    out = []
    for t, c, r in zip(texts, codes, results):
        pred = canonical(r.get("value")) if r.get("ok") else None
        if pred is not None:
            out.append({"pred": pred, "source": "code", "error": None})
        else:
            fb = extract_text_answer(t) if c is None else None
            src = "text" if fb is not None else ("code_error" if c else "none")
            out.append({"pred": fb, "source": src, "error": r.get("error")})
    return out


def vote(preds):
    vals = [p for p in preds if p is not None]
    if not vals:
        return None
    counts = Counter(vals)
    best = max(counts.values())
    for p in vals:
        if counts[p] == best:
            return p


SYSTEM = "Ти уважний учитель математики 5 класу. Розв'язуєш задачі українською мовою."

FORMAT_RULE = ("Відповідь пиши одним числом без одиниць вимірювання: десятковий дріб через крапку (17.7), "
               "звичайний дріб у вигляді a/b.")

COT_INSTR = ("Розв'яжи задачу. Міркуй коротко, крок за кроком, багатоцифрові обчислення виконуй по розрядах і перевіряй. "
             "Наприкінці напиши окремий рядок: Відповідь: <число>. " + FORMAT_RULE)

FEWSHOT_INSTR = "Розв'яжи задачу. Наприкінці напиши окремий рядок: Відповідь: <число>. " + FORMAT_RULE

TOOL_INSTR = ("Розв'яжи задачу за допомогою Python. Спочатку коротко (1-2 речення) напиши план розв'язання. "
              "Потім напиши один блок коду ```python```, який обчислює відповідь і записує її у змінну answer. "
              "Для десяткових дробів використовуй Decimal(\"...\"), для звичайних дробів Fraction. "
              "Якщо в умові всі числа цілі, а результат ділення не ціле число, обчислюй через Fraction: відповідь має бути звичайним дробом. "
              "Не використовуй round() для округлення до розрядів, бо Python округлює .5 до парного. "
              "answer має бути одним числом в одиницях, яких вимагає задача. Після коду нічого не пиши.")


def task_text(row, instr):
    return f"{instr}\n\nТема: {row['skill_title']}\nЗадача: {row['statement']}"


TOOL_DEMOS = [
    ("Додавання і віднімання десяткових дробів", "Обчисли: 14,6 - 9,85",
     "Віднімемо десяткові дроби точно за допомогою Decimal.\n```python\nfrom decimal import Decimal\nanswer = Decimal(\"14.6\") - Decimal(\"9.85\")\n```"),
    ("Задачі на дві дії", "У бібліотеці було 856 книжок. Видали 238 книжок, а потім повернули 97. Скільки книжок стало в бібліотеці?",
     "Спочатку віднімемо видані книжки, потім додамо повернені.\n```python\nbooks = 856\nbooks = books - 238\nbooks = books + 97\nanswer = books\n```"),
    ("Округлення натуральних чисел", "Округли число 73500 до тисяч.",
     "Округлюємо до тисяч: якщо цифра сотень 5 або більша, кількість тисяч збільшуємо на 1.\n```python\nn = 73500\nanswer = (n + 500) // 1000 * 1000\n```"),
    ("Множення і ділення на 10, 100, 1000", "Обчисли: 46 : 100",
     "Ділимо ціле число, і результат не цілий, тому записуємо його звичайним дробом.\n```python\nfrom fractions import Fraction\nanswer = Fraction(46, 100)\n```"),
    ("Мішані числа", "Запиши неправильний дріб 47/6 мішаним числом. Яка в нього дробова частина?",
     "Ціла частина дорівнює неповній частці від ділення 47 на 6, а дробова частина дорівнює остачі, поділеній на 6.\n```python\nfrom fractions import Fraction\nanswer = Fraction(47 % 6, 6)\n```"),
]


def msgs_cot(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_text(row, COT_INSTR)}]


def fewshot_demo_answer(ex):
    steps = []
    try:
        steps = json.loads(ex["steps"]) if isinstance(ex.get("steps"), str) else []
    except Exception:
        steps = []
    head = f"Проміжні результати: {'; '.join(str(s) for s in steps)}.\n" if steps else ""
    return f"{head}Відповідь: {ex['answer']}"


def msgs_fewshot(row, pool, k=3, seed=SEED):
    same = pool[pool["skill"] == row["skill"]]
    ex = same.sample(min(k, len(same)), random_state=seed + zlib.crc32(str(row["id"]).encode()) % 1000)
    m = [{"role": "system", "content": SYSTEM}]
    for _, e in ex.iterrows():
        m.append({"role": "user", "content": task_text(e, FEWSHOT_INSTR)})
        m.append({"role": "assistant", "content": fewshot_demo_answer(e)})
    m.append({"role": "user", "content": task_text(row, FEWSHOT_INSTR)})
    return m


def msgs_tool(row, demos=True):
    m = [{"role": "system", "content": SYSTEM}]
    if demos:
        for title, st, ans in TOOL_DEMOS:
            m.append({"role": "user", "content": task_text({"skill_title": title, "statement": st}, TOOL_INSTR)})
            m.append({"role": "assistant", "content": ans})
    m.append({"role": "user", "content": task_text(row, TOOL_INSTR)})
    return m


def clean_tool_response(text):
    blocks = CODE_RE.findall(text or "")
    if not blocks:
        return None
    head = text.split("```", 1)[0].strip()
    return f"{head}\n```python\n{blocks[0].strip()}\n```".strip()


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except Exception:
        return 1


def prefetch(model_id):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    except Exception as e:
        print(f"prefetch {model_id} failed: {type(e).__name__}: {str(e)[:300]}")
        return None


def run_jobs(jobs, workdir, poll=60):
    os.makedirs(workdir, exist_ok=True)
    n = gpu_count()
    free = list(range(n))
    queue = list(jobs)
    running = []
    failed = []
    last = time.time()
    t0 = time.time()
    while queue or running:
        while queue and free:
            name, cmd = queue.pop(0)
            g = free.pop(0)
            log = os.path.join(workdir, f"{name}.log")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
            fh = open(log, "w")
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=fh, stderr=subprocess.STDOUT)
            running.append((name, p, g, log, fh))
            print(f"[start] {name} on GPU {g}", flush=True)
        time.sleep(5)
        for item in list(running):
            name, p, g, log, fh = item
            if p.poll() is not None:
                fh.close()
                running.remove(item)
                free.append(g)
                status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
                print(f"[done] {name}: {status}, {time.time() - t0:.0f}s", flush=True)
                if p.returncode != 0:
                    failed.append(name)
                    print("".join(open(log, errors="ignore").readlines()[-40:]), flush=True)
        if running and time.time() - last > poll:
            last = time.time()
            for name, p, g, log, fh in running:
                lines = [l.strip() for l in open(log, errors="ignore").read().replace("\r", "\n").splitlines() if l.strip()]
                print(f"  {name}: {lines[-1][:150] if lines else '...'}", flush=True)
    if failed:
        raise RuntimeError(f"failed jobs: {failed}")


def generate(model, jobs, workdir, batch_size=8, max_seq=2048, tag="gen"):
    os.makedirs(workdir, exist_ok=True)
    n = gpu_count()
    results = {}
    pending = []
    for job in jobs:
        path = os.path.join(workdir, f"{job['name']}.jsonl")
        if os.path.exists(path):
            results[job["name"]] = read_generations(path)
            print(f"[cache] {job['name']}", flush=True)
        else:
            pending.append(job)
    if pending:
        shard_tasks = defaultdict(list)
        for job in pending:
            rows = job["rows"]
            for g in range(n):
                shard = rows[g::n]
                if not shard:
                    continue
                inp = os.path.join(workdir, f"{job['name']}.in{g}.jsonl")
                with open(inp, "w") as f:
                    for r in shard:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                shard_tasks[g].append({"inp": inp, "out": os.path.join(workdir, f"{job['name']}.out{g}.jsonl"),
                                       "n": job.get("n", 1), "temperature": job.get("temperature", 0.0),
                                       "max_new_tokens": job.get("max_new_tokens", 512)})
        cmds = []
        for g, tasks in shard_tasks.items():
            tf = os.path.join(workdir, f"{tag}.tasks{g}.json")
            json.dump(tasks, open(tf, "w"))
            cmds.append((f"{tag}_{g}", f"{shlex.quote(sys.executable)} {shlex.quote(os.path.join(SRC_DIR, 'gen_worker.py'))} "
                                      f"--model {shlex.quote(model)} --tasks {shlex.quote(tf)} --batch_size {batch_size} --max_seq {max_seq}"))
        run_jobs(cmds, workdir)
        for job in pending:
            merged = os.path.join(workdir, f"{job['name']}.jsonl")
            with open(merged, "w") as f:
                for g in range(n):
                    p = os.path.join(workdir, f"{job['name']}.out{g}.jsonl")
                    if os.path.exists(p):
                        f.write(open(p).read())
            results[job["name"]] = read_generations(merged)
    return results


def read_generations(path):
    out = defaultdict(dict)
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[r["key"]][r["sample"]] = r["text"]
    return {k: [v[i] for i in sorted(v)] for k, v in out.items()}


def predict(gens, keys, mode):
    flat, index = [], []
    for k in keys:
        for i, t in enumerate(gens.get(k, [""])):
            flat.append(t)
            index.append(k)
    parsed = answers_from_texts(flat, mode)
    per = defaultdict(list)
    for k, p in zip(index, parsed):
        per[k].append(p)
    rows = []
    for k in keys:
        ps = per.get(k, [])
        preds = [p["pred"] for p in ps]
        rows.append({"key": k, "pred": vote(preds), "first": preds[0] if preds else None,
                     "source": ps[0]["source"] if ps else "none", "error": ps[0]["error"] if ps else "no output",
                     "text": gens.get(k, [""])[0]})
    return pd.DataFrame(rows)


def score(df, gold):
    cols = [c for c in ["id", "skill", "statement", "answer", "typical_errors"] if c in gold.columns]
    d = df.merge(gold[cols], left_on="key", right_on="id")
    d["correct"] = d["pred"] == d["answer"].astype(str)
    return d


def classify_error(row):
    if row["correct"]:
        return "correct"
    if not isinstance(row["pred"], str) or not row["pred"]:
        return "no answer" if row["source"] == "none" else "code error"
    try:
        if abs(float(Fraction(row["pred"])) - float(Fraction(row["answer"]))) < 1e-9:
            return "format"
    except Exception:
        pass
    try:
        for e in json.loads(row.get("typical_errors") or "[]"):
            if canonical(e.get("value")) == row["pred"]:
                return "typical:" + e.get("id", "?")
    except Exception:
        pass
    return "other"


def make_submission(sample, preds, path):
    m = dict(zip(preds["key"], preds["pred"]))
    sub = sample[["id"]].copy()
    sub["answer"] = [m[i] if isinstance(m.get(i), str) and m[i] else "0" for i in sub["id"]]
    sub.to_csv(path, index=False)
    return sub


def hf_login():
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            tok = None
    if tok:
        os.environ["HF_TOKEN"] = tok
        from huggingface_hub import login
        login(token=tok, add_to_git_credential=False)
    return tok
