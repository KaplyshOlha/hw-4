import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(True)}


def src_cell(name):
    body = open(os.path.join(ROOT, "src", name)).read()
    return code(f"%%writefile src/{name}\n{body}")


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


INSTALL = code("""
!pip install -q unsloth
!mkdir -p src
""")

SETUP = """
import os, sys, json, glob
sys.path.insert(0, "src")
import pandas as pd
import matplotlib.pyplot as plt
import hw4lib as H
pd.set_option("display.width", 200)
print("HF token:", "ok" if H.hf_login() else "missing")
WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
OUT = os.path.join(WORK, "{out}" + ("_smoke" if SMOKE else ""))
GEN = os.path.join(OUT, "gen")
os.makedirs(GEN, exist_ok=True)
train, test, sample = H.load_data()
pool, val = H.split_train(train)
if SMOKE:
    val = val.groupby("skill").head(1).head(12).reset_index(drop=True)
    test_rows = test.head(16).reset_index(drop=True)
else:
    test_rows = test
val[["id", "skill"]].to_csv(os.path.join(OUT, "val_ids.csv"), index=False)
print("pool", len(pool), "val", len(val), "test", len(test_rows), "GPUs", H.gpu_count())
"""

NB1 = [
    md("""
# HW4, частина 1: промптинг Gemma-3-4B і MamayLM-4B

Обидві моделі на одному валідаційному спліті (20% train, стратифіковано за skill, seed 42), 4 стратегії:
zero-shot CoT, few-shot (3 приклади тієї ж теми з train), tool use (модель пише Python, ми його виконуємо), self-consistency (5 семплів tool use, голосування).

`SMOKE = True` запускає все на 12 задачах валідації і 16 задачах тесту (~15 хв). Для повного запуску постав `SMOKE = False`.
"""),
    code("""
SMOKE = True
BATCH_SIZE = 8
SC_K = 5
"""),
    INSTALL,
    src_cell("hw4lib.py"),
    src_cell("gen_worker.py"),
    md("## Дані та спліт"),
    code(SETUP.replace("{out}", "results_prompting")),
    md("## Стратегії"),
    code("""
STRATEGIES = {
    "zero_shot_cot": dict(mode="text", build=H.msgs_cot, n=1, temperature=0.0, max_new_tokens=768),
    "few_shot": dict(mode="text", build=lambda r: H.msgs_fewshot(r, pool), n=1, temperature=0.0, max_new_tokens=256),
    "tool_code": dict(mode="tool", build=H.msgs_tool, n=1, temperature=0.0, max_new_tokens=384),
    "tool_code_sc": dict(mode="tool", build=H.msgs_tool, n=SC_K, temperature=0.7, max_new_tokens=384),
}
MODELS = {"gemma": H.GEMMA, "mamay": H.MAMAY}


def rows_for(df, build):
    return [{"key": r["id"], "messages": build(r)} for _, r in df.iterrows()]


for m in H.msgs_tool(val.iloc[0])[-1:] + H.msgs_fewshot(val.iloc[0], pool)[-3:]:
    print(m["role"], "|", m["content"][:300])
"""),
    md("## Генерація на валідації"),
    code("""
gens = {}
for mname, mid in MODELS.items():
    H.prefetch(mid)
    jobs = [dict(name=f"{mname}__{s}", rows=rows_for(val, c["build"]), n=c["n"], temperature=c["temperature"],
                 max_new_tokens=c["max_new_tokens"]) for s, c in STRATEGIES.items()]
    gens.update(H.generate(mid, jobs, GEN, batch_size=BATCH_SIZE, tag=mname))
"""),
    md("## Точність"),
    code("""
scored, records = {}, []
for name, g in gens.items():
    mname, s = name.split("__")
    df = H.score(H.predict(g, list(val["id"]), STRATEGIES[s]["mode"]), val)
    df["error_type"] = df.apply(H.classify_error, axis=1)
    scored[name] = df
    texts = [t for ts in g.values() for t in ts]
    records.append({"model": mname, "strategy": s, "accuracy": df["correct"].mean(),
                    "no_answer": df["pred"].isna().mean(), "empty_outputs": sum(not t for t in texts) / max(1, len(texts))})
    df.drop(columns=["typical_errors"]).to_csv(os.path.join(OUT, f"pred_{name}.csv"), index=False)
records = pd.DataFrame(records)
records.to_csv(os.path.join(OUT, "summary_long.csv"), index=False)
summary = records.pivot(index="strategy", columns="model", values="accuracy").loc[list(STRATEGIES)].round(4)
summary.to_csv(os.path.join(OUT, "summary.csv"))
display(records.round(4))
display(summary)
"""),
    md("## Точність за темами (skill)"),
    code("""
per_skill = pd.DataFrame({n: d.groupby("skill")["correct"].mean() for n, d in scored.items()})
per_skill["n"] = val.groupby("skill").size()
per_skill = per_skill.round(3)
per_skill.to_csv(os.path.join(OUT, "per_skill.csv"))
display(per_skill)
mat = per_skill.drop(columns="n")
fig, ax = plt.subplots(figsize=(1.1 * mat.shape[1] + 3, 0.32 * mat.shape[0] + 1.5))
im = ax.imshow(mat.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(mat.shape[1]), [c.replace("__", "\\n") for c in mat.columns], fontsize=8)
ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "per_skill_heatmap.png"), dpi=150)
plt.show()
"""),
    md("## Аналіз помилок\n\n`typical:*` означає, що хибна відповідь збігається з однією з типових помилок із `typical_errors`."),
    code("""
err = pd.DataFrame({n: d["error_type"].str.replace(r"^typical:.*", "typical misconception", regex=True).value_counts()
                    for n, d in scored.items()}).fillna(0).astype(int)
err.to_csv(os.path.join(OUT, "error_types.csv"))
display(err)
typ = pd.concat([d.assign(config=n) for n, d in scored.items()])
typ = typ[typ["error_type"].str.startswith("typical:")]
top_typ = typ.groupby(["config", "error_type"]).size().rename("count").reset_index().sort_values(["config", "count"], ascending=[True, False])
top_typ.groupby("config").head(5).to_csv(os.path.join(OUT, "top_misconceptions.csv"), index=False)
display(top_typ.groupby("config").head(5))
"""),
    code("""
best_name = records.sort_values("accuracy", ascending=False).iloc[0]
best_key = f"{best_name['model']}__{best_name['strategy']}"
wrong = scored[best_key][~scored[best_key]["correct"]]
print(best_key, "wrong:", len(wrong))
for _, r in wrong.head(5).iterrows():
    print("-" * 80)
    print(r["skill"], "|", r["statement"][:200], "| gold:", r["answer"], "| pred:", r["pred"], "|", r["error_type"])
    print(r["text"][:400])
"""),
    md("## Перший сабміт: tool use (greedy) кращої з двох моделей, бо це найшвидша стратегія для 3561 задачі"),
    code("""
greedy = records[records["strategy"] == "tool_code"].sort_values("accuracy", ascending=False).iloc[0]
bm, bs = greedy["model"], greedy["strategy"]
cfg = STRATEGIES[bs]
print("test config:", bm, bs, round(greedy["accuracy"], 4))
tname = f"test__{bm}__{bs}"
tg = H.generate(MODELS[bm], [dict(name=tname, rows=rows_for(test_rows, cfg["build"]), n=1, temperature=0.0,
                                  max_new_tokens=cfg["max_new_tokens"])], GEN, batch_size=BATCH_SIZE, tag="test")
tp = H.predict(tg[tname], list(test_rows["id"]), cfg["mode"])
tp.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
sub_path = os.path.join(WORK, "submission_smoke.csv" if SMOKE else "submission_prompting.csv")
sub = H.make_submission(sample, tp, sub_path)
print(sub_path, sub.shape, "no answer:", round(tp["pred"].isna().mean(), 4))
display(sub.head())
"""),
]

NB2 = [
    md("""
# HW4, частина 2: дистиляція з Qwen3, синтетичні задачі, LoRA SFT MamayLM

1. Учитель Qwen3-4B-Instruct-2507 пише розв'язки з кодом для train (без валідації) і для синтетичних задач, які генерує наш код (`src/synth.py`). Залишаємо лише розв'язки, де виконаний код дає правильну відповідь.
2. LoRA SFT MamayLM у двох варіантах: тільки train і train + синтетика (ablation).
3. Порівняння з промптингом на тому самому спліті, self-consistency, сабміт, публікація адаптера на Hugging Face.

`SMOKE = True` перевіряє весь конвеєр на крихітних даних (~20-25 хв). Для повного запуску постав `SMOKE = False`.
"""),
    code("""
SMOKE = True
BATCH_SIZE = 8
N_SYN_PER_SKILL = 30
RUN_ABLATION = False
EPOCHS = 2
TRAIN_BS, TRAIN_GA = 8, 2
SC_K = 5
TEST_SC = False
PUSH_TO_HUB = not SMOKE
HF_REPO_NAME = "MamayLM-Gemma-3-4B-uk-math5-lora"
"""),
    INSTALL,
    src_cell("hw4lib.py"),
    src_cell("gen_worker.py"),
    src_cell("train_sft.py"),
    src_cell("synth.py"),
    md("## Дані, спліт, синтетичні задачі"),
    code(SETUP.replace("{out}", "results_sft") + """
import synth
syn = synth.make_synthetic(train, 1 if SMOKE else N_SYN_PER_SKILL)
if SMOKE:
    pool = pool.head(16)
syn.to_csv(os.path.join(OUT, "synthetic_problems.csv"), index=False)
print("synthetic:", len(syn))
display(syn.sample(min(8, len(syn)), random_state=0)[["skill", "statement", "answer"]])
"""),
    md("## Учитель: розв'язки з кодом, перевірка відповіді"),
    code("""
teacher_set = pd.concat([pool.assign(origin="train"), syn.assign(origin="synthetic"), val.assign(origin="val")], ignore_index=True)
gold = dict(zip(teacher_set["id"], teacher_set["answer"].astype(str)))


def tool_rows(df, demos=True):
    return [{"key": r["id"], "messages": H.msgs_tool(r, demos=demos)} for _, r in df.iterrows()]


def verified(gens):
    keys, texts = [], []
    for k, ts in gens.items():
        for t in ts:
            c = H.clean_tool_response(t)
            if c:
                keys.append(k)
                texts.append(c)
    good = {}
    for k, t, p in zip(keys, texts, H.answers_from_texts(texts, "tool")):
        if k not in good and p["source"] == "code" and p["pred"] == gold.get(k):
            good[k] = t
    return good


H.prefetch(H.TEACHER)
g1 = H.generate(H.TEACHER, [dict(name="teacher_greedy", rows=tool_rows(teacher_set), n=1, temperature=0.0, max_new_tokens=384)],
                GEN, batch_size=BATCH_SIZE, tag="teacher")["teacher_greedy"]
good = verified(g1)
teacher_set["greedy_ok"] = teacher_set["id"].isin(good)
miss = teacher_set[~teacher_set["greedy_ok"] & (teacher_set["origin"] != "val")]
print("resampling", len(miss))
if len(miss):
    g2 = H.generate(H.TEACHER, [dict(name="teacher_resample", rows=tool_rows(miss), n=4, temperature=0.8, max_new_tokens=384)],
                    GEN, batch_size=BATCH_SIZE, tag="teacher2")["teacher_resample"]
    for k, v in verified(g2).items():
        good.setdefault(k, v)
teacher_set["kept"] = teacher_set["id"].isin(good) & (teacher_set["origin"] != "val")
tstats = teacher_set.groupby("origin").agg(n=("id", "size"), teacher_greedy_acc=("greedy_ok", "mean"), kept=("kept", "sum")).round(4)
tstats.to_csv(os.path.join(OUT, "teacher_stats.csv"))
display(tstats)
print(next(iter(good.values()), "no verified solutions"))
"""),
    md("## Дані для SFT"),
    code("""
def sft_rows(df):
    return [{"messages": H.msgs_tool(r, demos=False) + [{"role": "assistant", "content": good[r["id"]]}]}
            for _, r in df.iterrows() if r["id"] in good]


VARIANTS = {"train_synth": sft_rows(pool) + sft_rows(syn)}
if RUN_ABLATION:
    VARIANTS = {"train_only": sft_rows(pool), **VARIANTS}
ADAPTERS = {}
for v, rows in VARIANTS.items():
    path = os.path.join(OUT, f"sft_{v}.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    ADAPTERS[v] = os.path.join(OUT, f"lora_{v}")
    print(v, len(rows))
"""),
    md("## LoRA SFT (варіанти тренуються паралельно на двох GPU)"),
    code("""
H.prefetch(H.MAMAY)
steps = "--max_steps 5" if SMOKE else f"--epochs {EPOCHS}"
jobs = []
for v, ad in ADAPTERS.items():
    if not os.path.exists(os.path.join(ad, "adapter_config.json")):
        jobs.append((f"train_{v}", f"{sys.executable} src/train_sft.py --model {H.MAMAY} --data {os.path.join(OUT, f'sft_{v}.jsonl')} "
                                   f"--out {ad} {steps} --bs {TRAIN_BS} --ga {TRAIN_GA}"))
H.run_jobs(jobs, os.path.join(OUT, "logs"))
fig, ax = plt.subplots(figsize=(6, 3.5))
for v, ad in ADAPTERS.items():
    log = json.load(open(os.path.join(ad, "train_log.json")))
    pts = [(e["step"], e["loss"]) for e in log["log_history"] if "loss" in e]
    if pts:
        ax.plot(*zip(*pts), label=v)
    print(v, "runtime, s:", round(log["train_runtime"] or 0), "examples:", log["n_examples"])
ax.set_xlabel("step")
ax.set_ylabel("train loss")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "train_loss.png"), dpi=150)
plt.show()
"""),
    md("## Валідація: базова MamayLM (tool use, few-shot) проти fine-tuned"),
    code("""
results, scored = [], {}


def evaluate(name, model, rows, n=1, temperature=0.0):
    g = H.generate(model, [dict(name=name, rows=rows, n=n, temperature=temperature, max_new_tokens=384)], GEN,
                   batch_size=BATCH_SIZE, tag=name)[name]
    df = H.score(H.predict(g, list(val["id"]), "tool"), val)
    df["error_type"] = df.apply(H.classify_error, axis=1)
    scored[name] = df
    df.drop(columns=["typical_errors"]).to_csv(os.path.join(OUT, f"pred_{name}.csv"), index=False)
    results.append({"config": name, "accuracy": round(float(df["correct"].mean()), 4), "no_answer": round(float(df["pred"].isna().mean()), 4)})
    print(results[-1])
    return df


evaluate("base_mamay_tool_fewshot", H.MAMAY, tool_rows(val, demos=True))
for v, ad in ADAPTERS.items():
    evaluate(f"sft_{v}", ad, tool_rows(val, demos=False))
display(pd.DataFrame(results))
"""),
    code("""
best_v = max(ADAPTERS, key=lambda v: scored[f"sft_{v}"]["correct"].mean())
BEST = ADAPTERS[best_v]
greedy_acc = scored[f"sft_{best_v}"]["correct"].mean()
sc_acc = evaluate(f"sft_{best_v}_sc{SC_K}", BEST, tool_rows(val, demos=False), n=SC_K, temperature=0.7)["correct"].mean()
USE_SC = TEST_SC and sc_acc > greedy_acc + 0.003
res = pd.DataFrame(results)
res.to_csv(os.path.join(OUT, "summary.csv"), index=False)
display(res)
print("best:", best_v, "use self-consistency on test:", USE_SC)
"""),
    code("""
per_skill = pd.DataFrame({n: d.groupby("skill")["correct"].mean() for n, d in scored.items()})
per_skill["n"] = val.groupby("skill").size()
per_skill.round(3).to_csv(os.path.join(OUT, "per_skill.csv"))
display(per_skill.round(3))
err = pd.DataFrame({n: d["error_type"].value_counts() for n, d in scored.items()}).fillna(0).astype(int)
err.to_csv(os.path.join(OUT, "error_types.csv"))
display(err)
wrong = scored[f"sft_{best_v}"][~scored[f"sft_{best_v}"]["correct"]]
for _, r in wrong.head(5).iterrows():
    print("-" * 80)
    print(r["skill"], "|", r["statement"][:200], "| gold:", r["answer"], "| pred:", r["pred"], "|", r["error_type"])
    print(r["text"][:400])
"""),
    md("## Тест і сабміт"),
    code("""
K = SC_K if USE_SC else 1
tname = f"test_{best_v}_k{K}"
tg = H.generate(BEST, [dict(name=tname, rows=tool_rows(test_rows, demos=False), n=K, temperature=0.7 if K > 1 else 0.0,
                            max_new_tokens=384)], GEN, batch_size=BATCH_SIZE, tag="test")[tname]
tp = H.predict(tg, list(test_rows["id"]), "tool")
tp.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)
sub_path = os.path.join(WORK, "submission_smoke_sft.csv" if SMOKE else f"submission_sft_{best_v}_k{K}.csv")
sub = H.make_submission(sample, tp, sub_path)
print(sub_path, sub.shape, "no answer:", round(tp["pred"].isna().mean(), 4))
display(sub.head())
"""),
    md("## Публікація на Hugging Face"),
    code("""
CARD = '''---
base_model: {base}
library_name: peft
language:
- uk
license: gemma
tags:
- lora
- unsloth
- math
- ukrainian
---

# {repo}

LoRA adapter for [{base}](https://huggingface.co/{base}) that solves grade-5 math word problems in Ukrainian
(UCU AI 2026, Homework 4). The model writes a short plan and a Python program that stores the result in `answer`;
the program is executed and its value is the final answer.

## Training data
- Train split of the homework dataset (Kmit Math 5, CC BY 4.0) without the validation rows: {n_train} problems with verified solutions.
- Synthetic problems generated by our own Python templates with exactly computed answers: {n_syn} problems with verified solutions.
- Solutions were written by the teacher model `{teacher}` (non-thinking) with a few-shot tool-use prompt.
  Only solutions whose executed code returned the reference answer were kept (greedy pass, then up to 4 samples at T=0.8 for misses).

## Training setup
Unsloth, LoRA r={r}, alpha={alpha}, dropout 0, language attention and MLP modules, {epochs} epochs, lr 2e-4, cosine schedule,
batch {bs}x{ga}, AdamW 8-bit, float16 on a single NVIDIA T4. Loss only on the assistant response.

## Validation accuracy
Fixed validation split: 20% of train.csv stratified by skill, seed 42, {n_val} problems.

| Configuration | Accuracy |
|---|---|
{table}

## Usage
Prompt format and code execution are in the homework repository (`src/hw4lib.py`, `msgs_tool(row, demos=False)` and `answers_from_texts`).
'''
def push_to_hub():
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    repo_id = f"{api.whoami()['name']}/{HF_REPO_NAME}"
    api.create_repo(repo_id, exist_ok=True, private=False)
    api.upload_folder(folder_path=BEST, repo_id=repo_id, ignore_patterns=["ckpt/*", "README.md"])
    table = "\\n".join(f"| {r['config']} | {r['accuracy']:.4f} |" for r in results)
    card = CARD.format(base=H.MAMAY, repo=repo_id, n_train=sum(k in good for k in pool["id"]),
                       n_syn=sum(k in good for k in syn["id"]) if best_v == "train_synth" else 0,
                       teacher=H.TEACHER, r=16, alpha=32, epochs=EPOCHS, bs=TRAIN_BS, ga=TRAIN_GA, n_val=len(val), table=table)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id)
    print("https://huggingface.co/" + repo_id)


if PUSH_TO_HUB:
    try:
        push_to_hub()
    except Exception as e:
        print("PUSH FAILED:", type(e).__name__, str(e)[:300])
        print("Adapter is saved in", BEST, "- fix the HF token (Write) and run push_to_hub() again")
else:
    print("push skipped")
"""),
]


def main():
    os.makedirs(os.path.join(ROOT, "notebooks", "clean"), exist_ok=True)
    for name, cells in [("01_prompting.ipynb", NB1), ("02_distill_sft.ipynb", NB2)]:
        with open(os.path.join(ROOT, "notebooks", "clean", name), "w") as f:
            json.dump(notebook(cells), f, ensure_ascii=False, indent=1)
        print("wrote", name)


if __name__ == "__main__":
    main()
