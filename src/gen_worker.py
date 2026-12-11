import os
import sys
import json
import time
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_seq", type=int, default=2048)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()

    import unsloth
    from unsloth import FastModel
    import torch

    model, tok = FastModel.from_pretrained(model_name=args.model, max_seq_length=args.max_seq,
                                           load_in_4bit=args.load_in_4bit, dtype=None, full_finetuning=False)
    FastModel.for_inference(model)
    tt = getattr(tok, "tokenizer", tok)
    tt.padding_side = "left"
    if tt.pad_token is None:
        tt.pad_token = tt.eos_token
    vocab = tt.get_vocab()
    eos = sorted({i for i in [tt.eos_token_id] + [vocab[t] for t in ("<end_of_turn>", "<|im_end|>", "<|endoftext|>") if t in vocab] if i is not None})
    print(f"model loaded, eos={eos}", flush=True)

    stop_ids = set(eos) | {tt.pad_token_id}
    special = sorted({t for t in getattr(tt, "all_special_tokens", []) if t}, key=len, reverse=True)

    def decode(ids):
        cut = []
        for i in ids:
            if i in stop_ids:
                break
            cut.append(i)
        text = tt.decode(cut, skip_special_tokens=False)
        for t in special:
            text = text.replace(t, "")
        return text

    def render(messages):
        try:
            return tt.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            mm = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
            return tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True)

    def gen_batch(prompts, n_new, temperature):
        try:
            enc = tt(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            kw = dict(max_new_tokens=n_new, eos_token_id=eos, pad_token_id=tt.pad_token_id, use_cache=True)
            if temperature > 0:
                kw.update(do_sample=True, temperature=temperature, top_p=0.95)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with torch.inference_mode():
                out = model.generate(**enc, **kw)
            return [decode(seq) for seq in out[:, enc["input_ids"].shape[1]:].tolist()]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(prompts) == 1:
                return [""]
            h = len(prompts) // 2
            return gen_batch(prompts[:h], n_new, temperature) + gen_batch(prompts[h:], n_new, temperature)

    def gen_safe(prompts, n_new, temperature):
        outs = gen_batch(prompts, n_new, temperature)
        bad = [i for i, o in enumerate(outs) if not o.strip()]
        if bad and len(prompts) > 1:
            torch.cuda.empty_cache()
            sub = [prompts[i] for i in bad]
            step = max(1, len(sub) // 2)
            redo = []
            for j in range(0, len(sub), step):
                redo += gen_safe(sub[j:j + step], n_new, temperature)
            for i, o in zip(bad, redo):
                outs[i] = o
        return outs

    for task in json.load(open(args.tasks)):
        rows = [json.loads(l) for l in open(task["inp"]) if l.strip()]
        texts = {r["key"]: render(r["messages"]) for r in rows}
        done = set()
        if os.path.exists(task["out"]):
            for l in open(task["out"]):
                if l.strip():
                    r = json.loads(l)
                    done.add((r["key"], r["sample"]))
        jobs = [(r["key"], s) for r in rows for s in range(task["n"]) if (r["key"], s) not in done]
        jobs.sort(key=lambda j: -len(texts[j[0]]))
        t0 = time.time()
        empty = 0
        with open(task["out"], "a") as f:
            for i in range(0, len(jobs), args.batch_size):
                batch = jobs[i:i + args.batch_size]
                outs = gen_safe([texts[k] for k, _ in batch], task["max_new_tokens"], task["temperature"])
                for (k, s), o in zip(batch, outs):
                    empty += int(not o.strip())
                    f.write(json.dumps({"key": k, "sample": s, "text": o.strip()}, ensure_ascii=False) + "\n")
                f.flush()
                done_n = min(i + args.batch_size, len(jobs))
                if i == 0:
                    print("SAMPLE OUTPUT:", repr(outs[0][:300]), flush=True)
                print(f"{os.path.basename(task['out'])}: {done_n}/{len(jobs)} {time.time() - t0:.0f}s empty={empty}", flush=True)
        if jobs and empty / len(jobs) > 0.5:
            os.remove(task["out"])
            print(f"ERROR: {empty}/{len(jobs)} empty outputs", flush=True)
            sys.exit(3)


if __name__ == "__main__":
    main()
