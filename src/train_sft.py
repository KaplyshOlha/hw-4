import os
import json
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--max_seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import unsloth
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig

    model, tok = FastModel.from_pretrained(model_name=args.model, max_seq_length=args.max_seq,
                                           load_in_4bit=False, dtype=None, full_finetuning=False)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     r=args.r, lora_alpha=2 * args.r, lora_dropout=0, bias="none",
                                     random_state=args.seed)
    tok = get_chat_template(tok, chat_template="gemma-3")

    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False).removeprefix("<bos>") for r in rows]
    ds = Dataset.from_dict({"text": texts})
    print(f"train examples: {len(ds)}", flush=True)
    print(texts[0], flush=True)

    cfg = SFTConfig(dataset_text_field="text", per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.ga,
                    warmup_ratio=0.05, num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
                    logging_steps=5, optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="cosine", seed=args.seed,
                    report_to="none", output_dir=os.path.join(args.out, "ckpt"), save_strategy="no", dataset_num_proc=1)
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, eval_dataset=None, args=cfg)
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n")
    stats = trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    json.dump({"log_history": trainer.state.log_history, "train_runtime": stats.metrics.get("train_runtime"),
               "n_examples": len(ds), "args": vars(args)}, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
