# LoRA fine-tune of Qwen4-35B-A3B (official FP8 checkpoint as the frozen base) on the WeightSmith transcripts, one H100.
#   python train_qwen4.py               train; resumes from the newest checkpoint in OUT
#   python train_qwen4.py --check-data  CPU only: tokenize + mask every example, print stats, no model
import json, os, sys
import numpy as np

MODEL = os.path.expanduser("~/models/Qwen4-35B-A3B-FP8")   # == unsloth/Qwen4-35B-A3B-FP8, same files
E = os.environ.get  # TRAIN, VALID, OUT, EPOCHS, LR, INIT_ADAPTER can be overridden from the environment (later pipeline stages)
TRAIN = os.path.expanduser(E("TRAIN", "~/dataset_final/train.jsonl"))
VALID = os.path.expanduser(E("VALID", "~/dataset_final/validation.jsonl"))
OUT = os.path.expanduser(E("OUT", "~/train/out"))
INIT_ADAPTER = os.path.expanduser(E("INIT_ADAPTER", ""))  # start from this LoRA adapter folder instead of a fresh LoRA
MAX_LEN = int(os.environ.get("MAX_LEN", 16384))            # longest of the 902 examples is 14,589 tokens (p95 9.5k); longer rows are dropped, not cut
REASONING_EFFORT = "off"   # the transcripts have no thinking, so train the no-thinking format
LORA_R, LORA_ALPHA = 16, 16  # serve with vllm --enable-lora --max-lora-rank 16
# attention + Gated DeltaNet projections: all LoRA-able in vLLM's Qwen4 (qkv_proj, in_proj_qkvz, o_proj, out_proj).
# Routed experts are left frozen: vLLM can't load fused-expert LoRA for this model (no is_3d_moe_weight).
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
BATCH, GRAD_ACC = 1, 4     # 4 examples per optimizer step
EPOCHS, LR, WARMUP = int(E("EPOCHS", 2)), float(E("LR", 1e-4)), 10  # small set (853): 2 passes, pick the best checkpoint by val loss
SAVE_EVERY_EXAMPLES = 100
SAVE_STEPS = SAVE_EVERY_EXAMPLES // (BATCH * GRAD_ACC)
assert SAVE_STEPS * BATCH * GRAD_ACC == SAVE_EVERY_EXAMPLES, "SAVE_EVERY_EXAMPLES must be a multiple of BATCH*GRAD_ACC"

CHECK = "--check-data" in sys.argv
if not CHECK:
    import unsloth  # noqa: F401  (must be imported before transformers so it can patch it)
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
enc = sys.modules[type(tok).__module__].Qwen4ChatEncoder(tok)  # the model's own chat encoder (encoding_qwen4.py)
ROLE_TAG = {"system": "sys", "user": "user", "assistant": "asst", "tool": "tool"}  # encoder segment tags


def encode(row):
    """Render with the model's encoder (tools included); loss only on tokens of messages in train_on_message_indices."""
    segs = enc.encode(row["messages"], row["tools"], reasoning_effort=REASONING_EFFORT)
    is_start = lambda s: s.allow_special and s.tag.endswith("/role") and s.text.startswith("<|im_start|>")
    roles = [s.tag.split("/")[0] for s in segs if is_start(s)]
    extra = len(roles) - len(row["messages"])  # system turns the encoder adds in front (reasoning effort + tools)
    assert roles[extra:] == [ROLE_TAG[m["role"]] for m in row["messages"]], "message order changed"
    keep, ids, labels, msg = set(row["train_on_message_indices"]), [], [], -1
    for s in segs:
        msg += is_start(s)  # index of the message this segment belongs to
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        ids += t
        labels += t if s.trainable and msg - extra in keep else [-100] * len(t)
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def load(path):
    rows = [json.loads(line) for line in open(path)]
    pairs = [(r, encode(r)) for r in rows]
    kept = [(r, d) for r, d in pairs if len(d["input_ids"]) <= MAX_LEN]
    print(f"{path}: {len(rows)} examples, dropped {len(rows) - len(kept)} longer than {MAX_LEN} tokens")
    return [r for r, _ in kept], [d for _, d in kept]


(train_rows, train), (valid_rows, valid) = load(TRAIN), load(VALID)
STEPS_PER_EPOCH = -(-len(train) // (BATCH * GRAD_ACC))  # the last step of an epoch takes the remainder (853 = 213*4 + 1)


def seen(step):  # training examples consumed after `step` optimizer steps
    epoch, k = divmod(step, STEPS_PER_EPOCH)
    return epoch * len(train) + min(k * BATCH * GRAD_ACC, len(train))


if CHECK:
    for name, rows, data in [("train", train_rows, train), ("valid", valid_rows, valid)]:
        n = np.array([len(d["input_ids"]) for d in data])
        t = np.array([sum(x != -100 for x in d["labels"]) for d in data])
        print(f"{name}: tokens min {n.min()} median {int(np.median(n))} p95 {int(np.percentile(n, 95))} max {n.max()}"
              f" total {n.sum()}; trained tokens {t.sum()} ({100 * t.sum() / n.sum():.1f}%), min per example {t.min()}")
        for r, d in zip(rows, data):  # same ids as the tokenizer's own apply_chat_template, and only assistant turns trained
            assert d["input_ids"] == tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=True,
                                                             add_generation_prompt=False, reasoning_effort=REASONING_EFFORT)
            assert all(r["messages"][i]["role"] == "assistant" for i in r["train_on_message_indices"])
    saves = [seen(k) for k in range(SAVE_STEPS, STEPS_PER_EPOCH * EPOCHS, SAVE_STEPS)] + [seen(STEPS_PER_EPOCH * EPOCHS)]
    print(f"save every {SAVE_STEPS} steps x {BATCH * GRAD_ACC} = {SAVE_EVERY_EXAMPLES} examples; {STEPS_PER_EPOCH} steps/epoch,"
          f" {EPOCHS} epochs; adapters at examples {saves}")
    d, out, prev = train[0], [], None  # first example, trained spans in ⟦ ⟧
    for i, l in zip(d["input_ids"], d["labels"]):
        on = l != -100
        out += ["⟦" if on else "⟧"] if prev is not None and on != prev else []
        out, prev = out + [tok.decode([i])], on
    print("".join(out) + ("⟧" if prev else ""))
    sys.exit()

import re, time
import torch
re._MAXCACHE = 4096  # the FP8 config lists 809 modules_to_not_convert regexes: > re's 512-entry cache = ~1 h of recompiling at load
from unsloth import FastLanguageModel
from transformers import Trainer, TrainerCallback, TrainingArguments, DataCollatorForSeq2Seq
from transformers.trainer_utils import get_last_checkpoint

model, _ = FastLanguageModel.from_pretrained(  # as in Unsloth's Qwen4 FP8 notebook; "auto" only offloads what doesn't fit
    MODEL, max_seq_length=MAX_LEN, load_in_4bit=False, dtype=torch.bfloat16, offload_layers="auto", trust_remote_code=True)
model = FastLanguageModel.get_peft_model(
    model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none", target_modules=TARGETS,
    use_gradient_checkpointing="unsloth", random_state=0)  # "unsloth" checkpointing offloads activations: long rows fit
if INIT_ADAPTER:  # same targets/rank, but the LoRA weights come from a saved adapter (e.g. the best SFT checkpoint)
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    res = set_peft_model_state_dict(model, load_file(f"{INIT_ADAPTER}/adapter_model.safetensors"))
    assert not res.unexpected_keys and not [k for k in res.missing_keys if "lora_" in k], res
    print("initialized LoRA from", INIT_ADAPTER)
model.print_trainable_parameters()
CLASSES = sorted({r["metadata"]["fault_class"] for r in valid_rows})


class Checkpoint(TrainerCallback):
    """At every save (each 100 examples) and at step 0: val loss overall + per fault class, plain PEFT adapter."""
    def on_step_end(self, args, state, control, **kw):
        control.should_save |= state.global_step == state.max_steps  # also save the very last step

    def on_train_begin(self, args, state, control, **kw):
        if state.global_step == 0:
            self.on_save(args, state, control, baseline=True)

    def on_save(self, args, state, control, baseline=False, **kw):
        by_class = {c: trainer.evaluate([d for d, r in zip(valid, valid_rows) if r["metadata"]["fault_class"] == c],
                                        metric_key_prefix=f"eval_{c}")[f"eval_{c}_loss"] for c in CLASSES}
        n = {c: sum(r["metadata"]["fault_class"] == c for r in valid_rows) for c in CLASSES}
        last = max([h["step"] for h in state.log_history if "val_loss" in h] + [0])
        recent = [h["loss"] for h in state.log_history if "loss" in h and h["step"] > last]
        row = {"examples_seen": seen(state.global_step), "step": state.global_step,
               "train_loss": sum(recent) / len(recent) if recent else None,
               "val_loss": sum(by_class[c] * n[c] for c in CLASSES) / sum(n.values()),  # = mean over the 49 examples
               "val_loss_by_class": by_class, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        state.log_history.append({"step": state.global_step, "val_loss": row["val_loss"]})
        print(json.dumps(row), file=open(f"{OUT}/metrics.jsonl", "a"), flush=True)
        print("checkpoint:", json.dumps(row), flush=True)
        if not baseline:  # adapter_config.json + adapter_model.safetensors, for vLLM --enable-lora
            model.save_pretrained(f"{OUT}/adapters/ckpt-{row['examples_seen']:04d}")


os.makedirs(OUT, exist_ok=True)
args = TrainingArguments(
    OUT, per_device_train_batch_size=BATCH, per_device_eval_batch_size=1, gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS, learning_rate=LR, warmup_steps=WARMUP, lr_scheduler_type="cosine", optim="adamw_8bit",
    weight_decay=0.0, bf16=True, logging_steps=1, eval_strategy="no", save_strategy="steps", save_steps=SAVE_STEPS,
    prediction_loss_only=True, remove_unused_columns=False, report_to="none", seed=0)  # loss only: no 16k x 248k logits kept
trainer = Trainer(model=model, args=args, train_dataset=train, data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100),
                  callbacks=[Checkpoint()])
trainer.train(resume_from_checkpoint=get_last_checkpoint(OUT))
tok.save_pretrained(f"{OUT}/adapters")
