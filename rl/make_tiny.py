"""Writes ~/rl/tiny_qwen4: a random 4-layer Qwen4-MoE (3 Gated DeltaNet + 1 attention layer, 4 experts) with the real 248k vocab,
so the --tiny training test runs the real chat encoding and the same LoRA target modules on CPU in seconds."""
import json, os, torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q, configuration_qwen4_moe as QC
c = json.load(open(os.path.expanduser("~/models/Qwen4-35B-A3B-FP8/config.json")))["text_config"]
c.update(num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
         head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, num_experts=4,
         num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32, ngram_vocab_size_base=4096,
         make_ngram_vocab_size_divisible_by=128, split_ngram_parts=4, ple_embed_dim=64, hc_lowrank=16, indexer_head_dim=16, indexer_n_heads=2,
         indexer_budget=64, mtp_num_hidden_layers=0, mtp=None)
torch.manual_seed(0)
m = Q.Qwen4MoeForCausalLM(QC.Qwen4MoeTextConfig(**{k: v for k, v in c.items() if k != "model_type"}))
m.save_pretrained(os.path.expanduser("~/rl/tiny_qwen4"))
print(sum(p.numel() for p in m.parameters()) / 1e6, "M parameters")
