"""Fine-tune a 135M-parameter causal language model to select the next tool."""

import argparse
import json
import random
import tempfile
from pathlib import Path

from lab import FIXTURES, action_prompt, snapshots
from policy import ACTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", default=1, type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    try:
        import torch
        import torch.nn.functional as functional
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        parser.exit(1, "Install PyTorch, Transformers, Accelerate and PEFT as described in README.md.\n")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or use a CUDA-enabled PyTorch install.")

    torch.manual_seed(42)
    rng = random.Random(42)
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    eos = tokenizer.eos_token_id

    def prefix(view):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": action_prompt(view)}], tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(text, add_special_tokens=False)

    def action_losses(model, start, names):
        """Per-action mean token loss, with padding and prompt tokens masked out."""
        tails = [tokenizer.encode(name, add_special_tokens=False) + [eos] for name in names]
        width = len(start) + max(len(tail) for tail in tails)
        inputs, labels, mask = [], [], []
        for tail in tails:
            pad = width - len(start) - len(tail)
            inputs.append(start + tail + [eos] * pad)
            labels.append([-100] * len(start) + tail + [-100] * pad)
            mask.append([1] * (len(start) + len(tail)) + [0] * pad)
        tokens = torch.tensor(inputs, device=device)
        target = torch.tensor(labels, device=device)[:, 1:]
        output = model(input_ids=tokens, attention_mask=torch.tensor(mask, device=device), use_cache=False)
        logits = output.logits[:, :-1, :].transpose(1, 2)
        loss = functional.cross_entropy(logits, target, reduction="none", ignore_index=-100)
        return loss.sum(dim=1) / target.ne(-100).sum(dim=1)

    train = [(prefix(v), chosen) for v, chosen, _ in snapshots(FIXTURES["train"])]
    test = [(v["run_id"], prefix(v), chosen) for v, chosen, _ in snapshots(FIXTURES["test"])]

    def evaluate(model):
        model.eval()
        rows = []
        with torch.inference_mode():
            for case_id, start, gold in test:
                choice = ACTIONS[action_losses(model, start, ACTIONS).argmin().item()]
                rows.append({"incident_id": case_id, "expected": gold, "selected": choice})
        return rows

    before = evaluate(base)
    adapter = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"], bias="none"))
    adapter.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in adapter.parameters() if p.requires_grad), lr=3e-4)
    adapter.train()
    for epoch in range(args.epochs):
        rng.shuffle(train)
        total = 0.0
        for start, chosen in train:
            optimizer.zero_grad(set_to_none=True)
            loss = action_losses(adapter, start, [chosen]).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}: mean completion loss {total / len(train):.4f}")
    after = evaluate(adapter)
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="lora-", dir=args.out))
    adapter.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    result = {"model": model_id, "device": device, "epochs": args.epochs, "base": before, "adapter": after}
    (out / "decision_scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, rows in (("base", before), ("adapter", after)):
        correct = sum(row["selected"] == row["expected"] for row in rows)
        print(f"{name}: {correct}/{len(rows)} correct next tool names")
    print(f"Adapter and held-out decision scores: {out}")


if __name__ == "__main__":
    main()
