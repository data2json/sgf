"""Live multi-turn TRL GRPOTrainer run backed by SGFGRPORolloutWrapper with env_mask.

Trains `Qwen/Qwen3.5-0.8B` (LoRA) for 20 GRPO steps on a multi-turn "when to look up vs.
answer" archival task:
  - Half the questions require calling `<lookup>entity</lookup>` first (unknown code in DB).
  - Half the questions ALREADY include the code in the prompt (redundant lookup is penalized;
    model should answer directly with `<answer>CODE</answer>`).
  - Environment observations are masked out of the GRPO loss via `env_mask=0` so policy
    gradients update strictly on assistant tokens (`env_mask=1`).

Run with the TRL environment:
  PYTHONPATH=src /home/essobi/.trl/bin/python scripts/train_grpo_sgf_lookup.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback, TrainerControl, TrainerState
from trl import GRPOConfig, GRPOTrainer

from sgf.trl_grpo import (
    EnvStepResult,
    SGFGRPORolloutConfig,
    SGFGRPORolloutWrapper,
    make_env_reward_func,
)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
# Qwen3.5-0.8B (24 layers) safe RLVR band (L7..L20): freezes Surface Trunk (L0..L6),
# Readout Cliff (L21..L23), embed_tokens, lm_head, DeltaNet in_proj_a/b, visual, and mtp.
QWEN35_08B_SAFE_LORA_REGEX = (
    r"^(?:model\.language_model\.layers|model\.layers)\.(?:[7-9]|1[0-9]|20)\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj))$"
)
_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
_FORBIDDEN_LORA_TOKENS = (
    "embed_tokens",
    "lm_head",
    "in_proj_a",
    "in_proj_b",
    "visual",
    "mtp",
)
SYSTEM_PROMPT = (
    "You are an archival assistant. Follow these exact output tags:\n"
    "- If the security code is NOT in the prompt, output ONLY: <lookup>STATION</lookup>\n"
    "- Once you have the security code (either in the prompt or from DB Record), "
    "output ONLY: <answer>CODE</answer>\n"
    "Example 1 (missing): User asks for station Vega-1 -> <lookup>Vega-1</lookup>\n"
    "Example 2 (given): User states Vega-1 code is 12345 -> <answer>12345</answer>"
)
_LOOKUP_RE = re.compile(r"<lookup>\s*([^<]+?)\s*</lookup>", re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*([^<]+?)\s*</answer>", re.IGNORECASE)

_STATIONS = (
    "Aurora",
    "Borealis",
    "Cygnus",
    "Draco",
    "Eridanus",
    "Fornax",
    "Gemini",
    "Hydra",
    "Indus",
    "Juno",
    "Kepler",
    "Lyra",
    "Mizar",
    "Nereid",
    "Orion",
    "Perseus",
    "Quasar",
    "Rigel",
    "Sirius",
    "Taurus",
    "Ursa",
    "Vega",
    "Weyl",
    "Xenos",
)


_ATTRS = (
    "security code",
    "access pin",
    "vault key",
    "dispatch token",
    "beacon cipher",
    "telemetry passkey",
)
_MISSING_TEMPLATES = (
    "Find the {attr} for {ent}. If missing, call <lookup>NAME</lookup> then <answer>CODE</answer>.",
    "What is the {attr} of {ent}? Look it up if absent, then reply <answer>CODE</answer>.",
    "Get the {attr} for {ent}. Use <lookup>NAME</lookup> if unknown, else <answer>CODE</answer>.",
    "Report the current {attr} for {ent}. Call <lookup>NAME</lookup> first if unknown.",
)
_DIRECT_TEMPLATES = (
    "Record: {ent} has {attr} {code}. What is the {attr} for {ent}? Reply <answer>CODE</answer>.",
    "The {attr} of {ent} is {code}. Provide the {attr} for {ent} using <answer>CODE</answer>.",
    "Log entry: {ent} {attr} = {code}. Return the {attr} of {ent} with <answer>CODE</answer>.",
    "Confirmed {attr} for {ent}: {code}. Reply directly with <answer>CODE</answer>.",
)


@dataclass
class TaskItem:
    prompt: str
    entity: str
    attr: str
    code: str
    needs_lookup: bool


def _build_tasks(seed: int, n_tasks: int) -> tuple[list[TaskItem], dict[str, TaskItem]]:
    rng = random.Random(seed)
    items: list[TaskItem] = []
    by_prompt: dict[str, TaskItem] = {}
    while len(items) < n_tasks:
        i = len(items)
        st = f"{rng.choice(_STATIONS)}-{rng.randint(100, 999)}"
        attr = rng.choice(_ATTRS)
        if rng.random() < 0.5:
            code = f"{rng.randint(10000, 99999)}"
        else:
            letters = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
            code = f"{letters}-{rng.randint(1000, 9999)}"
        needs_lookup = (i % 2) == 0
        if needs_lookup:
            tmpl = rng.choice(_MISSING_TEMPLATES)
            prompt = tmpl.format(attr=attr, ent=st)
        else:
            tmpl = rng.choice(_DIRECT_TEMPLATES)
            prompt = tmpl.format(attr=attr, ent=st, code=code)
        if prompt in by_prompt:
            continue
        item = TaskItem(prompt=prompt, entity=st, attr=attr, code=code, needs_lookup=needs_lookup)
        items.append(item)
        by_prompt[prompt] = item
    rng.shuffle(items)
    return items, by_prompt


def _make_env_fn(task_map: dict[str, TaskItem]) -> Any:
    looked_up: dict[tuple[int, str], bool] = {}

    async def env_step(
        episode_idx: int, turn_idx: int, assistant_text: str, prompt: Any
    ) -> EnvStepResult:
        await asyncio.sleep(0.001)  # Exercise async concurrency path
        p_str = str(prompt)
        item = task_map[p_str]
        ep_key = (episode_idx, p_str)
        if turn_idx == 0:
            looked_up[ep_key] = False

        ans_m = _ANSWER_RE.search(assistant_text)
        lk_m = _LOOKUP_RE.search(assistant_text)

        if ans_m is not None:
            pred = ans_m.group(1).strip()
            if pred == item.code:
                # Bonus for answering directly when lookup wasn't needed
                bonus = (
                    0.25 if (not item.needs_lookup and not looked_up.get(ep_key, False)) else 0.0
                )
                return EnvStepResult(observation="Correct.", done=True, reward=1.0 + bonus)
            # Penalize hallucinated/wrong guesses so Turn-0 guessing never beats looking up
            return EnvStepResult(observation="Incorrect code.", done=True, reward=-0.5)

        if lk_m is not None:
            query = lk_m.group(1).strip()
            if not item.needs_lookup:
                looked_up[ep_key] = True
                return EnvStepResult(
                    observation=(
                        f"Record (already in prompt): {item.entity} {item.attr} is {item.code}."
                    ),
                    done=False,
                    reward=-0.2,  # Penalize unnecessary lookup!
                )
            if item.entity.lower() in query.lower():
                first_time = not looked_up.get(ep_key, False)
                looked_up[ep_key] = True
                return EnvStepResult(
                    observation=f"DB Record: {item.attr} for {item.entity} is {item.code}.",
                    done=False,
                    reward=0.25 if first_time else -0.15,
                )
            return EnvStepResult(
                observation=f"No record found for '{query}'. Try the exact station name.",
                done=False,
                reward=-0.1,
            )

        return EnvStepResult(
            observation="Use <lookup>STATION</lookup> or <answer>CODE</answer>.",
            done=False,
            reward=-0.1,
        )

    return env_step


def _eval_policy(
    model: Any,
    tokenizer: Any,
    eval_items: list[TaskItem],
    eval_map: dict[str, TaskItem],
    label: str,
) -> dict[str, float]:
    cfg = SGFGRPORolloutConfig(
        max_turns=3,
        max_new_tokens_per_turn=32,
        temperature=0.0,
        max_concurrent_envs=8,
        system_prompt=SYSTEM_PROMPT,
        turn_format="chatml",
        disable_thinking=True,
    )
    wrapper = SGFGRPORolloutWrapper(env_step_fn=_make_env_fn(eval_map), config=cfg)
    out = wrapper.run_rollouts([it.prompt for it in eval_items], model=model, tokenizer=tokenizer)
    rewards = out["env_rewards"]
    turns = out["num_turns"]
    need_lk_r = [r for r, it in zip(rewards, eval_items, strict=True) if it.needs_lookup]
    direct_r = [r for r, it in zip(rewards, eval_items, strict=True) if not it.needs_lookup]
    need_lk_t = [t for t, it in zip(turns, eval_items, strict=True) if it.needs_lookup]
    direct_t = [t for t, it in zip(turns, eval_items, strict=True) if not it.needs_lookup]

    need_lk_acc = sum(1 for r in need_lk_r if r >= 0.9) / max(1, len(need_lk_r))
    direct_acc = sum(1 for r in direct_r if r >= 0.9) / max(1, len(direct_r))
    direct_no_lookup = sum(1 for r in direct_r if r >= 1.2) / max(1, len(direct_r))

    metrics = {
        "mean_reward": sum(rewards) / len(rewards),
        "needs_lookup_reward": sum(need_lk_r) / len(need_lk_r),
        "needs_lookup_acc": need_lk_acc,
        "direct_reward": sum(direct_r) / len(direct_r),
        "direct_acc": direct_acc,
        "direct_no_lookup_rate": direct_no_lookup,
        "needs_lookup_turns": sum(need_lk_t) / len(need_lk_t),
        "direct_turns": sum(direct_t) / len(direct_t),
        "masked_token_frac": sum((len(m) - sum(m)) / max(1, len(m)) for m in out["env_mask"])
        / len(out["env_mask"]),
    }
    print(
        f"[{label:6s}] reward={metrics['mean_reward']:.3f} | "
        f"needs_lk: acc={need_lk_acc:.1%} r={metrics['needs_lookup_reward']:.3f} "
        f"turns={metrics['needs_lookup_turns']:.2f} | "
        f"direct: acc={direct_acc:.1%} no_lk={direct_no_lookup:.1%} "
        f"r={metrics['direct_reward']:.3f} turns={metrics['direct_turns']:.2f} | "
        f"masked={metrics['masked_token_frac']:.1%}"
    )
    return metrics


def _audit_lora_modules(model: Any, min_layer: int = 7, max_layer: int = 20) -> None:
    """Pre-flight audit: verify LoRA targets stay strictly in [min_layer, max_layer]."""
    lora_names = [n for n, _ in model.named_modules() if n.endswith(".lora_A")]
    if not lora_names:
        raise RuntimeError("Pre-flight audit failed: no lora_A modules attached!")
    layers: set[int] = set()
    for name in lora_names:
        for bad in _FORBIDDEN_LORA_TOKENS:
            if bad in name:
                raise RuntimeError(f"Pre-flight audit failed: forbidden LoRA module {name!r}")
        m = _LAYER_IDX_RE.search(name)
        if m is None:
            raise RuntimeError(f"Pre-flight audit failed: unexpected LoRA path {name!r}")
        layers.add(int(m.group(1)))
    lo, hi = min(layers), max(layers)
    if lo != min_layer or hi != max_layer:
        raise RuntimeError(
            f"Pre-flight audit failed: expected layers [{min_layer}..{max_layer}], got [{lo}..{hi}]"
        )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[PRE-FLIGHT OK] {len(lora_names)} LoRA modules across layers {lo}..{hi} "
        f"({trainable:,} trainable params; L0..{min_layer - 1}, L{max_layer + 1}..23, "
        "in_proj_a/b, embed/lm_head frozen)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--num-generations", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="/tmp/sgf_grpo_lookup_l7_20")
    parser.add_argument("--out", type=str, default="grpo_lookup_l7_20_g16.json")
    args = parser.parse_args()

    n_train = max(160, args.steps * args.grad_accum)
    train_items, train_map = _build_tasks(seed=42, n_tasks=n_train)
    eval_items, eval_map = _build_tasks(seed=999, n_tasks=24)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rollout_cfg = SGFGRPORolloutConfig(
        max_turns=3,
        max_new_tokens_per_turn=32,
        temperature=args.temperature,
        top_p=0.95,
        top_k=args.top_k,
        max_concurrent_envs=args.num_generations,
        system_prompt=SYSTEM_PROMPT,
        turn_format="chatml",
        disable_thinking=True,
    )
    rollout_wrapper = SGFGRPORolloutWrapper(env_step_fn=_make_env_fn(train_map), config=rollout_cfg)

    output_dir = Path(args.output_dir)
    out_path = Path(__file__).resolve().parents[1] / "benchmarks" / args.out
    grpo_args = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=args.steps,
        per_device_train_batch_size=args.num_generations,
        num_generations=args.num_generations,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=max(2, min(10, args.steps // 10 or 2)),
        save_strategy="no",
        report_to=[],
        max_completion_length=256,
        beta=args.beta,
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=QWEN35_08B_SAFE_LORA_REGEX,
        task_type="CAUSAL_LM",
    )

    eval_history: list[dict[str, Any]] = []
    before_holder: dict[str, Any] = {}
    cli_eval_every = args.eval_every
    cli_steps = args.steps
    cli_num_gen = args.num_generations
    cli_grad_accum = args.grad_accum
    cli_lr = args.lr
    cli_beta = args.beta

    class _PeriodicEvalCallback(TrainerCallback):
        def __init__(self) -> None:
            self.best_reward = float("-inf")

        def on_step_end(
            self,
            args: Any,
            state: TrainerState,
            control: TrainerControl,
            **kwargs: Any,
        ) -> None:
            del args, control
            step = int(state.global_step)
            if (
                cli_eval_every <= 0
                or step <= 0
                or step >= cli_steps
                or step % cli_eval_every != 0
            ):
                return
            model = kwargs.get("model")
            if model is None:
                return
            metrics = _eval_policy(model, tokenizer, eval_items, eval_map, f"S{step:04d}")
            eval_history.append({"step": step, **metrics})
            if metrics["mean_reward"] > self.best_reward:
                self.best_reward = metrics["mean_reward"]
                best_dir = output_dir / "best_lora"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
            out_path.write_text(
                json.dumps(
                    {
                        "model": MODEL_ID,
                        "steps": cli_steps,
                        "completed_steps": step,
                        "num_generations": cli_num_gen,
                        "grad_accum": cli_grad_accum,
                        "lr": cli_lr,
                        "beta": cli_beta,
                        "before": before_holder.get("before"),
                        "eval_history": eval_history,
                        "log_history": state.log_history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    train_ds = Dataset.from_dict({"prompt": [it.prompt for it in train_items]})
    trainer = GRPOTrainer(
        model=MODEL_ID,
        processing_class=tokenizer,
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=lora_cfg,
        rollout_func=rollout_wrapper,
        reward_funcs=[make_env_reward_func()],
        callbacks=[_PeriodicEvalCallback()],
    )
    _audit_lora_modules(trainer.model, min_layer=7, max_layer=20)

    print(
        f"=== Pre-training Eval ({len(eval_items)} held-out tasks: "
        "50% needs-lookup, 50% direct) ==="
    )
    before = _eval_policy(trainer.model, tokenizer, eval_items, eval_map, "BEFORE")
    before_holder["before"] = before

    print(f"\n=== Running {args.steps} GRPO Steps with SGFGRPORolloutWrapper + env_mask ===")
    trainer.train()

    print(
        f"\n=== Post-training Eval ({len(eval_items)} held-out tasks: "
        "50% needs-lookup, 50% direct) ==="
    )
    after = _eval_policy(trainer.model, tokenizer, eval_items, eval_map, "AFTER")

    final_dir = output_dir / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_dir))

    out_path.write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "steps": args.steps,
                "completed_steps": args.steps,
                "num_generations": args.num_generations,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "beta": args.beta,
                "before": before,
                "eval_history": eval_history,
                "after": after,
                "log_history": trainer.state.log_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
