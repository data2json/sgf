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

import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from sgf.trl_grpo import (
    EnvStepResult,
    SGFGRPORolloutConfig,
    SGFGRPORolloutWrapper,
    make_env_reward_func,
)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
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


@dataclass
class TaskItem:
    prompt: str
    entity: str
    code: str
    needs_lookup: bool


def _build_tasks(seed: int, n_tasks: int) -> tuple[list[TaskItem], dict[str, TaskItem]]:
    rng = random.Random(seed)
    items: list[TaskItem] = []
    by_prompt: dict[str, TaskItem] = {}
    for i in range(n_tasks):
        st = f"{_STATIONS[i % len(_STATIONS)]}-{10 + i}"
        code = f"{rng.randint(10000, 99999)}"
        needs_lookup = (i % 2) == 0
        if needs_lookup:
            prompt = (
                f"Find the security code for station {st}. "
                "If you do not have it in the prompt, call <lookup>STATION</lookup> first. "
                "Once you know the code, reply with <answer>CODE</answer>."
            )
        else:
            prompt = (
                f"Station {st} has security code {code}. "
                f"What is the security code for station {st}? "
                "Only call <lookup>STATION</lookup> if the code is missing; "
                "otherwise answer directly with <answer>CODE</answer>."
            )
        item = TaskItem(prompt=prompt, entity=st, code=code, needs_lookup=needs_lookup)
        items.append(item)
        by_prompt[prompt] = item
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
            return EnvStepResult(observation="Incorrect code.", done=True, reward=0.0)

        if lk_m is not None:
            query = lk_m.group(1).strip()
            if not item.needs_lookup:
                looked_up[ep_key] = True
                return EnvStepResult(
                    observation=f"Record (already in prompt): {item.entity} code is {item.code}.",
                    done=False,
                    reward=-0.2,  # Penalize unnecessary lookup!
                )
            if item.entity.lower() in query.lower():
                first_time = not looked_up.get(ep_key, False)
                looked_up[ep_key] = True
                return EnvStepResult(
                    observation=(
                        f"DB Record: security code for station {item.entity} is {item.code}."
                    ),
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
        max_new_tokens_per_turn=40,
        temperature=0.0,
        max_concurrent_envs=8,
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

    metrics = {
        "mean_reward": sum(rewards) / len(rewards),
        "needs_lookup_reward": sum(need_lk_r) / len(need_lk_r),
        "direct_reward": sum(direct_r) / len(direct_r),
        "needs_lookup_turns": sum(need_lk_t) / len(need_lk_t),
        "direct_turns": sum(direct_t) / len(direct_t),
        "masked_token_frac": sum((len(m) - sum(m)) / max(1, len(m)) for m in out["env_mask"])
        / len(out["env_mask"]),
    }
    print(
        f"[{label:6s}] mean_reward={metrics['mean_reward']:.3f} | "
        f"needs_lookup: r={metrics['needs_lookup_reward']:.3f} "
        f"turns={metrics['needs_lookup_turns']:.2f} | "
        f"direct: r={metrics['direct_reward']:.3f} turns={metrics['direct_turns']:.2f} | "
        f"env_masked_frac={metrics['masked_token_frac']:.2%}"
    )
    return metrics


def main() -> None:
    train_items, train_map = _build_tasks(seed=42, n_tasks=40)
    eval_items, eval_map = _build_tasks(seed=999, n_tasks=16)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rollout_cfg = SGFGRPORolloutConfig(
        max_turns=3,
        max_new_tokens_per_turn=40,
        temperature=0.8,
        top_p=0.95,
        max_concurrent_envs=8,
        turn_format="chatml",
        disable_thinking=True,
    )
    rollout_wrapper = SGFGRPORolloutWrapper(env_step_fn=_make_env_fn(train_map), config=rollout_cfg)

    grpo_args = GRPOConfig(
        output_dir="/tmp/sgf_grpo_lookup_run",
        max_steps=20,
        per_device_train_batch_size=4,
        num_generations=4,
        gradient_accumulation_steps=1,
        learning_rate=5e-5,
        bf16=True,
        logging_steps=2,
        save_strategy="no",
        report_to=[],
        max_completion_length=256,
        beta=0.02,
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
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
    )

    print("=== Pre-training Eval (16 held-out tasks: 8 needs-lookup, 8 direct) ===")
    before = _eval_policy(trainer.model, tokenizer, eval_items, eval_map, "BEFORE")

    print("\n=== Running 20 GRPO Steps with SGFGRPORolloutWrapper + env_mask ===")
    trainer.train()

    print("\n=== Post-training Eval (16 held-out tasks: 8 needs-lookup, 8 direct) ===")
    after = _eval_policy(trainer.model, tokenizer, eval_items, eval_map, "AFTER")

    out_path = Path(__file__).resolve().parents[1] / "benchmarks" / "grpo_lookup_run.json"
    out_path.write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "steps": 20,
                "before": before,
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
