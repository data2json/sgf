"""True Active Orbital Memory Lookup GRPO on Qwen/Qwen3.5-0.8B (zero text injection).

Trains Qwen3.5-0.8B (L7..L20 safe-band LoRA, r=8, beta=0.0) to actively decide when
a queried fact has scrolled out of SGF's live KV window and emit `<recall>QUERY</recall>`
to trigger pre-RoPE KV rehydration from OrbitalStore into `[recalled pool]`:

  - 50% `evicted` tasks: target fact sits near the start of a ~700-token log, completely
    evicted past SGF's `window_size=192 + bridge_size=32` live buffer into OrbitalStore.
    Calling `<recall>QUERY</recall>` triggers `SGFBatchRunner.recall_batch()` -> pre-RoPE
    KV rehydration with ZERO fact text pasted into the prompt.
  - 50% `in_window` tasks: target fact sits at the end of the ~700-token log, still inside
    the live 192-token window. The model should answer directly with `<answer>CODE</answer>`
    in 1 turn (unnecessary `<recall>` is penalized).

Run with the TRL environment:
  PYTHONPATH=src /home/essobi/.trl/bin/python -u scripts/train_grpo_sgf_orbital_recall.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback, TrainerControl, TrainerState
from trl import GRPOConfig, GRPOTrainer

from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.trl_grpo import (
    EnvStepResult,
    SGFGRPORolloutConfig,
    SGFGRPORolloutWrapper,
    make_env_reward_func,
)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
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
    "You are an archival assistant with an active orbital KV memory.\n"
    "Older log entries may have scrolled out of your live attention window.\n"
    "Rules:\n"
    "- If you can read the requested code in your live context, "
    "output ONLY: <answer>CODE</answer>\n"
    "- If the entry has scrolled out of your live window, output ONLY: "
    "<recall>ENTITY ATTRIBUTE</recall> using the actual entity name from the question.\n"
    "- After orbital memory is loaded into your KV cache, output ONLY: <answer>CODE</answer>\n"
    "Example 1 (scrolled out): User asks for Vega-1 security code -> "
    "<recall>Vega-1 security code</recall>\n"
    "Example 2 (visible): Vega-1 security code is 12345 -> <answer>12345</answer>"
)

_RECALL_RE = re.compile(r"<recall>\s*([^<]+?)\s*</recall>", re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*([^<]+?)\s*</answer>", re.IGNORECASE)
_PLACEHOLDER_WORDS = {"entity", "name", "station", "query", "entity attribute", "code"}

_ID_STATIONS = (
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
_ID_ATTRS = (
    "security code",
    "access pin",
    "vault key",
    "dispatch token",
    "beacon cipher",
    "telemetry passkey",
)
_ID_QUESTIONS = (
    "Question: What is the {attr} for {ent}?",
    "Question: Report the {attr} of {ent}.",
    "Question: Which {attr} belongs to {ent}?",
    "Question: Provide the current {attr} assigned to {ent}.",
    "Question: What {attr} was logged for {ent}?",
    "Question: Give me the {attr} for {ent}.",
)

_OOD_STATIONS = (
    "Zenith",
    "Helios",
    "Calypso",
    "Valkyrie",
    "Nomad",
    "Solstice",
    "Aether",
    "Cobalt",
)
_OOD_ATTRS = ("override pin", "cipher key", "clearance code", "docking passkey")
_OOD_QUESTIONS = (
    "Query: Can you tell me {ent}'s {attr}?",
    "Query: I need the {attr} recorded under {ent}.",
)

_FILLER_LINES = (
    "Routine weather telemetry across sector grid remained nominal with zero packet drops.",
    "Scheduled coolant pressure inspection completed within standard operating margins.",
    "Shift handoff note: all backup generators passed automatic load-transfer diagnostics.",
    "Orbital relay antenna alignment verified at standard azimuth and elevation tolerances.",
    "Maintenance crew replaced two auxiliary thermal sensors along the northern corridor.",
    "Acoustic vibration monitors reported steady baseline readings throughout the cycle.",
    "Automated inventory reconciliation finished with no discrepancies in supply bay four.",
    "Solar array output stayed consistent during the afternoon orbital pass window.",
    "Environmental scrubber filters were cycled on schedule without pressure warnings.",
    "Communications bus latency remained below threshold across all redundant channels.",
)


@dataclass
class OrbitalTaskItem:
    prompt: str
    entity: str
    attr: str
    code: str
    evicted: bool


def _make_code(rng: random.Random, ood: bool = False) -> str:
    if ood:
        if rng.random() < 0.5:
            return f"{rng.randint(100000, 999999)}"
        return f"K{rng.randint(10, 99)}-{rng.randint(100, 999)}"
    if rng.random() < 0.5:
        return f"{rng.randint(10000, 99999)}"
    letters = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
    return f"{letters}-{rng.randint(1000, 9999)}"


def _build_orbital_tasks(
    seed: int, n_tasks: int, ood: bool = False
) -> tuple[list[OrbitalTaskItem], dict[str, OrbitalTaskItem]]:
    rng = random.Random(seed)
    stations = _OOD_STATIONS if ood else _ID_STATIONS
    attrs = _OOD_ATTRS if ood else _ID_ATTRS
    questions = _OOD_QUESTIONS if ood else _ID_QUESTIONS

    items: list[OrbitalTaskItem] = []
    by_prompt: dict[str, OrbitalTaskItem] = {}
    while len(items) < n_tasks:
        idx = len(items)
        evicted = (idx % 2) == 0

        # Pick target entity + 5 distractor entities (all unique)
        used_ents: set[str] = set()
        ents: list[str] = []
        while len(ents) < 6:
            num = rng.randint(10, 99) if ood else rng.randint(100, 999)
            cand = f"{rng.choice(stations)}-{num}"
            if cand not in used_ents:
                used_ents.add(cand)
                ents.append(cand)

        target_ent = ents[0]
        target_attr = rng.choice(attrs)
        target_code = _make_code(rng, ood=ood)
        target_line = f"Archive record: {target_ent} {target_attr} is {target_code}."

        distractors = [
            f"Archive record: {e} {rng.choice(attrs)} is {_make_code(rng, ood=ood)}."
            for e in ents[1:]
        ]

        # ~32 filler sentences (~480-520 tokens) guarantee early records are 100% evicted
        # past window_size=192 + bridge_size=32 = 224 tokens into OrbitalStore.
        filler_block = [rng.choice(_FILLER_LINES) for _ in range(32)]

        if evicted:
            early_lines = [distractors[0], target_line, distractors[1]]
            rng.shuffle(early_lines)
            late_lines = distractors[2:]
        else:
            early_lines = distractors[:3]
            late_lines = [distractors[3], target_line, distractors[4]]
            rng.shuffle(late_lines)

        q_line = rng.choice(questions).format(attr=target_attr, ent=target_ent)
        prompt = "\n".join(early_lines + filler_block + late_lines + ["", q_line])
        if prompt in by_prompt:
            continue
        item = OrbitalTaskItem(
            prompt=prompt,
            entity=target_ent,
            attr=target_attr,
            code=target_code,
            evicted=evicted,
        )
        items.append(item)
        by_prompt[prompt] = item

    rng.shuffle(items)
    return items, by_prompt


def _make_orbital_env_fn(task_map: dict[str, OrbitalTaskItem]) -> Any:
    recalled_flag: dict[tuple[int, str], bool] = {}

    async def env_step(
        episode_idx: int, turn_idx: int, assistant_text: str, prompt: Any
    ) -> EnvStepResult:
        prompt_str = str(prompt)
        item = task_map[prompt_str]
        key = (episode_idx, prompt_str)
        if turn_idx == 0:
            recalled_flag.pop(key, None)

        ans_m = _ANSWER_RE.search(assistant_text)
        if ans_m is not None:
            guess = ans_m.group(1).strip()
            did_recall = recalled_flag.get(key, False)
            if guess.upper() == item.code.upper():
                bonus = 0.25 if (not item.evicted and not did_recall) else 0.0
                return EnvStepResult(observation="Correct.", done=True, reward=1.0 + bonus)
            return EnvStepResult(observation="Incorrect code.", done=True, reward=-0.5)

        rec_m = _RECALL_RE.search(assistant_text)
        if rec_m is not None:
            query = rec_m.group(1).strip()
            if query.lower() in _PLACEHOLDER_WORDS or len(query) < 3:
                return EnvStepResult(
                    observation=(
                        "Invalid recall query. Use the actual entity name from the question."
                    ),
                    done=False,
                    reward=-0.3,
                )
            already = recalled_flag.get(key, False)
            if already:
                # Terminate duplicate <recall> spam so it can never beat attempting <answer>
                return EnvStepResult(
                    observation="Already recalled. Episode ended.",
                    done=True,
                    reward=-0.75,
                )
            recalled_flag[key] = True
            step_r = 0.25 if item.evicted else -0.25
            # ZERO fact text injected — SGFBatchRunner.recall_batch() loads pre-RoPE KV!
            return EnvStepResult(
                observation=(
                    "Orbital memory loaded into KV cache. Now output <answer>CODE</answer>."
                ),
                done=False,
                reward=step_r,
                recall_query=query,
            )

        return EnvStepResult(
            observation="Output ONLY <recall>ENTITY ATTRIBUTE</recall> or <answer>CODE</answer>.",
            done=(turn_idx >= 2),
            reward=-0.5 if turn_idx >= 2 else -0.2,
        )

    return env_step


def _orbital_sgf_config() -> SGFConfig:
    return SGFConfig(
        n_wells=1,
        recalled_max=48,
        bridge_size=32,
        window_size=192,
        enable_gist=False,
        enable_orbital=True,
        heuristics=SGFHeuristicsConfig(
            enable_dense_retrieval=True,
            dense_layer_fraction=0.75,
            dense_novelty_cos_threshold=0.52,
        ),
    )


def _system_anchor_len(tokenizer: Any) -> int:
    header = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    return len(tokenizer.encode(header, add_special_tokens=False))


def _eval_orbital_policy(
    model: Any,
    tokenizer: Any,
    eval_items: list[OrbitalTaskItem],
    eval_map: dict[str, OrbitalTaskItem],
    label: str,
    batch_size: int = 16,
) -> dict[str, float]:
    cfg = SGFGRPORolloutConfig(
        sgf_config=_orbital_sgf_config(),
        max_turns=3,
        max_new_tokens_per_turn=32,
        temperature=0.0,
        max_concurrent_envs=batch_size,
        system_prompt=SYSTEM_PROMPT,
        turn_format="chatml",
        disable_thinking=True,
        recall_on_every_turn=False,
        anchor_target=_system_anchor_len(tokenizer),
    )
    wrapper = SGFGRPORolloutWrapper(env_step_fn=_make_orbital_env_fn(eval_map), config=cfg)
    rewards: list[float] = []
    turns: list[int] = []
    recalled_counts: list[int] = []
    for s in range(0, len(eval_items), batch_size):
        chunk = eval_items[s : s + batch_size]
        out = wrapper.run_rollouts(
            [it.prompt for it in chunk], model=model, tokenizer=tokenizer
        )
        rewards.extend(out["env_rewards"])
        turns.extend(out["num_turns"])
        recalled_counts.extend(out["recalled_records_count"])

    ev_r = [r for r, it in zip(rewards, eval_items, strict=True) if it.evicted]
    iw_r = [r for r, it in zip(rewards, eval_items, strict=True) if not it.evicted]
    ev_t = [t for t, it in zip(turns, eval_items, strict=True) if it.evicted]
    iw_t = [t for t, it in zip(turns, eval_items, strict=True) if not it.evicted]
    ev_rec = [c for c, it in zip(recalled_counts, eval_items, strict=True) if it.evicted]

    ev_acc = sum(1 for r in ev_r if r >= 0.9) / max(1, len(ev_r))
    iw_acc = sum(1 for r in iw_r if r >= 0.9) / max(1, len(iw_r))
    iw_direct = sum(1 for r in iw_r if r >= 1.2) / max(1, len(iw_r))
    ev_rec_rate = sum(1 for c in ev_rec if c > 0) / max(1, len(ev_rec))

    metrics = {
        "mean_reward": sum(rewards) / len(rewards),
        "combined_acc": sum(1 for r in rewards if r >= 0.9) / len(rewards),
        "evicted_acc": ev_acc,
        "evicted_reward": sum(ev_r) / len(ev_r),
        "evicted_turns": sum(ev_t) / len(ev_t),
        "evicted_kv_recall_rate": ev_rec_rate,
        "in_window_acc": iw_acc,
        "in_window_direct_rate": iw_direct,
        "in_window_reward": sum(iw_r) / len(iw_r),
        "in_window_turns": sum(iw_t) / len(iw_t),
    }
    print(
        f"[{label:8s}] acc={metrics['combined_acc']:.1%} r={metrics['mean_reward']:.3f} | "
        f"evicted: acc={ev_acc:.1%} kv_rec={ev_rec_rate:.1%} r={metrics['evicted_reward']:.3f} "
        f"t={metrics['evicted_turns']:.2f} | "
        f"in_win: acc={iw_acc:.1%} direct={iw_direct:.1%} r={metrics['in_window_reward']:.3f} "
        f"t={metrics['in_window_turns']:.2f}"
    )
    return metrics


def _audit_lora_modules(model: Any, min_layer: int = 7, max_layer: int = 20) -> None:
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


def _run_cold_start_sft_warmup(
    model: Any,
    tokenizer: Any,
    n_steps: int = 16,
    lr: float = 5e-5,
) -> None:
    """Brief assistant-only SFT warmup covering both 1-turn direct and 2-turn recall->answer."""
    if n_steps <= 0:
        return
    rng = random.Random(123)
    # Each example is a list of (text_span, is_assistant) segments
    examples: list[list[tuple[str, bool]]] = []
    for i in range(n_steps * 2):
        ent = f"{rng.choice(_ID_STATIONS)}-{rng.randint(100, 999)}"
        attr = rng.choice(_ID_ATTRS)
        code = _make_code(rng, ood=False)
        q_line = rng.choice(_ID_QUESTIONS).format(attr=attr, ent=ent)
        if i % 2 == 0:
            # 2-turn recall -> loaded -> answer protocol (assistant-only loss on both turns)
            d_ent = f"{rng.choice(_ID_STATIONS)}-{rng.randint(100, 999)}"
            user_text = (
                f"Archive record: {ent} {attr} is {code}.\n"
                f"{rng.choice(_FILLER_LINES)}\n"
                f"{rng.choice(_FILLER_LINES)}\n"
                f"Archive record: {d_ent} {rng.choice(_ID_ATTRS)} is {_make_code(rng)}.\n\n"
                f"{q_line}"
            )
            p1 = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            a1 = f"<recall>{ent} {attr}</recall><|im_end|>"
            env1 = (
                "\n<|im_start|>user\n"
                "Orbital memory loaded into KV cache. Now output <answer>CODE</answer>."
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            a2 = f"<answer>{code}</answer><|im_end|>"
            examples.append([(p1, False), (a1, True), (env1, False), (a2, True)])
        else:
            # 1-turn direct answer
            user_text = (
                f"Archive record: {ent} {attr} is {code}.\n"
                f"{rng.choice(_FILLER_LINES)}\n\n{q_line}"
            )
            p1 = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            a1 = f"<answer>{code}</answer><|im_end|>"
            examples.append([(p1, False), (a1, True)])

    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    losses: list[float] = []
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for j in range(2):
            full_ids: list[int] = []
            full_labels: list[int] = []
            for span, is_asst in examples[step * 2 + j]:
                ids = tokenizer.encode(span, add_special_tokens=False)
                full_ids.extend(ids)
                full_labels.extend(ids if is_asst else [-100] * len(ids))
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            labels = torch.tensor([full_labels], dtype=torch.long, device=device)
            out = model(input_ids=inp, labels=labels)
            loss = out.loss / 2.0
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()
        losses.append(step_loss)
    model.eval()
    print(
        f"[SFT WARMUP OK] {n_steps} steps ({n_steps * 2} examples, 1-turn + 2-turn): "
        f"loss {losses[0]:.3f} -> {losses[-1]:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--sft-steps", type=int, default=16)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--output-dir", type=str, default="/tmp/sgf_grpo_active_orbital")
    parser.add_argument("--out", type=str, default="grpo_active_orbital_150steps.json")
    args = parser.parse_args()

    n_train = max(160, args.steps * args.grad_accum)
    train_items, train_map = _build_orbital_tasks(seed=42, n_tasks=n_train, ood=False)
    eval_id_items, eval_id_map = _build_orbital_tasks(seed=999, n_tasks=24, ood=False)
    eval_ood_items, eval_ood_map = _build_orbital_tasks(seed=7777, n_tasks=16, ood=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rollout_cfg = SGFGRPORolloutConfig(
        sgf_config=_orbital_sgf_config(),
        max_turns=3,
        max_new_tokens_per_turn=32,
        temperature=args.temperature,
        top_p=0.95,
        top_k=args.top_k,
        max_concurrent_envs=args.num_generations,
        system_prompt=SYSTEM_PROMPT,
        turn_format="chatml",
        disable_thinking=True,
        recall_on_every_turn=False,
        anchor_target=_system_anchor_len(tokenizer),
    )
    rollout_wrapper = SGFGRPORolloutWrapper(
        env_step_fn=_make_orbital_env_fn(train_map), config=rollout_cfg
    )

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
        gradient_checkpointing=True,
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
            m_id = _eval_orbital_policy(
                model, tokenizer, eval_id_items, eval_id_map, f"ID-S{step:03d}"
            )
            m_ood = _eval_orbital_policy(
                model, tokenizer, eval_ood_items, eval_ood_map, f"OOD-S{step:03d}"
            )
            eval_history.append({"step": step, "id": m_id, "ood": m_ood})
            if m_id["mean_reward"] > self.best_reward:
                self.best_reward = m_id["mean_reward"]
                best_dir = output_dir / "best_lora"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
            out_path.write_text(
                json.dumps(
                    {
                        "model": MODEL_ID,
                        "steps": cli_steps,
                        "completed_steps": step,
                        "before": before_holder,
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
    _run_cold_start_sft_warmup(trainer.model, tokenizer, n_steps=args.sft_steps, lr=5e-5)

    print("=== Pre-training Active Orbital Eval (24 ID + 16 OOD; zero text injection) ===")
    before_id = _eval_orbital_policy(
        trainer.model, tokenizer, eval_id_items, eval_id_map, "ID-PRE"
    )
    before_ood = _eval_orbital_policy(
        trainer.model, tokenizer, eval_ood_items, eval_ood_map, "OOD-PRE"
    )
    before_holder["id"] = before_id
    before_holder["ood"] = before_ood

    print(f"\n=== Running {args.steps} Active Orbital GRPO Steps ===")
    trainer.train()

    print("\n=== Post-training Active Orbital Eval (24 ID + 16 OOD; zero text injection) ===")
    after_id = _eval_orbital_policy(
        trainer.model, tokenizer, eval_id_items, eval_id_map, "ID-POST"
    )
    after_ood = _eval_orbital_policy(
        trainer.model, tokenizer, eval_ood_items, eval_ood_map, "OOD-POST"
    )

    final_dir = output_dir / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_dir))

    out_path.write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "steps": args.steps,
                "completed_steps": args.steps,
                "before": before_holder,
                "eval_history": eval_history,
                "after": {"id": after_id, "ood": after_ood},
                "log_history": trainer.state.log_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
