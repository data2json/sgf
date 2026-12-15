# 128K Baselines, Gist Ablation, Paraphrased Queries & Real-Text Perplexity Log

- **Timestamp:** 2026-12-15 03:27:40 UTC
- **Git commit:** `e54c569` (zero post-hoc tuning; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy) on NVIDIA RTX 4090

## 1. Suite A — `128K` Head-to-Head Baselines & Ablations (`L = 131,072` Tokens)

| Mode | Exact Probes | Paraphrased Probes | Total Exact Match | Recall Hit Rate | Cache Size (MB) | PyTorch Peak (MB) | Ingest `tok/s` | Mean Query (ms) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `stock_full_attn` | `3/5` | `3/5` | **6/10** | n/a | `1536.00` | `5,828.5` | `12,120` | `242.9` |
| `sgf_full` | `1/5` | `0/5` | **1/10** | `1/10` | `16.63` | `5,477.7` | `15,111` | `1066.5` |
| `sgf_orbital_off` | `0/5` | `0/5` | **0/10** | n/a | `16.63` | `5,477.7` | `15,111` | `763.5` |
| `window_plus_orbital` | `1/5` | `0/5` | **1/10** | `1/10` | `16.63` | `5,482.9` | `22,225` | `1013.7` |
| `plain_prompt_rag` | `0/5` | `0/5` | **0/10** | `1/10` | `16.63` | `5,482.9` | `22,225` | `843.6` |
| `window_only` | `0/5` | `0/5` | **0/10** | n/a | `16.63` | `5,482.9` | `22,225` | `672.8` |

### Suite A — Per-Probe Breakdown

| Probe | Group | Mode | Recalled Tok | Recall Hit | Expected | Model Output | Result |
| :--- | :--- | :--- | ---: | :---: | :--- | :--- | :---: |
| `exact_passkey_early` | `exact` | `stock_full_attn` | `0` | `n/a` | `914827` | `914827` | **PASS** |
| `exact_passkey_mid` | `exact` | `stock_full_attn` | `0` | `n/a` | `EX-4829` | `EX-4829` | **PASS** |
| `competing_update_3x` | `exact` | `stock_full_attn` | `0` | `n/a` | `GAMMA909` | `BETA222` | MISS |
| `vt_5hop_chain` | `exact` | `stock_full_attn` | `0` | `n/a` | `763195` | `4` | MISS |
| `multikey_two_facts` | `exact` | `stock_full_attn` | `0` | `n/a` | `B14, B87` | `B14, B87` | **PASS** |
| `para_storage_location` | `paraphrased` | `stock_full_attn` | `0` | `n/a` | `19` | `Vault 19` | **PASS** |
| `para_departure_time` | `paraphrased` | `stock_full_attn` | `0` | `n/a` | `23:45` | `19:45` | MISS |
| `para_budget_limit` | `paraphrased` | `stock_full_attn` | `0` | `n/a` | `4.7` | `4.7 million euros` | **PASS** |
| `para_allergy_note` | `paraphrased` | `stock_full_attn` | `0` | `n/a` | `hazelnut` | `Hazelnuts.` | **PASS** |
| `para_supervisor_name` | `paraphrased` | `stock_full_attn` | `0` | `n/a` | `Okafor` | `Henrik Holm` | MISS |
| `exact_passkey_early` | `exact` | `sgf_full` | `153` | `False` | `914827` | `H` | MISS |
| `exact_passkey_mid` | `exact` | `sgf_full` | `51` | `True` | `EX-4829` | `EX-4829` | **PASS** |
| `competing_update_3x` | `exact` | `sgf_full` | `47` | `False` | `GAMMA909` | `ALPHA111` | MISS |
| `vt_5hop_chain` | `exact` | `sgf_full` | `80` | `False` | `763195` | `K4` | MISS |
| `multikey_two_facts` | `exact` | `sgf_full` | `0` | `False` | `B14, B87` | `The berth numbers for Freighter Calla and Tugboa` | MISS |
| `para_storage_location` | `paraphrased` | `sgf_full` | `20` | `False` | `19` | `The maritime distress light stored in the Northe` | MISS |
| `para_departure_time` | `paraphrased` | `sgf_full` | `0` | `False` | `23:45` | `The late-night boat leaves for the Swedish islan` | MISS |
| `para_budget_limit` | `paraphrased` | `sgf_full` | `0` | `False` | `4.7` | `The maximum spending ceiling for the city water-` | MISS |
| `para_allergy_note` | `paraphrased` | `sgf_full` | `0` | `False` | `hazelnut` | `The diplomat's meal is kept away from the diplom` | MISS |
| `para_supervisor_name` | `paraphrased` | `sgf_full` | `170` | `False` | `Okafor` | `The foundry metals team is led by the foundry me` | MISS |
| `exact_passkey_early` | `exact` | `sgf_orbital_off` | `0` | `n/a` | `914827` | `The observatory cipher for Hyperion is 4997.` | MISS |
| `exact_passkey_mid` | `exact` | `sgf_orbital_off` | `0` | `n/a` | `EX-4829` | `The vault serial for Enceladus is 1982.` | MISS |
| `competing_update_3x` | `exact` | `sgf_orbital_off` | `0` | `n/a` | `GAMMA909` | `The latest code is 5118.` | MISS |
| `vt_5hop_chain` | `exact` | `sgf_orbital_off` | `0` | `n/a` | `763195` | `5` | MISS |
| `multikey_two_facts` | `exact` | `sgf_orbital_off` | `0` | `n/a` | `B14, B87` | `The berth numbers for Freighter Calla and Tugboa` | MISS |
| `para_storage_location` | `paraphrased` | `sgf_orbital_off` | `0` | `n/a` | `19` | `The maritime distress light stored is the mariti` | MISS |
| `para_departure_time` | `paraphrased` | `sgf_orbital_off` | `0` | `n/a` | `23:45` | `The late-night boat leaves for the Swedish islan` | MISS |
| `para_budget_limit` | `paraphrased` | `sgf_orbital_off` | `0` | `n/a` | `4.7` | `The maximum spending ceiling for the city water-` | MISS |
| `para_allergy_note` | `paraphrased` | `sgf_orbital_off` | `0` | `n/a` | `hazelnut` | `The diplomat's meal is kept away from the diplom` | MISS |
| `para_supervisor_name` | `paraphrased` | `sgf_orbital_off` | `0` | `n/a` | `Okafor` | `The foundry metals team is now leading the found` | MISS |
| `exact_passkey_early` | `exact` | `window_plus_orbital` | `192` | `False` | `914827` | `H  What is the observatory cipher for Hyperion? ` | MISS |
| `exact_passkey_mid` | `exact` | `window_plus_orbital` | `51` | `True` | `EX-4829` | `EX-4829` | **PASS** |
| `competing_update_3x` | `exact` | `window_plus_orbital` | `47` | `False` | `GAMMA909` | `ALPHA111` | MISS |
| `vt_5hop_chain` | `exact` | `window_plus_orbital` | `80` | `False` | `763195` | `K4` | MISS |
| `multikey_two_facts` | `exact` | `window_plus_orbital` | `0` | `False` | `B14, B87` | `The berth numbers for Freighter Calla and Tugboa` | MISS |
| `para_storage_location` | `paraphrased` | `window_plus_orbital` | `20` | `False` | `19` | `The maritime distress light was stored in the No` | MISS |
| `para_departure_time` | `paraphrased` | `window_plus_orbital` | `0` | `False` | `23:45` | `The late-night boat leaves for the Swedish islan` | MISS |
| `para_budget_limit` | `paraphrased` | `window_plus_orbital` | `0` | `False` | `4.7` | `The maximum spending ceiling for the city water-` | MISS |
| `para_allergy_note` | `paraphrased` | `window_plus_orbital` | `0` | `False` | `hazelnut` | `The user has asked for a response to a request t` | MISS |
| `para_supervisor_name` | `paraphrased` | `window_plus_orbital` | `171` | `False` | `Okafor` | `Who is now leading the foundry metals team?  The` | MISS |
| `exact_passkey_early` | `exact` | `plain_prompt_rag` | `175` | `False` | `914827` | `Hyperion: 4644` | MISS |
| `exact_passkey_mid` | `exact` | `plain_prompt_rag` | `33` | `True` | `EX-4829` | `4829` | MISS |
| `competing_update_3x` | `exact` | `plain_prompt_rag` | `29` | `False` | `GAMMA909` | `ALPHA111` | MISS |
| `vt_5hop_chain` | `exact` | `plain_prompt_rag` | `39` | `False` | `763195` | `4` | MISS |
| `multikey_two_facts` | `exact` | `plain_prompt_rag` | `0` | `False` | `B14, B87` | `Based on the provided text, the following berth ` | MISS |
| `para_storage_location` | `paraphrased` | `plain_prompt_rag` | `12` | `False` | `19` | `The maritime distress light stored is not mentio` | MISS |
| `para_departure_time` | `paraphrased` | `plain_prompt_rag` | `0` | `False` | `23:45` | `The late-night boat leaves for the Swedish islan` | MISS |
| `para_budget_limit` | `paraphrased` | `plain_prompt_rag` | `0` | `False` | `4.7` | `The maximum spending ceiling for the city water-` | MISS |
| `para_allergy_note` | `paraphrased` | `plain_prompt_rag` | `0` | `False` | `hazelnut` | `The diplomat's meal is kept away from the diplom` | MISS |
| `para_supervisor_name` | `paraphrased` | `plain_prompt_rag` | `190` | `False` | `Okafor` | `The provided text is a repetitive list of entrie` | MISS |
| `exact_passkey_early` | `exact` | `window_only` | `0` | `n/a` | `914827` | `The observatory cipher for Hyperion is Hyperion.` | MISS |
| `exact_passkey_mid` | `exact` | `window_only` | `0` | `n/a` | `EX-4829` | `The vault serial for Enceladus is 1.` | MISS |
| `competing_update_3x` | `exact` | `window_only` | `0` | `n/a` | `GAMMA909` | `The latest code is 12.` | MISS |
| `vt_5hop_chain` | `exact` | `window_only` | `0` | `n/a` | `763195` | `1` | MISS |
| `multikey_two_facts` | `exact` | `window_only` | `0` | `n/a` | `B14, B87` | `The berth numbers for Freighter Calla and Tugboa` | MISS |
| `para_storage_location` | `paraphrased` | `window_only` | `0` | `n/a` | `19` | `The maritime distress light is stored.` | MISS |
| `para_departure_time` | `paraphrased` | `window_only` | `0` | `n/a` | `23:45` | `The late-night boat leaves for the Swedish islan` | MISS |
| `para_budget_limit` | `paraphrased` | `window_only` | `0` | `n/a` | `4.7` | `The maximum spending ceiling for the city water-` | MISS |
| `para_allergy_note` | `paraphrased` | `window_only` | `0` | `n/a` | `hazelnut` | `The user has asked for a response to a request t` | MISS |
| `para_supervisor_name` | `paraphrased` | `window_only` | `0` | `n/a` | `Okafor` | `<think>  </think>  The user has requested a new ` | MISS |

## 2. Suite B — Real Long-Context Language Modeling Perplexity (Orbital OFF)

Evaluates causal next-token NLL and perplexity on real non-repeating text from this repository. `Post-4K` covers tokens `>= 4,096`, where `stock_full_attn`, `sgf_gist_on`, and `window_only` diverge.

| Corpus | Tokens | Mode | Overall PPL | Post-4K NLL | Post-4K PPL | 0-4K PPL | 4K-8K PPL | 8K-16K PPL | 16K-32K PPL | Peak VRAM (MB) | `tok/s` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_python_code` | `32,768` | `stock_full_attn` | `2.269` | `0.7672` | **2.154** | `3.263` | `2.426` | `2.186` | `2.075` | `6,712.5` | `23,914` |
| `real_python_code` | `32,768` | `sgf_gist_on` | `3.196` | `1.1552` | **3.175** | `3.344` | `2.829` | `2.968` | `3.380` | `6,346.9` | `15,160` |
| `real_python_code` | `32,768` | `window_equal_832` | `3.039` | `1.0936` | **2.985** | `3.446` | `2.745` | `2.803` | `3.146` | `6,344.5` | `13,778` |
| `real_python_code` | `32,768` | `window_only` | `3.283` | `1.1784` | **3.249** | `3.532` | `2.886` | `3.050` | `3.454` | `6,346.9` | `22,580` |
| `real_tech_prose` | `22,528` | `stock_full_attn` | `8.650` | `2.1667` | **8.729** | `8.301` | `9.952` | `8.611` | `8.145` | `6,592.5` | `25,810` |
| `real_tech_prose` | `22,528` | `sgf_gist_on` | `11.722` | `2.5303` | **12.557** | `8.598` | `12.161` | `11.385` | `14.619` | `6,346.9` | `14,898` |
| `real_tech_prose` | `22,528` | `window_equal_832` | `11.396` | `2.4910` | **12.073** | `8.788` | `12.732` | `10.500` | `14.036` | `6,344.5` | `22,402` |
| `real_tech_prose` | `22,528` | `window_only` | `12.163` | `2.5663` | **13.018** | `8.958` | `13.198` | `11.351` | `15.486` | `6,346.9` | `22,250` |
