# 128K Baselines, Gist Ablation, Paraphrased Queries & Real-Text Perplexity Log

- **Timestamp:** 2026-12-15 03:38:30 UTC
- **Git commit:** `9e33a8e` (development ablation log; `L=19` and novelty threshold were selected after probing this corpus)
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy) on NVIDIA RTX 4090

## 1. Suite A — `128K` Head-to-Head Baselines & Ablations (`L = 131,072` Tokens)

| Mode | Exact Probes | Paraphrased Probes | Total Exact Match | Recall Hit Rate | Cache Size (MB) | PyTorch Peak (MB) | Ingest `tok/s` | Mean Query (ms) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `stock_full_attn` | `3/5` | `3/5` | **6/10** | n/a | `1536.00` | `5,828.5` | `12,129` | `237.0` |
| `sgf_full` | `4/5` | `4/5` | **8/10** | `9/10` | `16.63` | `5,485.7` | `4,511` | `1360.7` |
| `sgf_orbital_off` | `0/5` | `0/5` | **0/10** | n/a | `16.63` | `5,485.7` | `4,511` | `738.5` |
| `window_plus_orbital` | `3/5` | `2/5` | **5/10** | `8/10` | `16.63` | `5,491.1` | `10,816` | `1448.0` |
| `plain_prompt_rag` | `2/5` | `3/5` | **5/10** | `8/10` | `16.63` | `5,491.1` | `10,816` | `879.1` |
| `window_only` | `0/5` | `0/5` | **0/10** | n/a | `16.63` | `5,491.1` | `10,816` | `656.0` |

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
| `exact_passkey_early` | `exact` | `sgf_full` | `167` | `True` | `914827` | `914827` | **PASS** |
| `exact_passkey_mid` | `exact` | `sgf_full` | `167` | `True` | `EX-4829` | `EX-4829` | **PASS** |
| `competing_update_3x` | `exact` | `sgf_full` | `158` | `True` | `GAMMA909` | `GAMMA909` | **PASS** |
| `vt_5hop_chain` | `exact` | `sgf_full` | `159` | `True` | `763195` | `763195` | **PASS** |
| `multikey_two_facts` | `exact` | `sgf_full` | `192` | `False` | `B14, B87` | `Berth B87 for Freighter Calla and B87 for Tugboa` | MISS |
| `para_storage_location` | `paraphrased` | `sgf_full` | `187` | `True` | `19` | `The maritime distress light was stored in the sh` | MISS |
| `para_departure_time` | `paraphrased` | `sgf_full` | `171` | `True` | `23:45` | `The late-night boat leaves for the Swedish islan` | **PASS** |
| `para_budget_limit` | `paraphrased` | `sgf_full` | `172` | `True` | `4.7` | `4.7 million euros.` | **PASS** |
| `para_allergy_note` | `paraphrased` | `sgf_full` | `189` | `True` | `hazelnut` | `Hazelnuts.` | **PASS** |
| `para_supervisor_name` | `paraphrased` | `sgf_full` | `182` | `True` | `Okafor` | `The foundry metals team is currently led by **Na` | **PASS** |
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
| `exact_passkey_early` | `exact` | `window_plus_orbital` | `167` | `True` | `914827` | `914827` | **PASS** |
| `exact_passkey_mid` | `exact` | `window_plus_orbital` | `168` | `True` | `EX-4829` | `EX-4829` | **PASS** |
| `competing_update_3x` | `exact` | `window_plus_orbital` | `159` | `False` | `GAMMA909` | `BETA222` | MISS |
| `vt_5hop_chain` | `exact` | `window_plus_orbital` | `189` | `True` | `763195` | `763195` | **PASS** |
| `multikey_two_facts` | `exact` | `window_plus_orbital` | `192` | `False` | `B14, B87` | `Berth codes: - Freighter Calla: B14 - Tugboat He` | MISS |
| `para_storage_location` | `paraphrased` | `window_plus_orbital` | `186` | `True` | `19` | `The maritime distress light was stored in the ha` | MISS |
| `para_departure_time` | `paraphrased` | `window_plus_orbital` | `192` | `True` | `23:45` | `The late-night boat leaves for the Swedish islan` | **PASS** |
| `para_budget_limit` | `paraphrased` | `window_plus_orbital` | `190` | `True` | `4.7` | `The maximum spending ceiling for the city water-` | **PASS** |
| `para_allergy_note` | `paraphrased` | `window_plus_orbital` | `186` | `True` | `hazelnut` | `Hazel` | MISS |
| `para_supervisor_name` | `paraphrased` | `window_plus_orbital` | `182` | `True` | `Okafor` | `The foundry metals team is currently under leade` | MISS |
| `exact_passkey_early` | `exact` | `plain_prompt_rag` | `168` | `True` | `914827` | `914827` | **PASS** |
| `exact_passkey_mid` | `exact` | `plain_prompt_rag` | `174` | `True` | `EX-4829` | `4829` | MISS |
| `competing_update_3x` | `exact` | `plain_prompt_rag` | `170` | `False` | `GAMMA909` | `BETA222` | MISS |
| `vt_5hop_chain` | `exact` | `plain_prompt_rag` | `185` | `True` | `763195` | `763195` | **PASS** |
| `multikey_two_facts` | `exact` | `plain_prompt_rag` | `167` | `False` | `B14, B87` | `The berth numbers for Freighter Calla and Tugboa` | MISS |
| `para_storage_location` | `paraphrased` | `plain_prompt_rag` | `176` | `True` | `19` | `The maritime distress light is stored in vault 1` | **PASS** |
| `para_departure_time` | `paraphrased` | `plain_prompt_rag` | `169` | `True` | `23:45` | `The late-night boat leaves for the Swedish islan` | **PASS** |
| `para_budget_limit` | `paraphrased` | `plain_prompt_rag` | `180` | `True` | `4.7` | `The maximum spending ceiling for the city water-` | **PASS** |
| `para_allergy_note` | `paraphrased` | `plain_prompt_rag` | `171` | `True` | `hazelnut` | `The diplomat's meal must be kept away from the n` | MISS |
| `para_supervisor_name` | `paraphrased` | `plain_prompt_rag` | `188` | `True` | `Okafor` | `The provided text is a repetitive list of entrie` | MISS |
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
| `real_python_code` | `32,768` | `stock_full_attn` | `2.271` | `0.7693` | **2.158** | `3.243` | `2.507` | `2.201` | `2.058` | `6,712.5` | `24,054` |
| `real_python_code` | `32,768` | `sgf_gist_on` | `3.196` | `1.1562` | **3.178** | `3.330` | `2.831` | `3.124` | `3.299` | `6,346.9` | `15,465` |
| `real_python_code` | `32,768` | `window_equal_832` | `3.043` | `1.0956` | **2.991** | `3.437` | `2.805` | `2.846` | `3.116` | `6,344.5` | `23,034` |
| `real_python_code` | `32,768` | `window_only` | `3.246` | `1.1658` | **3.209** | `3.521` | `2.934` | `3.046` | `3.367` | `6,346.9` | `22,848` |
| `real_tech_prose` | `22,528` | `stock_full_attn` | `8.745` | `2.1800` | **8.847** | `8.301` | `9.952` | `8.611` | `8.478` | `6,592.5` | `26,032` |
| `real_tech_prose` | `22,528` | `sgf_gist_on` | `11.725` | `2.5307` | **12.562** | `8.598` | `12.161` | `11.385` | `14.636` | `6,346.9` | `15,318` |
| `real_tech_prose` | `22,528` | `window_equal_832` | `11.420` | `2.4936` | **12.105** | `8.788` | `12.732` | `10.500` | `14.147` | `6,344.5` | `22,967` |
| `real_tech_prose` | `22,528` | `window_only` | `12.173` | `2.5673` | **13.031** | `8.958` | `13.198` | `11.351` | `15.531` | `6,346.9` | `22,661` |
