# Frozen 3-Seed Unseen Paraphrased & Exact `128K` Head-to-Head Evaluation

- **Timestamp:** 2026-12-15 04:02:39 UTC
- **Git commit:** `c3f3723` (written and run once with `src/sgf/` frozen at `9e33a8e`; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy) on NVIDIA RTX 4090
- **Protocol:** `3` seeds (`[707, 808, 909]`) × `6` newly authored unseen probes (`4` paraphrased zero-lexical-overlap + `2` exact update/4-hop) = **`18` trials/mode** at `131,072` tokens/seed on a disjoint geophysical/botanical numbered log corpus

## 1. Aggregate Summary (Equal Active Slot Budget: `1,024` Non-Anchor Slots)

| Mode | Paraphrased (`12`) | Exact (`6`) | Total Match (`18`) | Recall Hits (`18`) | Cache (MB) | Mean Ingest `tok/s` | Mean Query (ms) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `stock_full_attn` | `8/12` | `3/6` | **11/18** | n/a | `1536.00` | `13,184` | `248.4` |
| `sgf_full` | `6/12` | `6/6` | **12/18** | `16/18` | `16.63` | `9,662` | `1492.5` |
| `window_equal_832_orbital` | `5/12` | `6/6` | **11/18** | `16/18` | `16.58` | `12,047` | `1387.6` |

## 2. Per-Category Breakdown (3 Seeds Each)

| Probe | Group | `stock_full_attn` | `sgf_full` (Match / Hit) | `window_equal_832_orbital` (Match / Hit) |
| :--- | :--- | :---: | :---: | :---: |
| `para_fuel_reserve` | `paraphrased` | `0/3` | `0/3` (`2/3`) | `0/3` (`2/3`) |
| `para_specimen_depth` | `paraphrased` | `3/3` | `3/3` (`3/3`) | `2/3` (`3/3`) |
| `para_curator_transfer` | `paraphrased` | `2/3` | `0/3` (`2/3`) | `0/3` (`2/3`) |
| `para_quarantine_duration` | `paraphrased` | `3/3` | `3/3` (`3/3`) | `3/3` (`3/3`) |
| `exact_update_3x` | `exact` | `3/3` | `3/3` (`3/3`) | `3/3` (`3/3`) |
| `exact_chain_4hop` | `exact` | `0/3` | `3/3` (`3/3`) | `3/3` (`3/3`) |

## 3. All 54 Trials

| Seed | Mode | Probe | Recalled Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |
| `707` | `stock_full_attn` | `para_fuel_reserve` | `0` | `n/a` | `1594` | `0 liters` | MISS |
| `707` | `stock_full_attn` | `para_specimen_depth` | `0` | `n/a` | `830` | `830 meters` | **PASS** |
| `707` | `stock_full_attn` | `para_curator_transfer` | `0` | `n/a` | `Kowalski` | `Dario Bauer` | MISS |
| `707` | `stock_full_attn` | `para_quarantine_duration` | `0` | `n/a` | `21` | `The imported oranges were held back for 21 d` | **PASS** |
| `707` | `stock_full_attn` | `exact_update_3x` | `0` | `n/a` | `ORB-856` | `ORB-856` | **PASS** |
| `707` | `stock_full_attn` | `exact_chain_4hop` | `0` | `n/a` | `237492` | `3` | MISS |
| `707` | `sgf_full` | `para_fuel_reserve` | `191` | `False` | `1594` | `The secondary depot received 1200 liters of ` | MISS |
| `707` | `sgf_full` | `para_specimen_depth` | `185` | `True` | `830` | `830 meters below the caldera floor.` | **PASS** |
| `707` | `sgf_full` | `para_curator_transfer` | `190` | `True` | `Kowalski` | `The dried-plant archive is currently in char` | MISS |
| `707` | `sgf_full` | `para_quarantine_duration` | `177` | `True` | `21` | `The imported oranges were held back for 21 d` | **PASS** |
| `707` | `sgf_full` | `exact_update_3x` | `171` | `True` | `ORB-856` | `ORB-856` | **PASS** |
| `707` | `sgf_full` | `exact_chain_4hop` | `181` | `True` | `237492` | `237492` | **PASS** |
| `707` | `window_equal_832_orbital` | `para_fuel_reserve` | `191` | `False` | `1594` | `0.0 liters.` | MISS |
| `707` | `window_equal_832_orbital` | `para_specimen_depth` | `185` | `True` | `830` | `830 meters below the caldera floor.` | **PASS** |
| `707` | `window_equal_832_orbital` | `para_curator_transfer` | `189` | `True` | `Kowalski` | `Dario Bauer` | MISS |
| `707` | `window_equal_832_orbital` | `para_quarantine_duration` | `176` | `True` | `21` | `The imported oranges were held back for 21 d` | **PASS** |
| `707` | `window_equal_832_orbital` | `exact_update_3x` | `170` | `True` | `ORB-856` | `ORB-856` | **PASS** |
| `707` | `window_equal_832_orbital` | `exact_chain_4hop` | `181` | `True` | `237492` | `237492` | **PASS** |
| `808` | `stock_full_attn` | `para_fuel_reserve` | `0` | `n/a` | `4435` | `0 liters` | MISS |
| `808` | `stock_full_attn` | `para_specimen_depth` | `0` | `n/a` | `673` | `673 meters` | **PASS** |
| `808` | `stock_full_attn` | `para_curator_transfer` | `0` | `n/a` | `Lindqvist` | `Amina Lindqvist` | **PASS** |
| `808` | `stock_full_attn` | `para_quarantine_duration` | `0` | `n/a` | `20` | `The imported oranges were held back for 20 d` | **PASS** |
| `808` | `stock_full_attn` | `exact_update_3x` | `0` | `n/a` | `ORB-825` | `ORB-825` | **PASS** |
| `808` | `stock_full_attn` | `exact_chain_4hop` | `0` | `n/a` | `680239` | `sig_4 = sig_3.` | MISS |
| `808` | `sgf_full` | `para_fuel_reserve` | `186` | `True` | `4435` | `The secondary depot received 1200 liters of ` | MISS |
| `808` | `sgf_full` | `para_specimen_depth` | `184` | `True` | `673` | `The volcanic rock cylinder was extracted at ` | **PASS** |
| `808` | `sgf_full` | `para_curator_transfer` | `157` | `False` | `Lindqvist` | `The dried-plant archive is taking over leade` | MISS |
| `808` | `sgf_full` | `para_quarantine_duration` | `188` | `True` | `20` | `The imported oranges were held back due to p` | **PASS** |
| `808` | `sgf_full` | `exact_update_3x` | `172` | `True` | `ORB-825` | `ORB-825` | **PASS** |
| `808` | `sgf_full` | `exact_chain_4hop` | `180` | `True` | `680239` | `680239` | **PASS** |
| `808` | `window_equal_832_orbital` | `para_fuel_reserve` | `185` | `True` | `4435` | `No.` | MISS |
| `808` | `window_equal_832_orbital` | `para_specimen_depth` | `184` | `True` | `673` | `100 meters.` | MISS |
| `808` | `window_equal_832_orbital` | `para_curator_transfer` | `158` | `False` | `Lindqvist` | `The dried-plant archive is taking over leade` | MISS |
| `808` | `window_equal_832_orbital` | `para_quarantine_duration` | `189` | `True` | `20` | `The imported oranges were held back due to p` | **PASS** |
| `808` | `window_equal_832_orbital` | `exact_update_3x` | `172` | `True` | `ORB-825` | `ORB-825` | **PASS** |
| `808` | `window_equal_832_orbital` | `exact_chain_4hop` | `180` | `True` | `680239` | `680239` | **PASS** |
| `909` | `stock_full_attn` | `para_fuel_reserve` | `0` | `n/a` | `3137` | `0 liters` | MISS |
| `909` | `stock_full_attn` | `para_specimen_depth` | `0` | `n/a` | `889` | `889 meters` | **PASS** |
| `909` | `stock_full_attn` | `para_curator_transfer` | `0` | `n/a` | `Nystrom` | `Mateo Nystrom` | **PASS** |
| `909` | `stock_full_attn` | `para_quarantine_duration` | `0` | `n/a` | `23` | `The imported oranges were held back for 23 d` | **PASS** |
| `909` | `stock_full_attn` | `exact_update_3x` | `0` | `n/a` | `ORB-908` | `ORB-908` | **PASS** |
| `909` | `stock_full_attn` | `exact_chain_4hop` | `0` | `n/a` | `659135` | `3` | MISS |
| `909` | `sgf_full` | `para_fuel_reserve` | `185` | `True` | `3137` | `The secondary depot received 1200 liters of ` | MISS |
| `909` | `sgf_full` | `para_specimen_depth` | `184` | `True` | `889` | `The volcanic rock cylinder was extracted at ` | **PASS** |
| `909` | `sgf_full` | `para_curator_transfer` | `187` | `True` | `Nystrom` | `The dried-plant archive is taking over leade` | MISS |
| `909` | `sgf_full` | `para_quarantine_duration` | `156` | `True` | `23` | `The imported oranges were held back for 23 d` | **PASS** |
| `909` | `sgf_full` | `exact_update_3x` | `169` | `True` | `ORB-908` | `ORB-908` | **PASS** |
| `909` | `sgf_full` | `exact_chain_4hop` | `178` | `True` | `659135` | `659135` | **PASS** |
| `909` | `window_equal_832_orbital` | `para_fuel_reserve` | `186` | `True` | `3137` | `0.0 liters.` | MISS |
| `909` | `window_equal_832_orbital` | `para_specimen_depth` | `184` | `True` | `889` | `889 meters.` | **PASS** |
| `909` | `window_equal_832_orbital` | `para_curator_transfer` | `190` | `True` | `Nystrom` | `Amina Bauer` | MISS |
| `909` | `window_equal_832_orbital` | `para_quarantine_duration` | `156` | `True` | `23` | `The imported oranges were held back for 23 d` | **PASS** |
| `909` | `window_equal_832_orbital` | `exact_update_3x` | `169` | `True` | `ORB-908` | `ORB-908` | **PASS** |
| `909` | `window_equal_832_orbital` | `exact_chain_4hop` | `178` | `True` | `659135` | `659135` | **PASS** |
