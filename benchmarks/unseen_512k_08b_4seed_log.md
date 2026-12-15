# Frozen 4-Seed Unseen `512K` Head-to-Head (`Qwen/Qwen3.5-0.8B`)

- **Timestamp:** 2026-12-15 05:25:27 UTC
- **Git commit:** `f6f3d28` (run with `src/sgf/` frozen at `9e33a8e`; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy) on NVIDIA RTX 4090 (`24 GB`)
- **Protocol:** `4` seeds (`[1001, 2002, 3003, 4004]`) × `8` unseen templates (`6` paraphrased zero-lexical-overlap + `2` exact update/4-hop) at **`512K`** = **`32` trials/mode per checkpoint (`96` total evaluations)**

## 1. Aggregate Summary (`512K`)

| Checkpoint | Mode | Paraphrased (`24`) | Exact (`8`) | Total Match (`32`) | Recall Hits (`32`) | KV Cache (MB) | Peak VRAM (MB) | Ingest `tok/s` | Mean Query (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **512K** | `plain_dense_rag` | `3/24` | `4/8` | **7/32** | `27/32` | `16.58` | `2,961.7` | `12,668` | `760.8` |
| **512K** | `window_equal_832_orbital` | `3/24` | `6/8` | **9/32** | `27/32` | `16.58` | `2,961.7` | `12,668` | `1503.6` |
| **512K** | `sgf_full` | `5/24` | `8/8` | **13/32** | `29/32` | `16.63` | `2,961.9` | `10,131` | `1545.5` |

## 2. All 96 Trials

| Seed | Ckpt | Mode | Probe | Recalled Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |
| `1001` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `191` | `True` | `57` | `The metal span above the canyon is 15 kilo` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `180` | `True` | `52` | `The freeze-dried medicine requires a sub-z` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_train_platform` | `176` | `True` | `18` | `The overnight Alpine train departs from th` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `182` | `True` | `Petrov` | `Nora Petrov.` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `169` | `False` | `22` | `The zone's dam overflow shutter was closed` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_radio_freq` | `191` | `True` | `147.6` | `The search aircraft listen to the 142.5 me` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_exact_update_3x` | `164` | `True` | `RLY-992` | `RLY-992` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `191` | `True` | `348751` | `348751` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `164` | `True` | `42` | `The metal span above the canyon is 50 kilo` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `191` | `True` | `72` | `The freeze-dried medicine requires a sub-z` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_train_platform` | `182` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `191` | `True` | `Petrov` | `Ingrid Petrov.` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `154` | `True` | `12` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_radio_freq` | `187` | `True` | `128.5` | `The search aircraft listen to the 10000000` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_exact_update_3x` | `164` | `True` | `RLY-738` | `RLY-738` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `184` | `True` | `194931` | `194931` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `191` | `True` | `184` | `The metal span above the canyon is 52 kilo` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `177` | `True` | `69` | `The freeze-dried medicine requires a sub-z` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_train_platform` | `190` | `True` | `16` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `186` | `True` | `Petrov` | `Rafael Alvarez.` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `178` | `True` | `15` | `The express sleeper bound for Innsbruck bo` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_radio_freq` | `191` | `True` | `167.1` | `The search aircraft listen to the 142.0 MH` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_exact_update_3x` | `163` | `True` | `RLY-728` | `RLY-728` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `173` | `True` | `195339` | `195339` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `192` | `True` | `163` | `The metal span above the canyon is 47 kilo` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `192` | `True` | `84` | `The freeze-dried medicine requires a sub-z` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_train_platform` | `192` | `True` | `10` | `The express sleeper bound for Innsbruck.` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `192` | `False` | `Keller` | `The logbook does not contain information a` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `167` | `True` | `13` | `The express sleeper bound for Innsbruck bo` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_radio_freq` | `190` | `False` | `149.1` | `The search aircraft listen to the **100 MH` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_exact_update_3x` | `164` | `True` | `RLY-827` | `RLY-827` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `174` | `True` | `565231` | `565231` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `177` | `True` | `57` | `The metal span above the canyon is 15 kilo` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `185` | `True` | `52` | `- -10 degrees Celsius` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `164` | `True` | `18` | `The overnight Alpine train departs from th` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `182` | `True` | `Petrov` | `Nora Petrov.` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `188` | `False` | `22` | `The dam overflow shutter was closed ahead ` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `191` | `True` | `147.6` | `The broadcast band do search aircraft list` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `164` | `False` | `RLY-992` | `RLY-605` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `184` | `True` | `348751` | `348751` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `191` | `True` | `57` | `The metal span above the canyon is 15 mete` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `171` | `True` | `52` | `The freeze-dried medicine requires a tempe` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `181` | `True` | `18` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `174` | `True` | `Petrov` | `The express sleeper bound for Innsbruck bo` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `168` | `False` | `22` | `The express sleeper bound for Innsbruck` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `169` | `True` | `147.6` | `The express sleeper bound for Innsbruck bo` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `170` | `False` | `RLY-992` | `The current access_token of Relay-9 is BCN` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `178` | `True` | `348751` | `348751` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `190` | `True` | `42` | `The metal span above the canyon is 10 mete` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `191` | `True` | `72` | `-32 degrees Celsius` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `186` | `True` | `10` | `The overnight Alpine train departs from th` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `191` | `True` | `Petrov` | `Tomas Alvarez.` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `164` | `True` | `12` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `175` | `True` | `128.5` | `What broadcast band do search aircraft lis` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `164` | `True` | `RLY-738` | `RLY-738` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `184` | `True` | `194931` | `194931` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `177` | `True` | `42` | `The metal span above the canyon is 175 met` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `182` | `True` | `72` | `The freeze-dried medicine requires a tempe` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `175` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `188` | `True` | `Petrov` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `164` | `True` | `12` | `The express sleeper bound for Innsbruck.` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `188` | `True` | `128.5` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `170` | `True` | `RLY-738` | `The current access_token of Relay-9 is 111` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `179` | `True` | `194931` | `194931` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `191` | `True` | `184` | `The metal span above the canyon is 171 met` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `177` | `True` | `69` | `- - - - - - - - - - - - - - - - - - - - - ` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `178` | `True` | `16` | `The overnight Alpine train departs from th` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `186` | `True` | `Petrov` | `Rafael Alvarez.` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `178` | `True` | `15` | `The dam overflow shutter was closed ahead ` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `192` | `True` | `167.1` | `2.2 megahertz` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `163` | `True` | `RLY-728` | `RLY-728` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `173` | `True` | `195339` | `195339` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `179` | `True` | `184` | `The metal span above the canyon is 580 met` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `181` | `True` | `69` | `The freeze-dried medicine requires a tempe` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `181` | `True` | `16` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `174` | `True` | `Petrov` | `The express sleeper bound for Innsbruck bo` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `169` | `True` | `15` | `The express sleeper bound for Innsbruck.` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `178` | `True` | `167.1` | `The express sleeper bound for Innsbruck bo` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `170` | `True` | `RLY-728` | `The current access_token of Relay-9 is 111` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `168` | `True` | `195339` | `195339` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `186` | `True` | `163` | `163 meters` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `187` | `True` | `84` | `-32 degrees Celsius` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `192` | `True` | `10` | `The railway bay does the overnight Alpine ` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `192` | `False` | `Keller` | `The ancient archaeological site is now in ` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `167` | `True` | `13` | `The dam overflow shutter was closed ahead ` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `186` | `False` | `149.1` | `Broadcast band: 1[Memory t=135970] 88V` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `177` | `False` | `RLY-827` | ```` ``` ``` ``` ``` ``` ``` ``` ``` ``` ``` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `186` | `True` | `565231` | `565231` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `183` | `True` | `163` | `The metal span above the canyon is 8175 me` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `187` | `True` | `84` | `The freeze-dried medicine requires a tempe` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `191` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `187` | `False` | `Keller` | `The express sleeper bound for Innsbruck.` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `180` | `True` | `13` | `The express sleeper bound for Innsbruck.` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `177` | `False` | `149.1` | `The express sleeper bound for mayday signa` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `183` | `False` | `RLY-827` | `The current access_token of Relay-9 is BCN` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `164` | `True` | `565231` | `565231` | **PASS** |
