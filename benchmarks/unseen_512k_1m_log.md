# Frozen 2-Seed Unseen `512K` → `1M` Four-Mode Head-to-Head Evaluation

- **Timestamp:** 2026-12-15 04:42:15 UTC
- **Git commit:** `9e013af` (written and run once with `src/sgf/` frozen at `9e33a8e`; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy) on NVIDIA RTX 4090 (`24 GB`)
- **Protocol:** `2` seeds (`[1001, 2002]`) × `8` newly authored unseen templates (`6` paraphrased zero-lexical-overlap + `2` exact update/4-hop) at BOTH **`512K`** (`524,288` tok, `2.0×` native) and **`1M`** (`1,048,576` tok, `4.0×` native) = **`16` trials/mode per checkpoint (`128` total evaluations)** on a disjoint infrastructure/science numbered log corpus

## 1. Aggregate Summary (`512K` & `1M`)

| Checkpoint | Mode | Paraphrased (`12`) | Exact (`4`) | Total Match (`16`) | Recall Hits (`16`) | KV Cache (MB) | Peak VRAM (MB) | Ingest `tok/s` | Mean Query (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **512K** | `stock_yarn_rope` | `2/12` | `1/4` | **3/16** | n/a | `6,144.00` | `15,788.5` | `4,329` | `509.1` |
| **512K** | `plain_dense_rag` | `1/12` | `2/4` | **3/16** | `14/16` | `16.58` | `2,937.7` | `12,573` | `804.2` |
| **512K** | `window_equal_832_orbital` | `2/12` | `3/4` | **5/16** | `14/16` | `16.58` | `2,937.7` | `12,573` | `1466.4` |
| **512K** | `sgf_full` | `4/12` | `4/4` | **8/16** | `15/16` | `16.63` | `2,937.9` | `10,065` | `1587.7` |
| **1M** | `stock_yarn_rope` | `0/12` | `0/4` | **0/16** | n/a | `0.00` | `0.0` | `0` | `0.0` |
| **1M** | `plain_dense_rag` | `4/12` | `1/4` | **5/16** | `14/16` | `16.58` | `2,937.7` | `12,468` | `582.3` |
| **1M** | `window_equal_832_orbital` | `4/12` | `3/4` | **7/16** | `14/16` | `16.58` | `2,937.7` | `12,468` | `1484.4` |
| **1M** | `sgf_full` | `4/12` | `3/4` | **7/16** | `12/16` | `16.63` | `2,937.9` | `10,034` | `1388.8` |

## 2. All 128 Trials

| Seed | Ckpt | Mode | Probe | Recalled Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |
| `1001` | `512K` | `stock_yarn_rope` | `p512_para_bridge_clearance` | `0` | `n/a` | `57` | `The metal span is 57 meters.` | **PASS** |
| `1001` | `512K` | `stock_yarn_rope` | `p512_para_vaccine_temp` | `0` | `n/a` | `52` | `-156°F` | MISS |
| `1001` | `512K` | `stock_yarn_rope` | `p512_para_train_platform` | `0` | `n/a` | `18` | `Silesia` | MISS |
| `1001` | `512K` | `stock_yarn_rope` | `p512_para_excavation_lead` | `0` | `n/a` | `Petrov` | `The ancient archaeological site is now in ` | MISS |
| `1001` | `512K` | `stock_yarn_rope` | `p512_para_reservoir_valve` | `0` | `n/a` | `22` | `Zone 1` | MISS |
| `1001` | `512K` | `stock_yarn_rope` | `p512_para_radio_freq` | `0` | `n/a` | `147.6` | `118.5 MHz` | MISS |
| `1001` | `512K` | `stock_yarn_rope` | `p512_exact_update_3x` | `0` | `n/a` | `RLY-992` | `RLY-9` | MISS |
| `1001` | `512K` | `stock_yarn_rope` | `p512_exact_chain_4hop` | `0` | `n/a` | `348751` | `167` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_para_tunnel_length` | `0` | `n/a` | `15` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_para_battery_cycles` | `0` | `n/a` | `7019` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_para_lighthouse_range` | `0` | `n/a` | `21` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_para_dean_appointment` | `0` | `n/a` | `Novak` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_para_seed_humidity` | `0` | `n/a` | `20` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_para_crane_load` | `0` | `n/a` | `176` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_exact_update_3x` | `0` | `n/a` | `BCN-984` | `CUDA_OOM` | MISS |
| `1001` | `1M` | `stock_yarn_rope` | `p1m_exact_chain_4hop` | `0` | `n/a` | `551056` | `CUDA_OOM` | MISS |
| `2002` | `512K` | `stock_yarn_rope` | `p512_para_bridge_clearance` | `0` | `n/a` | `42` | `The metal span is 42 meters high.` | **PASS** |
| `2002` | `512K` | `stock_yarn_rope` | `p512_para_vaccine_temp` | `0` | `n/a` | `72` | `-156°F` | MISS |
| `2002` | `512K` | `stock_yarn_rope` | `p512_para_train_platform` | `0` | `n/a` | `10` | `Silesia` | MISS |
| `2002` | `512K` | `stock_yarn_rope` | `p512_para_excavation_lead` | `0` | `n/a` | `Petrov` | `The text does not contain information abou` | MISS |
| `2002` | `512K` | `stock_yarn_rope` | `p512_para_reservoir_valve` | `0` | `n/a` | `12` | `Zone 10` | MISS |
| `2002` | `512K` | `stock_yarn_rope` | `p512_para_radio_freq` | `0` | `n/a` | `128.5` | `117.5 MHz` | MISS |
| `2002` | `512K` | `stock_yarn_rope` | `p512_exact_update_3x` | `0` | `n/a` | `RLY-738` | `RLY-738` | **PASS** |
| `2002` | `512K` | `stock_yarn_rope` | `p512_exact_chain_4hop` | `0` | `n/a` | `194931` | `110` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_para_tunnel_length` | `0` | `n/a` | `50` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_para_battery_cycles` | `0` | `n/a` | `7481` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_para_lighthouse_range` | `0` | `n/a` | `30` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_para_dean_appointment` | `0` | `n/a` | `Moreau` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_para_seed_humidity` | `0` | `n/a` | `23` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_para_crane_load` | `0` | `n/a` | `251` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_exact_update_3x` | `0` | `n/a` | `BCN-710` | `CUDA_OOM` | MISS |
| `2002` | `1M` | `stock_yarn_rope` | `p1m_exact_chain_4hop` | `0` | `n/a` | `749398` | `CUDA_OOM` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `191` | `True` | `57` | `The metal span above the canyon is 15 kilo` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `180` | `True` | `52` | `The freeze-dried medicine requires a sub-z` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_train_platform` | `176` | `True` | `18` | `The overnight Alpine train departs from th` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `182` | `True` | `Petrov` | `Nora Petrov.` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `169` | `False` | `22` | `The zone's dam overflow shutter was closed` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_radio_freq` | `191` | `True` | `147.6` | `The search aircraft listen to the 142.5 me` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_exact_update_3x` | `164` | `True` | `RLY-992` | `RLY-992` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `191` | `True` | `348751` | `348751` | **PASS** |
| `1001` | `1M` | `sgf_full` | `p1m_para_tunnel_length` | `190` | `True` | `15` | `The underground rock passage for trains is` | **PASS** |
| `1001` | `1M` | `sgf_full` | `p1m_para_battery_cycles` | `176` | `True` | `7019` | `The experimental power pack can be refille` | MISS |
| `1001` | `1M` | `sgf_full` | `p1m_para_lighthouse_range` | `178` | `True` | `21` | `The coastal beacon is visible.` | MISS |
| `1001` | `1M` | `sgf_full` | `p1m_para_dean_appointment` | `190` | `True` | `Novak` | `Viktor Novak.` | **PASS** |
| `1001` | `1M` | `sgf_full` | `p1m_para_seed_humidity` | `178` | `False` | `20` | `Standard humidity equilibrium inside the c` | MISS |
| `1001` | `1M` | `sgf_full` | `p1m_para_crane_load` | `172` | `True` | `176` | `The harbor crane can safely raise the heav` | MISS |
| `1001` | `1M` | `sgf_full` | `p1m_exact_update_3x` | `189` | `True` | `BCN-984` | `BCN-984` | **PASS** |
| `1001` | `1M` | `sgf_full` | `p1m_exact_chain_4hop` | `187` | `False` | `551056` | `1003` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `164` | `True` | `42` | `The metal span above the canyon is 50 kilo` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `191` | `True` | `72` | `The freeze-dried medicine requires a sub-z` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_train_platform` | `182` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `191` | `True` | `Petrov` | `Ingrid Petrov.` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `154` | `True` | `12` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_radio_freq` | `187` | `True` | `128.5` | `The search aircraft listen to the 10000000` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_exact_update_3x` | `164` | `True` | `RLY-738` | `RLY-738` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `184` | `True` | `194931` | `194931` | **PASS** |
| `2002` | `1M` | `sgf_full` | `p1m_para_tunnel_length` | `191` | `True` | `50` | `The underground rock passage for trains is` | **PASS** |
| `2002` | `1M` | `sgf_full` | `p1m_para_battery_cycles` | `178` | `True` | `7481` | `The experimental power pack can be refille` | MISS |
| `2002` | `1M` | `sgf_full` | `p1m_para_lighthouse_range` | `191` | `False` | `30` | `The coastal beacon is visible.` | MISS |
| `2002` | `1M` | `sgf_full` | `p1m_para_dean_appointment` | `186` | `True` | `Moreau` | `Rafael Moreau.` | **PASS** |
| `2002` | `1M` | `sgf_full` | `p1m_para_seed_humidity` | `183` | `False` | `23` | `Standard humidity equilibrium.` | MISS |
| `2002` | `1M` | `sgf_full` | `p1m_para_crane_load` | `192` | `True` | `251` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `1M` | `sgf_full` | `p1m_exact_update_3x` | `189` | `True` | `BCN-710` | `[Memory t=925272] Status bulletin: the rou` | **PASS** |
| `2002` | `1M` | `sgf_full` | `p1m_exact_chain_4hop` | `173` | `True` | `749398` | `749398` | **PASS** |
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
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_para_tunnel_length` | `190` | `True` | `15` | `The underground rock passage for trains is` | **PASS** |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_para_battery_cycles` | `183` | `True` | `7019` | `The experimental power pack can be refille` | MISS |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_para_lighthouse_range` | `190` | `True` | `21` | `The coastal beacon is visible.` | MISS |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_para_dean_appointment` | `190` | `True` | `Novak` | `Leila Moreau.` | MISS |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_para_seed_humidity` | `172` | `False` | `20` | `The heritage grain storage room is kept at` | MISS |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_para_crane_load` | `171` | `True` | `176` | `The harbor crane can safely raise the heav` | MISS |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_exact_update_3x` | `189` | `True` | `BCN-984` | `BCN-984` | **PASS** |
| `1001` | `1M` | `window_equal_832_orbital` | `p1m_exact_chain_4hop` | `166` | `True` | `551056` | `551056` | **PASS** |
| `1001` | `1M` | `plain_dense_rag` | `p1m_para_tunnel_length` | `186` | `True` | `15` | `The underground rock passage for trains is` | **PASS** |
| `1001` | `1M` | `plain_dense_rag` | `p1m_para_battery_cycles` | `190` | `True` | `7019` | `The experimental power pack can be refille` | MISS |
| `1001` | `1M` | `plain_dense_rag` | `p1m_para_lighthouse_range` | `175` | `True` | `21` | `The coastal beacon is visible.` | MISS |
| `1001` | `1M` | `plain_dense_rag` | `p1m_para_dean_appointment` | `192` | `True` | `Novak` | `The express sleeper bound for Innsbruck.` | MISS |
| `1001` | `1M` | `plain_dense_rag` | `p1m_para_seed_humidity` | `186` | `True` | `20` | `The heritage grain storage room is kept in` | MISS |
| `1001` | `1M` | `plain_dense_rag` | `p1m_para_crane_load` | `187` | `True` | `176` | `The harbor crane can safely raise a weight` | **PASS** |
| `1001` | `1M` | `plain_dense_rag` | `p1m_exact_update_3x` | `191` | `True` | `BCN-984` | `The latest code is: ``` ```` | MISS |
| `1001` | `1M` | `plain_dense_rag` | `p1m_exact_chain_4hop` | `177` | `False` | `551056` | `4` | MISS |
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
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_para_tunnel_length` | `191` | `True` | `50` | `The underground rock passage for trains is` | **PASS** |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_para_battery_cycles` | `180` | `True` | `7481` | `The experimental power pack can be refille` | MISS |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_para_lighthouse_range` | `189` | `True` | `30` | `The coastal beacon is visible across the o` | MISS |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_para_dean_appointment` | `186` | `True` | `Moreau` | `Rafael Moreau.` | **PASS** |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_para_seed_humidity` | `175` | `False` | `23` | `The heritage grain storage room is kept at` | MISS |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_para_crane_load` | `167` | `True` | `251` | `The heaviest cargo weight the harbor crane` | **PASS** |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_exact_update_3x` | `189` | `True` | `BCN-710` | `[Memory t=921796] Telemetry log #77608 (Na` | MISS |
| `2002` | `1M` | `window_equal_832_orbital` | `p1m_exact_chain_4hop` | `173` | `True` | `749398` | `749398` | **PASS** |
| `2002` | `1M` | `plain_dense_rag` | `p1m_para_tunnel_length` | `167` | `True` | `50` | `The underground rock passage for trains is` | **PASS** |
| `2002` | `1M` | `plain_dense_rag` | `p1m_para_battery_cycles` | `184` | `True` | `7481` | `The experimental power pack can be refille` | MISS |
| `2002` | `1M` | `plain_dense_rag` | `p1m_para_lighthouse_range` | `176` | `True` | `30` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `1M` | `plain_dense_rag` | `p1m_para_dean_appointment` | `172` | `True` | `Moreau` | `The express sleeper bound for Innsbruck bo` | MISS |
| `2002` | `1M` | `plain_dense_rag` | `p1m_para_seed_humidity` | `190` | `False` | `23` | `The heritage grain storage room is kept in` | MISS |
| `2002` | `1M` | `plain_dense_rag` | `p1m_para_crane_load` | `170` | `True` | `251` | `The harbor crane can safely raise a weight` | **PASS** |
| `2002` | `1M` | `plain_dense_rag` | `p1m_exact_update_3x` | `191` | `True` | `BCN-710` | `The latest code is:  ``` ```` | MISS |
| `2002` | `1M` | `plain_dense_rag` | `p1m_exact_chain_4hop` | `181` | `True` | `749398` | `749398` | **PASS** |
