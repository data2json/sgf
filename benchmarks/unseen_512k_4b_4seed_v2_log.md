# Frozen 4-Seed Unseen `512K` Head-to-Head (`Qwen/Qwen3.5-4B`)

- **Timestamp:** 2026-12-15 06:10:25 UTC
- **Git commit:** `d17a0cb` (post-global-layer dense hook & novelty fix; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-4B` (`bfloat16`, greedy) on NVIDIA RTX 4090 (`24 GB`)
- **Protocol:** `4` seeds (`[1001, 2002, 3003, 4004]`) × `8` unseen templates (`6` paraphrased zero-lexical-overlap + `2` exact update/4-hop) at **`512K`** = **`32` trials/mode per checkpoint (`96` total evaluations)**

## 1. Aggregate Summary (`512K`)

| Checkpoint | Mode | Paraphrased (`24`) | Exact (`8`) | Total Match (`32`) | Recall Hits (`32`) | KV Cache (MB) | Peak VRAM (MB) | Ingest `tok/s` | Mean Query (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **512K** | `plain_dense_rag` | `11/24` | `4/8` | **15/32** | `26/32` | `44.15` | `9,694.6` | `6,092` | `1977.5` |
| **512K** | `window_equal_832_orbital` | `14/24` | `7/8` | **21/32** | `26/32` | `44.15` | `9,694.6` | `6,092` | `2062.7` |
| **512K** | `sgf_full` | `14/24` | `7/8` | **21/32** | `28/32` | `44.30` | `9,693.6` | `5,126` | `2082.1` |

## 2. All 96 Trials

| Seed | Ckpt | Mode | Probe | Recalled Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |
| `1001` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `175` | `True` | `57` | `57 meters` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `185` | `False` | `52` | `The sub-zero temperature required for the ` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_train_platform` | `189` | `True` | `18` | `The overnight Alpine train departs from th` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `192` | `True` | `Petrov` | `Nora Petrov` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `191` | `True` | `22` | `The dam overflow shutter was closed in the` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_radio_freq` | `162` | `True` | `147.6` | `147.6 megahertz` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_exact_update_3x` | `160` | `True` | `RLY-992` | `RLY-992` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `187` | `True` | `348751` | `348751` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `183` | `True` | `42` | `42 meters` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `190` | `False` | `72` | `The sub-zero temperature required for the ` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_train_platform` | `185` | `True` | `10` | `The overnight Alpine train departs from th` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `166` | `True` | `Petrov` | `Ingrid Petrov` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `192` | `True` | `12` | `[Memory t=6155]` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_radio_freq` | `165` | `True` | `128.5` | `128.5 megahertz` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_exact_update_3x` | `159` | `True` | `RLY-738` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `187` | `True` | `194931` | `194931` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `175` | `True` | `184` | `184 meters` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `189` | `False` | `69` | `The sub-zero temperature required for the ` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_train_platform` | `173` | `True` | `16` | `The overnight Alpine train departs from Ba` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `171` | `True` | `Petrov` | `Viktor Petrov` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `161` | `True` | `15` | `The zone's dam overflow shutter was closed` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_radio_freq` | `166` | `True` | `167.1` | `167.1 megahertz` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_exact_update_3x` | `190` | `True` | `RLY-728` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `186` | `True` | `195339` | `195339` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `175` | `True` | `163` | `163 meters` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `186` | `False` | `84` | `The sub-zero temperature required for the ` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_train_platform` | `167` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `160` | `True` | `Keller` | `Nora Keller` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `167` | `True` | `13` | `The[Memory t=327982] The[Memory t=327982] ` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_radio_freq` | `165` | `True` | `149.1` | `149.1 megahertz` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_exact_update_3x` | `161` | `True` | `RLY-827` | `[Memory t=238652] Telemetry log #57739 (Po` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `187` | `True` | `565231` | `565231` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `175` | `True` | `57` | `57 meters` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `185` | `False` | `52` | `The sub-zero temperature required for the ` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `189` | `True` | `18` | `The overnight Alpine train departs from Tr` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `192` | `True` | `Petrov` | `Nora Petrov` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `191` | `True` | `22` | `The dam overflow shutter was closed in the` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `162` | `True` | `147.6` | `147.6 megahertz` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `160` | `True` | `RLY-992` | `[Memory t=386275] Telemetry log #61595 (Mo` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `187` | `True` | `348751` | `348751` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `181` | `True` | `57` | `The metal span is 57 meters above the cany` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `168` | `False` | `52` | `- 55 (Navarre ballast sensor, 183V) record` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `185` | `True` | `18` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `183` | `True` | `Petrov` | `- 589 (Lombardy pump manifold, 234V) archi` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `192` | `True` | `22` | `- Technicians sealed the spillway intake g` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `171` | `True` | `147.6` | `Relevant excerpts: - 4261 (Jutland telemet` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `174` | `True` | `RLY-992` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `168` | `True` | `348751` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `183` | `True` | `42` | `42 meters` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `190` | `False` | `72` | `The sub-zero temperature required for the ` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `185` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `166` | `True` | `Petrov` | `Ingrid Petrov` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `192` | `True` | `12` | `[Memory t=268288]` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `164` | `True` | `128.5` | `128.5 megahertz` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `158` | `True` | `RLY-738` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `187` | `True` | `194931` | `194931` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `177` | `True` | `42` | `The metal span above the canyon is 42 mete` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `179` | `False` | `72` | `- 4671 (Moravia pump manifold, 177V) recor` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `173` | `True` | `10` | `The overnight Alpine train departs from Tr` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `180` | `True` | `Petrov` | `The ancient archaeological site is now in ` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `170` | `True` | `12` | `- Technicians sealed the spillway intake g` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `179` | `True` | `128.5` | `- 77 (Jutland switchboard cabinet, 210V) a` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `175` | `True` | `RLY-738` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `169` | `True` | `194931` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `175` | `True` | `184` | `184 meters` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `190` | `False` | `69` | `What sub-zero temperature is required for ` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `173` | `True` | `16` | `The overnight Alpine train departs from Tr` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `191` | `True` | `Petrov` | `Viktor Petrov` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `161` | `True` | `15` | `[Memory t=359948]` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `165` | `True` | `167.1` | `167.1 megahertz` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `190` | `True` | `RLY-728` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `186` | `True` | `195339` | `195339` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `185` | `True` | `184` | `The metal span above the canyon is 184 met` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `190` | `False` | `69` | `- 163V) recorded standard humidity equilib` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `182` | `True` | `16` | `The overnight Alpine train departs from Tr` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `187` | `True` | `Petrov` | `The ancient archaeological site is now in ` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `175` | `True` | `15` | `The dam overflow shutter was closed ahead ` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `190` | `True` | `167.1` | `Relevant excerpts: - 77 (Jutland switchboa` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `175` | `True` | `RLY-728` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `168` | `True` | `195339` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `175` | `True` | `163` | `163 meters` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `180` | `False` | `84` | `What sub-zero temperature is required for ` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `167` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `171` | `False` | `Keller` | `Technicians` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `163` | `True` | `13` | `The[Memory t=2157] zone's dam overflow shu` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `182` | `False` | `149.1` | `VHF` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `157` | `True` | `RLY-827` | `[Memory t=65694] Status bulletin: the acce` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `187` | `True` | `565231` | `565231` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `187` | `True` | `163` | `The metal span is 163 meters above the can` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `179` | `False` | `84` | `- 233V) recorded standard humidity equilib` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `187` | `True` | `10` | `The overnight Alpine train departs from Tr` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `170` | `False` | `Keller` | `The ancient archaeological site is now in ` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `180` | `True` | `13` | `The dam overflow shutter was closed ahead ` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `167` | `False` | `149.1` | `- Telemetry log #58165 (Jutland signal gan` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `174` | `True` | `RLY-827` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `169` | `True` | `565231` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
