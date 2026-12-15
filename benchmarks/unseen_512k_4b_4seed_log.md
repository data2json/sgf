# Frozen 4-Seed Unseen `512K` Head-to-Head (`Qwen/Qwen3.5-4B`)

- **Timestamp:** 2026-12-15 05:42:07 UTC
- **Git commit:** `f6f3d28` (run with `src/sgf/` frozen at `9e33a8e`; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-4B` (`bfloat16`, greedy) on NVIDIA RTX 4090 (`24 GB`)
- **Protocol:** `4` seeds (`[1001, 2002, 3003, 4004]`) × `8` unseen templates (`6` paraphrased zero-lexical-overlap + `2` exact update/4-hop) at **`512K`** = **`32` trials/mode per checkpoint (`96` total evaluations)**

## 1. Aggregate Summary (`512K`)

| Checkpoint | Mode | Paraphrased (`24`) | Exact (`8`) | Total Match (`32`) | Recall Hits (`32`) | KV Cache (MB) | Peak VRAM (MB) | Ingest `tok/s` | Mean Query (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **512K** | `plain_dense_rag` | `9/24` | `3/8` | **12/32** | `20/32` | `44.15` | `9,694.6` | `6,836` | `1867.4` |
| **512K** | `window_equal_832_orbital` | `14/24` | `3/8` | **17/32** | `21/32` | `44.15` | `9,694.6` | `6,836` | `1910.7` |
| **512K** | `sgf_full` | `14/24` | `4/8` | **18/32** | `22/32` | `44.30` | `9,693.6` | `4,897` | `1873.7` |

## 2. All 96 Trials

| Seed | Ckpt | Mode | Probe | Recalled Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |
| `1001` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `190` | `True` | `57` | `The metal span is 57 meters above the cany` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `186` | `True` | `52` | `The sub-zero temperature required for the ` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_train_platform` | `184` | `True` | `18` | `The overnight Alpine train departs from th` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `190` | `True` | `Petrov` | `Nora Petrov` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `165` | `False` | `22` | `The[Memory t=505856]` | MISS |
| `1001` | `512K` | `sgf_full` | `p512_para_radio_freq` | `162` | `True` | `147.6` | `147.6 megahertz` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_exact_update_3x` | `190` | `True` | `RLY-992` | `RLY-992` | **PASS** |
| `1001` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `190` | `False` | `348751` | `4` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `191` | `True` | `42` | `42 meters` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `169` | `False` | `72` | `The sub-zero temperature required for the ` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_train_platform` | `162` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `191` | `True` | `Petrov` | `Ingrid Petrov` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `165` | `True` | `12` | `The zone's dam overflow shutter was closed` | MISS |
| `2002` | `512K` | `sgf_full` | `p512_para_radio_freq` | `167` | `True` | `128.5` | `128.5 megahertz` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_exact_update_3x` | `191` | `True` | `RLY-738` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `2002` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `167` | `False` | `194931` | `4` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `192` | `True` | `184` | `184 meters` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `167` | `False` | `69` | `The sub-zero temperature required for the ` | MISS |
| `3003` | `512K` | `sgf_full` | `p512_para_train_platform` | `183` | `True` | `16` | `The overnight Alpine train departs from Ba` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `158` | `True` | `Petrov` | `Viktor Petrov` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `162` | `True` | `15` | `[Memory t=315002]` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_para_radio_freq` | `166` | `True` | `167.1` | `167.1 megahertz` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_exact_update_3x` | `192` | `True` | `RLY-728` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `3003` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `189` | `False` | `195339` | `4` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_bridge_clearance` | `191` | `True` | `163` | `163 meters` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_vaccine_temp` | `169` | `False` | `84` | `The sub-zero temperature required for the ` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_train_platform` | `172` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_para_excavation_lead` | `160` | `False` | `Keller` | `The ancient archaeological site is now in ` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_reservoir_valve` | `165` | `True` | `13` | `The zone's dam overflow shutter was closed` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_para_radio_freq` | `182` | `False` | `149.1` | `VHF` | MISS |
| `4004` | `512K` | `sgf_full` | `p512_exact_update_3x` | `192` | `True` | `RLY-827` | `RLY-827` | **PASS** |
| `4004` | `512K` | `sgf_full` | `p512_exact_chain_4hop` | `167` | `False` | `565231` | `4` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `158` | `True` | `57` | `57 meters` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `166` | `True` | `52` | `The sub-zero temperature required for the ` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `184` | `True` | `18` | `The overnight Alpine train departs from Tr` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `187` | `True` | `Petrov` | `Nora Petrov` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `179` | `False` | `22` | `The dam overflow shutter was closed in the` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `162` | `True` | `147.6` | `147.6 megahertz` | **PASS** |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `191` | `False` | `RLY-992` | `The current access_token of Relay-9 is RLY` | MISS |
| `1001` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `190` | `False` | `348751` | `4` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `181` | `True` | `57` | `The metal span is 57 meters above the cany` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `174` | `False` | `52` | `- 55 (Navarre ballast sensor, 183V) record` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `186` | `True` | `18` | `The overnight Alpine train departs from Tr` | **PASS** |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `171` | `True` | `Petrov` | `- 57807 (Navarre signal gantry, 170V) reco` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `177` | `False` | `22` | `The zone's dam overflow shutter was closed` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `170` | `True` | `147.6` | `Relevant excerpts: - 4261 (Jutland telemet` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `164` | `False` | `RLY-992` | `Relevant excerpts: - Status bulletin: the ` | MISS |
| `1001` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `171` | `False` | `348751` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `191` | `True` | `42` | `42 meters` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `168` | `False` | `72` | `What sub-zero temperature is required for ` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `162` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `178` | `True` | `Petrov` | `Ingrid Petrov` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `164` | `True` | `12` | `The dam overflow shutter was closed in the` | MISS |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `167` | `True` | `128.5` | `128.5 megahertz` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `192` | `True` | `RLY-738` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `2002` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `190` | `False` | `194931` | `4` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `182` | `True` | `42` | `The metal span above the canyon is 42 mete` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `183` | `False` | `72` | `- 4671 (Moravia pump manifold, 177V) recor` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `175` | `True` | `10` | `The overnight Alpine train departs from Tr` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `174` | `True` | `Petrov` | `The ancient archaeological site is now in ` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `192` | `True` | `12` | `The dam overflow shutter was closed ahead ` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `180` | `True` | `128.5` | `- 77 (Jutland switchboard cabinet, 210V) a` | MISS |
| `2002` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `164` | `True` | `RLY-738` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `2002` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `172` | `False` | `194931` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `155` | `True` | `184` | `184 meters` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `169` | `False` | `69` | `What sub-zero temperature is required for ` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `183` | `True` | `16` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `158` | `True` | `Petrov` | `Viktor Petrov` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `164` | `True` | `15` | `The dam overflow shutter was closed in the` | MISS |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `167` | `True` | `167.1` | `167.1 megahertz` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `189` | `True` | `RLY-728` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `3003` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `166` | `False` | `195339` | `4` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `188` | `True` | `184` | `The metal span above the canyon is 184 met` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `164` | `False` | `69` | `- 163V) recorded standard humidity equilib` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `180` | `True` | `16` | `The overnight Alpine train departs from Tr` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `192` | `True` | `Petrov` | `The ancient archaeological site is now in ` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `186` | `True` | `15` | `The dam overflow shutter was closed ahead ` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `181` | `True` | `167.1` | `- Telemetry log #56005 (Jutland signal gan` | MISS |
| `3003` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `164` | `True` | `RLY-728` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `3003` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `191` | `False` | `195339` | `- Answer using only facts from the provide` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_bridge_clearance` | `191` | `True` | `163` | `163 meters` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_vaccine_temp` | `184` | `False` | `84` | `The sub-zero temperature required for the ` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_train_platform` | `172` | `True` | `10` | `The express sleeper bound for Innsbruck bo` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_excavation_lead` | `156` | `False` | `Keller` | `The ancient archaeological site is now in ` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_reservoir_valve` | `165` | `True` | `13` | `The[Memory t=315002] zone's dam overflow s` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_para_radio_freq` | `182` | `False` | `149.1` | `VHF` | MISS |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_exact_update_3x` | `192` | `True` | `RLY-827` | `[Memory t=125015] Status bulletin: the acc` | **PASS** |
| `4004` | `512K` | `window_equal_832_orbital` | `p512_exact_chain_4hop` | `190` | `False` | `565231` | `4` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_bridge_clearance` | `191` | `True` | `163` | `The metal span above the canyon is 163 met` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_vaccine_temp` | `177` | `False` | `84` | `- 99V) recorded standard humidity equilibr` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_train_platform` | `187` | `True` | `10` | `The overnight Alpine train departs from Tr` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_excavation_lead` | `166` | `False` | `Keller` | `The ancient site is now under the control ` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_reservoir_valve` | `170` | `True` | `13` | `The dam overflow shutter was closed ahead ` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_para_radio_freq` | `169` | `False` | `149.1` | `<think>  </think>  <think>  </think>  <thi` | MISS |
| `4004` | `512K` | `plain_dense_rag` | `p512_exact_update_3x` | `164` | `True` | `RLY-827` | `The current access_token of Relay-9 is RLY` | **PASS** |
| `4004` | `512K` | `plain_dense_rag` | `p512_exact_chain_4hop` | `168` | `False` | `565231` | `- Signal trace: node_a4 = node_a3. - Signa` | MISS |
