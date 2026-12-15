# Standalone Qwen3.5-0.8B Hidden-State Dense Retrieval & Novelty Probe

- **Timestamp:** 2026-12-15 03:25:59 UTC
- **Git commit:** `e54c569` (standalone probe; zero changes to `src/sgf/`)
- **Corpus:** `131,066` tokens (`4,137` sentences: numbered `Archive entry #1000..` filler + `17` planted needle lines)

| Layer | Pooling | Exact R@1 | Exact R@5 | Exact R@16 | Para R@1 | Para R@5 | Para R@16 | Filler Adj Cos (mean / p05) | Needle Adj Cos (mean / max) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6` | `mean` | `0/5` | `0/5` | **0/5** | `0/5` | `0/5` | **0/5** | `0.967` / `0.955` | `0.688` / `0.773` |
| `6` | `last` | `1/5` | `2/5` | **2/5** | `1/5` | `1/5` | **1/5** | `0.902` / `0.854` | `0.641` / `0.868` |
| `11` | `mean` | `0/5` | `0/5` | **0/5** | `0/5` | `0/5` | **1/5** | `0.950` / `0.930` | `0.616` / `0.742` |
| `11` | `last` | `1/5` | `1/5` | **1/5** | `0/5` | `0/5` | **0/5** | `0.870` / `0.764` | `0.558` / `0.770` |
| `15` | `mean` | `1/5` | `2/5` | **2/5** | `1/5` | `2/5` | **3/5** | `0.950` / `0.932` | `0.572` / `0.679` |
| `15` | `last` | `0/5` | `0/5` | **0/5** | `0/5` | `0/5` | **0/5** | `0.901` / `0.836` | `0.669` / `0.881` |
| `19` | `mean` | `2/5` | `5/5` | **5/5** | `4/5` | `5/5` | **5/5** | `0.968` / `0.955` | `0.733` / `0.810` |
| `19` | `last` | `0/5` | `0/5` | **0/5** | `0/5` | `0/5` | **1/5** | `0.967` / `0.946` | `0.811` / `0.913` |
| `23` | `mean` | `2/5` | `4/5` | **4/5** | `5/5` | `5/5` | **5/5** | `0.918` / `0.880` | `0.667` / `0.782` |
| `23` | `last` | `0/5` | `0/5` | **2/5** | `0/5` | `0/5` | **1/5** | `0.976` / `0.958` | `0.812` / `0.924` |

## Best Layer/Pooling Per-Probe Target Ranks (`L=19`, `mean`)

| Probe | Target Sentence Rank(s) out of 4,137 |
| :--- | :--- |
| `exact_passkey_early` | `[1]` |
| `exact_passkey_mid` | `[1]` |
| `competing_update_3x` | `[3]` |
| `vt_5hop_chain` | `[3]` |
| `multikey_two_facts` | `[2, 1]` |
| `para_storage_location` | `[4]` |
| `para_departure_time` | `[1]` |
| `para_budget_limit` | `[1]` |
| `para_allergy_note` | `[1]` |
| `para_supervisor_name` | `[1]` |
