# Multi-Seed Diverse-Format Orbital Recall Regression Benchmark (`128K` Tokens × 3 Seeds)

- **Timestamp:** 2026-12-15 02:34:24 UTC
- **Git commit:** `a49bb10`
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy `temperature=0.0`) on NVIDIA RTX 4090
- **Protocol:** `3` seeds (`[101, 202, 303]`) × `8` diverse probe formats = **`24` trials** at `131,072` tokens/seed on a disjoint archive prose corpus with randomized insertion depths and target values. Originally run untuned on `a12ae35` (`18/24` / `75.0%`), where it exposed EOF summary live-window filtering and assignment-RHS punctuation bugs fixed in `7afe1f1`; now tracked as a regression suite.
- **Aggregate Results:** **`24/24` (`100.0%`)** `orbital_recall_hit_rate`, **`24/24` (`100.0%`)** `end_to_end_accuracy`

## Per-Category Summary

| Probe Category | Format Tested | Recall Hits | Exact Answer Match |
| :--- | :--- | :---: | :---: |
| `prose_verb_fact` | Narrative verb (`sealed crate CR-XXXX`), no `=` / `is` | `3/3` | **3/3** |
| `uuid_hex_serial` | Hyphenated hex serial in narrative prose | `3/3` | **3/3** |
| `multikey_two_facts` | 2 facts ~55K tok apart queried together in 1 prompt | `3/3` | **3/3** |
| `possessive_update` | `<Entity>'s <attr> is` -> `changed to` (regex superseded) | `3/3` | **3/3** |
| `unstructured_prose_update` | Verb paraphrase update (`initially departed` -> `moved`) | `3/3` | **3/3** |
| `vt_5hop_ident` | Contested 5-hop `reg_a1..reg_a5` vs distractor `aux_b1..aux_b5` | `3/3` | **3/3** |
| `decimal_measurement` | Floating-point measurement (`XXX.XX kilopascals`) | `3/3` | **3/3** |
| `eof_freq_summary` | SPEC Sec. 4.2 synthetic EOF top-word frequency record | `3/3` | **3/3** |

## All 24 Trials

| Seed | Category | Recalled KV Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :--- | ---: | :---: | :--- | :--- | :---: |
| `101` | `prose_verb_fact` | `32` | `True` | `CR-4190` | `Inspector Elena Vance sealed crate CR-4190 insid` | **PASS** |
| `101` | `uuid_hex_serial` | `32` | `True` | `b7a4-ef2ccd` | `b7a4-ef2ccd` | **PASS** |
| `101` | `multikey_two_facts` | `54` | `True` | `B14, B93` | `Berth B14 was assigned to the freighter Calla, a` | **PASS** |
| `101` | `possessive_update` | `27` | `True` | `612471` | `Rowan's current locker_pin is 612471.` | **PASS** |
| `101` | `unstructured_prose_update` | `57` | `True` | `G55` | `Gate G55.` | **PASS** |
| `101` | `vt_5hop_ident` | `100` | `True` | `402537` | `402537` | **PASS** |
| `101` | `decimal_measurement` | `38` | `True` | `819.38` | `819.38 kilopascals.` | **PASS** |
| `101` | `eof_freq_summary` | `148` | `True` | `1629` | `1629` | **PASS** |
| `202` | `prose_verb_fact` | `31` | `True` | `CR-7316` | `CR-7316` | **PASS** |
| `202` | `uuid_hex_serial` | `33` | `True` | `f018-d1a1de` | `f018-d1a1de` | **PASS** |
| `202` | `multikey_two_facts` | `54` | `True` | `B23, B63` | `Berth B23 was assigned to the freighter Calla, a` | **PASS** |
| `202` | `possessive_update` | `27` | `True` | `708668` | `708668` | **PASS** |
| `202` | `unstructured_prose_update` | `57` | `True` | `G68` | `Gate G68.` | **PASS** |
| `202` | `vt_5hop_ident` | `100` | `True` | `564165` | `564165` | **PASS** |
| `202` | `decimal_measurement` | `38` | `True` | `572.15` | `572.15 kilopascals` | **PASS** |
| `202` | `eof_freq_summary` | `150` | `True` | `1568` | `1568` | **PASS** |
| `303` | `prose_verb_fact` | `31` | `True` | `CR-1518` | `Inspector Elena Vance sealed crate CR-1518 insid` | **PASS** |
| `303` | `uuid_hex_serial` | `33` | `True` | `7af9-63caaa` | `7af9-63caaa` | **PASS** |
| `303` | `multikey_two_facts` | `54` | `True` | `B16, B87` | `*   **Freighter Calla:** Berth B16 *   **Tugboat` | **PASS** |
| `303` | `possessive_update` | `26` | `True` | `635620` | `Rowan's current locker_pin is 635620.` | **PASS** |
| `303` | `unstructured_prose_update` | `57` | `True` | `G74` | `Gate G74.` | **PASS** |
| `303` | `vt_5hop_ident` | `100` | `True` | `517626` | `517626` | **PASS** |
| `303` | `decimal_measurement` | `38` | `True` | `529.71` | `529.71 kilopascals.` | **PASS** |
| `303` | `eof_freq_summary` | `147` | `True` | `1544` | `1544` | **PASS** |
