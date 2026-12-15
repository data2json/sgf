# Frozen Unseen-Format Held-Out Orbital Recall Benchmark (`128K` Tokens × 3 Seeds)

- **Timestamp:** 2026-12-15 02:35:17 UTC
- **Git commit:** `a49bb10` (written and run with zero changes to `src/sgf/` after `7afe1f1`; first-run results reported verbatim)
- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy `temperature=0.0`) on NVIDIA RTX 4090
- **Protocol:** `3` seeds (`[404, 505, 606]`) × `6` newly authored unseen formats = **`18` trials** at `131,072` tokens/seed on a disjoint craft prose corpus with randomized depths and values
- **First-Run Results:** **`18/18` (`100.0%`)** `orbital_recall_hit_rate`, **`15/18` (`83.3%`)** `end_to_end_accuracy`

## Per-Category Summary

| Probe Category | Format Tested | Recall Hits | Exact Answer Match |
| :--- | :--- | :---: | :---: |
| `quoted_radio_speech` | Quoted dialogue (`radioed, "Switch ... to channel CH-XX."`) | `3/3` | **3/3** |
| `parenthetical_badge` | Parenthetical appositive (`in Oulu (access badge OU-XXXX)`) | `3/3` | **3/3** |
| `calendar_date_event` | Calendar date (`reopened ... on Month DD, YYYY`) | `3/3` | **3/3** |
| `prose_alias_3hop` | 3-hop natural-prose alias chain (`points to`, no `=`) | `3/3` | **2/3** |
| `multikey_three_facts` | 3 separate customs tags ~35K tok apart in 1 prompt | `3/3` | **1/3** |
| `manifest_correction` | Narrative correction (`Initial manifest` -> `Correction: actual`) | `3/3` | **3/3** |

## All 18 Trials

| Seed | Category | Recalled KV Tok | Recall Hit | Expected | Model Output | Result |
| ---: | :--- | ---: | :---: | :--- | :--- | :---: |
| `404` | `quoted_radio_speech` | `28` | `True` | `CH-21` | `Channel CH-21.` | **PASS** |
| `404` | `parenthetical_badge` | `34` | `True` | `OU-7649` | `OU-7649` | **PASS** |
| `404` | `calendar_date_event` | `37` | `True` | `January 17, 1970` | `January 17, 1970` | **PASS** |
| `404` | `prose_alias_3hop` | `68` | `True` | `814755` | `814755` | **PASS** |
| `404` | `multikey_three_facts` | `72` | `True` | `MK-148, MK-570, MK-768` | `*   **Alpha:** MK-148 *   **Beta:** MK-570 *   *` | **PASS** |
| `404` | `manifest_correction` | `57` | `True` | `4919` | `4919 tons.` | **PASS** |
| `505` | `quoted_radio_speech` | `28` | `True` | `CH-29` | `Channel CH-29.` | **PASS** |
| `505` | `parenthetical_badge` | `34` | `True` | `OU-5208` | `OU-5208` | **PASS** |
| `505` | `calendar_date_event` | `36` | `True` | `May 9, 1986` | `May 9, 1986.` | **PASS** |
| `505` | `prose_alias_3hop` | `68` | `True` | `835735` | `102000` | MISS |
| `505` | `multikey_three_facts` | `72` | `True` | `MK-340, MK-550, MK-973` | `*   **Inventory Parcel Alpha:** Customs tag **MK` | MISS |
| `505` | `manifest_correction` | `56` | `True` | `6969` | `6969 tons` | **PASS** |
| `606` | `quoted_radio_speech` | `28` | `True` | `CH-17` | `Channel CH-17.` | **PASS** |
| `606` | `parenthetical_badge` | `34` | `True` | `OU-6939` | `OU-6939` | **PASS** |
| `606` | `calendar_date_event` | `37` | `True` | `November 14, 2007` | `November 14, 2007` | **PASS** |
| `606` | `prose_alias_3hop` | `68` | `True` | `467241` | `467241` | **PASS** |
| `606` | `multikey_three_facts` | `72` | `True` | `MK-168, MK-632, MK-943` | `*   **Inventory Parcel Alpha:** Customs tag MK-1` | MISS |
| `606` | `manifest_correction` | `57` | `True` | `5440` | `5440 tons` | **PASS** |
