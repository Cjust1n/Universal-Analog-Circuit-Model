# Catatan perubahan dan rencana berikutnya

## Perubahan (2026-12-13)

### 1. Desain: dari "SCM sebagai prior MCTS" ke UCM-Zero

Rencana F1 awal hanya memakai SCM sebagai prior untuk MCTS AnalogLite. Rencana itu diganti dengan **UCM-Zero**: satu jaringan, SCM, menjadi f(s, spec) = (p, v), lalu dilatih dari self-play ke target (π, z) seperti AlphaGo Zero. Warm start dari F0.

Keputusan desain:
- **Reward** r(T, spec) = 0,3 + 0,6·S + 0,1·𝟙[lulus]. Rangkaian yang tidak berfungsi = 0,05; gagal ERC/semantik = 0. Nilainya diambil sebagai maksimum atas titik sizing T, sehingga bisa dihitung ulang untuk spec apa pun tanpa simulasi baru (`CORE_Reward.py`).
- **Satu topologi bisa mengisi banyak sel** lewat sizing berbeda. Setiap anggota sel menyimpan `_sizing`, `_ibias`, dan `_origin` (`dataset`/`resize`/`selfplay`).
- **Iterasi:** resize (MAP-Elites, donor dari sel tetangga dengan warm start W/L) → self-play → ingest ke arsip → train (`SCM_Train.py --az`) → gate di H01/H10/H20/H25 setiap 3 iterasi.
- **Arsip adaptif:** grid awal 6×6×6 (AV0 × UGB × P_DISS). Sel dipecah bila berisi ≥ 40 topologi dan dianggap penuh bila ≥ 10.
- **Berhenti** bila semua sel yang bisa diisi sudah penuh, 3 iterasi stagnan, atau 2M simulasi.

### 2. File baru dan yang diubah

| File | Perubahan |
|---|---|
| `CORE_Reward.py` (baru) | `prepare_spec`, `bounds_to_spec`, `point_reward`, `reward` |
| `Models/SCM.py` | `value_tok_head`; `decode(..., return_value=True)`; **`Block.step` + `SCM.decode_step` (KV-cache)** |
| `SCM_Train.py` | Loss warm-up value `w_vtok` (spec hindsight sendiri maupun frontier lain); mode `--az` (CE(p, π) + MSE(v, z), replay `--az-buffer`); batch default 8 + 4 |
| `CORE_Archive.py` | Anggota menyimpan sizing/ibias/origin; `members_of`, `frontier_records`, `donors` |
| `rl/terminal.py` (baru) | `Harvester` merekam setiap simulasi beserta W/L. `Terminal` memberi reward ber-cache, **dibatasi sisa anggaran** (termasuk simulasi verifikasi `_final`) |
| `rl/az_mcts.py` (baru) | MCTS PUCT; grammar 6-state + mode penutupan; p-filtering; Dirichlet; KV-cache; pemangkasan cabang buntu; berhenti saat macet |
| `rl/selfplay_phase.py` (baru) | Episode per spec, `examples.jsonl`, `--eval` |
| `rl/resize_phase.py` (baru) | Sizing ulang donor dengan warm start |
| `rl/self_play.py` (ditulis ulang) | Orkestrator; `--arm zero\|search`; **kunci per run-dir** |
| `eval/report_rl.py` | `--overlap` (Jaccard sel@10) menggantikan NMI; asal pengisian sel |
| `eval/build_frontier_pool.py` | Menyimpan `sizing` + `ibias` per titik (belum dijalankan ulang) |
| `tests/` | `test_reward` (4), `test_archive` (7), `test_az_mcts` (4, termasuk KV-cache = decode penuh) |
| `docs/ucm_flowchart.html` | Flowchart interaktif untuk paper (ID/EN, detail per proses) |

### 3. Perbaikan dari smoke test 2 → 3

| Masalah | Perbaikan | Hasil |
|---|---|---|
| Self-play ±5,5 menit per spec | KV-cache untuk langkah yang sudah dimainkan; forward hanya menghitung token di bawah root | forward 25 ms → 4–8 ms |
| Grammar memakan 77 % waktu | Di dalam pohon `allowed_tokens` dipanggil tanpa lookahead, dan cabang buntu dipangkas saat ditemui. Langkah yang benar-benar dimainkan tetap memakai lookahead | episode 159 token: 32 s → 16 s |
| Separuh episode berhenti di 256 token | `max_len` 512 (permintaan user) | — |
| Episode macet berputar sampai batas | Stop bila sisa kerja tidak turun dalam 128 token. Di dataset dataran maksimal 27 token; episode MCTS yang berhasil maksimal 99 | — |
| Anggaran per spec terlampaui (150 → 248–337) | Sizing terakhir dibatasi sisa anggaran; sizing paksa di akhir episode dihapus | tepat ≤ anggaran |
| Cache prior salah: prior ternormalisasi atas satu himpunan langkah dipakai ulang untuk himpunan lain | Cache menyimpan logit mentah | — |
| Dua orkestrator di run-dir yang sama (ngspice 6, GPU OOM) | `fcntl` lock | ditolak dengan pesan |

### 4. Hasil

**Diagnosa F0** (`results/diagnose/report.json`, 42 rangkaian validasi):
- Akurasi level vs tebakan mayoritas: AV0 0,86 vs 0,52; PSRR 0,55 vs 0,26; CMRR 0,48 vs 0,29; offset 0,64 vs 0,52; UGB 0,50 vs 0,45; P_DISS 0,33 vs 0,29; PM 0,79 vs 0,79 (tidak informatif).
- Retrieval P@10 = 0,57, dengan base rate 0,37.
- Sampel valid 41/60 untuk SCM vs 36/60 untuk AnalogToBi; novel 28 vs 30.
- t-SNE: z_ckt terpisah rapi menurut level gain, tetapi z_spec mengumpul di tengah (modality gap).

**Smoke 3** (1 iterasi, 2 spec, N_sim 48, 2 episode, 150 simulasi/spec): selesai dalam 9,2 menit.
- Self-play ±90 s per spec.
- Kedua spec target lulus, mean z 0,67.
- 2 topologi baru, 14 sel baru terisi, sel penuh 38 → 43.
- Gate menolak kandidat 50 step.
- ngspice ≤ 3, RAM bebas ≥ 3,2 GB.

## Rencana berikutnya

1. **Rapikan ketergantungan.** Commit perubahan lokal di `AnalogToBi` (`MCTS_Inference_Grammar.py`, `specs/heldout/`) dan `graph-to-netlist/opamp_sizing.py`, lalu salin `AnalogToBi.pth` dan `checkpoints/scm/last.pt` ke mesin GPU 32 GB (lihat handoff.md).
2. **Smoke di mesin baru:** jalankan semua tes dan smoke 1 iterasi. Naikkan `--max-parallel` sesuai core CPU, lalu ukur waktu per iterasi.
3. **(Opsional, murah) F0 ulang dengan checkpoint terbaik.** Simpan checkpoint dengan val NCE terendah (sekitar step 4000), atau naikkan bobot InfoNCE untuk UGB/P_DISS. Cek modality gap di t-SNE dan retrieval. Di GPU 32 GB batch bisa diperbesar (`--n-labelled`, `--n-any`), yang membantu InfoNCE.
4. **Run utama `runs/zero_warm`** dengan pengaturan default. Pantau per iterasi:
   - `new_topologies` (bukti kontribusi generator);
   - `full`/`nonempty` di arsip;
   - korelasi v vs z;
   - keputusan gate.
5. **Lengan pembanding**, masing-masing di run-dir sendiri dengan anggaran simulasi yang sama:
   - `--arm search` (AnalogLite + prior SCM beku);
   - `--arm search --analogtobi` (titik nol);
   - `--no-train`;
   - Zero murni: `--init` dari checkpoint SCM yang dilatih `SCM_Train.py --scratch`. `self_play.py` belum punya flag sendiri untuk ini.
6. **Evaluasi untuk paper:**
   - simulasi sampai lulus pertama pada 30 spec held-out vs lengan pembanding;
   - cakupan sel;
   - sel yang hanya terisi oleh topologi self-play;
   - `eval/report_rl.py --overlap`.
7. **(Opsional)** Bangun ulang `frontier_pool.jsonl` dengan W/L (`eval/build_frontier_pool.py`) supaya titik pool tidak lagi bergantung pada `DATASET_POOL`.
8. **(Opsional)** Terjemahan bagian detail flowchart ke bahasa Inggris.

Pertanyaan terbuka:
- Apakah gate perlu dilonggarkan, misalnya dengan uji statistik pada lebih banyak spec, agar model tidak tertahan di F0 terlalu lama?
- Apakah `--sims-per-spec` 400 cukup, mengingat satu topologi memakan hingga 96 simulasi?
