# Handoff: Universal Circuit Model (SCM + UCM-Zero)

Status per 2026-12-13. Isi dokumen ini:
- apa yang sudah jadi;
- cara menyiapkan mesin baru (target: GPU 32 GB);
- cara menjalankan;
- hal-hal yang harus diketahui sebelum melanjutkan.

Riwayat perubahan dan rencana berikutnya ada di [`CATATAN.md`](CATATAN.md). Arsitektur dan daftar file ada di [`README.md`](README.md). Flowchart interaktif ada di `docs/ucm_flowchart.html`.

## Ringkasan satu paragraf

Generator topologi op-amp yang dikondisikan pada spesifikasi (spec-aware). Modelnya **SCM** (SpecCircuitModel, 19,1M parameter), terdiri atas:
- `E_spec`: batas spec kontinu ala CktGen;
- `E_ckt`: encoder sekuens bipartit;
- `G`: GPT AnalogToBi ditambah soft-prompt z dan embedding tipe ala Universal Brain Model;
- head level/nilai per metrik;
- `value_tok_head` v(s, spec).

SCM diinisialisasi dari bobot AnalogToBi, lalu dilatih F0 (penyejajaran spec–rangkaian). Sesudah itu dilatih dengan **UCM-Zero**, yaitu loop ala AlphaGo Zero: SCM sebagai f(s, spec) = (p, v), MCTS PUCT di grammar AnalogToBi, reward dari sizing SPICE AnalogLite, dan arsip sel spec adaptif. Satu topologi boleh mengisi banyak sel lewat sizing yang berbeda.

## Status

| Bagian | Status |
|---|---|
| `data/circuit_index.jsonl`, `data/frontier_pool.jsonl` (438 op-amp, 88,9 menit) | selesai, ikut di repo |
| Frontier pool menyimpan W/L (`sizing`, `ibias`) | kode siap, **pool belum dibangun ulang**. Arsip mengambil sizing dari `DATASET_POOL` lewat `circuit_id`, jadi 1146/1146 anggota sudah punya sizing |
| Training F0 (6000 step, 90,8 menit, GTX 1050 Ti) | selesai, `checkpoints/scm/last.pt` (220 MB, **tidak ada di git**) |
| Diagnosa F0 | selesai, `results/diagnose/` (lihat CATATAN.md) |
| Kode UCM-Zero | selesai; semua tes lulus |
| Smoke 1 (1 iterasi, N_sim 16) | lulus |
| Smoke 2 (gate, interupsi + resume) | lulus; menemukan 3 masalah, semua sudah diperbaiki |
| Smoke 3 (setelah perbaikan) | lulus: 1 iterasi dalam 9,2 menit, anggaran simulasi dipatuhi |
| Run penuh `runs/zero_warm` | **belum dijalankan** |
| Lengan pembanding (search, `--no-train`, `--analogtobi`, `--scratch`) | kode siap, belum dijalankan |

## Ketergantungan di luar repo ini (penting)

Folder ini mengimpor `../AnalogToBi` dan `../graph-to-netlist` lewat `ucm_paths.py` dan tidak pernah mengubahnya. Di mesin baru, letakkan repo ini **di samping** keduanya:

```
Tugas-Akhir/
├── AnalogToBi/            https://github.com/Cjust1n/AnalogToBi (commit c62643ba + perubahan lokal, lihat di bawah)
├── graph-to-netlist/      bagian dari https://github.com/Cjust1n/Tugas-Akhir (commit 44f8b256 + perubahan lokal)
└── Universal_Circuit_Model/   repo ini
```

Pada 2026-12-13, beberapa berkas yang dipakai UCM **belum di-commit** di kedua repo tersebut. Commit dulu, atau salin manual, sebelum pindah mesin:

| Berkas | Kenapa dibutuhkan |
|---|---|
| `AnalogToBi/MCTS_Inference_Grammar.py` (modified) | grammar 6-state, `terminal_reward`, `set_spec`, `objective`, sizing bertahap |
| `AnalogToBi/specs/heldout/H01..H30.json` (untracked) | spec held-out untuk evaluasi dan gate |
| `AnalogToBi/eval/dataset_pool.jsonl` | sizing awal arsip |
| `AnalogToBi/checkpoints/AnalogToBi.pth` (44 MB, tidak di git) | bobot awal SCM |
| `graph-to-netlist/opamp_sizing.py` (modified) | `size_topology(..., objective=...)` alias, dipakai `rl/resize_phase.py` |

Checkpoint F0 `checkpoints/scm/last.pt` (220 MB) juga tidak ada di git. Salin manual, atau latih ulang dengan `python SCM_Train.py --steps 6000` (±1,5 jam di GTX 1050 Ti).

## Lingkungan

- Python 3.8: env conda `AnalogToBi` (`~/anaconda3/envs/AnalogToBi/bin/python`), dengan torch dan numpy. Tidak ada pytest; tes dijalankan sebagai skrip.
- ngspice wajib ada di PATH (sizing).
- Mesin lokal: GTX 1050 Ti 4 GB, RAM 8 GB, i5 gen 7.
  - Jangan jalankan training GPU dan ngspice bersamaan; orkestrator sudah menjalankan fase berurutan sebagai subprocess.
  - Maksimal 3 ngspice paralel (`--max-parallel 3`).
- Mesin target: GPU 32 GB. Memori GPU tidak perlu dibatasi. Yang tetap membatasi adalah sizing ngspice di CPU: naikkan `--max-parallel` sesuai jumlah core dan RAM.

## Cara menjalankan

```bash
cd Universal_Circuit_Model
PY=~/anaconda3/envs/AnalogToBi/bin/python

# tes (beberapa menit, CPU)
for t in tests/test_*.py; do CUDA_VISIBLE_DEVICES= $PY $t; done

# (opsional) bangun ulang frontier pool dengan W/L: ±1,5 jam ngspice, bisa di-resume
$PY eval/build_frontier_pool.py

# F0 (bila checkpoint tidak ikut dipindah)
$PY SCM_Train.py --steps 6000
$PY eval/diagnose_scm.py            # tambah --sizing untuk uji kondisi nyata (ngspice)

# smoke UCM-Zero (±10 menit)
$PY rl/self_play.py --run-dir runs/smoke --init checkpoints/scm/last.pt --iterations 1 \
    --specs-per-iter 2 --episodes 2 --n-sim 48 --sims-per-spec 150 --donors 1 --train-steps 50 \
    --eval-every 1 --eval-specs H01 H10

# run utama (berhenti sendiri: sel penuh semua, 3 iterasi stagnan, atau 2M simulasi)
nohup $PY -u rl/self_play.py --run-dir runs/zero_warm --init checkpoints/scm/last.pt \
    > logs/zero_warm.log 2>&1 &
$PY eval/report_rl.py --run-dir runs/zero_warm
```

**Resume:** jalankan perintah yang sama. Status disimpan di `runs/<nama>/state.json` per fase, dan self-play di-resume per spec. Setiap run-dir dikunci (`.lock`), jadi orkestrator kedua di run-dir yang sama akan ditolak.

Isi run-dir:
- `archive.json`;
- `iter_XXX/{targets.json, resize_*.jsonl, sims.jsonl, examples.jsonl, summary.jsonl}`;
- `eval_*/`;
- `ckpt/iter_XXX/last.pt`;
- `selfplay_frontier.jsonl`;
- log per fase (`resize.log`, `selfplay.log`, `train.log`).

## Hal yang perlu diketahui

1. **Gate sering menolak di awal.** Pada smoke, training 50 step selalu ditolak. Evaluasi 2 spec × 150 simulasi sangat berisik: F0 sendiri lulus H10 di satu smoke dan gagal di smoke lain. Untuk run penuh, pakai default (4 spec, 400 simulasi, 1000 step).
2. **Kapasitas lulus F0 masih rendah.** Evaluasi awal hanya lulus 1 dari 2 spec. Value head v baru dilatih dari frontier pool (warm-up), jadi kualitas pencarian di iterasi awal bergantung pada v yang masih kasar.
3. **Episode bisa macet.** Grammar AnalogToBi bisa masuk state yang tidak bisa ditutup, misalnya net internal baru saat semua pin device sudah terpakai. `az_mcts` menghentikan episode bila sisa kerja tidak turun dalam 128 token (`stall`), lalu memberinya z = 0.
4. **Episode tanpa label.** Bila anggaran simulasi habis sebelum topologi akhir disizing, z = `null` dan contohnya dibuang. Ini perilaku yang disengaja.
5. **InfoNCE F0 overfit.** Val NCE terendah 1,03 di step 4000, lalu naik ke 1,29 di step 6000. Hanya `last.pt` yang disimpan. Lihat rencana di CATATAN.md.
6. `rl/search_phase.py` memakai field `tag` (dulu `spec_id`) di `sims.jsonl`.
