# Handoff: Universal Circuit Model (SCM + UCM-Zero)

Status per 2026-12-14 malam (branch `spec-v2`, commit terakhir `098e63d`). Isi dokumen ini:
- apa yang sudah jadi, termasuk spec v2;
- pekerjaan yang sedang berjalan di PC lab dan langkah berikutnya;
- cara menyiapkan mesin dan menjalankan;
- hal-hal yang harus diketahui sebelum melanjutkan.

Riwayat perubahan ada di [`CATATAN.md`](CATATAN.md). Arsitektur dan daftar file ada di [`README.md`](README.md). Flowchart interaktif v2 (ID/EN, dengan tanya jawab desain) ada di https://claude.ai/artifact/TAyYAbbS9Wkv66rkf8SwSc. Salinan lama di `docs/ucm_flowchart.html` masih versi v1.

## Ringkasan satu paragraf

Generator topologi op-amp yang dikondisikan pada spesifikasi (spec-aware). Modelnya **SCM** (SpecCircuitModel), terdiri atas:
- `E_spec`: batas spec kontinu ala CktGen, ditambah token kondisi kerja dan token batas atas PM;
- `E_ckt`: encoder sekuens bipartit;
- `G`: GPT AnalogToBi ditambah soft-prompt z dan embedding tipe ala Universal Brain Model;
- head level/nilai per metrik, yang dikondisikan pada kondisi kerja;
- `value_tok_head` v(s, spec).

SCM diinisialisasi dari bobot AnalogToBi, lalu dilatih F0 (penyejajaran spec–rangkaian). Sesudah itu dilatih dengan **UCM-Zero**, yaitu loop ala AlphaGo Zero: SCM sebagai f(s, spec) = (p, v), MCTS PUCT di grammar AnalogToBi, reward dari sizing SPICE AnalogLite, dan arsip sel CVT di ruang 9 metrik. Model hanya menghasilkan topologi; ukuran transistor dicari dengan sizing ngspice dan disimpan di arsip. Latent z kontinu; sel arsip hanya pembukuan (target self-play dan ukuran cakupan).

## Spec v2 (keputusan 2026-12-14)

| Hal | Keputusan |
|---|---|
| Metrik spec (9) | AV0_dB, **GBW** (menggantikan UGB), PM, CMRR, PSRR, P_DISS, OFFSET, **SR**, **FoM** |
| FoM | GBW·CL/P_DISS dalam MHz·pF/mW; boleh diminta sebagai batas sendiri |
| SR | transient kedua, pengikut tegangan dengan step 1 V (VCM ± 0,5 V), kemiringan 10–90 %, tepi terburuk; `None` bila ayunan < 0,5 V. SR lama (step 20 mV) disimpan sebagai `SR_SS` |
| Kondisi kerja (masuk z) | VDD 1,8 / 3,3 / 5 V × CL 1 / 10 / 100 pF × RL tanpa / 1 MΩ = 18 kondisi. 5 V memakai `nfet/pfet_06v0` (L ≥ 0,6 µm), 1,8 dan 3,3 V memakai `03v3` (L ≥ 0,28 µm) |
| Noise | **bukan** metrik spec |
| PM | setiap spec op-amp **selalu** menuntut 45° ≤ PM < 90°. Spec boleh meminta batas atas lebih ketat, misalnya `"PM": {"min": 60, "max": 75}`; batas atas masuk ke `E_spec` sebagai token ke-10 (`PM_max`). Kecepatan diminta lewat SR/GBW, bukan dengan mempersempit jendela PM |
| Offset | **tanpa batas bawaan** untuk saat ini (offset yang tidak disebut = bebas) |
| Arsip | CVT-MAP-Elites di ruang 9 metrik (dinormalisasi, diarahkan lebih besar = lebih baik), terpisah per kondisi. K sel referensi per kondisi (k-means atas pool + 20 % salinan yang didorong), target = kuantil 25 % per metrik, **dibekukan** untuk perbandingan adil. Sel eksplorasi tumbuh: novelty (jarak > persentil 95 pool) dan stretch (2 anak dari sel penuh, +0,1 di 1–2 metrik), maks 192 per kondisi. Anggota = memenuhi semua batas + jendela PM. Penuh = 10 topologi unik |
| K | dipilih dari pool v2 lengkap dengan `eval/choose_k.py` (K 32/64/128, q 0,1/0,25/0,5): sekitar separuh sel referensi terbuka, biaya status < 2 juta simulasi |
| Held-out v2 | H01–H30 dari op-amp Validation, kondisi k mod 18, aturan grup A; setiap spec punya batas atas PM = PM sumber + 10°, dibulatkan ke atas, maks 90 |

Checkpoint SCM v1 **tidak kompatibel** (token kondisi, head terkondisi, `metric_emb` 10 baris). F0 wajib dilatih ulang setelah pool v2 selesai.

## Status

| Bagian | Status |
|---|---|
| Kode spec v2 + arsip CVT + jendela PM + batas atas PM | selesai, di branch `spec-v2` (`796ad50`, `2c2df9a`, `098e63d`); semua tes lulus; smoke `SCM_Train` lulus |
| Smoke UCM-Zero v2 end-to-end (laptop, checkpoint 20 step, k = 8) | lulus: arsip 144 sel, resize → selfplay → ingest → train, `report_rl` menghasilkan plot |
| **Pool v2** (`data/frontier_v2/<kondisi>.jsonl`) | **sedang berjalan di PC lab** sejak 2026-12-14 21:17. 7884 rekaman (438 × 18). Perkiraan selesai 2026-12-15 **05:00–06:00** |
| Batas level GBW, SR, FoM di `CORE_SpecTokens.EDGES` | masih sementara; disesuaikan dari kuantil pool v2 |
| Pilih K dan q | belum (menunggu pool) |
| Spec held-out v2 (`specs/heldout_v2/`) | belum dibuat (menunggu pool) |
| F0 v2 | belum (menunggu pool) |
| Run UCM-Zero v2 dan lengan pembanding | belum |

Data dan run lama (v1) masih ada: `data/frontier_pool.jsonl`, `checkpoints/scm/last.pt` v1, `results/diagnose/` v1. Semuanya hanya untuk referensi.

## Pekerjaan yang sedang berjalan di PC lab

- PC: `risetdac@10.42.0.167` (link ethernet langsung, laptop di 10.42.0.1). Login dengan SSH key. 32 core, RAM 125 GB, RTX 4070 Ti 12 GB, ngspice 44.2.
- Lingkungan: `source ~/ucm.env` (venv `~/ucm-env`, torch 2.6 + cu124, `PDK_ROOT=$HOME/pdk`, `PDK=gf180mcuD`, `OMP_NUM_THREADS=1`). Model GF180 ada di `~/pdk/gf180mcuD/libs.tech/ngspice`.
- Kode: `~/Tugas-Akhir/{AnalogToBi,graph-to-netlist,Universal_Circuit_Model}`, disalin dengan rsync (bukan git). Sinkronkan dari laptop dengan:
  ```bash
  rsync -a --exclude data --exclude checkpoints --exclude runs --exclude logs --exclude results \
      --exclude __pycache__ ./ risetdac@10.42.0.167:~/Tugas-Akhir/Universal_Circuit_Model/
  ```
- Pool: 18 proses `eval/build_frontier_pool_v2.py --conditions <c> --max-parallel 2`, satu per kondisi, berjalan dengan nohup (induk systemd, aman bila SSH diputus). Log ada di `logs/pool_v2c/cond<c>.log`. Builder bisa di-resume: jalankan perintah yang sama.
- Cek progres:
  ```bash
  ssh risetdac@10.42.0.167 'cd ~/Tugas-Akhir/Universal_Circuit_Model && wc -l data/frontier_v2/*.jsonl | tail -1; ps -eo comm,args | grep -c "^python.*build_frontier_pool_v2"'
  ```
- Data lain di PC yang tidak dipakai, disimpan untuk referensi:
  - `data/frontier_v2_pm45only/`: run pertama (1080 rekaman), sizing hanya PM ≥ 45. Dihentikan karena 32 % titik ber-PM ≥ 90. Salinan sebagian juga ada di laptop.
  - `data/frontier_v2_test_w3/`: uji bobot PM 3× (6 kondisi × 25 topologi), tidak dipakai.

## Langkah berikutnya (mulai 2026-12-15 pagi)

1. **Cek dan tarik pool v2** → verifikasi: 18 file × 438 rekaman, tanpa error di `logs/pool_v2c/`. Hitung titik sah per kondisi (AV0 > 0, 45 ≤ PM < 90) dan catat kondisi yang tipis. rsync `data/frontier_v2/` ke laptop, lalu commit.
2. **Sesuaikan `EDGES` GBW, SR, FoM** dari kuantil pool v2 → verifikasi: `tests/test_spec_tokens.py` lulus.
3. **Pilih K dan q:** `python eval/choose_k.py --k 32 64 128 --q 0.1 0.25 0.5`. Laporkan ke pengguna sebelum dipakai.
4. **Buat held-out v2:** `python eval/make_heldout_v2.py`. Cek berapa spec yang batas atas PM-nya benar-benar < 90; bila terlalu sedikit, kecilkan `PM_SLACK`.
5. **Latih ulang F0 v2 di PC:** `SCM_Train.py --steps 6000` (default `--frontier` = `data/frontier_v2/*.jsonl`). Perkiraan < 1 jam di 4070 Ti (belum diukur).
6. **Diagnosa F0:** `eval/diagnose_scm.py` (default `--heldout-dir specs/heldout_v2`), dengan `--sizing` untuk uji nyata.
7. **Smoke UCM-Zero v2 di PC** (1–2 iterasi, `--max-parallel` lebih tinggi), untuk mengukur waktu per iterasi.
8. **Run utama dan lengan pembanding**, setelah pengguna melihat hasil langkah 6–7.

## Ketergantungan di luar repo ini (penting)

Folder ini mengimpor `../AnalogToBi` dan `../graph-to-netlist` lewat `ucm_paths.py` dan tidak pernah mengubahnya. Letakkan repo ini **di samping** keduanya:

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
| `AnalogToBi/specs/heldout/H01..H30.json` (untracked) | spec held-out v1 (v2 dibuat di `specs/heldout_v2/`) |
| `AnalogToBi/eval/dataset_pool.jsonl` | sizing awal pool dan arsip |
| `AnalogToBi/checkpoints/AnalogToBi.pth` (44 MB, tidak di git) | bobot awal SCM |
| `graph-to-netlist/opamp_sizing.py` (modified) | `size_topology(..., objective=...)` alias, dipakai `rl/resize_phase.py` |

Berkas-berkas ini sudah tersalin ke PC lab.

## Lingkungan

- **Laptop:** Python 3.8, env conda `AnalogToBi` (`~/anaconda3/envs/AnalogToBi/bin/python`) dengan torch dan numpy. Python bawaan (`base`) tidak punya torch. Tidak ada pytest; tes dijalankan sebagai skrip. GTX 1050 Ti 4 GB, RAM 8 GB: jangan jalankan training GPU dan ngspice bersamaan; maksimal 3 ngspice paralel.
- **PC lab:** lihat bagian di atas. ngspice di PC dikompilasi dengan OpenMP dan mengabaikan `OMP_NUM_THREADS`. `~/.spiceinit` berisi `set num_threads=1`; tanpa itu setiap instance membuat 8 thread dan CPU kelebihan beban (load > 100). Hasil ngspice 44.2 (PC) identik dengan 42 (laptop) pada topologi yang diuji.
- Hati-hati dengan `pkill -f <pola>` lewat SSH: polanya ikut cocok dengan perintah SSH sendiri dan memutus sesi. Bunuh per PID, atau saring `comm == python`.

## Cara menjalankan

```bash
cd Universal_Circuit_Model
PY=~/anaconda3/envs/AnalogToBi/bin/python      # di PC: source ~/ucm.env (PY sudah diset)

# tes (beberapa menit, CPU)
for t in tests/test_*.py; do CUDA_VISIBLE_DEVICES= $PY $t; done

# pool v2 (di PC; satu proses per kondisi, bisa di-resume)
for c in $(seq 0 17); do nohup $PY eval/build_frontier_pool_v2.py --conditions $c --max-parallel 2 \
    > logs/pool_v2c/cond$c.log 2>&1 & done

# setelah pool selesai
$PY eval/choose_k.py --k 32 64 128 --q 0.1 0.25 0.5
$PY eval/make_heldout_v2.py
$PY SCM_Train.py --steps 6000
$PY eval/diagnose_scm.py            # tambah --sizing untuk uji kondisi nyata (ngspice)

# smoke UCM-Zero
$PY rl/self_play.py --run-dir runs/smoke --init checkpoints/scm/last.pt --iterations 1 \
    --specs-per-iter 2 --episodes 2 --n-sim 48 --sims-per-spec 150 --donors 1 --train-steps 50 \
    --eval-every 1 --eval-specs H01 H10 --k <K>

# run utama (berhenti sendiri: sel penuh semua, 3 iterasi stagnan, atau 2M simulasi)
nohup $PY -u rl/self_play.py --run-dir runs/zero_warm --init checkpoints/scm/last.pt --k <K> \
    > logs/zero_warm.log 2>&1 &
$PY eval/report_rl.py --run-dir runs/zero_warm
```

Argumen v2 di `rl/self_play.py`: `--k` (default 64), `--novelty-dist` (default dari data), `--max-explore 192`, `--jitter 0.05`, `--heldout-dir` (default `specs/heldout_v2`).

**Resume:** jalankan perintah yang sama. Status disimpan di `runs/<nama>/state.json` per fase, dan self-play di-resume per spec. Setiap run-dir dikunci (`.lock`), jadi orkestrator kedua di run-dir yang sama akan ditolak.

Isi run-dir:
- `archive.json`;
- `iter_XXX/{targets.json, resize_*.jsonl, sims.jsonl, examples.jsonl, summary.jsonl}`;
- `eval_*/`;
- `ckpt/iter_XXX/last.pt`;
- `selfplay_frontier.jsonl`;
- log per fase (`resize.log`, `selfplay.log`, `train.log`).

## Hal yang perlu diketahui

1. **PM ≥ 90 tetap ada di pool.** Sizing menuntut PM ≥ 45 secara keras, tetapi PM < 90 hanya penalti lunak (objektif rentang di spec sizing, karena gate AnalogLite hanya bisa min atau max dan AnalogToBi tidak diubah). Pada uji 150 topologi, sekitar 18 % titik terukur masih ber-PM ≥ 90, kemungkinan topologi berkutub tunggal. Titik ini disaring saat dipakai (arsip, label latih, reward).
2. **PM dan SR.** Pada pool sejauh ini korelasi PM–SR lemah (ρ = −0,24). PM ≥ 90 jelas paling lambat (median SR 0,24 V/µs), tetapi di 45–80 tidak ada tren menurun. Korelasi kuat hanya di CL 100 pF lewat GBW (ρ = −0,73).
3. **Gate sering menolak di awal.** Evaluasi 2 spec × 150 simulasi sangat berisik. Untuk run penuh, pakai default (4 spec, 400 simulasi, 1000 step).
4. **Episode bisa macet.** Grammar AnalogToBi bisa masuk state yang tidak bisa ditutup. `az_mcts` menghentikan episode bila sisa kerja tidak turun dalam 128 token (`stall`), lalu memberinya z = 0. `tests/test_az_mcts.py` menerima akhir episode seperti ini.
5. **Episode tanpa label.** Bila anggaran simulasi habis sebelum topologi akhir disizing, z = `null` dan contohnya dibuang. Ini perilaku yang disengaja.
6. **InfoNCE F0 v1 overfit** (val NCE terendah 1,03 di step 4000, 1,29 di step 6000). Perhatikan lagi saat melatih F0 v2.
7. **p-filtering** (langkah dengan p ≥ 0,99 diambil langsung) mengurangi eksplorasi bila model terlalu yakin. Pantau jumlah topologi baru per iterasi.
8. `rl/search_phase.py` memakai field `tag` (dulu `spec_id`) di `sims.jsonl`.
