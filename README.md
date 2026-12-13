# Universal Circuit Model — SpecCircuitModel (SCM) dan UCM-Zero

Generator op-amp yang memahami spesifikasi (spec-aware). Polanya mengikuti Universal Brain Model, dengan latent space spec–rangkaian ala CktGen. Folder ini hanya **membaca** `../AnalogToBi` dan `../graph-to-netlist`, tidak pernah mengubahnya (lihat `ucm_paths.py`). https://drive.google.com/drive/u/0/folders/1DcJYaZwtLR3O9Xjaqfv6gRK3ONgfq-ZV

Encoding dipisah menjadi dua sumbu:
1. **Cluster spec–rangkaian.** `E_spec` (batas kontinu ternormalisasi per metrik, ANY bila tidak diminta) dan `E_ckt` (sekuens bipartit) berbagi satu latent space, disejajarkan dengan InfoNCE + filter mask.
2. **Tipe rangkaian.** Embedding tipe dijumlahkan ke setiap token.

Label sebuah topologi adalah **frontier** hasil sizing dengan 3 objektif (gain, speed, power), ditambah titik pool. Bukan satu titik sizing; label satu titik itulah penyebab uji no-go di `AnalogToBi/eval/finetune_conditioned.py`.

| File | Isi |
|---|---|
| `CORE_SpecTokens.py` | Tepi level per metrik, `spec_to_levels`, `consistent`, `sample_hindsight_levels` |
| `CORE_Resources.py` | Guard RAM, batas GPU/thread, `cap_parallel_sims` (≤ 3 ngspice tanpa mengubah populasi ES), bersihkan ngspice |
| `eval/build_index.py` | `data/circuit_index.jsonl`: 2165 rangkaian, tipe, split per rangkaian, panjang |
| `eval/build_frontier_pool.py` | `data/frontier_pool.jsonl`: frontier 438 op-amp (bisa di-resume, `--limit`) |
| `Models/SCM.py` | Model (19,1M); `from_analogtobi()` menyalin bobot AnalogToBi ke G dan E_ckt |
| `SCM_Train.py` | Training (`--probe`, `--limit`, ablasi `--no-align --no-mask --scratch`), bisa di-resume |
| `SCM_Generate.py` | Spec → sampel dengan grammar AnalogToBi; validitas dan novelty; `--baseline` = AnalogToBi |
| `eval/diagnose_scm.py` | Gate F0: akurasi level, retrieval, validitas/novelty, uji sizing nyata (`--sizing`), t-SNE |
| `CORE_Reward.py` | r(T, spec) dari titik sizing T, dihitung ulang untuk spec apa pun (target value) |
| `CORE_Archive.py` | Arsip sel spec adaptif (grid 6×6×6, split, status, sampler curriculum, donor resize); satu topologi bisa mengisi banyak sel |
| `rl/az_mcts.py` | MCTS AlphaGo Zero: SCM = f(s, spec) = (p, v), grammar 6-state, p-filtering, Dirichlet |
| `rl/terminal.py` | Panen setiap simulasi beserta sizing-nya; reward terminal AnalogLite dengan cache dan anggaran |
| `rl/resize_phase.py`, `rl/selfplay_phase.py` | Fase resize (MAP-Elites) dan self-play satu iterasi |
| `rl/self_play.py` | Loop UCM-Zero: resize → self-play → ingest → train (`SCM_Train.py --az`) → gate; `--arm search` = lengan AnalogLite |
| `rl/search_phase.py` | Lengan pembanding: MCTS AnalogLite dengan prior SCM/AnalogToBi beku |
| `eval/report_rl.py` | Tabel per iterasi, cakupan, heatmap, asal pengisian sel, `--overlap` |
| `tests/` | `test_spec_tokens`, `test_scm_init`, `test_archive`, `test_reward`, `test_az_mcts` (jalankan sebagai skrip) |

Python: `~/anaconda3/envs/AnalogToBi/bin/python`. Batas hardware (GTX 1050 Ti 4 GB, RAM 8 GB): jangan jalankan sizing dan training GPU bersamaan.

Urutan:
```
python eval/build_index.py
python eval/build_frontier_pool.py
python SCM_Train.py --probe
python SCM_Train.py --steps 200 --limit 100 --out checkpoints/smoke
python SCM_Train.py --steps 6000
python eval/diagnose_scm.py --sizing
# UCM-Zero (smoke dulu, lalu run penuh)
python rl/self_play.py --run-dir runs/smoke --init checkpoints/scm/last.pt --iterations 1 --specs-per-iter 2 \
    --episodes 1 --n-sim 16 --sims-per-spec 60 --donors 1 --train-steps 50 --no-eval
python rl/self_play.py --run-dir runs/zero_warm --init checkpoints/scm/last.pt
python eval/report_rl.py --run-dir runs/zero_warm
```
