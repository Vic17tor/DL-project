# 專案交接文件（Handoff）

> 這是對話總結，供新對話快速接手。開新 chat 後，把這個檔案的內容貼給 AI，或讓它 `git pull` 後讀取本檔。

## 一、專案是什麼

- **課程**：DSAA 2012 Deep Learning（HKUST-GZ，Fall 2026）
- **題目**：From Sparsity to Speedup —— CIFAR-10 + AlexNet-style CNN 的神經網路剪枝
- **GitHub**：`Vic17tor/DL-project`（私有 repo，push 用 PAT）
- **截止**：報告 2026-12-11（4 頁 NeurIPS 主文，35 分）+ 影片（20 分）
- **核心 4 個 RQ**：
  - RQ1：剪枝比例 vs accuracy（剪後/微調後）
  - RQ2：同 accuracy / 同 computation 下的效率取捨（matched pairs）
  - RQ3：名義壓縮 vs 實際 latency speedup
  - RQ4：繼承權重（fine-tune）vs 隨機初始化（scratch）在相同 compact 架構上的比較

## 二、目前狀態總覽

| 版本 | 狀態 |
|---|---|
| **CPU 版** | ✅ 完成，但**已重新審查**：見下方 §2.1 |
| **CPU follow-up** | 🟡 63 個 run 已設計（`main` 分支的 `slurm/followup.slurm`），**尚未提交** |
| **GPU 版** | 🟡 裝置 bug 已修，待送 `slurm/gpu/smoke.slurm` 驗證 |
| **報告** | ❌ 尚未開始寫 |

### 2.1 2026-11-10 的審查結論（重要，優先於下文舊數字）

三份文件改變了對既有結果的解讀，**讀舊段落前先看這裡**：

| 文件 | 內容 |
|---|---|
| `REPORT_PLAN.md` | 每個 RQ 的設計／結論／延伸、邏輯鏈、**§6.2 設計不對稱登記表（D1–D11）**、§6.1 要跑的 63 個 run |
| `CONCLUSION_AUDIT.md` | **26 條主張的證據分級：A14 / B3 / C6 / D3**，以及每條的處置 |
| `RIGOR_AUDIT.md` | 程式與協議層的審查（test set 未使用、latency 協議不一致等） |

必須知道的四件事：

1. **`structured p60 FT = 0.519 ± 0.369` 這個寫法是錯的。** 分佈是雙峰（0.1002 / 0.7986 / 0.6576），
   mean±std 掩蓋了 1 個 seed 的完全崩潰。雙峰 cell 一律逐 seed 列，不報 mean。
2. **同一個 ratio 標籤不是同一個壓縮量。** unstructured p80 = 80% 權重歸零；structured p80 = **96% 參數消失**
   （每層剪 p 的通道 ⇒ 約 (1−p)² 的參數與算術）。fig1 的 x 軸要改成實測壓縮量，不能用 ratio 標籤。
3. **崩潰不是父模型的問題。** 崩潰的 seed 0 起點最好（父 0.9056、剪完 0.261）。
4. **「batch-1 的 37.5% 不是算術」目前是 D 級**——affine 擬合的截距身份從未量測，不能當 headline。

## 三、CPU 版完整結論（已鎖定，勿改）

### Dense baseline
```
val_acc = 0.9048 ± 0.0012（3 seeds，100 epochs，batch 128，lr 0.1 cosine，32 threads）
```

### 完整結果表（val_acc）

| 比例 | unstructured FT | structured FT | structured scratch |
|---|---|---|---|
| p20 | 0.902 ±0.002 | 0.900 ±0.001 | 0.902 ±0.003 |
| p40 | 0.902 ±0.002 | 0.891 ±0.003 | 0.899 ±0.001 |
| p60 | 0.902 ±0.001 | **0.519 ±0.369** ⚠️ | **0.890 ±0.004** |
| p80 | 0.696 ±0.143 | 0.789 ±0.048 | **0.862 ±0.006** |

### 核心發現（報告的 punchline）

1. **RQ3 主結論**：unstructured 名義壓縮大但 **latency 零加速**（~1.0x，因為 dense backend 對零值照算）；structured 真加速 **1.31→2.50x**（batch 1，32 threads）
2. **batch-size 效應**（figS1，supplementary）：structured speedup 隨 batch 增大而放大，batch 128 達 **11.4x**（因為進入 compute-bound）
3. **RQ4 反轉**：同 compact 架構，scratch 全面不輸，p60 大勝 37pp
4. **dying ReLU**：structured p60 繼承權重微調時 1/3 seed 崩潰（conv4 ReLU 全死，loss 卡 ln(10)=2.303）；**是 lr 0.01 太激進造成**（lr 0.001 重跑恢復到 0.866）
5. **繼承權重對 lr 極敏感**：lr 0.001→0.866 ✅、lr 0.01→dying ReLU ⚠️、lr 0.1→全部 NaN ❌
6. **matched accuracy**：同 ~90% 準確率下，structured 比 unstructured 快 1.32x

### 圖（5 張，在 outputs/figures/）
- fig1_rq1_accuracy_vs_ratio
- fig2_rq2_accuracy_latency
- fig3_rq3_speedup
- fig4_rq4_scratch_vs_ft
- figS1_speedup_vs_batchsize（supplementary）

## 四、關鍵數據定義（報告必須嚴格區分）

- **tensor parameters**：conv 權重+bias 元素數（structured 會縮小，unstructured 不變）
- **nonzero weights**：非零權重數（unstructured 會降，但不是檔案大小）
- **dense MACs**：按實際 tensor shape 算（unstructured 不變 167M）
- **nominal MACs**：只算非零連接（unstructured 名義下降）
- **FLOPs**：1 MAC = 2 FLOPs（要明示）
- **latency**：batch 1 為主指標；100 warmup + 200×10 組，取中位數
- 大綱要求：CPU latency 固定 threads；GPU 用 CUDA events

## 五、HPC 環境

- **登入**：`hpc2login.hpc.hkust-gz.edu.cn`，帳號 `dsaa2012_049`
- **conda 環境**：
  - `prune` = CPU torch 2.15.0+cpu（CPU 版用）
  - `prune-gpu` = CUDA torch 2.5.1+cu121（GPU 版用，已驗證可跑）
- **每個新終端都要**：`module load anaconda3` 然後 `source activate <env>`
- **CPU partitions**：`i64m512u`（64核）、`a128m512u`（128核）→ 訓練用 32 threads
- **GPU partitions**：`i64m1tga800u`（A800）、`i64m1tga40u`（A40）、`debug`（A40，30min 上限）
- **資料夾**：
  - `~/DL-project` = CPU 版（main 分支，凍結）
  - `~/DL-project-gpu` = GPU 版（gpu 分支）

## 六、Git 分支

```
main = CPU 版（凍結，勿再改）
gpu  = GPU 版（含 device 修正 + slurm/gpu/*.slurm + run_gpu.sh）
```

- 本機 repo 在 `C:\Users\sengh\Documents\year 3\DL\project\model`
- GPU 版在 HPC 上要 `cd ~/DL-project-gpu && git pull origin gpu` 更新

## 七、GPU 版準備狀態

### 已完成
- ✅ 獨立資料夾 `~/DL-project-gpu`（outputs 只剩 step-01 的 5 個檔案）
- ✅ conda 環境 `prune-gpu` 驗證通過（A40 上 `cuda: True`，forward OK）
- ✅ 資料 `cifar-10-batches-py` 已複製
- ✅ split/normalization 與 CPU 版一致（indices.npz、meta.json 保留）
- ✅ device 修正（3 個 bug）：
  1. `finetune.py`：unstructured mask 移到 training device
  2. `prune.apply_masks`：mask 移到 weight device
  3. `metrics.compute_macs` + `eval_pruned.py`：dummy input / device 自適應
- ✅ `run_gpu.sh` + `slurm/gpu/run_all.slurm`：一鍵跑完整流程

### 已提交排隊
- job **13623745**（`dsaa2012_0`），4 小時，A800，前面約 82 個 Priority
- 預計 **1-3 天**排到

### GPU job 排到後（run_gpu.sh 自動做）
```
test_gpu_full.py（硬閘門，失敗即 abort）
→ baseline ×3 → finetune ×24 → scratch ×12 → latency → eval → analyze → plot
```

## 八、下一步待辦（按優先級）

1. **等 GPU 排到**（1-3 天），期間去寫報告
2. **寫報告**（4 頁 NeurIPS）—— 這是 35 分大頭，最該現在做
3. GPU 結果出來後：對比 CPU/GPU 的 speedup（device-dependent 是加分發現）
4. 可選補充實驗：layer-wise activation 圖（解釋 dying ReLU，成本極低）

## 九、待解決的坑 / 注意事項

1. **🔴 `CUDA_VISIBLE_DEVICES` 與 cgroup 編號不一致**（2026-11-10，job 13661469 因此 23 秒失敗）：
   Slurm 匯出的是**實體** GPU 編號（例：`CUDA_VISIBLE_DEVICES=7`、`=5`），但 job 的 cgroup 只把分配到的那張卡暴露成 **0**。
   torch 於是去找「第 7 個」可見裝置，回報 `No CUDA GPUs are available` / `device_count=0`，而 `nvidia-smi` 一切正常。
   **修法**：所有 GPU 腳本在 `source activate` 之後加 `unset CUDA_VISIBLE_DEVICES`（已套用到 `run_gpu.sh` 與 `slurm/gpu/*.slurm`）。
   **診斷法**：`slurm/gpu/diag.slurm`——比較「CVD 照設定」與「CVD 未設」兩種情況下 `torch.cuda.device_count()`。
2. **SSH host key 變了**（2026-11-07）：連線警告 `REMOTE HOST IDENTIFICATION HAS CHANGED`，需先確認管理員是否換 key，再 `ssh-keygen -R hpc2login.hpc.hkust-gz.edu.cn` 重連
3. **torch 版本差異**：CPU 2.15 vs GPU 2.5.1，可能造成極小 accuracy 差異；GPU baseline 出來後看是否 ~0.905
4. **GPU latency 的 CUDA events 分支**：未在真 GPU 驗證過，`test_gpu_full.py` 會測
5. **報告口徑**：RQ4 是「20ep 微調 vs 100ep scratch 的實務方案比較」，不能說「繼承權重本質有害」（大綱限制）
6. **dying ReLU 是加分發現**：要當主角寫，不是藏起來

## 十、重要檔案清單

| 檔案 | 作用 |
|---|---|
| `config.py` | 所有超參數（大綱鎖死，勿 tune） |
| `data.py` | in-memory tensor 資料載入 |
| `model.py` | AlexNetCIFAR（2,254,154 參數） |
| `train.py` | 訓練迴圈 + resume + mask_fn |
| `prune.py` | unstructured/structured 剪枝 |
| `metrics.py` | 4 種指標計算 |
| `finetune.py` | 微調/scratch 入口 |
| `latency.py` | batch-1 latency 量測 |
| `eval_pruned.py` | 剪後/微調後評估 |
| `analyze.py` | 彙整分析（含 matched pairs） |
| `plot_results.py` | 5 張圖 |
| `run_gpu.sh` | GPU 一鍵流程 |
| `test_gpu_full.py` | GPU device 冒煙測試 |
| `slurm/gpu/*.slurm` | GPU 版 slurm 腳本 |

## 十一、報告寫作時要記住的原則

- 主線是「解釋 speedup gap」（不是「比較哪個剪枝好」）
- matched accuracy / matched computation 是 RQ2 硬要求（已寫進 analyze.py）
- unstructured 零加速是**發現**，不是失敗
- 所有 latency 比較必須同 device、同 threads
- 4 頁主文，不超過；圖放主文，表可進附錄
