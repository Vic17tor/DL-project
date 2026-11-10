# 實驗嚴謹性審查與外部評估摘要

> 產出日期：2026-11-10。內容分兩部分：(1) 程式與參數設定的嚴謹性審查；(2) 兩份外部評估意見的重點與我的取捨。
> 本文件是「行動依據」，不是已完成的修正。

---

# Part 1｜嚴謹性審查（Based on current code）

## 1.1 重大缺口

### 🔴 A. test set 從未被評估

**證據**
- `data.py:169` 建了 `test_loader`，但**全專案沒有任何地方使用**
- `eval_pruned.py:64` 只取 `val_loader`
- 所有 accuracy（baseline / finetune / scratch / prune_eval）都是 **validation** 數字

**為什麼嚴重**
1. 大綱 / 03：「test 只用於正式評估」；/ 08：「按固定規則評估 test」
2. 我們用 val 選 checkpoint（best_val_acc），又用 val 報結果 → 選模偏差
3. 大綱 / 04 的 matched accuracy 明確要求「按 validation 配對，**再報 test**」
4. 報告缺 held-out 數字，reviewer 必問

**修法（不需重訓）**
- 寫 `eval_test.py`：讀 `checkpoints/best_*.pt`，在 test set（10,000 張）上評估
- 輸出 `outputs/test_results.json`
- 在報告中：主表用 test，val 僅用於選模與配對

---

## 1.2 高嚴重度

### 🟠 B. `latency_batchsize.py` 協議與主協議不一致

**證據**
| 腳本 | warmup | groups | repeats |
|---|---|---|---|
| `latency.py:32-33`（主） | 100 | 10 | 200 |
| `latency_batchsize.py:27`（補充） | **50** | **5** | **100** |

大綱 / 05 規定：100 次 warm-up；每組 200 次 forward，共 10 組。

**影響**：batch-128 的 11.4x 是報告的核心數字之一，若協議不同會被質疑。

**修法**：把 `latency_batchsize.py` 預設改為 100/10/200（或報告明確標註差異）。

### 🟠 C. latency 量測沒有「輪流」

**證據**：`latency.py:96-119` 的流程是
```
量 dense（10 組 × 200 次）→ 量 unstr p20 → ... → 量 str p80
```
**不是**交替量測。

大綱 / 05：「重複輪流量 baseline 與各模型，減少時段／負載偏差」。

**影響**：若量測期間 CPU 頻率/負載漂移（例如 thermal），後量的模型系統性偏差。

**修法**：改為多輪（例如 5 輪），每輪對所有 9 個模型各量少量次數，最後取各模型中位數。

---

## 1.3 中嚴重度

### 🟡 D. CPU 與 GPU 的 torch 版本不同

| | torch |
|---|---|
| CPU 版 | 2.15.0+cpu |
| GPU 版 | 2.5.1+cu121 |

**影響**：跨 device 比較時，「device」與「函式庫版本」兩個變數同時改變。若 GPU/CPU 的 accuracy 有差異，無法乾淨歸因。

**修法**：報告 limitation 明寫；若差異 > 0.5pp，需進一步排查。

### 🟡 E. latency 只量一次 session

**影響**：沒有 run-to-run 變異資訊，無法判斷 batch-8 的 2.39 vs batch-1 的 2.51 是否為雜訊。

**修法**：重跑 2–3 次，報中位數與範圍。

### 🟡 F. CPU threads 的選擇需要說明

CPU latency 用 **32 threads**，因為實測最快（1.11ms；64 threads 會暴增到 342ms）。

**這不違反大綱**（大綱只要求「CPU 固定 threads」），但報告要寫明：
> 32 threads 為該硬體上 batch-1 forward 的最快設定；所有模型量測使用相同設定。

### 🟡 G. GPU threads=8 與 CPU threads=32 不同

**影響**：跨 device 比較多一個變數。

**可接受的解釋**：GPU 的 threads 只影響 CPU 端資料準備，不影響 GPU 計算；且 latency 量測時輸入已在 device 上。

---

## 1.4 低嚴重度（寫作時注意即可）

| # | 項目 | 處理 |
|---|---|---|
| H | batch-8 speedup（2.39）低於 batch-1（2.51），差 5% | 不要說「強烈非單調」；說「未觀察到單調關係」 |
| I | dying ReLU 診斷只有 1 個 seed（seed 0） | 明確標為 diagnostic，不可替換主結果 |
| J | RQ4 控制實驗用 lr 0.1 對繼承權重是「不適用的 recipe」 | 口徑寫成「證明兩者需要不同 recipe」，不是「繼承權重本質有害」 |
| K | val 同時用於選模與報結果 | 用 test 補足（見 A） |

---

## 1.5 修復優先順序

| 優先 | 動作 | 需重訓？ | 成本 |
|---|---|---|---|
| 1 | 寫 `eval_test.py`，補 test set 評估 | ❌ | 低（讀 checkpoint 評估） |
| 2 | `latency_batchsize` 協議改 100/10/200 | ❌ | 低（重跑幾分鐘） |
| 3 | `latency.py` 改多輪輪流量測 | ❌ | 低（重跑幾分鐘） |
| 4 | latency 重複 2–3 次 session | ❌ | 低 |
| 5 | 報告 limitation 寫 torch 版本、threads 選擇 | ❌ | 寫作 |

**以上全部不需要重新訓練。**

---

# Part 2｜外部評估意見摘要與取捨

> 來源：兩份外部 AI 評估。以下標明「我同意 / 我不同意」，避免照單全收。

## 2.1 兩份評估一致的重點（我同意）

1. **不要再擴張研究方向**（不加 dataset / pruning algorithm / loss sensitivity）
2. **現在最該做的是寫報告**
3. **dying ReLU 是「深度」的最佳素材**（把失敗變成診斷）
4. **RQ4 只能寫成「實務方案比較」**（20ep vs 100ep，非嚴格控制）
5. **不能拿 lr 0.001 的結果替換主結果**
6. **文獻不用堆數量，要批判性綜合**

## 2.2 評分預估（僅供參考，不可當目標）

| 項目 | 第一份 | 第二份（修正後） |
|---|---|---|
| 總分 | 82–88（中心 85） | Contribution 上調至 89–92 |
| Grade | B+ 至 A- | A- 至 A 潛力 |

**我的看法**：TA 對「insight」的判斷是主觀的，五項平均計算；分數預測精度有限，不應作為優化目標。**不要為了分數改研究設計。**

## 2.3 我不同意的一點：Contribution 上調的邏輯矛盾

第二份評估先舉了兩篇論文，證明「unstructured 零加速」「batch size 影響 speedup」**已被發表**，然後卻把 Contribution 從 86–89 上調到 89–92。

**這是矛盾的。** quality guide 明說：

> B = 有紮實基礎但沒有新 insights；純粹重現已知結論不足以展現高等級貢獻。

**正確定位應該是**：
> 本工作不是首次發現這些現象，而是在**統一的實驗設定**下，系統性量化 pruning strategy × batch size × 實測 latency 之間的 gap。

不要把 novelty 說成「發現」，要說成「系統性量化與統一比較」。

## 2.4 文獻定位（需實際閱讀後才能引用）

評估提到兩篇關鍵文獻，會影響我們的 novelty 定位：

| 文獻 | 已知的重疊點 | 我們要如何區分 |
|---|---|---|
| Wang et al. (2020), *Structured Pruning of Large Language Models* | 指出 unstructured pruning 在一般硬體上難以轉為加速 | 我們在 CIFAR-10 + CPU、batch-1 的統一協議下量化 |
| Campos & Zhai (2023), *To Asymmetry and Beyond* | 分析 batch size 對 inference speedup 的影響 | 我們提供完整的 batch-size 曲線與非單調證據 |

⚠️ **提交前必須實際讀過這兩篇**（大綱：引用實際讀過版本）。若未讀，不要引用。

## 2.5 它給的 benchmark 驗證清單（我同意，且已逐項檢查）

| 檢查項 | 我們的狀態 |
|---|---|
| 每個 batch size 都用同 batch 的 dense 作分母 | ✅ `latency_batchsize.py` 是這樣做的 |
| 排除 data loading | ✅ 輸入預先在 device 上 |
| CPU thread 數一致 | ✅ 32（所有模型） |
| warm-up、重複次數、統計方式一致 | ⚠️ **主協議一致，但 batch-size 腳本不一致（見 B）** |
| 報 absolute latency | ✅ |
| 報 per-sample latency | ❌ **尚未輸出** |
| 報 throughput | ❌ **尚未輸出** |

## 2.6 關於 11.4x 的定位（重要修正）

第二份評估建議把「2.5× 到 11.4×」放進 Abstract。

**我不同意把它當主要賣點**，理由：
- 大綱 / 05 明說 **batch 1 是主指標，batch 128 只能作補充，不能代替**
- Abstract 應以 **batch-1 的 2.50x** 為主，batch-size 依賴（→11.4x）作為「進一步分析」

## 2.7 第二份評估漏掉的事

1. **batch-size 協議不一致**（它自己列的檢查清單有這項，卻沒發現我們已經不一致）
2. **test set 從未評估**（最大的洞）
3. **RQ4 與 dying ReLU 在新框架中變成孤兒** —— 若整篇只談 efficiency gap，會丟掉 Depth 分數的主要來源
4. **latency 沒有輪流量測**

---

# Part 3｜需要拍板的決定

- [ ] D1. GPU job 策略：繼續等 8h job / 取消改小 task / 兩者並行
- [ ] D2. 若 GPU batch-1 speedup 很弱（<1.2x），主敘事怎麼寫
- [ ] D3. 主文放哪幾張圖（建議 fig3 + fig4，fig1 改表格）
- [ ] D4. 是否補讀 Wang (2020)、Campos & Zhai (2023)
- [ ] D5. 影片（20 分）與報告的時間分配

---

# Part 4｜行動清單

## 立即可做（不需 GPU、不需重訓）
- [ ] 寫 `eval_test.py`，補 test set 評估 ← **最高優先**
- [ ] `latency_batchsize.py` 協議改 100/10/200
- [ ] `latency.py` 改多輪輪流量測
- [ ] latency 輸出 per-sample latency + throughput
- [ ] `env.json` 在 GPU 節點重新生成
- [ ] 清理 gpu 分支裡殘留的 72 個 CPU 結果檔追蹤
- [ ] `HANDOFF.md` / 本文件 commit

## 等 GPU
- [ ] 驗證 GPU baseline val ≈ 0.905
- [ ] GPU 的 batch-1 speedup、batch-size 曲線
- [ ] GPU 上 dying ReLU 是否重現
- [ ] GPU 的 RQ4 control（lr 0.1）是否也全 NaN

## 報告
- [ ] 定 thesis：「Reducing computational complexity ≠ improving computational efficiency」
- [ ] 定位 novelty：系統性量化（非首次發現）
- [ ] Abstract（等 test/GPU 數據再定稿）
- [ ] Introduction 三層論證
- [ ] Related Work（4 篇核心 + 2 篇定位，需實際讀過）
- [ ] Method（含量測協議，寫明 threads/device/warmup）
- [ ] Results（RQ1–RQ4，主表用 test）
- [ ] Discussion（speedup gap 機制、workload/device dependence、RQ4 caveat）
- [ ] Limitations（torch 版本、threads、單架構、單資料集、dense backend）
- [ ] 附錄（完整表、dying ReLU 曲線、batch-size 全表）

## 影片
- [ ] 8–10 分鐘腳本
- [ ] Slides（≤15 頁）
- [ ] 錄製與檢查
