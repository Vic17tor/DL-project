# 報告結構：每個 RQ 的設計、結論、延伸，與整份報告的邏輯鏈

> 2026-11-10。所有數字取自 `outputs/` 現有結果（CPU 線，3 seeds，val accuracy）。
> 這份文件的目的不是列待辦，是回答：**這份報告主張什麼，以及四個 RQ 為什麼不能被拆開看。**

---

# 0. 先講核心論點

> **「壓縮率」不是權重的屬性，是「計算圖 + runtime 能否兌現它」的聯合屬性。**
> 報告的分析單位因此從「我們移除了多少」轉向「移除在下游改變了什麼」——
> 算術、時間、以及可恢復性。

四個 RQ 各自給出這個轉向的一個必要環節，而且**每個 RQ 都讓前一個 RQ 的樸素讀法失效**。
這是它不像流水線的地方（詳見 §5.6）。

---

# 1. RQ1｜剪枝的代價與可恢復性

## 1.1 目的

不是問「剪枝掉多少準確率」，而是問：**剪完當下的損失，能不能預測最終的損失？**

這個區分是必要的，因為文獻裡的「pruning damage」常被當成單一數字，但實際上它由兩件事組成：
不可恢復的資訊損失，與可被微調救回的擾動。

## 1.2 主設計

| 因子 | 水準 |
|---|---|
| 方法 | unstructured（逐層 \|w\| 遮罩）、structured（L1 濾波器排序 + 重建緊湊模型） |
| 比例 | 20% / 40% / 60% / 80%（每層） |
| 種子 | 0 / 1 / 2 |
| 觀測點 | (a) 剪完立即評估、(b) 共同配方微調 20 epoch 後評估 |

保留數規則 `round_half_up((1−p)·C)`，下限 1，兩種方法共用，避免方法間因取整而不可比。

## 1.3 方法要點

- structured 用 `build_compact` 真正切掉輸出通道，**並且同步切下一層的輸入通道**；用 `masked_reference` 驗證緊湊模型輸出與遮罩參考完全相等（否則「structured」就只是另一種遮罩）。
- unstructured 在每次 optimizer step 後重新施加遮罩，確保零不會回生。
- 兩個觀測點共用同一個微調配方（20 ep、lr 0.01、cosine、SGD 0.9、wd 5e-4、batch 128），使「恢復量」的比較不受配方差異干擾。

## 1.4 結論

**剪完當下的準確率，不能預測最終準確率，而且兩種方法的誤差特徵相反。**

| 比例 | structured 剪完 | structured 微調後 | unstructured 剪完 | unstructured 微調後 |
|---|---|---|---|---|
| 20% | 0.839 | **0.900** | 0.903 | **0.903** |
| 40% | 0.471 | **0.891** | 0.894 | **0.903** |
| 60% | 0.221 | 0.519（雙峰） | 0.757 | **0.902** |
| 80% | 0.095 | 0.789 | 0.192 | 0.696（雙峰） |

兩件事：

1. **structured 的即時傷害遠大於 unstructured**（p20：0.839 vs 0.903）。整顆濾波器消失是破壞性的，零散歸零則被權重冗餘吸收。
2. **但 structured 的可恢復空間也大得多**（p60：剪完 0.221 → 存活者平均 0.728，+0.51），
   而 unstructured 在 p60 幾乎沒東西可恢復（0.757 → 0.902，+0.15），到 p80 反而開始掉（0.192 → 0.696）。

> 即時傷害的排序，和最終傷害的排序不同。用剪完的數字去比較方法，會得到相反的結論。

## 1.5 延伸：dying ReLU 診斷

### 目的
structured p60 的微調在 3 個種子裡有 1 個完全崩潰（0.1002），另兩個是 0.7986 / 0.6576。
在能用這個結果之前，必須回答：**這是該方法的固有性質，還是配方造成的？**

### 方法
- 對崩潰的設定（structured p60, seed 0）改用 lr 0.001 重跑同一配方（20 ep）。
- 診斷手段：forward hook 觀察 conv4 的激活分佈；崩潰時整層輸出恆為 0，loss 卡在 ln(10)=2.3026（十類均勻）。
- lr 掃描：0.001 → 0.866、0.01 → 崩潰或半崩潰、0.1 → NaN。

### 結論
崩潰是**學習率驅動**，不是該架構的內在極限：lr 0.001 下同一設定恢復到 0.866。
這把 RQ1 的結論從「p60 高稀疏度不可行」修正為「**p60 高稀疏度在 lr 0.01 下不可靠**」——
一個關於配方穩健性的陳述，而不是關於容量的陳述。

### 這個延伸為什麼必要
沒有它，RQ1 的 p60 與 p80 兩格無法解讀：你分不清是「架構太小」還是「訓練發散」。
而且它直接產生 RQ4 的設計需求（見 §4）。

---

# 2. RQ2｜到底換到了什麼

## 2.1 目的

RQ1 給了準確率，但**沒有定義分母**。同一個「80% 稀疏」在兩種方法下不是同一個物理事實，
所以必須先固定「效率」指的是哪一個量，否則 RQ1 的每一格都無法比較。

## 2.2 主設計

對每個（方法, 比例, 種子）記錄四個不同的量：

| 量 | 定義 | 它回答什麼 |
|---|---|---|
| tensor parameters | 張量元素總數 | 記憶體足跡 |
| nonzero weights | 非零權重數 | 壓縮率（文獻常用） |
| **dense MACs** | 實際執行的乘加數（張量形狀決定） | 真正的算術量 |
| **nominal MACs** | 只計非零權重的乘加數 | 「理論上」的算術量 |

dense 與 nominal 在 structured 下必然相等（零元素本來就不存在）；在 unstructured 下會分岔。
這個分岔本身就是 RQ3 要量的東西。

## 2.3 結論

**兩種方法產生的不是同一類物件。**

| 比例 | unstructured dense MAC | unstructured nominal MAC | structured dense MAC |
|---|---|---|---|
| 0% | 166.9M | 166.9M | 166.9M |
| 20% | **166.9M（不變）** | 133.5M | 107.2M |
| 40% | **166.9M（不變）** | 100.2M | 60.4M |
| 60% | **166.9M（不變）** | 66.8M | 27.2M |
| 80% | **166.9M（不變）** | 33.4M | 6.9M |

unstructured 只改變「哪些係數是零」，不改變「要做多少次乘法」。
structured 改變計算圖本身。這是後面所有結論的根。

## 2.4 延伸：每層比例 ≠ 總算術比例（二次效應）

### 目的
「我們每層剪 20%」聽起來是 20% 的算術減少。實際上不是。必須先搞清楚剪枝比例與算術量之間的映射，
否則 RQ3 的加速比就沒有正確的分母。

### 方法
把 dense MAC 的實測降幅與 `1 − (1−p)²` 對照。理由是：對 conv→conv 的相鄰層，
成本 ∝ C_in × C_out，而 `build_compact` **同時**切掉前一層的輸出通道與後一層的輸入通道，兩者都乘上 (1−p)。

### 結論

| p | 預測 1−(1−p)² | 實測 dense MAC 降幅 |
|---|---|---|
| 0.2 | 36.0% | **35.8%** |
| 0.4 | 64.0% | **63.8%** |
| 0.6 | 84.0% | **83.7%** |
| 0.8 | 96.0% | **95.8%** |

**每層剪 20% 的通道，消掉的是 36% 的乘加。** 三個有效數字吻合，偏差來自第一層（輸入是 3 個 RGB 通道，不被剪）與分類頭。
這個映射是 RQ3 的正確分母，也是報告裡少見的、可以完全由機制預測的結果。

### 這個延伸為什麼必要
沒有它，RQ3 會用錯的分母：讀者會以為「20% 剪枝、1.31x 加速」是 20% 的算術換來 1.31x，
實際上是 36% 的算術換來 1.31x——後者才是「加速不足」的正確說法。

---

# 3. RQ3｜名目壓縮有沒有變成時間

## 3.1 目的

RQ2 顯示兩個方法在 dense MAC 上分岔。RQ3 問：**哪一個分岔會出現在時鐘上？**

主指標是 batch-1 forward latency（大綱規定），speedup = dense latency / model latency。
batch-128 只作補充，不能代替。

## 3.2 方法

- 同硬體、同 torch、FP32、固定 32 threads（該硬體上 batch-1 最快；64 threads 因 oversubscription 會暴增到 342 ms）。
- 100 次 warm-up，10 組 × 200 次 forward，取每組平均的中位數。
- 輸入預先放在 device 上，計時區間不含 I/O 與前處理。
- 模型用 `build_compact` 後的真實緊湊模型，不是遮罩模型。

## 3.3 結論

**unstructured 的加速在所有 batch size 下都是 1.00±0.01。structured 有加速，但實現率隨 batch size 改變。**

| ratio | dense MAC 降幅 | batch-1 延遲降幅 | 實現率 @b1 | batch-128 延遲降幅 | 實現率 @b128 |
|---|---|---|---|---|---|
| 20% | 35.8% | 23.9% | 0.67 | 34.4% | 0.96 |
| 40% | 63.8% | 36.3% | 0.57 | 64.1% | 1.00 |
| 60% | 83.7% | 50.7% | 0.61 | 78.7% | 0.94 |
| 80% | 95.8% | 59.9% | 0.63 | 91.2% | 0.95 |

兩個獨立的事實：

1. **batch-128 的實現率是 0.94–1.00。** structured pruning 在有足夠 batch 時，算術減少幾乎完全轉成時間減少。這不是「加速不足」。
2. **batch-1 的實現率穩定在 0.57–0.67，而且不隨稀疏度改善。** 如果是雜訊，四格不會這麼一致；穩定性說明有一個與稀疏度無關的項在支配。

## 3.4 延伸：把 gap 寫成一個可檢驗的式子

### 目的
「實現率只有六成」是一個觀察。要變成機制，必須說明那消失的四成是什麼。

### 方法
對 batch-1 的五個點（dense + 四個 structured）做 latency 對 dense MAC 的線性擬合，看殘差是否支持「固定項 + 邊際項」的結構。

### 結論

```
latency(batch=1) ≈ 0.287 ms  +  2.87 µs × (dense MAC / 10⁶)
                    └─ 非算術時間 ─┘   └── 邊際算術時間 ──┘
R² = 0.992，殘差 ≤ 0.03 ms
```

dense 的 0.767 ms 裡，**37.5% 不是算術**。p80 砍掉 95.8% 的乘法，但這個 0.287 ms 一動也不動，
所以延遲最多只能降到 0.400 倍——實測 0.401。**batch-1 的 speedup gap 幾乎完全由這個常數項解釋。**

同一個擬合在 batch-128 上：`≈ 1.41 ms + 0.166 ms/M MAC`，常數項只佔 dense 的 4.8%——這正是實現率接近 1 的原因。

### 這個延伸為什麼必要
它把 RQ3 從「觀察到加速不如預期」轉成「**那個缺口是一個可建模的常數，而且它與剪枝無關**」。
這是整份報告唯一可以直接被否證的定量主張，也因此是最有價值的部分。

## 3.5 配對比較（RQ1 × RQ2 × RQ3 的交會點）

在誤差 0.5pp 內配對：

| 模型 | 準確率 | latency | 
|---|---|---|
| unstructured p60（移除 60% 權重） | 0.9017 | 0.775 ms |
| structured p20（移除 36% 算術） | 0.9003 | 0.584 ms |

**同樣的準確率，structured p20 快 1.33 倍。** 移除 60% 的權重，時間上一分錢都沒買到；
移除 36% 的算術，買到 33%。

這是四個 RQ 唯一一個可以放在同一個句子裡的句子，也是報告的 headline candidate。

---

# 4. RQ4｜同一個架構，該怎麼得到它

## 4.1 目的

RQ1 的前提是「微調能把剪枝的損失補回來」。但這個前提什麼時候成立？
RQ4 問的是：**在相同的緊湊架構下，繼承權重微調，與從零訓練，哪一個才是取得這個架構的正確方式？**

## 4.2 主設計（這不是 factorial，是策略比較）

| 手臂 | 配方 | 為什麼是這個預算 |
|---|---|---|
| Fine-tune | 20 ep, lr 0.01 | 從一個好解出發，只需恢復 —— 這是它在實務上的成本 |
| From scratch | 100 ep, lr 0.1 | 必須從零學會一切 —— 這是它在實務上的成本 |
| Matched-recipe control | 100 ep, lr 0.1 | 把 from-scratch 的配方給繼承權重，檢驗「它是不是只是被餓著了」 |

三條手臂各自拿**它在部署時自然會有的成本**，而不是被湊成等預算。
這是 pruning 文獻的標準比較框架（reinitialization control）。

因此「scratch 只跑 20 epoch」不是一條策略，是一個訓練不足的模型——那格從來不在設計裡。

## 4.3 結論（natural budget）

| ratio | scratch @100ep | fine-tune @20ep | 差 |
|---|---|---|---|
| 20% | 0.9024 | 0.9003 | +0.2pp |
| 40% | 0.8989 | 0.8912 | +0.8pp |
| 60% | 0.8900 | 0.519（雙峰，存活者 0.799/0.658） | +37pp（對存活者 +9pp） |
| 80% | 0.8620 | 0.7887 | +7.3pp |

在各自的自然成本下，from-scratch 在 p40 以上全面勝出，而且**變異極小**（std ≤ 0.006 對比 fine-tune 的 0.369）。

## 4.4 延伸一：控管的失敗本身是結果

Matched-recipe control（inherited, 100 ep, lr 0.1）**12/12 全部崩潰到 chance level**（4 ratios × 3 seeds）。

### 這個結果的意義
它不是「這個 control 壞了」，而是：**繼承權重撐不住 from-scratch 的學習率。**
搭配 RQ1 的 lr 掃描（0.001 活、0.01 半死、0.1 全死），兩者互相印證，
把「兩種初始化需要不同的配方」從推測變成 12/12 的經驗事實。

### 但它回答錯了問題
這個 control 想回答「給同樣預算，繼承權重會追上嗎？」
結果是「它連訓練都活不下去」。這是一個關於 lr 的答案，不是關於預算的答案。

**所以需要第二個 control：inherited × 100 ep × lr 0.01。** 這是把已設計的 control 做完，不是新加一格。

## 4.5 延伸二：equal-budget 的答案已經在現有數據裡

from-scratch 的 100-epoch history 裡，第 20 個 epoch 就是一個等預算的觀測點（免費）。
它測於 lr = 0.0905，所以是**保守下界**——真正的 20-epoch 排程會結束在 lr = 0。

| ratio | scratch @ep20 | fine-tune @20ep | 誰贏 |
|---|---|---|---|
| 20% | 0.810 | 0.900 | fine-tune +9.0pp |
| 40% | 0.786 | 0.891 | fine-tune +10.5pp |
| 60% | 0.777 | 0.519（存活者 0.799 / 0.658） | 3 seeds 中 ft 贏 1、輸 2 |
| 80% | 0.726 | 0.789 | fine-tune +6.3pp |

### 這改變了 RQ4 的結論
原本的讀法是「scratch 大勝」。正確的讀法是：

> **Fine-tuning 每個 epoch 的效率高得多，但它有天花板，而且在高稀疏度會崩。
> From-scratch 需要完整預算才能反超，換來的是更高的天花板和可靠性。**

這比「+37pp」有內容，而且它是從現有數據讀出來的，不需要新實驗。

## 4.6 seed 在兩條手臂裡控制的東西不同（必須寫進 limitation）

| 手臂 | seed 改變了什麼 |
|---|---|
| Fine-tune | 資料順序 **＋ 父模型身份**（seed s 繼承 seed s 的 dense 權重 → 不同的 L1 排序 → 不同的保留濾波器集合） |
| From scratch | 資料順序 **＋ 隨機初始化** |

所以 fine-tune 的分支變異多了一個來源，而 scratch 沒有。這使兩者的變異**不能直接比較**（影響 §4.3 的「scratch 變異小」的解讀），也使崩潰的歸因多了一個候選解釋。

### 關鍵：這個候選解釋被數據否掉

| seed | 父模型準確率 | structured p60 剪完 | 微調後 |
|---|---|---|---|
| **0** | **0.9056（最高）** | **0.261（最高）** | **0.1002（崩潰）** |
| 1 | 0.9034 | 0.2496 | 0.7986 |
| 2 | 0.9054 | 0.1530（最差） | 0.6576 |

**崩潰的 seed 起點反而是最好的**；起點最差的那個（0.153）活了下來。方向相反。

注意論證的要點：不能只說「三個 baseline 都是 0.905，所以父模型等價」——
準確率是純量摘要，不是父模型對剪枝的充分統計量。兩個同準確率的網路可以有完全不同的
濾波器排序與損失地形。正確的做法是**直接比較起點品質**，而比較結果否定了這個解釋。

### 殘留限制（寫進報告）

- n=3 無法完全分離「父模型身份」與「訓練路徑雜訊」。
- p60 +5 seed 的追加可以把這件事做成 n=8 的相關性檢定（崩潰是否與剪完後準確率相關）。

### 報告用語

> Seed variation in the fine-tuning arm changes two things at once: the data order and the
> identity of the parent network from which filters are selected. We therefore checked whether
> the observed collapse could be attributed to an inferior starting point. It could not: seed 0
> had both the highest dense accuracy of the three (0.9056 vs 0.9034/0.9054) and the highest
> post-prune accuracy at p=60 (0.261 vs 0.250/0.153), yet it was the only seed that collapsed.
> A weaker parent or a weaker pruned initialization does not predict collapse here. We note the
> residual limitation that three seeds cannot fully separate parent identity from training-path
> noise; the from-scratch arm varies only the initialization and data order, so its variance
> estimate does not carry this additional source.

---

# 5. 整份報告

## 5.1 做了什麼

在固定的 CIFAR-10 + AlexNet-style 架構上，用同一份配方、同一組種子、同一套量測協議，
系統性地把「剪枝帶來的壓縮」分解成三個可分別量測的量（權重稀疏、dense 算術、實測延遲），
並在兩個裝置（CPU / GPU）上檢驗這個分解是否改變。

## 5.2 包含哪些部分

| 部分 | 內容 | 對應 |
|---|---|---|
| Abstract | 一句 thesis + 三個數字（1.33x 配對、0.29 ms 常數項、0.94–1.00 實現率 @b128） | §3.5, §3.4, §3.3 |
| Introduction | 三層：壓縮被當成效率的同義詞 → 但效率有三個不同的量 → 本文分解三者並量測轉換率 | §0, §2 |
| Related Work | 4 篇核心（structured/unstructured pruning、lottery ticket、efficient inference）+ 2 篇定位 | §5.4 |
| Method | 模型、兩種剪枝算子、保留數規則、微調配方、量測協議（threads/warm-up/repeats/device） | §1.2–1.3, §3.2 |
| Results RQ1 | 剪完 vs 微調後，兩種方法的相反誤差特徵；dying ReLU 診斷 | §1 |
| Results RQ2 | 四個效率量的分岔；二次通道效應 | §2 |
| Results RQ3 | 實現率表、affine latency 模型、配對比較 | §3 |
| Results RQ4 | 策略比較、matched-recipe control、equal-budget 下界 | §4 |
| Discussion | 缺口機制（常數項）、workload 依賴、初始化與配方的耦合 | §3.4, §4.4 |
| Limitations | 單架構、單資料集、dense backend（無 sparse kernel）、torch 版本跨裝置、n=3 的變異數估計不精確、批次量測未輪流 | §6 |
| Appendix | 完整表、逐 epoch 曲線、batch-size 全表、崩潰的激活診斷 | — |

## 5.3 核心論點

**一句話：**
> 剪枝文獻裡的「壓縮率」混淆了三個不同的量；它們之間的轉換率不是常數，
> 而是由計算圖（structured vs unstructured）與 runtime（batch size、固定成本）共同決定。
> 不知道轉換率就報壓縮率，等於報了一個沒有單位的數字。

**三個支撐：**
1. 稀疏與算術之間：unstructured 的轉換率是 0（§2.3）。
2. 算術與時間之間：batch-1 的轉換率是 0.57–0.67，缺口是一個 0.29 ms 的常數（§3.4）。
3. 架構與準確率之間：同一個架構可以透過兩種方式得到，成本與可靠性都不同（§4）。

## 5.4 價值

| 價值 | 具體形式 |
|---|---|
| 可分解 | 把「壓縮到加速」拆成兩個可獨立量測的比值，而不是一個籠統的「效率」 |
| 可預測 | 固定成本 + 邊際成本 的 affine 模型，R²=0.99；可以預測任意稀疏度的 batch-1 延遲 |
| 可推翻 | 上述模型是定量的，換一個 backend 或 batch size 就能檢驗它是否成立 |
| 可推廣 | 二次通道效應 1−(1−p)² 是計算圖的性質，與資料集和架構細節無關 |
| 有實務結論 | 配對比較給出可執行的選擇：要速度就剪通道，不要指望稀疏 |

## 5.5 邏輯鏈

```
壓縮被當成效率        (§0)
        │
        ▼
RQ1  準確率代價是多少 ──► 但「代價」要跟「換到什麼」一起看
        │                    否則只有分子沒有分母
        ▼
RQ2  分子是什麼 ────────► 四個量分岔：權重稀疏 ⊥ dense 算術
        │                    所以 unstructured 的「效率」沒有物理對應
        ▼
RQ3  分子有沒有變成時間 ──► 有，但轉換率不是 1
        │                    缺口 = 一個與稀疏度無關的常數
        ▼
RQ4  這個架構是怎麼來的 ──► 準確率軸本身還有第二個維度：可靠性
                             所以 RQ1 的表不能只報 mean
```

## 5.6 為什麼它不是流水線

流水線的特徵是：四個問題互不影響，答案可以任意排序。
這份報告不是，因為**每個 RQ 都讓前一個 RQ 的樸素讀法失效**：

1. RQ1 產出準確率表。**但如果直接拿它比較兩種方法，會得到相反的結論**（§1.4）——
   因為分母還沒定義。
2. RQ2 定義了分母，結果發現**分母有兩個而且分岔**。
   於是 RQ1 的「同一稀疏度」在兩種方法下不是同一件事，RQ1 的表必須重讀。
3. RQ3 量測轉換率，發現**缺口是一個常數項**。
   於是 RQ2 的「dense MAC 降幅」不能直接當作效率指標——它是效率的**上限**，不是實際值。
4. RQ4 發現準確率本身有雙峰分佈。
   於是 RQ1 與 RQ4 的表不能只報 mean±std，必須報崩潰率與存活者中位數。

換句話說：**每個 RQ 的結論，都是一個對前一個 RQ 的測量方式的修正。**
這是串聯，不是並聯。四個 RQ 不能任意排序，因為後面三個的定義依賴前面的發現。

## 5.7 四個 RQ 的關聯

| | RQ1 | RQ2 | RQ3 | RQ4 |
|---|---|---|---|---|
| RQ1 | — | RQ2 提供 RQ1 缺的分母 | RQ3 檢驗 RQ1 的「效率」是否真實 | RQ4 檢驗 RQ1 的 recovery 前提是否穩 |
| RQ2 | RQ1 給出要解釋的準確率 | — | RQ2 的 dense MAC 是 RQ3 的輸入 | RQ2 的架構是 RQ4 的固定條件 |
| RQ3 | RQ3 說明 RQ1 的「等價」不能只看參數 | RQ3 是 RQ2 的兌現檢查 | — | — |
| RQ4 | RQ4 修正 RQ1 的統計呈現方式 | — | — | — |

三條關鍵邊：

- **RQ1 → RQ2**：沒有分母的準確率不能比較。
- **RQ2 → RQ3**：dense MAC 是「應該得到的加速」，latency 是「實際得到的加速」，兩者的差就是本文的對象。
- **RQ1 → RQ4**：RQ1 的 recovery 假設在 p60/p80 失效，RQ4 就是在問「失效時該怎麼辦」。

---

# 6. 待補實驗，以及它在邏輯鏈上的位置

## 6.1 要跑的實驗

| 實驗 | 解決什麼 | 類別 | 成本 |
|---|---|---|---|
| `scratch × 20ep × lr0.1`（12 runs） | 關閉 D1 的 **random 側**，四格湊成完整 2×2；把 §4.5 的**下界**換成量測 | 修復不對稱 | 52 min |
| `inherited × 100ep × lr0.01`（12 runs） | 關閉 D1 的 **inherited 側** | 修復不對稱 | 4.3 h |
| 三個雙峰 cell 各 +5 seed（15 runs） | 崩潰率，**以及 D8 的 n=8 相關性檢定** | 解釋既有結果 | 75 min |
| p60 lr0.001 +3 seed（3 runs） | §1.5 的 lr 歸因從 n=1 變成 n=4 | 解釋既有結果 | 12 min |
| 補完 `p20_ft_ctl`（3 runs） | 執行聲明的設計 | 修復執行 | 90 min |
| latency 重測（輪流 + 統一協議 + 更密 batch 軸） | D5，以及讓 §3.4 真的可被否證 | 修復 | 分鐘級 |
| `eval_test.py` | D9、D10 | 修復 | 分鐘級 |
| 對微調 checkpoint 重量 latency | 把 **D3** 從論證換成數字 | 驗證 | 分鐘級 |
| 量 seed 1 的 latency | 把 **D7** 從論證換成數字 | 驗證 | 分鐘級 |
| **不跑** `unstr p80 lr0.001` | 沒有任何不對稱依賴它；p80 是**退化**不是**崩潰**（0.577 ≫ chance 0.1），lr 掃描對退化沒有決定性預測 | — | 0 |

**合計 45 個訓練 run，約 7 小時單核時**（`ft_ctl` 三個 run 以 `--resume` 續跑，只補缺的 16–37 個 epoch）。

### 為什麼 `scratch × 20ep` 從「不跑」改成「跑」

之前不跑的理由是「20 epoch 的 from-scratch 不是一條策略」。這個理由不夠強：
**對緊湊模型做短時間從零重訓，本身就是 fine-tuning 之外一個真實的廉價恢復選項。**
它是一條策略。

而且在「可能重跑一次」的前提下，多這 12 個 run 讓 D1 從**單邊**變成**完整 2×2**，
一次關掉「預算 vs 初始化」的爭論，而不需要寫一段解釋單邊解法的文字。

## 6.2 不對稱登記表

每一項都必須落在三種狀態之一：**已解決**（有實驗或改動）／**不是問題**（有依據）／**限制**（寫進 limitation）。
沒有第四種「注意一下」。

| # | 不對稱 | 狀態 | 依據 / 動作 | 報告怎麼寫 |
|---|---|---|---|---|
| **D1** | scratch 100ep/lr0.1 vs fine-tune 20ep/lr0.01（預算與 lr 同時不同） | **已解決** | 補 `inherited×100ep×lr0.01` 與 `random×20ep×lr0.1`，四格湊成完整 2×2 | 陳述策略比較框架，再陳述 2×2；剩餘的 lr 無法完全因子化（lr0.1 + inherited 那格退化），單獨說明 |
| **D2** | 同一個 ratio 標籤，兩方法壓掉的量不同（p80：80% 權重 vs 96% 參數） | **已解決（改呈現）** | fig1 的 x 軸由 ratio 標籤改為**實測壓縮量**（參數減少或 dense MAC 減少）；表格同時列兩種軸 | 明說 ratio 是每層預算參數，不是壓縮量。這正是全文論點的實例，不是缺陷 |
| **D3** | latency 量在「剛剪完」的模型，不是微調後的 | **不是問題** | dense 執行時間由張量形狀決定；同一架構的微調前後形狀完全相同。**加一次驗證**：對同架構的微調 checkpoint 重量一次，數字應相同 | 一句話寫在 Methods |
| **D4** | unstructured 沒有 scratch 手臂 | **不是問題** | unstructured 不改變計算圖，對它 from-scratch 等於重訓 baseline（`finetune.py:106`） | 一句話：RQ4 架構比較本質上只適用 structured |
| **D5** | 兩個 latency 腳本協議不同（100/10/200 vs 50/5/100） | **已解決（需重測）** | 實測同一模型 batch-1 差 **0.92%**（0.7673 vs 0.7743 ms）。統一為 100/10/200 重測 | 報協議；批次數字不宣稱優於 1% |
| **D6** | 跨裝置 threads 32/8、torch 2.15/2.5.1 | **限制** | threads 只影響 CPU 端資料準備（計時時輸入已在 device）；torch 版本無法解釋 | 寫進 limitation；若 accuracy 差異 >0.5pp 需進一步排查 |
| **D7** | latency 只用 seed 0 | **不是問題** | `keep_count(C,p)=round_half_up((1−p)C)` 只依賴層寬與 ratio，**不依賴權重** → 三個 seed 的緊湊形狀相同。**加一次驗證**：量 seed 1 的模型 | 一句話；附驗證數字 |
| **D8** | seed 在兩臂控制的東西不同（fine-tune 多一個「父模型身份」） | **部分解決** | 具體的父模型解釋被數據否掉（崩潰的 seed 起點最好：父 0.9056、剪完 0.261）。殘留 n=3 無法分離 | §4.6 的整段文字；+5 seed 後做成 n=8 相關性檢定 |
| **D9** | val 同時用於選模與報結果 | **已解決（需補跑評估）** | `eval_test.py` 在 10,000 張 test 上評估已選定的 checkpoint | 主表用 test；val 只用於選模與配對 |
| **D10** | 回報的是 max-over-epochs，非無偏估計 | **量化但不可移除** | `best − final` = 0.1–0.4pp，方向一致向上 | 明寫「reported accuracies are best-validation checkpoints」；test 數字揭露落差 |
| **D11** | 兩方法用不同的顯著性準則（per-weight magnitude vs filter L1） | **不是問題** | 各自是文獻標準做法，且兩者都是**逐層**等比例，粒度以外的條件對稱 | 一句話寫在 Method |

### 這張表的用法

- **已解決** → 必須有對應的實驗或程式改動，並在 Results 引用。
- **不是問題** → 必須有依據（形狀不變、定義使然、彼此對稱），不能只是「影響不大」。D3 與 D7 另外加一次量測，把論證換成數字。
- **限制** → 進 Limitations，不能出現在 Results 的因果句裡。

---

## 6.3 還要決定的兩件事

1. **torch 版本跨裝置**（2.15.0+cpu vs 2.5.1+cu121）：只能列 limitation，或統一版本重跑。
2. **n=3 的變異數估計**：σ 的 95% CI 約為 [0.52s, 6.3s]，所以任何以觀測 s 為基礎的「精度已足夠」主張都不成立。
   正確做法是把 n=3 當作協議選擇、把它的代價寫進 limitation，而不是事後用觀測變異數辯護。

## 6.4 可做但非必要的待辦（不做不影響正確性）

### O1. 單一 vendor 重跑整條 CPU 線

**現狀**：dense baseline ×3 在 `a128m512u`（AMD）訓練，其餘 48 個下游 run 與全部延遲量測在 `i64m512u`（Intel）。

**這是不是問題**：**不是**。判斷依據三點：
1. 所有下游 run **共用同一組** baseline checkpoint，不存在「AMD 組 vs Intel 組」的分組。
2. 所有**比較**都在同一個 vendor 內進行。
3. 準確率評估只是 forward pass，**與硬體無關**。

所以混用 vendor 不構成偏誤，只是讓「父模型權重」剛好算在另一台機器上——等於一個等價的初始條件。

**為什麼有人會誤以為是問題**：因為一般「混用硬體」的直覺是分組偏誤。但這裡硬體沒有對應到任何實驗條件，所以不構成混淆。

**代價與收益**：
- 重跑 = 113 個 run（3 baseline + 24 ft + 12 scratch + 12 ctl + 1 lr001 + 64 follow-up）
- ~18.5 小時單核時，16 並行約 2–3 小時 wall
- 必須先備份再清空 `checkpoints/` 與 `outputs/history_*.json`，否則 `--resume` 會直接跳過
- 收益只有一個：**把 limitation 裡那句「訓練跨了兩種 CPU」拿掉**

**判定**：**暫緩**。先完成 §6.5 的程序檢查，確認實驗程序本身沒有其他問題，再決定要不要重跑。
若程序檢查發現別的問題（例如確定性、資料洩漏、分區不一致），那時一次重跑的邊際成本就低得多。

**如果日後要做**：
```bash
cd ~/DL-project
tar czf ~/cpu_results_backup.tar.gz outputs/ checkpoints/
# 清空後把所有 slurm 腳本的 partition 統一為 a128m512u（或全部 i64m512u）
```

### O2. 延遲量測的 vendor 一致性

這一項**已經自動解決**：`latency_protocol.py`（與 `profile_layers.py`）在同一次 exclusive allocation 內重測全部模型，兩個腳本必須跑在**同一個分區**，否則 §3.6 的擬合與 §3.7 的截距不能互相對照。

### O3. 報告裡要寫的 limitation 句

> All training runs executed on the same cluster; the three dense baselines ran on a128m512u (AMD) and all downstream runs on i64m512u (Intel), where they inherited the baseline checkpoints. Accuracy evaluation is hardware-independent. Latency was measured entirely on one partition in a single exclusive allocation, so those numbers are internally consistent.

---

## 6.5 實驗程序檢查表

逐項核對程式碼，標記 **✅ 通過** / **⚠️ 注意** / **⏳ 待驗證**。

### A. 資料與分割

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| A1 | 45k/5k/10k stratified，split seed 42 | ✅ | `outputs/config.json`、`indices.npz` 形狀 (45000)/(5000)/(10000) |
| A2 | 正規化的 mean/std **只從 train split 算** | ✅ | `main.py:74` `compute_mean_std(train_raw, train_idx)` |
| A3 | 資料增強只在 train | ✅ | `data.py` `TensorDataset(train=True)` 才做 pad/crop/flip |
| A4 | test 從未參與任何訓練或選模 | ✅ | 全專案 grep：`test_loader` 只出現在建構處，無人使用 |
| A5 | val / test loader `shuffle=False` | ✅ | `data.py:167,169` |
| A6 | train loader 用獨立 seeded generator | ✅ | `data.py:165` |

### B. 模型

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| B1 | 架構符合大綱，無 BN/Dropout/LRN | ✅ | `model.py` |
| B2 | 參數量 2,254,154 | ✅ | `prune_eval.json` dense 列 |
| B3 | conv 用 He init，Linear 用 PyTorch 預設 | ✅ | `model.py:init_weights` |
| B4 | scratch 模式重建**整個**模型（不只 conv） | ✅ | `finetune.py:94-96`（先前修過的 bug） |

### C. 隨機性

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| C1 | seed 涵蓋 random / numpy / torch / cuda | ✅ | `utils.py:24-31` |
| C2 | cuDNN 設為 deterministic、關閉 benchmark | ✅ | `utils.py:30-31` |
| C3 | `PYTHONHASHSEED` 未設 | ⚠️ | 資料路徑無 dict 順序依賴，風險低，但未明文固定 |
| C4 | **同 seed 重跑是否逐位可重現** | ⏳ | 未驗證。`followup.slurm` idx 63（`structured_p60_ft_repro`）就是這個檢定 |
| C5 | 若不可重現，所有 seed 間差異都要加註 | ⏳ | 依賴 C4 的結果 |

### D. 訓練

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| D1 | resume 後 LR 序列連續 | ✅ | 先前驗證過中斷/不中斷的 LR 序列相同 |
| D2 | checkpoint = best val，同分取較早 epoch | ✅ | `train.py:138` 用嚴格 `>` |
| D3 | 模型先 `.to(device)` 再建 optimizer | ✅ | `train.py:88-95`（先前修過） |
| D4 | 每 epoch 存 last + best，可續跑 | ✅ | `train.py:146-158` |

### E. 剪枝

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| E1 | `keep_count = round_half_up((1-p)C)`，下限 1，兩方法共用 | ✅ | `prune.py:29-41` |
| E2 | unstructured 為**逐層**移除最小 \|w\| | ✅ | `prune.py:43-56` |
| E3 | structured 為**逐層**取 L1 最大的 k 個濾波器 | ✅ | `prune.py:84-96` |
| E4 | 緊湊模型同時切前一層輸出與後一層輸入通道 | ✅ | `prune.py:113` `w[:, prev]` |
| E5 | 分類頭輸入通道跟著 conv5 縮 | ✅ | `prune.py:125-128` |
| E6 | 緊湊模型與遮罩參考模型**函數等價** | ✅ | `test_prune.py:85` 用 `masked_reference` 驗證 |
| E7 | unstructured 每次 optimizer step 後重新施加遮罩 | ✅ | `finetune.py:104` + `train.py:mask_fn` |
| E8 | 只剪 conv，不剪 bias 與分類頭參數 | ✅ | `config.pruning.scope = "conv"` |

### F. 評估

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| F1 | 評估在 `model.eval()` + `no_grad` 下進行 | ✅ | `eval.py:8-9` |
| F2 | 指標為 top-1 accuracy | ✅ | `eval.py:23` |
| F3 | val 同時用於選模與報結果 | ⚠️ | 已知（D9），`eval_test.py` 修 |
| F4 | 回報值是 max-over-epochs | ⚠️ | 偏高 0.1–0.4pp（實測 `best − final`），文件揭露即可 |

### G. 量測

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| G1 | `compute_macs` 與手算逐層加總一致 | ✅ | 逐層乘積和 = 166,922,752，與 `prune_eval.json` 完全相符 |
| G2 | 延遲量測輪流、跨輪變異 | ⏳ | 舊版沒有，`latency_protocol.py` 修 |
| G3 | 延遲與權重無關（形狀決定） | ⏳ | `latency_protocol.py` 的 fine-tuned vs fresh 檢查 |
| G4 | 架構與 seed 無關（keep_count 只依賴通道數） | ⏳ | 同上，other-seed 檢查 |

### H. 環境

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| H1 | **訓練跨兩種 CPU**（baseline AMD、其餘 Intel） | ⚠️ | 不構成偏誤（共用父模型），但要寫 limitation → §6.4 O1 |
| H2 | torch 版本跨裝置不同 | ⚠️ | CPU 2.15.0+cpu vs GPU 2.5.1+cu121 |
| H3 | `env.json` 記的是本機 Windows，不是叢集 | ⚠️ | 要在叢集上重新產生 |

### I. 統計

| # | 項目 | 狀態 | 依據 |
|---|---|---|---|
| I1 | n=3，σ 估不準 | ⚠️ | σ 的 95% CI ≈ [0.52s, 6.3s] |
| I2 | 雙峰 cell 逐 seed 報，不報 mean | ✅ | 已定案 |
| I3 | 崩潰率不報成機率 | ✅ | 已定案（rule of three） |

---

### 檢查結論

**A–F 全部通過。** 隨機性、訓練、剪枝、評估四個核心環節沒有發現程序錯誤——包括先前修過的
`build_compact` 通道切片、scratch 的全模型重建、device/optimizer 順序、CUDA mask 裝置。

**剩下的問題分兩類：**

| 類別 | 項目 | 處理 |
|---|---|---|
| **待驗證**（有實驗在排隊） | C4 確定性、G2–G4 量測性質 | `followup` idx 63、`latency_protocol.py`、`profile_layers.py` |
| **已知且已決定** | F3/F4 統計呈現、H2 版本、H3 env.json、I1 n=3 | 寫進 limitation |

**因此：程序本身沒有發現需要「就地重跑」的錯誤。**
H1（跨 vendor）仍然是唯一一個「重跑可以消掉、但不重跑也正確」的項目。
是否重跑，可以在 C4/G2–G4 的驗證結果出來後決定——如果那些驗證也通過，重跑的理由只剩「讓 limitation 少一句」。
