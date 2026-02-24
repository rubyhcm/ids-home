# Phần 3: Khắc phục Concept Drift bằng Adaptive Random Forest (ARF)

## 1. Mục tiêu

Phần 2 đã chứng minh Static IDS (Random Forest) suy giảm khi gặp concept drift (89.51% → 84.78%). Phần 3 implement **Adaptive Random Forest (ARF)** - một thuật toán online/streaming learning có khả năng tự thích nghi khi phân phối dữ liệu thay đổi.

---

## 2. Thuật toán: Adaptive Random Forest (ARF)

### 2.1 Thư viện sử dụng

- **`river`** (v0.23.0) - thư viện Python chuyên về online/streaming machine learning
- Thay thế cho `skmultiflow` (đã ngừng phát triển)

### 2.2 Cơ chế hoạt động

ARF khác Random Forest truyền thống ở 3 điểm:

| | Random Forest (sklearn) | Adaptive Random Forest (river) |
|---|---|---|
| **Cách học** | Batch learning - train 1 lần trên toàn bộ dataset | Online learning - học từng sample một (instance-incremental) |
| **Cập nhật** | Không thể cập nhật sau khi train | Liên tục cập nhật khi có data mới |
| **Xử lý drift** | Không có | ADWIN drift detector trên mỗi tree |

### 2.3 Kiến trúc ARF

```
ARF Ensemble (100 trees)
├── Tree 1
│   ├── Hoeffding Tree (online decision tree)
│   ├── ADWIN Drift Detector ──→ phát hiện drift → thay tree
│   ├── ADWIN Warning Detector ──→ cảnh báo sớm → bắt đầu train background tree
│   └── Background Learner ──→ tree dự phòng, sẵn sàng thay thế
├── Tree 2
│   ├── ...
│   └── ...
└── Tree 100
    └── ...
```

**Quy trình khi drift xảy ra:**
1. Warning Detector phát hiện dấu hiệu drift → kích hoạt Background Learner
2. Background Learner bắt đầu train trên data mới
3. Drift Detector xác nhận drift → thay tree cũ bằng Background Learner
4. Model tiếp tục predict với tree mới đã thích nghi

### 2.4 ADWIN (Adaptive Windowing)

ADWIN là drift detector được sử dụng trong ARF:
- Duy trì một cửa sổ trượt (sliding window) trên dòng dữ liệu
- Tự động phát hiện khi phân phối dữ liệu thay đổi đáng kể
- Khi phát hiện drift → thu nhỏ window, giữ lại data mới, loại bỏ data cũ

---

## 3. Cấu hình Model

```python
arf_model = forest.ARFClassifier(
    n_models=100,              # 100 trees (tương đương n_estimators)
    max_depth=20,              # Giới hạn độ sâu
    seed=42,                   # Reproducibility
    leaf_prediction="mc",      # Majority class prediction
    drift_detector=drift.ADWIN(),    # Drift detector cho mỗi tree
    warning_detector=drift.ADWIN(),  # Warning detector
)
```

---

## 4. Quy trình thực nghiệm

### 4.1 Phase 1: Online Training trên Old Attacks

- **Data**: 113,270 samples (Normal + DoS) từ KDDTrain+
- **Phương pháp**: `learn_one()` - học từng sample một
- **Thời gian**: ~900 giây (~15 phút)
- **Kết quả Phase 1 Test**: **Accuracy = 90.51%**

```
Progress: 10% (11,327/113,270) - Elapsed: 70.0s
Progress: 20% (22,654/113,270) - Elapsed: 150.7s
...
Progress: 100% (113,270/113,270) - Elapsed: 900.9s
```

### 4.2 Phase 2: Adaptive Learning trên New Attacks (Test-Then-Train)

Đây là bước quan trọng nhất - giả lập scenario thực tế:

```
Với mỗi sample trong Phase 2:
  1. PREDICT trước (test)  → ghi nhận prediction
  2. LEARN sau (train)     → cập nhật model với true label
```

- **Data**: 5,231 samples (R2L + U2R + Probe) từ KDDTest+
- **Thời gian**: ~24 giây
- **Kết quả Phase 2**: **Accuracy = 99.79%**

Learning curve cho thấy ARF thích nghi rất nhanh:
```
Progress: 10%  - Running Acc: 0.9790
Progress: 20%  - Running Acc: 0.9895
Progress: 30%  - Running Acc: 0.9930
...
Progress: 100% - Running Acc: 0.9979
```

Ngay từ 10% đầu tiên, ARF đã đạt 97.9% accuracy trên attack types chưa từng thấy.

### 4.3 Đánh giá lại Phase 1 sau Adaptive Learning

Sau khi ARF học Phase 2, kiểm tra lại trên Phase 1 (old attacks):
- **Accuracy Phase 1 (sau drift)**: **56.55%** (giảm từ 90.51%)
- **Forgetting Measure**: **0.3395** → CATASTROPHIC FORGETTING

---

## 5. Kết quả tổng hợp

### 5.1 Bảng so sánh Static RF vs Adaptive RF

| Metric | Static RF | Adaptive RF (ARF) | Nhận xét |
|--------|-----------|-------------------|----------|
| Phase 1 Accuracy (trước drift) | 89.51% | **90.51%** | ARF nhỉnh hơn nhẹ |
| Phase 2 Accuracy (new attacks) | 84.78% | **99.79%** | ARF vượt trội +15.01% |
| Phase 1 Accuracy (sau drift) | 89.51% | **56.55%** | ARF quên nghiêm trọng |
| Forgetting Measure (FM) | 0.0473 | **0.3395** | ARF: catastrophic forgetting |
| Phase 2 Improvement | baseline | **+15.01%** | Thích nghi rất tốt |

### 5.2 Phân tích Forgetting Measure

```
Static RF:   FM = 0.0473  → Moderate forgetting (mức chấp nhận được)
Adaptive RF: FM = 0.3395  → Catastrophic forgetting (mất >33% accuracy)
```

---

## 6. Phát hiện quan trọng: Stability-Plasticity Dilemma

Kết quả bộc lộ **Stability-Plasticity Dilemma** - bài toán kinh điển trong continual learning:

### 6.1 Plasticity (Khả năng thích nghi) - RAT TOT

- ARF nhanh chóng học được new attack patterns (R2L, U2R, Probe)
- Phase 2 accuracy đạt **99.79%** nhờ cơ chế test-then-train
- ADWIN drift detector phát hiện và kích hoạt cập nhật tree hiệu quả
- Ngay từ 10% data đầu tiên đã đạt 97.9%

### 6.2 Stability (Giữ kiến thức cũ) - YEU

- Sau adaptive learning Phase 2, ARF **quên** cách detect old attacks
- Phase 1 accuracy giảm từ 90.51% xuống 56.55%
- FM = 0.3395 vượt xa ngưỡng catastrophic (0.1)
- ADWIN thay thế quá nhiều tree cũ → mất kiến thức về Normal và DoS

### 6.3 Bản chất của Dilemma

```
           Plasticity cao          Stability cao
           (Thích nghi nhanh)      (Nhớ lâu)
                ◄────────────────────►
    ARF ████████████░░░░░░░░░░  Static RF

    ARF:       Phase 2 = 99.79%   Phase 1 sau = 56.55%
    Static RF: Phase 2 = 84.78%   Phase 1 sau = 89.51%
```

Không có model nào đạt cả hai mục tiêu cùng lúc - đây là trade-off cốt lõi.

---

## 7. So sánh hai cách tiếp cận

| Tiêu chí | Static RF | ARF (Online) |
|----------|-----------|--------------|
| **Uu diem** | On dinh, khong quen kien thuc cu | Thich nghi nhanh voi data moi |
| **Nhuoc diem** | Khong the hoc attack moi | Co the quen attack cu (catastrophic) |
| **Phu hop khi** | Data on dinh, it drift | Data thay doi lien tuc |
| **Thoi gian train** | ~1.4s (batch) | ~900s (online, 113K samples) |
| **Cap nhat model** | Phai retrain tu dau | Tu dong cap nhat tung sample |

---

## 8. Huong khac phuc trong thuc te

### 8.1 Experience Replay
Tron data cu khi hoc data moi de chong quen:
```python
# Khi hoc Phase 2, dinh ky replay Phase 1 samples
for new_sample in phase2_stream:
    arf_model.learn_one(new_sample)        # Hoc data moi
    old_sample = replay_buffer.sample()     # Lay 1 sample cu
    arf_model.learn_one(old_sample)         # On lai kien thuc cu
```

### 8.2 Ensemble ket hop
Giu Static RF cho old attacks + ARF cho new attacks:
```python
# Combine predictions
static_pred = static_model.predict(x)   # Chuyen gia old attacks
arf_pred = arf_model.predict_one(x)      # Chuyen gia new attacks
final_pred = weighted_vote(static_pred, arf_pred)
```

### 8.3 Periodic Retraining
Dinh ky retrain tren toan bo data (cu + moi):
```
Thang 1: Train tren data thang 1
Thang 2: Retrain tren data thang 1 + 2
Thang 3: Retrain tren data thang 1 + 2 + 3
...
```

### 8.4 Human-in-the-Loop
- Security analyst review predictions truoc khi dung lam label
- Kiem soat chat luong label de tranh model hoc sai
- Quyet dinh khi nao can cap nhat model va khi nao can giu on dinh

---

## 9. Ket luan Phan 3

ARF da chung minh duoc **kha nang thich nghi vuot troi** (+15% accuracy tren new attacks) nhung dong thoi boc lo **Stability-Plasticity Dilemma** - van de co ban cua moi he thong continual learning. Trong thuc te, mot IDS hieu qua can ket hop ca hai cach tiep can: **stability cua batch learning** va **plasticity cua online learning**, cung voi su giam sat cua con nguoi de dam bao chat luong.
