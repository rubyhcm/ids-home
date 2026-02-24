# Mục đích tổng thể

Đây là bài tập về nhà nghiên cứu hiện tượng **Concept Drift** (trôi dạt khái niệm) trong hệ thống IDS (Intrusion Detection System - Hệ thống phát hiện xâm nhập) sử dụng dataset NSL-KDD. Notebook gồm 3 phần (nhưng hiện tại chỉ hoàn thành 2/3 phần):

## Phần 1: EDA (Exploratory Data Analysis)

**Mục tiêu:** Khám phá dữ liệu để hiểu bản chất concept drift.

- Load dữ liệu NSL-KDD - gồm 2 file: `KDDTrain+.txt` (125,973 mẫu) và `KDDTest+.txt` (22,544 mẫu), mỗi mẫu có 41 features mô tả kết nối mạng (duration, protocol, bytes, error rates...) + cột attack_type.
- Mapping attack types thành 5 category:
  - **Normal** - lưu lượng bình thường
  - **DoS** - Denial of Service (neptune, smurf, back...)
  - **Probe** - dò quét mạng (ipsweep, nmap, portsweep...)
  - **R2L** - Remote to Local (guess_passwd, ftp_write...)
  - **U2R** - User to Root (buffer_overflow, rootkit...)
- Phát hiện Class Imbalance: DoS chiếm 36.5% training, trong khi U2R chỉ có 52 mẫu, R2L chỉ 995 mẫu.
- Giả lập Concept Drift bằng cách chia dữ liệu:
  - **Phase 1 (Old Attacks):** chỉ gồm Normal + DoS (113,270 mẫu train)
  - **Phase 2 (New Attacks - DRIFT):** gồm R2L + U2R + Probe (5,231 mẫu test)
- Ý tưởng: model chỉ được học các attack "cũ", rồi bị test trên các attack "mới" chưa từng thấy.
- Preprocessing: Label Encoding cho categorical features (protocol_type, service, flag), StandardScaler cho numerical features.

## Phần 2: Tái hiện sự suy giảm của IDS tĩnh (Static IDS)

**Mục tiêu:** Chứng minh bằng code rằng một IDS tĩnh sẽ suy giảm hiệu suất khi gặp concept drift.

- Train một Random Forest (100 trees, max_depth=20) chỉ trên Phase 1 (Normal + DoS).
- Đánh giá trên Phase 1 Test: Accuracy = 89.51% - model hoạt động tốt trên dữ liệu tương tự training.
- Đánh giá trên Phase 2 Test (new attacks): Accuracy giảm xuống 84.78% - suy giảm 4.73% khi gặp attack types mới.
- Tính Forgetting Measure (FM) = 0.0473 - cho thấy mức "moderate forgetting", model không thể phân loại đúng các attack mới mà nó chưa được train.
- Visualization: biểu đồ so sánh accuracy giữa 2 phase và confusion matrix cho Phase 2.

## Phần 3: Khắc phục bằng Adaptive Random Forest (CHƯA IMPLEMENT)

Theo mục tiêu đề ra ở đầu notebook, Phần 3 sẽ implement Adaptive Random Forest để khắc phục concept drift, nhưng chưa có code trong notebook hiện tại. Notebook dừng lại ở cell 37 (tóm tắt Phần 2).

## Tóm lại

| Khía cạnh          | Chi tiết                                      |
|--------------------|-----------------------------------------------|
| Chủ đề             | Concept Drift trong IDS                       |
| Dataset            | NSL-KDD (train: 125K, test: 22K)              |
| Vấn đề chứng minh  | IDS tĩnh suy giảm khi gặp attack types mới   |
| Model tĩnh         | Random Forest (sklearn)                       |
| Kết quả            | Accuracy giảm từ 89.5% → 84.8% (FM = 0.047)  |
| Phần còn thiếu     | Phần 3 - Adaptive Random Forest chưa được code |

## Các cells đã thêm

| Section | Nội dung                                      |
|---------|-----------------------------------------------|
| 3.1     | Import thư viện river (ARF, ADWIN drift detector) |
| 3.2     | Khởi tạo ARFClassifier với 100 trees, max_depth=20, ADWIN detector |
| 3.3     | Online training trên Phase 1 (learn_one từng sample) |
| 3.4     | Đánh giá ARF trên Phase 1 Test (predict_one) |
| 3.5     | Test-then-train trên Phase 2 - điểm mấu chốt: ARF vừa predict vừa learn, theo dõi accuracy over time |
| 3.6     | Đánh giá lại ARF trên Phase 1 sau adaptive learning + tính FM |
| 3.7     | Bảng so sánh Static RF vs ARF (accuracy, FM) |
| 3.8     | 3 biểu đồ: accuracy comparison, FM comparison, learning curve |
| 3.9     | So sánh Confusion Matrix (Static vs ARF) trên Phase 2 |
| 3.10    | Kết luận toàn bài |

## Lưu ý khi chạy

- Đã cài thư viện `river==0.23.0` (thay thế cho skmultiflow cũ)
- Online training (`learn_one`) sẽ chậm hơn batch training vì xử lý từng sample - cần kiên nhẫn chờ Phase 1 training (~113K samples)

## 3 file này sinh ra trong quá trình làm việc

| File                              | Nội dung                                                                 | Tạo bởi                          |
|-----------------------------------|--------------------------------------------------------------------------|----------------------------------|
| `ids_concept_drift_NSL-KDD.ipynb` | Notebook chính, có Phần 3 mới thêm, chưa có output (cần Run All)         | File gốc + tôi thêm Phần 3      |
| `ids_concept_drift_NSL-KDD_source.ipynb` | Bản sao y hệt của file chính (backup trước khi sửa)                  | Tôi backup                       |
| `ids_concept_drift_NSL-KDD_executed.ipynb` | Notebook đã chạy xong, có đầy đủ output + biểu đồ                    | `jupyter nbconvert --execute` tạo ra |

### Tóm lại:

- `_source` và file chính hiện tại giống hệt nhau - cả hai đều là code + Phần 3 mới, chưa có output
- `_executed` là bản đã chạy xong, mở ra sẽ thấy ngay kết quả mà không cần Run All
- Bạn chỉ cần giữ 1 trong 2:
  - Giữ `ids_concept_drift_NSL-KDD.ipynb` để tự chạy lại
  - Hoặc giữ `ids_concept_drift_NSL-KDD_executed.ipynb` nếu muốn xem kết quả ngay
