Bài tập về nhà: Coding tái hiện & khắc phục suy giảm IDS

Nhiệm vụ chính: Coding để minh họa sự suy giảm của IDS tĩnh (không adaptive/continual), sau đó implement giải pháp khắc phục.
Dữ liệu: Sử dụng CIC-IDS2018 hoặc NSL-KDD với kịch bản concept drift giả lập.
Công cụ: Python (scikit-learn, scikit-multiflow, Avalanche).
Thời gian: 1–2 tuần, báo cáo 10–15 trang + code GitHub.

Bài tập về nhà - Phần 1: EDA dữ liệu để thấy kịch bản suy giảm

Nhiệm vụ EDA:
Phân tích dataset (feature distribution, class imbalance).
Giả lập concept drift: Chia dataset thành các phase (old attacks → new attacks).
Visualize: Accuracy/FPR theo thời gian (matplotlib/seaborn).
Yêu cầu: Chứng minh IDS tĩnh (e.g., Random Forest) suy giảm mạnh sau drift.
Mục tiêu: Hiểu rõ kịch bản thực tế qua dữ liệu.

Bài tập về nhà - Phần 2: Coding tái hiện sự suygiảm

Nhiệm vụ coding:
Train IDS tĩnh trên phase đầu (old data).
Test trên phase sau (new data với drift).
Đo lường: Accuracy drop, Forgetting Measure (FM).
Yêu cầu: Không dùng adaptive/continual ở phần này →
highlight catastrophic forgetting.
Mục tiêu: Thấy rõ hạn chế của IDS không thích nghi.

Bài tập về nhà - Phần 3: Implement phương pháp khắc phục

Nhiệm vụ coding:
Chọn 1 phương pháp (e.g., ARF cho adaptive hoặc GEM
cho continual).
Train/test trên cùng kịch bản drift.
So sánh metrics: AA, FM, BWT trước/sau khắc phục.
Yêu cầu: Chỉ dừng ở implement cơ bản, không mở rộng phức
tạp.
Mục tiêu: Chứng minh hiệu quả thích nghi/liên tục.

Hướng dẫn đánh giá & Tài liệu hỗ trợ

Đánh giá: EDA (30%), tái hiện suy giảm (30%), khắc phục
(40%).
Tài liệu:
Libraries: scikit-multiflow (ARF), Avalanche (GEM/SSF).
Dataset: NSL-KDD
Lời khuyên: Tập trung EDA để hiểu kịch bản trước khi code

và báo cáo "So sánh metrics: AA, FM, BWT trước/sau khắc phục."

