# Nhật ký làm việc

## 2026-11-06 – T00: dựng repo và môi trường
- Đã làm: tạo cấu trúc mục 4, `.gitignore`, env conda `braindec` (Python 3.11, phiên bản ghim trong `requirements.txt`), `logs/hardware.md`, workflow CI, test khói.
- Kết quả: `pytest -q` đạt 8/8, ruff và black sạch. Workflow CI chưa chạy thật vì repo chưa có remote.
- Sai khác so với PLAN: `.gitignore` dùng `/data/` thay vì `data/`, vì `data/` sẽ chặn cả code trong `brain/data/` và `gaze/data/`.
- Vấn đề còn lại: máy là Apple M4 16 GB, không có CUDA, ổ còn 22 GiB (dưới ngưỡng 50 GB của mục 10). T02 và T03 cần chị quyết định trước khi tải dữ liệu.
- Vấn đề còn lại: chưa có `docs/Plan_nghien_cuu_ban2.pdf` và `.claude/settings.json` (mục 6.3, chị tự thêm). Tên `scripts/queue.py` sẽ che module `queue` của Python khi chạy trực tiếp, nên cần đổi tên khi tới task đó.

## 2026-11-09 – T01, T10 (một phần), T11: code nền nhánh EEG và notebook Colab
- Đã làm: loader THINGS-EEG2 (đọc pickle, chuyển float16 theo khúc, memmap), tách validation theo concept, gán 27 category THINGS, sáu control, metric embedding và PRR có bootstrap, `bench/profile.py`, hai notebook Colab, `docs/colab_data_plan.md`.
- Kết quả: `pytest -q` đạt 29/29, ruff và black sạch. Notebook mới được kiểm tra cú pháp, chưa chạy trên Colab.
- Số đo: bản 63 kênh 250 Hz trên Hugging Face nặng 10,35 GB mỗi subject (float64); float16 còn khoảng 2,59 GB. Đọc pickle protocol 4 tốn RAM khoảng 1,1 lần kích thước mảng (đo trên máy).
- Vấn đề còn lại: trong 1.854 concept THINGS, 559 không có category và 302 có nhiều category (bảng manual), cần chị chốt cách xử lý cho shuf-w. Chưa có wrapper train NICE và ATM, chưa có metric ảnh.

## 2026-11-09 – T12 (chuẩn bị): ghi lại giao thức NICE và ATM
- Đã làm: đọc code `main` của NICE (a7709d8) và ATM (49cb3a2), ghi giao thức vào `brain/protocols.py`: cửa sổ thời gian, lần lặp, validation, đích retrieval, k-way. Đổi lưu trữ mặc định sang float32 vì code gốc đưa float32 vào model.
- Kết quả: `pytest -q` đạt 34/34.
- Phát hiện: NICE rút seed ngẫu nhiên không ghi lại, ATM không đặt seed, nên chỉ tái tạo được quy trình, không tái tạo được đúng con số. ATM cắt `times[50:]` làm mặt nạ cho trục thời gian 250 mẫu; cần kiểm tra trên file thật.
- Vấn đề còn lại: float32 cho 10 subject cần khoảng 52 GB trên Drive.

## 2026-11-29 · T12 chuẩn bị: kết quả notebook 00 trên sub-01
- Dữ liệu sub-01: train (16540, 4, 63, 250), test (200, 80, 63, 250), float32; sai số đổi kiểu lớn nhất 3,8e-6. Chuyển đổi mất khoảng 6 phút, RAM đỉnh 11,85 GB (cần High-RAM).
- `times` trong file gốc dài 300 (−0,2 đến 0,996 s) nhưng dữ liệu chỉ có 250 mẫu: code tiền xử lý NICE/ATM cắt `[..., 50:]` mà không cắt `times`. Đã sửa `open_split` để căn trục thời gian; dữ liệu ứng với 0–0,996 s. Mặt nạ của ATM giữ đủ 250 mẫu, nên NICE và ATM dùng cùng cửa sổ thời gian.
- Category (bảng manual): bỏ concept nhiều category còn 115/200 ảnh cho shuf-w. Gộp nhóm con vào nhóm cha theo quan hệ bao hàm trên toàn bộ 1.854 concept (bird, insect ⊂ animal; dessert, fruit, vegetable ⊂ food) còn 151/200. Chờ chị chọn.
- Notebook 01 trên embedding ATM công bố: top-1 29,5%; PRR two-way của shuf-w 0,42. Two-way trong cùng category dưới shuf-w thấp hơn mức ngẫu nhiên do ảnh cho tín hiệu nằm trong nhóm so sánh; chờ chị chọn cách sửa.
- Chị chốt (29/11): category dùng cách `parent` (151/200 ảnh cho shuf-w); two-way bỏ cặp (i, j) khi dự đoán j lấy từ tín hiệu của chính ảnh i (`source` trong `Condition`). Test mô phỏng: cách cũ cho dưới 0,42, cách mới về 0,50 ± 0,03. Cập nhật notebook 00 và 01.
- T12: thêm `brain/decoders/eeg_models.py` (NICE, ATM-S chép từ code gốc), `brain/decoders/train_eeg.py` (vòng train gốc, seed cố định; ATM báo cáo epoch cuối và trung bình 10 epoch cuối) và `colab/P1_EEG_02_train.ipynb`. Phát hiện: đích test "tâm concept" của NICE cần bộ ảnh THINGS đầy đủ và bước tính trung bình không có trong code công bố; tạm chấm NICE bằng ảnh đã xem, chờ chị quyết.

## 2026-11-30 · T12: kết quả train lại sub-01, seed 0
- ATM-S train lại: epoch cuối (40) top-1 21,0%, top-5 52,5%; trung bình 10 epoch cuối 21,3% / 50,5%. k-way (epoch cuối): 2-way 93,5%, 4-way 83%, 10-way 72,5%, 50-way 41%, 100-way 31%.
- Thấp hơn embedding ATM công bố của chính sub-01 (29,5% / 62,5%) khoảng 8,5 điểm top-1. Nguyên nhân chưa rõ: bản công bố chọn checkpoint theo độ chính xác test, và mới có 1 seed. Chưa kết luận.
- NICE train lại (checkpoint loss val nhỏ nhất, epoch 72; đích là ảnh đã xem): 15,5% / 42,0%. Nằm giữa số của bài NICE (13,8 / 39,5, trung bình 10 người, đích là tâm concept) và số NICE chạy lại trong bài ATM (19–21,5).
- Việc tiếp: đo top-1 từng epoch trong 10 epoch cuối (chỉ để báo cáo), chạy thêm seed 1 và 2.
- NICE seed 0 mất 29,8 phút (ước lượng ban đầu 3–10 phút). Loss val thấp nhất phẳng từ epoch 60 đến 110 (5,49–5,50), sau đó tăng: overfit. Nguyên nhân chậm: DataLoader gom từng mẫu trên CPU. Đã chuyển dữ liệu train lên GPU, giữ nguyên thứ tự batch (có test so với DataLoader cũ).
- Rà lại toàn bộ code train với code gốc. NICE khớp `nice_stand.py`. ATM-S khớp `ATMS_retrieval.py` và `eegdatasets_leaveone.py`, trừ một dòng trong `Embed.py` của commit đã dùng (49cb3a2): positional embedding luôn được cộng vào token kênh. Ở bản cũ c892f70 (12/2025, bản sớm nhất còn trên GitHub), ATM-S không có positional embedding; tác giả đổi ở commit 61fc9c3 (24/12/2025), sau khi bài báo ra. Đã kiểm tra trên code thật: với đầu vào 0, bản cũ cộng 0, bản mới cộng tới 1,0; cùng 3.202.413 tham số.
- Chị chốt (30/11): train lại ATM bằng bản c892f70. `load_atm_modules` nhận cả hai cấu trúc thư mục; notebook 02 gắn mã commit vào tên file ATM (`atmc892f70_seed0_*`), nên kết quả lần chạy với 49cb3a2 (`atm_seed0_*`, top-1 21,0%) vẫn giữ nguyên.
- Kết quả ATM-S @c892f70 (sub-01, seed 0): epoch cuối top-1 19,0%, top-5 44,0%; trung bình 10 epoch cuối 19,05% / 44,55%. k-way: 2-way 91,5%, 4-way 80%, 10-way 66,5%, 50-way 33,5%, 100-way 28,5%. Không cao hơn bản 49cb3a2 (21,0% / 52,5%), nên positional embedding không giải thích được khoảng cách với embedding công bố (29,5%). Báo nguyên trạng.
- NICE chạy lại cùng seed, cùng thứ tự batch: epoch tốt nhất vẫn là 72, top-1 17,0% (lần trước 15,5%), top-5 40,5% (lần trước 42,0%). Khác nhau do tính toán GPU không tất định. Với 200 ảnh test, sai số chuẩn của top-1 quanh 20% là khoảng 2,8 điểm, nên chênh 2 điểm giữa hai bản ATM nằm trong nhiễu.
- Top-1 theo epoch (31–40, sub-01, seed 0, chỉ để báo cáo). @49cb3a2: trung bình 21,3%, độ lệch chuẩn 2,5 điểm, thấp nhất 16,0%, cao nhất 24,5%. @c892f70: trung bình 19,05%, độ lệch chuẩn 2,1 điểm, 14,5–23,0%. Hai epoch liền nhau chênh tới 6 điểm. Chọn epoch tốt nhất trên test (như code gốc) cộng thêm khoảng 3–4 điểm so với trung bình 10 epoch cuối, chưa đủ giải thích khoảng cách tới 29,5%. Top-5 của bản 49cb3a2 cao hơn ở cả 10 epoch (47–53% so với 41,5–48,5%), nhưng mới có một seed.

## 2026-12-01 · T12: kết quả sub-01, seed 1
- ATM-S @c892f70, seed 1: epoch cuối top-1 18,0%, top-5 46,0%; trung bình 10 epoch cuối 18,35% / 47,65%. k-way (epoch cuối): 2-way 92,5%, 4-way 85,5%, 10-way 66,5%, 50-way 38,5%, 100-way 23,5%. Train ATM mất 23,3 phút.
- NICE seed 1 (checkpoint loss val nhỏ nhất, epoch 80; đích là ảnh đã xem): 14,5% / 41,5%.
- So với seed 0 (ATM 19,05% trung bình 10 epoch cuối; NICE 15,5% và 17,0% ở hai lần chạy): hai seed chênh dưới 1 điểm với ATM và 1–2,5 điểm với NICE, đều nhỏ hơn sai số chuẩn khoảng 2,8 điểm. Khoảng cách tới embedding ATM công bố (29,5%) vẫn khoảng 11 điểm, không do seed. Còn seed 2.

## 2026-12-01 · T12: kết quả sub-01, seed 2 và tổng hợp ba seed
- ATM-S @c892f70, seed 2: epoch cuối 20,0% / 47,5%; trung bình 10 epoch cuối 19,1% / 45,0%. k-way (epoch cuối): 2-way 92,5%, 4-way 82%, 10-way 64,5%, 50-way 41%, 100-way 23,5%. NICE seed 2 (epoch 88): 14,5% / 39,5%.
- Ba seed, ATM-S @c892f70: epoch cuối top-1 19,0 ± 1,0 (18,0–20,0), top-5 45,8; trung bình 10 epoch cuối top-1 18,8 ± 0,4, top-5 45,7. NICE (lần chạy đầu của mỗi seed): top-1 14,8 (14,5–15,5), top-5 41,0. ATM hơn NICE khoảng 4 điểm top-1 ở cả ba seed.
- Độ dao động giữa các seed (khoảng 1 điểm) nhỏ hơn sai số chuẩn do 200 ảnh test (khoảng 2,8 điểm). Khoảng cách tới embedding ATM công bố của sub-01 (29,5% / 62,5%) là khoảng 10,5 điểm top-1, không giải thích được bằng seed. Chọn epoch tốt nhất trên test chỉ giải thích khoảng 3–4 điểm.
- Top-1 theo epoch (31–40, ATM-S @c892f70, chỉ để báo cáo): seed 0 trung bình 19,05%, độ lệch chuẩn 2,1 điểm, cao nhất 23,0%; seed 1: 18,35%, 1,6, cao nhất 21,0%; seed 2: 19,1%, 1,1, cao nhất 20,5%. Nếu chọn epoch tốt nhất trên test như code gốc, top-1 trung bình ba seed là 21,5%, cao hơn trung bình 10 epoch cuối 1,4–4,0 điểm (trung bình 2,7). Vẫn thiếu khoảng 8 điểm so với 29,5%.
- Kiểm tra thêm (01/12) vì sao lệch số công bố, đọc bài ATM (arXiv 2403.07721) và các issue GitHub của repo ATM:
  - Issue #21, tác giả trả lời: cột trong hình chính là top-1 test cao nhất trong quá trình train (5 lần khởi tạo); bảng phụ lục (Table 8) là trung bình 10 epoch cuối (5 lần khởi tạo). Table 8: ATM-S top-1 28,64 ± 6,39 (trung bình 10 người), NICE 19,32 ± 5,33. Bài không cho số riêng của sub-01.
  - Table 8 ghi "batch size=1024"; mục B.5 nói batch 16 là lựa chọn tốt. Code gốc (cả c892f70 và 49cb3a2) mặc định `--batch_size 64`, ta dùng 64. Đây là khác biệt cấu hình chưa thử.
  - Issue #28 (mở 10/2024, đóng 01/2026): tác giả xác nhận việc bỏ qua positional embedding khi `x_mark=None` là lỗi, và bài báo mô tả có positional embedding. Như vậy bản 49cb3a2 khớp mô tả trong bài hơn; c892f70 khớp code công bố lúc đó. Chưa biết số trong bài được tạo bằng bản nào.
  - Code train của ta vẫn khớp code gốc. Khoảng lệch nhiều khả năng do cấu hình (batch size, phiên bản) và cách báo cáo, chưa thấy dấu hiệu lỗi trong code của ta. Chờ chị chọn thí nghiệm kiểm tra.
