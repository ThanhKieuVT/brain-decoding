# Đọc hiểu Project 1: decoder não sang ảnh dựa vào não bao nhiêu

Trang này giúp chị nắm lại project trong khoảng 15 phút. Chi tiết nằm ở các file khác, có ghi ở cuối trang.

## Từ ngữ dùng trong trang

| Từ | Nghĩa trong project |
|---|---|
| decoder | Model nhận tín hiệu não (EEG hoặc fMRI) và trả về embedding hoặc ảnh |
| embedding | Vector đặc trưng của ảnh, ở đây là không gian CLIP |
| prior | Những gì model sinh ảnh hoặc dữ liệu train đã "biết sẵn", không đến từ não |
| control | Phép thay tín hiệu não thật bằng tín hiệu giả để xem kết quả tụt bao nhiêu |
| shuffle | Lấy tín hiệu não của ảnh khác ghép vào ảnh này |
| two-way | Metric: embedding dự đoán có gần ảnh đúng hơn một ảnh khác không. Ngẫu nhiên là 50% |
| top-k | Metric: ảnh đúng có nằm trong k ảnh gần nhất không |
| PRR | Prior Reliance Ratio, tỉ lệ điểm còn giữ được khi không có tín hiệu não đúng |

## Câu hỏi của project

Các bài giải mã ảnh từ não (MindEye2, ATM, NICE...) báo cáo điểm rất cao. Nhưng điểm cao chưa chắc vì model đọc được não. Model có thể đoán category ("đây là con chó") rồi để prior vẽ phần còn lại.

Project hỏi: **nếu bỏ hoặc làm hỏng tín hiệu não, điểm còn lại bao nhiêu?** Phần điểm còn lại là phần đến từ prior, không đến từ não.

## Cách đo

Với mỗi decoder đã train xong, ta giữ nguyên model và chỉ thay đầu vào:

| Control | Thay đầu vào bằng | Câu hỏi nó trả lời |
|---|---|---|
| real | Tín hiệu thật | Điểm gốc |
| shuf-w | Tín hiệu của ảnh khác **cùng** category | Chỉ biết category thì được bao nhiêu điểm |
| shuf-x | Tín hiệu của ảnh khác **khác** category | Tín hiệu sai hoàn toàn thì còn bao nhiêu |
| null-0, null-g | Toàn số 0, hoặc nhiễu Gauss | Không có não thì model trả về gì |
| pca-k | Tín hiệu chỉ giữ k thành phần chính | Cần bao nhiêu thông tin não là đủ |
| nn-train | Ảnh train gần nhất với dự đoán | Model có đang "tra cứu" ảnh train không |

Sau đó tính PRR cho từng control:

```
PRR = (điểm control − điểm ngẫu nhiên) / (điểm real − điểm ngẫu nhiên)
```

- PRR gần 0: control làm mất hết điểm, nghĩa là decoder dựa vào não.
- PRR gần 1: bỏ não đi mà điểm vẫn gần như cũ, nghĩa là decoder dựa vào prior.
- PRR của shuf-w cao: decoder chủ yếu đọc được category, chưa đọc được chi tiết của ảnh.

Mọi con số đều có khoảng tin cậy bootstrap theo ảnh.

## Hai tầng đánh giá

- **Tầng 1, trên embedding.** Rẻ, chạy cho mọi decoder, mọi người, mọi control. Đây là phần chính.
- **Tầng 2, trên ảnh sinh ra.** Đắt vì phải chạy diffusion. Chỉ chạy trên một tập ảnh nhỏ cố định.

## Dữ liệu

- **THINGS-EEG2 (đang làm).** 10 người. Train có 1.654 concept, mỗi concept 10 ảnh, mỗi ảnh xem 4 lần. Test có 200 concept, mỗi concept 1 ảnh, mỗi ảnh xem 80 lần. Decoder: NICE, ATM.
- **NSD fMRI (chưa làm).** Cần nộp đơn xin dữ liệu. Decoder dự kiến: MindEye2, MindEye1, Brain-Diffuser.

Một điểm dễ nhầm: 200 concept test **không có** trong train. Vì vậy "đoán đúng category" trên THINGS-EEG2 đã là một kỹ năng thật, và shuf-w cho biết kỹ năng này chiếm bao nhiêu phần điểm.

## Hai chế độ chạy

- **Chế độ tái hiện.** Chạy đúng quy trình của từng bài gốc để so số với bài đó. NICE và ATM xử lý khác nhau ở nhiều chỗ, bảng đối chiếu nằm ở mục 4 của `docs/colab_data_plan.md`.
- **Chế độ audit.** Mọi decoder dùng chung một quy trình: validation 74 concept tách theo concept, chọn checkpoint theo validation, seed cố định. Chỉ dùng chế độ này khi so PRR giữa các decoder.

Cả NICE và ATM đều không cố định seed. Vì vậy ta chỉ tái hiện được quy trình, không tái hiện được đúng từng con số. Cách so đúng là chạy nhiều seed rồi xem số của bài gốc có nằm trong khoảng đó không.

## Đã làm đến đâu

| Phần | Trạng thái |
|---|---|
| Code metric, bootstrap, PRR | Xong, có test |
| Code các control | Xong, mới chạy trên dữ liệu giả |
| Code đọc và chuyển đổi EEG, tách validation, gán category | Xong, chờ chị chạy notebook 00 trên Colab |
| Train lại NICE và ATM | Chưa làm, cần kết quả notebook 00 trước |
| Metric ảnh tầng 2, sinh ảnh | Chưa làm |
| Nhánh fMRI | Chưa làm, chờ NSD |

## Bản đồ code

| Thư mục hoặc file | Làm gì |
|---|---|
| `colab/P1_EEG_00_data.ipynb` | Tải và chuẩn bị dữ liệu trên Colab |
| `colab/P1_EEG_01_pipeline_check.ipynb` | Thử toàn bộ đường đi control và PRR trên embedding ATM đã công bố |
| `brain/data/` | Đọc EEG, tách validation, gán category |
| `brain/protocols.py` | Quy trình của NICE, ATM và chế độ audit |
| `brain/controls.py` | Các control |
| `brain/tier1.py` | Chạy control, xuất bảng điểm theo ảnh và bảng PRR |
| `common/metrics.py`, `common/stats.py` | Metric và thống kê |
| `bench/profile.py` | Đo thời gian và RAM |

## Nên đọc theo thứ tự nào

1. **Trang này.**
2. **`docs/colab_data_plan.md`**: dữ liệu, dung lượng, khác biệt giữa NICE và ATM, các điểm chị cần quyết định.
3. **`docs/literature_review_P1.pdf`**: bối cảnh của lĩnh vực và các bài có nguy cơ trùng, nhất là Brain-Measurable và NeuroAdapter.
4. **`PLAN.md`**: kế hoạch đầy đủ và bảng trạng thái. File này chỉ có trên máy chị, không có trên GitHub.
5. **`logs/journal.md`**: nhật ký từng phiên làm việc.
