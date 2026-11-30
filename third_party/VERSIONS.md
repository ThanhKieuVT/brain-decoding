# Phiên bản repo gốc

Ghi commit của mỗi repo gốc khi thêm vào `third_party/` (PLAN 1.5).

| Repo | URL | Commit | Ngày thêm | Task |
|---|---|---|---|---|
| NICE-EEG | https://github.com/eeyhsong/NICE-EEG | a7709d81af9c4971c711b03fbee4e09e01477c4b | 2026-11-09 (code đọc ngày 2026-11-06) | Giao thức trong `brain/protocols.py` |
| EEG_Image_decode (ATM) | https://github.com/dongyangli-del/EEG_Image_decode | 49cb3a20a0c1fd35fd2955f78d0e4d0f2939c70d | 2026-11-09 (code đọc ngày 2026-11-06) | Giao thức trong `brain/protocols.py`; nhánh `develop` có code viết lại, chưa đọc |
| EEG_Image_decode (ATM), bản dùng để train lại | https://github.com/dongyangli-del/EEG_Image_decode | c892f7033f84cbc24e2808a23eaedf13320a48ee | 2026-11-30 | T12. Bản sớm nhất còn trên GitHub ("Initial commit (clean history)", 22/12/2025). So với 49cb3a2, các lớp con của ATM-S chỉ khác ở `DataEmbedding`: bản này không cộng positional embedding khi `x_mark=None`; commit 61fc9c3 (24/12/2025) đổi thành luôn cộng. `ATMS_retrieval.py` và dataset giống nhau trừ đường dẫn import |
