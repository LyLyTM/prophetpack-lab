# prophetpack-lab — đóng thùng trực tuyến prophet / random-order / học từ mẫu, chính xác quy mô nhỏ

Mô phỏng chính xác quy mô nhỏ bài toán của **Optimal Online Bin
Packing under Prophet, Random-Order, and Learning-from-Samples
Models** ([arXiv:2612.34286](https://arxiv.org/abs/2612.34286), nộp
21/12/2026). Chỉ đọc abstract nên đây là **tái dựng tường minh**,
không phải tái lập bài báo. Abstract công bố: khung
Learn-and-Execute với linear grouping học cấu trúc thô từ mẫu nhỏ
đạt `OPT + o(OPT)` thùng; trong mô hình prophet (món đến từ phân
phối độc lập không đồng nhất) không thuật toán nào đạt tỉ lệ
`1 + eps` cố định dù biết hằng số moment của mỗi phân phối, nhưng
**một mẫu tiên nghiệm từ mỗi phân phối là đủ**; mô hình
adversarial-order-with-sample (mẫu ngẫu nhiên tỉ lệ `p` lộ trước)
cũng đạt `OPT + o(OPT)`; random-order và IID có tỉ lệ cạnh tranh
tối ưu đúng `1` (khẳng định tác giả công bố, chưa tái lập).

## Mô hình tái dựng

- Kích thước món là số nguyên trên dung lượng `C` (kích thước `s`
  nghĩa là `s/C` thùng). OPT tính chính xác bằng DP tập con.
  Kỳ vọng là `Fraction` chính xác bằng liệt kê mọi hiện thực /
  mọi mẫu / DP trạng thái trên đa tập tải thùng. Bảng mô phỏng có
  seed cố định được ghi rõ, đo lãng phí trên cận dưới
  `ceil(tổng/C)`.
- Quy tắc trực tuyến: Next/First/Best/Worst Fit, Harmonic.
- **slot-pack** (tái dựng Learn-and-Execute): đa tập kế hoạch (mẫu,
  có thể linear-grouping / nhân tỉ lệ) được đóng offline bằng
  First-Fit Decreasing thành thùng mẫu; mỗi món kế hoạch thành một
  *slot* ẩn danh đúng kích thước của nó. Món đến lấy slot trống nhỏ
  nhất vừa nó; không có thì Best-Fit vào thùng mẫu, rồi thùng mới.
  Thùng mẫu đã đặt chỗ tính tiền kể cả khi cuối cùng trống.
- **home-pack**: đặt chỗ theo từng món — món `i` chỉ được vào thùng
  của mẫu `i`. Ý tưởng đầu tiên ai cũng nghĩ tới; đo để thấy nó tệ.
- **mean-slot**: kế hoạch dựng từ trung bình phân phối (thông tin
  moment bậc 1, không mẫu). **linear grouping**: sắp xếp mẫu giảm
  dần, chia `G` nhóm bằng số lượng, làm tròn lên cực đại nhóm.
- Random-order / đối kháng / thứ tự tốt nhất: DP chính xác trên
  (số lượng còn lại, đa tập tải) cho Best/Worst Fit.

## Phát hiện chính (benchmark 8 bảng, ~61 giây)

- **Random-order: Best-Fit tự nó đã tiến về tỉ lệ 1, lãng phí cỡ
  căn bậc hai.** Họ `2/3+1/3` nhân bản: `E[BF]/OPT` = 1,083 →
  1,100 → 1,091 → 1,083 → 1,071 (rep 2→12), lãng phí 0,17 → 0,86
  thùng trong khi OPT 2 → 12. Họ ba kích thước `1/2+1/3+1/6` còn
  nhanh hơn: 1,061 → 1,022. Nhưng thứ tự đối kháng **không** suy
  giảm: 1,25–1,50 ở mọi quy mô, và họ `3/5+2/5` đối kháng đúng
  1,5000 mọi rep. Khoảng cách random/đối kháng là toàn bộ câu
  chuyện của mô hình. Census n=8 kích thước {1/3,1/2,2/3}: BF/OPT
  tệ nhất đúng 3/2 trên dãy, còn đa tập tệ nhất cho kỳ vọng
  random-order là 1,2500 (sáu món 1/3 + hai món 1/2).
- **Prophet đồng nhất ở quy mô nhỏ: mẫu một-món-một-mẫu thua cả
  Best-Fit mù.** n=8, họ `2/3|1/3`: BF/OPT = 1,033, mean-slot
  1,049, sample-slot 1,097, sample-home 1,208, Harmonic 1,256.
  Nhiễu mẫu ở n=8 đắt hơn thông tin nó mang; đặt chỗ theo danh
  tính từng món (home) là thảm họa nhất quán 1,15–1,23 mọi họ —
  mẫu chỉ dùng được ở mức tổng hợp, không dùng theo danh tính.
  Ngoại lệ duy nhất: họ `1|1/2`, nơi mean-slot sụp 1,280 (kế
  hoạch trung bình 3/4 đặt chỗ sai cấu trúc) và mẫu cứu về 1,063,
  trong khi BF mù đạt đúng 1,0000 vì món nguyên thùng không cần
  học gì cả.
- **Thứ tự phân phối cắn BF, không cắn kế hoạch mẫu.** Prophet
  không đồng nhất A=`2/3|1/3`, B=`1/2` chắc chắn: A-rồi-B và
  B-rồi-A BF/OPT = 1,014, nhưng xen kẽ A,B đẩy BF lên 1,086 —
  cùng đa tập phân phối, chỉ đổi thứ tự đến. Sample-slot gần như
  không đổi (1,063–1,078). Đây là chỗ mẫu mua bảo hiểm thật:
  không phải thắng BF trung bình, mà là không phụ thuộc thứ tự.
- **Cùng moment, khác bài toán.** Bốn họ cùng mean 1/2, n=8:
  `E[OPT]` chạy 4,000 (chắc chắn) → 4,340 (`1|1/3`) → 4,398
  (`3/4|1/4`) → 4,512 (`2/3|1/3`); kế hoạch mean-slot giống hệt
  nhau cho cả bốn nên tỉ lệ của nó trôi 1,000 → 1,076 theo họ mà
  nó không phân biệt được. Cặp cùng cả mean lẫn variance
  (`1/4|3/4` vs `1/6|1/2|5/6`, n=6) vẫn cho `E[OPT]` khác nhau
  3,359 vs 3,399. Minh họa hữu hạn cho tuyên bố "hằng số moment
  không đủ" của abstract.
- **AOS: mẫu chỉ thắng khi thứ tự thật sự đối kháng, và mẫu quá
  nhỏ thì hại.** Họ `2/3+1/3`, phần còn lại nhỏ-trước: p=1/8
  slot 58,6 vs BF 69,8 thùng; p=1/2 slot 32,7 vs 40,1. Nhưng
  thứ tự ngẫu nhiên/lớn-trước slot luôn thua BF, và p=1/16 ở thứ
  tự ngẫu nhiên slot 65,1 vs BF 58,8 — nhân tỉ lệ mẫu bé thổi
  nhiễu thành đặt chỗ thừa. Họ `1/2+1/3+1/6` BF đã tối ưu mọi
  thứ tự nên slot hại ở mọi p (40,5 vs 38,2 tại p=1/16). Giá trị
  của mẫu là bảo hiểm chống thứ tự xấu, phải trả phí ở thứ tự
  lành; p phải đủ lớn để phí không nuốt bảo hiểm.
- **IID: lãng phí BF dưới tuyến tính rõ rệt, Harmonic/Next-Fit
  tuyến tính.** Uniform lưới, lãng phí trên cận dưới n=60→960:
  BF 2,95 → 18,10 (9,9% → 3,7% của LB), NF 9,30 → 156,05,
  Harmonic 14,55 → 138,85. Slot-mẫu thua BF ở uniform và hai
  điểm, chỉ thắng ở họ nhỏ-nhiều n lớn (1,75 vs 8,00 tại n=960)
  nơi mẫu học được cấu trúc lớp kích thước mà BF phải tự khám
  phá. Tỉ lệ tối ưu 1 của abstract vì thế không cần thuật toán
  lạ ở các họ này — nó cần tránh các quy tắc lãng phí tuyến tính.
- **Linear grouping trong tái dựng slot này là chi phí thuần.**
  IID uniform n=480: lãng phí giảm đơn điệu theo độ mịn G và cỡ
  mẫu m, nhưng mẫu thô (không grouping) luôn tốt nhất, và ngay
  cả m=n=480 slot thô vẫn lãng phí 14,70 so BF không mẫu 12,35.
  G=1 thảm họa (~235). Grouping trong bài báo phục vụ phân tích
  và chương trình cấu hình; ghép slot ngây thơ trên kích thước
  đã làm tròn chỉ cộng thêm lãng phí làm tròn. Đây là điểm tái
  dựng lệch bài báo rõ nhất, ghi thẳng để bản sau sửa.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 -m benchmarks.bench             # 8 bảng, ~61 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact small-scale reconstruction of arXiv:2612.34286 (abstract
only). Integer item sizes over capacity C, subset-DP OPT, exact
Fraction expectations by enumerating realisations/samples and a
load-multiset DP for random/adversarial order; seeded simulations
are labelled. Findings: Best-Fit under random order already tends
to ratio 1 with square-root waste (1.100 → 1.071 on replicated
2/3+1/3) while adversarial order stays at 1.25–1.50; one-sample
slot plans lose to blind Best-Fit at n=8 (1.097 vs 1.033) and
per-item home reservation is consistently worst (1.15–1.23), but
sample plans are insensitive to distribution order, which moves
Best-Fit from 1.014 to 1.086; same-mean families have E[OPT] from
4.00 to 4.51 with an identical mean-only plan; in AOS the sample
only pays under adversarial order and tiny samples hurt; IID
Best-Fit waste is sublinear while Next-Fit/Harmonic waste is
linear; linear grouping is pure cost in this naive slot matching,
unlike its analytic role in the paper.
