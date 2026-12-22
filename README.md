# boardreplay-lab

**Differential replay** cho bài toán số hoá board game: một engine tham
chiếu cài đúng luật, 23 engine *mutant* mỗi cái bỏ hoặc sai đúng một
rule (kiểu lỗi khi biến rulebook thành code), lịch sử nước đi sinh trên
engine tham chiếu rồi phát lại trên mutant — mutant bị *phát hiện* khi
phát lại lệch nhau. Mọi xác suất phát hiện dưới chơi ngẫu nhiên hợp lệ
đều tính **chính xác** bằng DP nguyên hoá mẫu số chung trên cặp trạng
thái (tham chiếu, mutant), lịch sử phân biệt ngắn nhất bằng BFS, và tính
tương đương của mutant bằng lập luận bất biến. Thư viện chuẩn thuần.

Lấy cảm hứng từ abstract arXiv:2612.34655, *Beyond Code Generation:
Evaluating LLM Agents' Software Engineering Capabilities via Board Game
Digitization* (Wang và cộng sự; nộp 21/12/2026): BG-100 biến luật 100
board game thành Python engine, BG-DIVER sinh test hướng rule +
differential replay; model tốt nhất đạt Rule Fidelity 31,45/100,
full-suite pass 16,0% trên 9.624 hidden test, bao phủ rule 88,2% so
49,6% khám phá không hướng. Chỉ đọc abstract nên đây là **tái dựng tường
minh** ở quy mô nhỏ: một game vòng 8 ô hai người chơi, 17 rule (portal,
coin/vàng, shield, capture + extra turn, trap, dash + cooldown, lap
bonus, wall, trần năng lượng, ngưỡng kết thúc — và một *rule chết*
không bao giờ kích hoạt được), 23 mutant sai một rule.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 28 test, ~11 giây
python3 benchmarks/benchmark.py            # 8 bảng số liệu, ~3 phút
```

## Phát hiện chính (số liệu từ benchmark)

1. **Mutant thuần legality vô hình với state-replay, lộ ngay qua legal
   set.** `wall_open` (được đáp lên ô tường) và `no_cooldown` (dash hai
   lượt liên tiếp) không đổi kết quả chuyển trạng thái của bất kỳ lịch
   sử hợp lệ nào của engine tham chiếu, nên phát hiện state-only đúng
   bằng 0 ở mọi độ sâu. Nhưng nếu harness nhìn được tập nước đi hợp
   lệ, `wall_open` bị phát hiện với xác suất **1,0 ngay ply đầu tiên**
   (đối thủ đứng ô 4, nước +1 đáp tường chỉ hợp lệ phía mutant) và
   `no_cooldown` đạt 0,5501 ở 12 ply — toàn bộ khối phát hiện là loại
   `legal_set`, không một chút `state`/`illegal` nào. Hệ quả cho
   digitization: engine chỉ lộ state mà giấu legal-move API thì một lớp
   lỗi luật không thể bị test nào bắt.
2. **Hai mutant tương đương thật, và trần bao phủ < 100%.**
   `dead_rule_dropped` bỏ "+3 wall bonus" — rule không bao giờ cháy vì
   ô tường không đáp được (0/230.626 trạng thái tới được có quân trên
   ô tường). `coin_trap_order` đổi thứ tự giải quyết coin/trap — hai
   loại ô rời nhau {1,6} và {7} nên không bao giờ cùng kích hoạt. Cả
   hai có xác suất phát hiện đúng 0 và không tồn tại lịch sử phân biệt.
   Rule chết cũng kéo trần bao phủ xuống 16/17 = 94,1%: lịch sử ngẫu
   nhiên 12 ply phủ trung bình 12,18/17 rule, tối đa quan sát được là
   16. Mẫu số coverage chứa rule chết sẽ làm mọi engine trông tệ hơn
   thực tế.
3. **Test hướng rule thắng ngẫu nhiên ở ngân sách ply nhỏ hơn 4 lần.**
   Suite hướng rule (mỗi rule cháy được một lịch sử ngắn nhất làm nó
   cháy: 16 lịch sử, tổng 31 ply) phát hiện **21/23 mutant** — chỉ sót
   hai mutant tương đương, tức là tối ưu tuyệt đối; state-only được
   19/23. Ngẫu nhiên cần 120 ply (10 lịch sử × 12) mới kỳ vọng phát
   hiện 20,79/23, và không bao giờ chạm được hai mutant tương đương.
   Đây là phiên bản thu nhỏ, đo chính xác được, của khoảng cách bao
   phủ 88,2% so 49,6% trong abstract.
4. **Coverage ≠ detection: rule cháy nhưng hiệu ứng bị che.**
   Xác suất phát hiện ở 12 ply thường bằng đúng xác suất rule cháy
   (`no_portal` 0,7846 = portal cháy 0,7846) nhưng nhiều mutant thấp
   hơn rõ: `coin_before_portal` 0,5005 so portal cháy 0,7846 (vàng sau
   portal đã bị lấy trước thì thứ tự không còn quan trọng),
   `coins_worth_2` 0,8013 so coin cháy 0,9975 (coin đầu tiên là vàng
   thì hai engine đồng ý), `no_trap` 0,7812 so trap cháy 0,8581 (trap
   ở điểm 0/năng lượng 0 thì không mất gì), `end_threshold_6` 0,1542
   so game_end cháy 0,2019 (kết thúc ở ≥6 điểm thì cả hai cùng kết
   thúc). Đếm rule đã chạm qua sẽ phóng đại độ tin cậy đúng ở những
   rule có hiệu ứng phụ thuộc ngữ cảnh.
5. **Harness nhìn thấy gì quyết định bắt được gì.** Ở độ sâu 10,
   state-only: `dash_free` và `energy_cap_3` có phát hiện full-state
   0,7629/0,4551 nhưng đúng **0** dưới mọi projection board/score/
   winner — và bằng 0 ở mọi độ sâu, vì năng lượng chỉ ảnh hưởng tính
   hợp lệ của dash chứ không đổi diễn biến bàn cờ theo cùng một dãy
   nước đi, mà mutant lại luôn đủ năng lượng khi tham chiếu đủ.
   `coins_worth_2` gần như vô hình trên board (0,0388, chỉ lộ qua thời
   điểm kết thúc ván) nhưng rõ trên score (0,7420);
   `shield_not_consumed` tụt 0,3031 → 0,0819 (board) → 0,0268 (chỉ
   winner). Chỉ chấm winner cuối ván là cách chấm mù nhất.
6. **Fidelity cao không cứu full-suite pass, và sàn của nó là tỉ lệ
   mutant tương đương.** Qua 23 mutant, tỉ lệ qua một lịch sử 12 ply
   trung bình là 0,3453; tỉ lệ mutant kỳ vọng qua trọn suite tụt
   0,3453 → 0,1557 (3 lịch sử) → 0,0960 (10) → 0,0870 (100), sàn đúng
   2/23 = 0,0870 của hai mutant tương đương. Muốn phát hiện 95% bằng
   lịch sử ngẫu nhiên 12 ply: `no_portal` cần 2, `energy_cap_3` cần 4,
   `shield_ignored` cần 7, `end_threshold_6` cần 18, mutant tương
   đương cần vô hạn.
7. **Mutant kép bị che và bị nuốt (subsumption).** Ở độ sâu 9, bốn cặp
   có xác suất phát hiện đúng bằng mutant đơn mạnh hơn, thấp xa mức
   độc lập: `no_portal + coin_before_portal` 0,6922 (độc lập 0,8418),
   `no_capture + no_extra_turn` 0,5869 (0,8222),
   `shield_ignored + shield_not_consumed` 0,2655 (0,4605),
   `capture_no_score + end_threshold_6` 0,5869 (0,6270 — tới 5 điểm
   bắt buộc phải capture vì coin tối đa 3 điểm, mà capture đó đã lệch
   sẵn). Ngược lại `dash_free + no_cooldown` 0,9386 còn cao hơn mức
   độc lập 0,9316. Số lỗi trong engine không cộng dồn thành độ dễ phát
   hiện: lỗi thứ hai thường nằm trong bóng của lỗi thứ nhất.
8. **Rút gọn lịch sử thất bại bằng xoá tham lam còn xa tối ưu.**
   Lịch sử ngẫu nhiên 16 ply làm `no_portal` lệch rút từ 14,40 xuống
   trung bình 4,53 ply (tệ nhất 13) trong khi chứng nhân ngắn nhất chỉ
   1 ply; `shield_not_consumed` 16,00 → 8,47 (chứng nhân 2);
   `end_threshold_6` gần như không rút được, 9,43 → 9,37, vì xoá nước
   nào cũng phá đường tích điểm hoặc tính hợp lệ. 1-minimal không phải
   minimal, và khoảng cách lớn nhất nằm ở mutant dễ phát hiện nhất.
9. **Chứng nhân rất ngắn, phát hiện ngẫu nhiên vẫn chậm.** Mọi mutant
   không tương đương đều có lịch sử phân biệt ≤ 4 ply (đa số 1–2),
   nhưng phát hiện ngẫu nhiên ở 6 ply chỉ từ 0,0377
   (`end_threshold_6`) tới 1,0 (`wall_open`); ở 12 ply `shield_*` mới
   0,3751 và `end_threshold_6` 0,1542. Độ khó không nằm ở độ dài
   chứng nhân mà ở xác suất tiền điều kiện của rule xuất hiện dưới
   phân phối test — đúng chỗ test hướng rule thắng.

## Cấu trúc

- `boardreplay/core.py` — engine tham chiếu + 23 mutant, replay và
  phân loại lệch (legal_set/illegal/state), projection quan sát, BFS
  chứng nhân ngắn nhất và lịch sử cháy rule, DP chính xác xác suất
  phát hiện/cháy rule theo độ sâu, suite hướng rule, rút gọn lịch sử.
- `tests/test_boardreplay.py` — 28 test: luật engine, lệch đã biết,
  DP đối chiếu vét cạn mọi lịch sử ở độ sâu 6, mutant tương đương,
  suite hướng rule, tính 1-minimal của rút gọn.
- `benchmarks/benchmark.py` — 8 bảng: census mutant, coverage so
  detection, projection, loại lệch, suite hướng rule so ngẫu nhiên,
  fidelity so full-suite, mutant kép, rút gọn + số lịch sử cần.

## English summary

Differential replay for board-game digitization: a reference engine for
an 8-cell two-player ring game (17 rules, including one unreachable
"dead" rule) and 23 single-rule mutants. Exact detection probabilities
under uniform random legal play (integer DP over paired states),
shortest distinguishing histories (BFS), rule-fire probabilities,
observable projections, and a rule-directed suite. Headlines:
legality-only mutants are exactly invisible to state-only replay but
`wall_open` is caught with probability 1.0 in one ply once legal-move
sets are observable; two mutants are provably equivalent and cap rule
coverage at 16/17; a 31-ply rule-directed suite detects 21/23 mutants
(the optimum) while 120 random plies expect 20.79; coverage overstates
detection whenever a rule's effect is context-masked; compound mutants
are often subsumed by their stronger half; greedy minimisation stays
far from the shortest witness. Standard library only; 28 tests.
