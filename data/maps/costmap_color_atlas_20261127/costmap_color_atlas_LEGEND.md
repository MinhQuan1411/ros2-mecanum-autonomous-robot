# Atlas màu Costmap Studio — bản giả tưởng 2026-11-27

Bộ map này **chỉ để xem màu offline**. Không phải map thật, không áp runtime,
không gọi service reload, không gửi goal/`cmd_vel`.

## 1. Cách mở

```bash
source /opt/ros/humble/setup.bash
source ~/DoAn_XeTuHanh_ROS2/install/setup.bash
unset QT_QPA_PLATFORM
ros2 run mecanum_robot costmap_studio \
  --map /home/minhquan/maps/costmap_color_atlas_20261127/costmap_color_atlas.yaml
```

Trong cửa sổ **NAV2 COSTMAP STUDIO**:

1. Bấm **“Nạp profile/forms có sẵn cạnh map”** — chỉ đọc 2 file cạnh map; **không bấm Save/Apply**.
2. Bấm `Ctrl+P`. Cửa sổ Xem trước ghi nhãn `Bảng màu: RViz costmap (khớp file zip)`,
   không có combo để đổi (ADR-072).
3. Nhìn canvas để thấy palette `nav2-virtual-layer-main` trên polygon khép kín; nhìn ảnh preview
   để đối chiếu byte cost theo đúng schema `costmap` của RViz/file zip.

## 2. Kết luận nhanh

- Preview tra màu theo **byte cost**, không theo nguồn. Vì là một lưới cost duy nhất nên tường
  tĩnh `254` và polygon khép kín `254` **cùng RGB `(255,0,255)` purple** — đây là biểu diễn đúng
  của RViz/runtime, không phải lỗi (ADR-072).
- `253` là cyan `(0,255,255)`; `1..252` là gradient `(v,0,255-v)`; `255` là `(112,137,134)`;
  cost `0` vô sắc trong RViz nên preview RGB dùng nền xám `(232,232,232)`.
- Màu `purple/cyan` là palette **costmap chung** theo `Color Scheme: costmap` của RViz Humble;
  nó **không phải palette riêng của tường** hay của polygon.
- Trên **canvas**, polygon khép kín dùng palette `nav2-virtual-layer-main`, còn tường là PGM đen;
  circle/line/polygon mở dùng LUT chung. ADR-072 không đổi canvas, không đổi byte cost hay runtime.

## 3. Thông số map/profile

| Thứ | Giá trị |
|---|---|
| Ảnh | `costmap_color_atlas.pgm` — `1000 × 700`, P5, 8-bit |
| Kích thước thế giới | `10.0 m × 7.0 m` |
| `resolution` | `0.01 m/ô` |
| `origin` | `[0.0, 0.0, 0.0]` |
| PGM gray | trống `255`, chưa biết `140`, vật cản `0` |
| Profile | `Zip Hybrid (k=3.0, r=0.34)`, `inscribed=0.14 m` |
| Số ô cost | `0`: 543054 · `50`: 11102 · `128`: 8281 · `200`: 14071 · `253`: 39667 · `254`: 24572 · `255`: 6400 |

## 4. Bố cục và điểm mẫu đã đo

Toạ độ `(x, y)` là mét trong frame map; `(col, row)` là ô ảnh (row 0 ở trên cùng).
Cột **Preview RViz** là màu duy nhất trong cửa sổ Xem trước; cột **Canvas** là màu vẽ trên bản đồ.

| Khu vực | Điểm mẫu `(x, y)` | `(col,row)` | Cost | Preview RViz RGB | Canvas |
|---|---:|---:|---:|---|---|
| Tường tĩnh core — ngang | `(1.00, 5.67)` | `(100,133)` | `254` | `(255,0,255)` purple | PGM đen |
| Tường tĩnh inscribed | `(1.00, 5.50)` | `(100,150)` | `253` | `(0,255,255)` cyan | PGM đen |
| Unknown | `(2.60, 1.60)` | `(260,540)` | `255` | `(112,137,134)` | PGM xám |
| Polygon khép kín `254` | `(4.25, 5.95)` | `(425,105)` | `254` | `(255,0,255)` purple | magenta `(180,72,170)` |
| Polygon khép kín `253` | `(5.45, 5.95)` | `(545,105)` | `253` | `(0,255,255)` cyan | cyan `(72,252,255)` |
| Polygon khép kín `200` | `(6.65, 5.95)` | `(665,105)` | `200` | `(196,0,59)` | vàng `(252,252,170)` |
| Polygon khép kín `128` | `(7.85, 5.95)` | `(785,105)` | `128` | `(127,0,128)` | xanh lá `(72,252,170)` |
| Polygon khép kín `50` | `(9.05, 5.95)` | `(905,105)` | `50` | `(48,0,207)` | xanh dương `(36,252,255)` |
| Circle `50` | `(2.60, 4.60)` | `(260,240)` | `50` | `(48,0,207)` | **LUT chung**, không dùng palette polygon |
| Line `200` | `(7.00, 2.20)` | `(700,480)` | `200` | `(196,0,59)` | **LUT chung** |
| Polygon **mở** `200` — cạnh trên | `(4.20, 3.50)` | `(420,350)` | `200` | `(196,0,59)` | **LUT chung** |
| Polygon `254` đặt sát tường | `(1.30, 4.10)` | `(130,290)` | `254` | `(255,0,255)` purple | magenta `(180,72,170)` |

Kiểm chứng trực tiếp bằng code:

- RViz: màu tường core `254` **==** màu polygon `254` → `True` (`(255,0,255)`).
- Canvas: tường là PGM đen, polygon khép kín `254` là magenta `(180,72,170)` → khác nhau.
- Hai lớp này không ghi đè byte cost; preview và canvas chỉ là hai cách nhìn khác nhau.

## 5. Forms trong file YAML

- Polygon khép kín dùng cú pháp upstream `POLYGON((), x1 y1, ...)` → `closed=True` → dùng palette polygon trên canvas.
- `CIRCLE(...)`, `LINESTRING(...)` và `POLYGON(x y, ...)` không có `()` đầu → không dùng palette polygon.
- ID `1001..1009`, cost `254/253/200/128/50`. Không có ID trùng.

## 6. An toàn

Atlas nằm trong thư mục **mới** `/home/minhquan/maps/costmap_color_atlas_20261127/`;
không ghi đè file nào khác trong `~/maps`, không sửa `nav2_params.yaml`
(hash vẫn `a8d6ea5890a3c356ab108414f434c6f44962463ef3ce6424eed344568f0d3290`).
Runtime Nav2 vẫn **NOT VERIFIED**.
