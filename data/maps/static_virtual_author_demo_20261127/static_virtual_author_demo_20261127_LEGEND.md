# Demo Static RViz + Virtual Distinct — ADR-073

**Offline Simulation — chưa xác minh với Nav2 Runtime.** Thư mục này chỉ để xem trước
trong Nav2 Costmap Studio; không gọi service, không gửi goal/`cmd_vel`, không restart
AMCL/Nav2 và không sửa `nav2_params.yaml`.

## Mở trong Studio

```bash
ros2 run mecanum_robot costmap_studio
```

Mở `static_virtual_author_demo_20261127.yaml`, bấm **Nạp profile + forms** (file
`*_costmap_profile.yaml` và `*_virtual_forms.yaml` nằm cạnh map), rồi **XEM TRƯỚC
COSTMAP** ở chế độ `Combined Costmap`.

Profile demo ghi rõ `preview_color_mode: static_rviz_virtual_distinct`. Từ ADR-074 đây cũng là
mặc định của Studio, nên map không có khóa này vẫn tách màu static/virtual như dưới đây;
`rviz_only` chỉ còn để đối chiếu file zip.

## Hai nhóm điều khiển trong tab `Costmap`

- **LỚP INFLATION TĨNH — SAU SLAM (RViz)**: `inscribed_radius_m`,
  `inflation_radius_m`, `cost_scaling_factor` (có thêm local/MPPI ở phần nâng cao).
- **LỚP CHI PHÍ ẢO + INFLATION — SHERIF FATHEY**: `virtual_inflation_radius_m`,
  `virtual_cost_scaling_factor`.

Giảm radius hoặc tăng `cost_scaling_factor` của một nhóm chỉ làm nhóm đó co lại. Hai nhóm
được lưu riêng trong profile; preset chỉ đặt giá trị ban đầu. Khe hở sau inflation được hiện
ở thanh trạng thái của cửa sổ preview.

## Hai nhóm màu

### Static / occupancy — giữ đúng RViz costmap

| Byte cost | RGB | Ý nghĩa |
|---:|---|---|
| `254` | `(255, 0, 255)` | vật cản tĩnh / lethal |
| `253` | `(0, 255, 255)` | inscribed cost |
| `1..252` | `(v, 0, 255-v)` | inflation mềm |
| `255` | `(112, 137, 134)` | unknown |
| `0` | `(232, 232, 232)` | free (nền xám trong ảnh RGB) |

### Virtual — Virtual Distinct, cố ý khác RViz

| Byte cost | RGB | Ý nghĩa |
|---:|---|---|
| `254` | `(225, 35, 160)` | polygon cấm; **chỉ cost này sinh inflation** |
| `253` | `(255, 120, 0)` | polygon chi phí cao, overlay cố định |
| `200` | `(255, 205, 60)` | polygon chi phí cố định |
| `128` | `(100, 230, 60)` | polygon chi phí cố định |
| `50` | `(0, 215, 150)` | polygon chi phí cố định |

Halo quanh polygon `254` là **Inflation Layer** của Nav2, dùng cùng palette Virtual
Distinct. Các polygon `253/200/128/50` không sinh inflation, đúng ngữ nghĩa plugin
hiện tại. Vùng chồng lấp static/virtual tô **hatch trắng** để dễ nhận ra; byte cost
không đổi và vẫn lấy `max`.

## Nội dung map

- Tường bao, một tường dọc + nhánh ngang, một khối đặc và một cột nhỏ: static obstacle.
- Một vùng unknown ở góc trên-trái.
- Năm polygon khép kín `254/253/200/128/50` ở nửa phải.
- Một polygon `254` đặt sát tường dọc để tạo **vùng chồng lấp** có hatch.
- Tất cả polygon dùng `POLYGON((), ...)`, khép kín, không dùng polygon mở có `THICKNESS`.

## Kỳ vọng khi duyệt

- Tường tĩnh `254` vẫn **purple** `(255,0,255)`, không bị đổi sang màu virtual.
- Polygon `254` là **magenta-pink** `(225,35,160)`, khác rõ tường tĩnh.
- Halo của polygon `254` có màu virtual, không lẫn màu inflation tĩnh.
- `253/200/128/50` là các ô đặc, không có halo.
- Vùng sát tường có hatch trắng; chi phí nền vẫn là `max(static, virtual)`.

Virtual Distinct đã là mặc định cho toàn bộ preview/canvas của Studio (ADR-074) sau khi palette
được duyệt. Runtime Nav2/RViz thật vẫn giữ nguyên; tách inflation runtime thật cần ADR và quyền
xác minh riêng.
