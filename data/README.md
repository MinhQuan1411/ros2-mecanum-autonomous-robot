# data/ — dữ liệu người dùng của robot

- `maps/`: bản đồ SLAM đã lưu (`*.yaml` + `*.pgm`), điểm đến (`*_destinations.json`), vùng cấm/hình học ảo, bản đồ 3D.
- `config_mecanum_robot/`: hiệu chuẩn và thông số xe (`vehicle.yaml`, `wheel_pid.json`, `wheel_trim.json`,
  `encoder_calibration.json`, `motor_polarity.json`, camera–LiDAR, vị trí ban đầu…).

Ứng dụng đọc dữ liệu ở `~/maps` và `~/.config/mecanum_robot`, KHÔNG đọc thẳng thư mục này. Khôi phục bằng:

```bash
./tools/restore_user_data.sh
```

Không có trong repo: voiceprint giọng chủ (`speaker_profile.npz`) — đăng ký lại bằng
`~/.venvs/mecanum_ai/bin/python src/mecanum_ai/scripts/enroll_speaker.py --guided`.
