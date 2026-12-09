#!/usr/bin/env bash
# Chép data/maps ⇒ ~/maps và data/config_mecanum_robot ⇒ ~/.config/mecanum_robot.
# File trùng tên đã có sẵn được sao lưu thành *.bak-<thời gian> trước khi ghi đè; hỏi xác nhận trước.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
copy_dir() {
  local src="$1" dst="$2"
  [[ -d "$src" ]] || { echo "bỏ qua: không có $src"; return; }
  mkdir -p "$dst"
  find "$src" -type f | while read -r f; do
    rel="${f#"$src"/}"; target="$dst/$rel"
    mkdir -p "$(dirname "$target")"
    if [[ -e "$target" ]] && ! cmp -s "$f" "$target"; then cp -p "$target" "$target.bak-$STAMP"; fi
    cp -p "$f" "$target"
  done
  echo "✓ $src ⇒ $dst"
}
echo "Sẽ chép bản đồ vào ~/maps và hiệu chuẩn vào ~/.config/mecanum_robot (file cũ khác nội dung được sao lưu .bak-$STAMP)."
read -r -p "Tiếp tục? [y/N] " ans
[[ "${ans:-}" =~ ^[yY]$ ]] || { echo "Huỷ."; exit 1; }
copy_dir "$REPO/data/maps" "$HOME/maps"
copy_dir "$REPO/data/config_mecanum_robot" "$HOME/.config/mecanum_robot"
