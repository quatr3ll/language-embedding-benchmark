#!/usr/bin/env bash
# Отрисовывает man-страницы разделов 1, 5, 7, 8 в обычный текст.
# Запуск: bash render_man.sh <папка для результата>
out=${1:?нужна папка}; mkdir -p "$out"
render() { f=$1; out=$2; [ -L "$f" ] && exit 0; b=$(basename "$f"); b=${b%.gz}; b=${b%.zst}; b=${b%.bz2}; b=${b%.xz}
  MANWIDTH=100 LC_ALL=C.UTF-8 man -P cat -l "$f" 2>/dev/null | col -bx > "$out/$b.txt"; [ -s "$out/$b.txt" ] || rm -f "$out/$b.txt"; }
export -f render
find /usr/share/man/man1 /usr/share/man/man5 /usr/share/man/man7 /usr/share/man/man8 -type f 2>/dev/null | xargs -P "$(nproc)" -I{} bash -c 'render "$1" "$2"' _ {} "$out"
echo "страниц: $(ls "$out" | wc -l), объём: $(du -sh "$out" | cut -f1)"
