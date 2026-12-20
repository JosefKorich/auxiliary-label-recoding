#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
python paper/check_recoding.py
out=$(mktemp -d)
echo "Reproduction directory $out"
python -m zipfile -e tie.zip "$out"
python -m zipfile -e tie_early.zip "$out"
bash "$out/tie/verify.sh"
script="$PWD/check_early.py"
(
  cd "$out/tie_early"
  sha256sum -c design_early.sha256
  sha256sum --quiet -c records_early.sha256
  python "$script"
)
if [[ ${1:-} == --quick ]]; then exit 0; fi
cat archive/main.part-* > "$out/main.zip"
python -m zipfile -e "$out/main.zip" "$out/main"
for file in analysis/*; do
  name=$(basename "$file")
  case "$name" in
    round3.py|analyze.py) src=hand/reproduction/source ;;
    replay_checkpoints.py) src=hand/reproduction ;;
    LICENSE) src=v8/code ;;
    *) src=. ;;
  esac
  cmp "$file" "$out/main/$src/$name"
done
cd "$out/main"
if [[ ${1:-} == --verify-inputs ]]; then
  sha256sum --quiet -c inputs.sha256
  echo "Verified main study inputs."
  exit 0
fi
bash run.sh
