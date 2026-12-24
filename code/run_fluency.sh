#!/bin/bash
# aggregate, then fit two targets at a time (3 threads each)
cd "$(dirname "$0")/.."
python code/02_elp_items.py > results/02.log 2>&1 || exit 1
for pair in "naming_z ldt_word_z" "nonword_err nonword_z"; do
  for t in $pair; do python code/03_fluency_model.py $t > results/03_$t.log 2>&1 & done; wait
done
echo finished > results/03_done.flag
