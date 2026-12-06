#!/bin/bash
# Run 16: run 13 with the page words cut at looser thresholds (lead >= 1, rate <= 1.5 instead of 2 and 1.135).
# Waits for the keep-everything cut (pages_m8_all) to finish. Run 13 is its baseline.
W=$HOME/LargerProjects/kharchang-work
cd $W/ptrain
until grep -q "^saved pages_m8_all" pages_m8_all.log 2>/dev/null; do sleep 120; done
python3 build_poh18.py > poh18_build.txt 2>&1 || exit 1
cd $W/pengpt
python3 -u pengpt.py train --dataset ../ptrain/poh18_m8pages_loose.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --out_dir ../ptrain/out/p16 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p16.log
python3 pengpt.py unseen --checkpoint ../ptrain/out/p16/best.pt --dataset ../ptrain/bench.hand.parquet --n 5472 --device mps 2>&1 | grep -v Warning > ../ptrain/score_p16.txt
cd ../ptrain && python3 legible_fa.py out/p16/best.pt --data poh12.hand.parquet --n 600 --out legible_p16.md --sheet legible_p16.png > legible_p16.log 2>&1
echo QUEUE_DONE >> p16.log
