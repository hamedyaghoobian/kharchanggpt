#!/bin/bash
# Run 14: run 13 without the page words of the 55 writers who had no words before (30,828 recut page words kept,
# poh16_m8pages_oldwriters). Same 207 training writers as run 8; run 13 is its baseline.
W=$HOME/LargerProjects/kharchang-work
cd $W/pengpt
python3 -u pengpt.py train --dataset ../ptrain/poh16_m8pages_oldwriters.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --out_dir ../ptrain/out/p14 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p14.log
python3 pengpt.py unseen --checkpoint ../ptrain/out/p14/best.pt --dataset ../ptrain/bench.hand.parquet --n 5472 --device mps 2>&1 | grep -v Warning > ../ptrain/score_p14.txt
cd ../ptrain && python3 legible_fa.py out/p14/best.pt --data poh12.hand.parquet --n 600 --out legible_p14.md --sheet legible_p14.png > legible_p14.log 2>&1
echo QUEUE_DONE >> p14.log
