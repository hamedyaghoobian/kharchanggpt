#!/bin/bash
# Run 15: run 14 with a random 9,246 of its 30,828 recut page words (seed 15), as many as run 8 had from the old
# cutter, same 207 writers. Separates the number of recut page words from their cut noise.
W=$HOME/LargerProjects/kharchang-work
cd $W/pengpt
python3 -u pengpt.py train --dataset ../ptrain/poh17_m8pages_third.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --out_dir ../ptrain/out/p15 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p15.log
python3 pengpt.py unseen --checkpoint ../ptrain/out/p15/best.pt --dataset ../ptrain/bench.hand.parquet --n 5472 --device mps 2>&1 | grep -v Warning > ../ptrain/score_p15.txt
cd ../ptrain && python3 legible_fa.py out/p15/best.pt --data poh12.hand.parquet --n 600 --out legible_p15.md --sheet legible_p15.png > legible_p15.log 2>&1
echo QUEUE_DONE >> p15.log
