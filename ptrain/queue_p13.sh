#!/bin/bash
# Run 13: run 8 (English weights, 208 wide, 60k steps) with the old page words replaced by the 33,903 words the
# model-guided cutter took from the same pages, held-out words removed (poh15_m8pages). Runs 8 and 11 are its baselines.
W=$HOME/LargerProjects/kharchang-work
cd $W/pengpt
python3 -u pengpt.py train --dataset ../ptrain/poh15_m8pages.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --out_dir ../ptrain/out/p13 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p13.log
python3 pengpt.py unseen --checkpoint ../ptrain/out/p13/best.pt --dataset ../ptrain/bench.hand.parquet --n 5472 --device mps 2>&1 | grep -v Warning > ../ptrain/score_p13.txt
cd ../ptrain && python3 legible_fa.py out/p13/best.pt --data poh12.hand.parquet --n 600 --out legible_p13.md --sheet legible_p13.png > legible_p13.log 2>&1
echo QUEUE_DONE >> p13.log
