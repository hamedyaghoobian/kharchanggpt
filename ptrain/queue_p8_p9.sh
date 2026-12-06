#!/bin/bash
# After run 7 finishes: run 8 starts from PenGPT's English weights (hand.pt), run 9 is the matched control
# (same 208-wide model, same English merges, same data, steps and seed, fresh weights). Both on poh13 (no held-out words).
OLD=../ptrain   # where run 7 was logged
W=$HOME/LargerProjects/kharchang-work
until grep -q "^step 60000 |" $OLD/p7.log 2>/dev/null; do sleep 120; done; sleep 180
cd $W/pengpt
COMMON="--dataset ../ptrain/poh13.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6"
python3 -u pengpt.py train $COMMON --out_dir ../ptrain/out/p8 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p8.log
python3 -u pengpt.py train $COMMON --out_dir ../ptrain/out/p9 --merges_from ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p9.log
