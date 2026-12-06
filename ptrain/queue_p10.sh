#!/bin/bash
# Run 10: run 8 (PenGPT's English weights, poh13, 208 wide) plus whole-line training: a quarter of the examples are
# consecutive words of one written line or page, in order. Run 8 is its baseline. Starts when run 9 finishes.
W=$HOME/LargerProjects/kharchang-work
until grep -q "^step 60000 |.*word score" $W/ptrain/p9.log 2>/dev/null && grep -A1 "^step 60000 |.*word score" $W/ptrain/p9.log | grep -q unseen; do sleep 120; done; sleep 60
cd $W/pengpt
python3 -u pengpt.py train --dataset ../ptrain/poh13.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --lines 0.25 --out_dir ../ptrain/out/p10 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p10.log
