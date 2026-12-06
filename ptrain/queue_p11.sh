#!/bin/bash
# Run 11, the pages ablation: run 8 (PenGPT's English weights, 208 wide) on poh13 without the words cut from paragraph
# pages (poh14_nopages: 46,882 words). Run 8 is its baseline. Starts when run 10 finishes.
W=$HOME/LargerProjects/kharchang-work
until grep -A1 "^step 60000 |.*word score" $W/ptrain/p10.log 2>/dev/null | grep -q unseen; do sleep 120; done; sleep 60
cd $W/pengpt
python3 -u pengpt.py train --dataset ../ptrain/poh14_nopages.hand.parquet --steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --out_dir ../ptrain/out/p11 --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p11.log
