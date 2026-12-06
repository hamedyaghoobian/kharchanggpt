#!/bin/bash
# Run 12: English weights (hand.pt) -> OUHD-L pretrain (Persian-letter words only, held-out words removed: 7,131 words,
# 284 writers) for 6,000 steps (~65 passes) -> fine-tune on poh13 exactly as run 8. Run 8 is its baseline.
# OUHD-L is never mixed into the Persian data; the POH stage starts from the OUHD-L checkpoint only.
W=$HOME/LargerProjects/kharchang-work
cd $W/pengpt
M="--batch_size 64 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6"
python3 -u pengpt.py train $M --dataset ../ptrain/ouhdl_m8_noheld.hand.parquet --steps 6000 --eval_every 500 --sample_every 3000 --out_dir ../ptrain/out/p12a --init ../pengpt-release/hand.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p12a.log
python3 -u pengpt.py train $M --dataset ../ptrain/poh13.hand.parquet --steps 60000 --eval_every 2000 --sample_every 20000 --out_dir ../ptrain/out/p12 --init ../ptrain/out/p12a/best.pt 2>&1 | grep --line-buffered -v Warning > ../ptrain/p12.log
python3 pengpt.py unseen --checkpoint ../ptrain/out/p12/best.pt --dataset ../ptrain/bench.hand.parquet --n 5472 --device mps 2>&1 | grep -v Warning > ../ptrain/score_p12.txt
cd ../ptrain && python3 legible_fa.py out/p12/best.pt --data poh12.hand.parquet --n 600 --out legible_p12.md --sheet legible_p12.png > legible_p12.log 2>&1
echo QUEUE_DONE >> p12.log
