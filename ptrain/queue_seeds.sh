#!/bin/bash
# Second seeds (--train_seed 1: new weight init and batch order, same data split) of run 8 (old page words) and
# run 13 (pages recut by the model). Settles whether run 13's lower legibility is real or seed variation.
W=$HOME/LargerProjects/kharchang-work
cd $W/pengpt
M="--steps 60000 --batch_size 64 --eval_every 2000 --sample_every 20000 --print_every 100 --no-compile --max_text_length 80 --n_layer 8 --n_embd 208 --n_head 4 --holdout 8 --loader_workers 6 --init ../pengpt-release/hand.pt --train_seed 1"
for r in "p8s1 poh13" "p13s1 poh15_m8pages"; do
  set -- $r
  python3 -u pengpt.py train $M --dataset ../ptrain/$2.hand.parquet --out_dir ../ptrain/out/$1 2>&1 | grep --line-buffered -v Warning > ../ptrain/$1.log
  python3 pengpt.py unseen --checkpoint ../ptrain/out/$1/best.pt --dataset ../ptrain/bench.hand.parquet --n 5472 --device mps 2>&1 | grep -v Warning > ../ptrain/score_$1.txt
  (cd ../ptrain && python3 legible_fa.py out/$1/best.pt --data poh12.hand.parquet --n 600 --out legible_$1.md --sheet legible_$1.png > legible_$1.log 2>&1)
  echo QUEUE_DONE >> ../ptrain/$1.log
done
