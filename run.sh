python train.py --data_name NAB --data_dir ./data/NAB  --batch_size 512 --window 64 --gpu 0 --kernel_size 12 --stride 4 --condition_emb_dim 8 --dropout_rate 0
python train.py --data_name Yahoo --data_dir ./data/Yahoo  --window 128 --gpu 0 --kernel_size 24 --stride 8 --condition_emb_dim 64 --dropout_rate 0.05
python train.py --data_name WSD --data_dir ./data/WSD --window 128 --gpu 0 --kernel_size 8 --stride 8 --condition_emb_dim 16 --dropout_rate 0
python train.py --data_name AIOPS --data_dir ./data/AIOPS  --window 128 --gpu 0 --kernel_size 16 --stride 16 --condition_emb_dim 16 --dropout_rate 0
