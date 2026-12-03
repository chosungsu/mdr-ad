# MDRAD (paper Section 3)
python main.py                                    # 5 seeds, train + evaluate
# python main.py --eval-only true                 # re-evaluate saved checkpoints
# python main.py --mgda-norm none                 # MGDA exactly as written (no gradient normalisation)
# python main.py --deep-scale val_minmax          # rescale s_deep before mixing with s_stat
