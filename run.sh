# ==========================================
# MDR-AD: Train / Evaluate / All commands
# ==========================================

# ---------- Train ----------
python main.py --model mdrad  --mode train --epochs 100
python main.py --model mscvae --mode train --epochs 100
python main.py --model tcad   --mode train --epochs 100

# ---------- Evaluate (requires trained checkpoint) ----------
python main.py --model mdrad  --mode eval
python main.py --model mscvae --mode eval
python main.py --model tcad   --mode eval

# ---------- Train + Evaluate ----------
python main.py --model mdrad  --mode all --epochs 100
python main.py --model mscvae --mode all --epochs 100
python main.py --model tcad   --mode all --epochs 100
