# Galaxy Deblender

Separate two overlapping galaxies with a compact U-Net, with physics-guided losses and an evaluation + demo suite.

## Files
| File | What it does | Team role |
|---|---|---|
| data.py | galaxies, train/val/test split, blend generator, Dataset | Members 1 + 2 |
| model.py | U-Net (1 channel in, 2 out), checkpoint loading, prediction | Member 3 |
| losses.py | recon + flux + blend-consistency loss, swap-proof | Member 3 / Lead |
| train.py | training loop, saves best checkpoint | Member 3 |
| evaluate.py | metrics, binned tables, residual plots, failure cases | **Member 4 (you)** |
| app.py | Streamlit demo | **Member 4 (you)** |

## Run order
    pip install -r requirements.txt
    python train.py --mode baseline          # recon loss only
    python train.py --mode physics           # + flux + consistency
    python evaluate.py --ckpts checkpoints/baseline.pt checkpoints/physics.pt --split val
    streamlit run app.py
    # Only when model choices are final, ONCE:
    python evaluate.py --ckpts checkpoints/baseline.pt checkpoints/physics.pt --split test

Use a GPU (Colab) for real training: `python train.py --mode physics --size 128 --base 16 --epochs 60`

## Using the real CANDELS cutouts
Save Member 1's cleaned galaxies as one array `galaxies.npy` of shape (N, H, W), then:
    python train.py --mode physics --real_path galaxies.npy --size 128
Galaxies are split before blending. Delete data/val.npz and data/test.npz when you change dataset.

## Key ideas
* Blend = A (shifted) + B (shifted, scaled) + noise. Images are divided by the blend's peak for training; `scale` stored per example turns predictions back into real flux.
* Swap ambiguity is handled in the loss and in evaluate_one().
* Same validation blends, same metrics for every model, plus a naive 50/50 split to beat.
