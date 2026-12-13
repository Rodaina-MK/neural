# Member 2 — ResNet-style Network (Model 2, From Scratch)

## Architecture

`ResidualCNN` uses a 3x3 convolutional stem followed by four stages. Each stage
has two residual blocks, each containing two 3x3 convolutions with batch
normalization. Stage widths grow from 32 to 64, 128, and 256 channels; the
first block of stages 2-4 downsamples by two. Identity shortcuts are used
when input and output shapes match; otherwise a 1x1 convolution projects the
skip path. Adaptive average pooling and a linear layer produce the 11 class
logits.

The skip path lets signals and gradients pass directly across both
convolutions. This gives each block the option to learn a residual correction
to its input rather than a complete mapping, which can make deeper networks
easier to optimize and reduce degradation from vanishing gradients.

## Training setup

`configs/residual_cnn.json` uses the shared 80/20 split and 224-pixel inputs.
Training used batch size 16 to fit the local 4 GB Quadro P1000, AdamW at
0.001, cosine annealing, weight decay 0.0001, and 40 epochs. For a direct
batch-size-matched comparison with the VGG 80/20 baseline, use
`configs/residual_cnn_baseline_comparison.json`; it uses batch size 64 and
otherwise matches the baseline's training settings.

Train and export from the repository root:

```powershell
python pipelines/02_train.py --config configs/residual_cnn.json
python pipelines/02_train.py --config configs/residual_cnn_baseline_comparison.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_onecycle_baseline_comparison.json
python pipelines/03_evaluate_and_export.py `
  --config configs/residual_cnn.json `
  --checkpoint members/member2_resnet/runs/best.pt `
  --out-dir members/member2_resnet/outputs
python pipelines/03_evaluate_and_export.py `
  --config configs/residual_cnn_baseline_comparison.json `
  --checkpoint members/member2_resnet/runs/baseline_comparison_batch64/best.pt `
  --out-dir members/member2_resnet/outputs/baseline_comparison_batch64
python pipelines/03_evaluate_and_export.py `
  --config configs/residual_cnn_adamw_onecycle_baseline_comparison.json `
  --checkpoint members/member2_resnet/runs_adamw_onecycle_baseline_batch64/best.pt `
  --out-dir members/member2_resnet/outputs/onecycle_baseline_comparison_batch64
```

The training pipeline writes the selected checkpoint and history under the
configured `out_dir`; the evaluation pipeline writes validation metrics and
prediction exports under the configured output directory.

## Results

The full 224-pixel run completed 40 epochs on the local Quadro P1000 using
batch size 16. Best validation accuracy was 96.17% at epoch 39; epoch 40
finished at 96.04%. Evaluation of the best checkpoint exported validation and
test probabilities plus a submission file. A separate 112-pixel, batch-32
five-epoch quick run reached 81.23%; it is exploratory and not used in the
comparison below.

| Model / run | Input size | Batch size | Validation split | Best validation accuracy | Best epoch |
|---|---:|---:|---:|---:|---:|
| VGG-style baseline | 224px | 64 | 80/20 | 92.68% | 38 |
| ResidualCNN full run | 224px | 16 | 80/20 | 96.17% | 39 |
| ResidualCNN batch-matched comparison | 224px | 64 | 80/20 | Pending | — |
| ResidualCNN OneCycle baseline comparison | 224px | 64 | 80/20 | Pending | — |
| ResidualCNN quick run | 112px | 32 | 80/20 | 81.23% | 5 |

The full ResNet score is 3.49 percentage points above the reported baseline
on the same validation split and image resolution, but this comparison is
confounded by batch size (16 versus 64). The batch-64 comparison configs
control that difference; their results are pending.

## Hyperparameter experiments

The tuning configs keep the 80/20 split, 224-pixel inputs, seed 42, model
architecture, augmentation, and 40-epoch/early-stopping policy fixed. Most
use batch size 16 and cosine scheduling; the baseline-comparison configs use
batch size 64. Each config writes to its own run directory. The AdamW run at
learning rate 0.001 is the existing full run above and acts as the control.

| Config | Optimizer | Learning rate | Weight decay | Purpose |
|---|---|---:|---:|---|
| `residual_cnn.json` | AdamW | 0.001 | 0.0001 | Existing control |
| `residual_cnn_adamw_lr0005.json` | AdamW | 0.0005 | 0.0001 | Test a smaller step size |
| `residual_cnn_adamw_lr002.json` | AdamW | 0.002 | 0.0001 | Test a larger step size |
| `residual_cnn_adamw_wd0005.json` | AdamW | 0.001 | 0.0005 | Test stronger regularization |
| `residual_cnn_adamw_wd001.json` | AdamW | 0.001 | 0.001 | Test stronger regularization |
| `residual_cnn_adamw_wd002.json` | AdamW | 0.001 | 0.002 | Test stronger regularization |
| `residual_cnn_adamw_wd005.json` | AdamW | 0.001 | 0.05 | Test much stronger regularization |
| `residual_cnn_sgd.json` | SGD, momentum 0.9 | 0.01 | 0.0001 | Compare optimizer |
| `residual_cnn_adamw_onecycle.json` | AdamW | 0.01 max | 0.0001 | Compare OneCycle schedule with SGD settings |
| `residual_cnn_adamw_onecycle_baseline_comparison.json` | AdamW | 0.001 max | 0.0001 | Compare OneCycle against the VGG baseline settings |
| `residual_cnn_adamw_onecycle_long.json` | AdamW | 0.01 max | 0.0001 | Batch 64, 80 epochs, dropout 0.1, label smoothing 0.1 |
| `residual_cnn_adamw_onecycle_wide48.json` | AdamW | 0.01 max | 0.0001 | Batch 64, 60 epochs, 48 base channels, dropout 0.1, label smoothing 0.1 |
| `residual_cnn_adamw_onecycle_lr005_s123.json` | AdamW | 0.005 max | 0.0001 | Batch 64, 80 epochs, seed 123, dropout 0.1, label smoothing 0.1 |

Run each experiment independently from the repository root:

```powershell
python pipelines/02_train.py --config configs/residual_cnn_adamw_lr0005.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_lr002.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_wd0005.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_wd001.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_wd002.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_wd005.json
python pipelines/02_train.py --config configs/residual_cnn_sgd.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_onecycle.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_onecycle_baseline_comparison.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_onecycle_long.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_onecycle_wide48.json
python pipelines/02_train.py --config configs/residual_cnn_adamw_onecycle_lr005_s123.json
```

For the extended OneCycle experiments, run `residual_cnn_adamw_onecycle_long`
first, then `residual_cnn_adamw_onecycle_wide48`, and finally
`residual_cnn_adamw_onecycle_lr005_s123` if time allows. They all use
`shared/split.csv` and write checkpoints to separate run directories. Export
each checkpoint with `pipelines/03_evaluate_and_export.py` before using its
validation/test probabilities in the ensemble. All three now use batch size
64; allow additional training time and monitor GPU memory on Kaggle.

For the 40-epoch cosine schedule, 574 batches per epoch, and base learning
rate 0.001, AdamW's decoupled weight-decay multiplier alone is approximately
0.988 at `weight_decay=0.001` (about 1.2% cumulative shrink) and 0.555 at
`weight_decay=0.05` (about 44.5% cumulative shrink). These are schedule-based
estimates that ignore gradient updates and early stopping; they explain why
0.05 is a much stronger regularization test than a 15-25% shrink target would
suggest.

The OneCycle configuration keeps the SGD experiment's split, architecture,
batch size, seed, epoch budget, weight decay, and learning-rate maximum, while
using AdamW and a per-batch OneCycle schedule. Its `lr` value (0.01) is the
OneCycle peak learning rate; OneCycle starts lower and anneals after the peak.
This is a deliberately controlled optimizer/scheduler comparison, but 0.01
may be aggressive for AdamW, so inspect its training and validation losses
for instability before treating it as a candidate.

The batch-64 OneCycle baseline-comparison config matches the VGG baseline's
data split, batch size, input size, seed, AdamW settings, and epoch policy.
The scheduler is the intentional difference: OneCycle uses `lr=0.001` as its
peak learning rate rather than the baseline's cosine schedule.

The SGD run already has a saved two-epoch checkpoint in
`members/member2_resnet/runs_sgd`; continue it with `--resume` rather than
restarting. Compare best validation accuracy and loss, best epoch, and
training history. The runs use the same split, so validation results are
directly comparable; differences in optimizer, learning rate, or weight decay
are the intended variables. The completed 96.17% AdamW control is the
reference result; alternative settings should only be described as better if
their full runs improve on that score.
