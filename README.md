# CIFAR-10 Classification: CNNs and Transfer Learning

An experimental computer vision project comparing custom CNN architectures and ImageNet-pretrained EfficientNet-B0 and ResNet-50 using PyTorch.

## Dataset and evaluation

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 RGB images (32 × 32), 10 classes. The experiments use a stratified 45,000/5,000 training/validation split and the official 10,000-image test set. Checkpoint selection uses validation accuracy.

## Architectures

- **Baseline CNN:** two convolutional layers (64 and 32 channels), ReLU, max pooling and a 256-unit fully connected layer.
- **Improved CNN:** three stages of two 3 × 3 convolutions (32, 64, 128 channels), batch normalization, GELU, max pooling, global average pooling and a 64-unit classifier with dropout 0.10.
- **Transfer learning:** frozen feature extraction followed by partial fine-tuning of EfficientNet-B0 and ResNet-50 on 160 × 160 inputs.

## Experiments

Channel width, network depth, dropout, batch normalization, learning rate, GELU/SiLU, RMSprop/Nesterov/Adagrad, batch size and training-only random crop/horizontal flip. Diagnostics include learning curves, confusion matrices, learned filters and feature maps.

## Experimental results

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Baseline CNN | 62.78% | 61.84% |
| Augmented sequential CNN | 82.06% | 81.34% |
| Improved CNN | 88.48% | 87.17% |
| EfficientNet-B0 frozen | 91.30% | 90.55% |
| EfficientNet-B0 fine-tuned | 94.68% | 93.62% |
| ResNet-50 frozen | 93.06% | 92.36% |
| ResNet-50 fine-tuned | **95.50%** | **94.98%** |

The improved custom CNN gains 25.33 percentage points in test accuracy over the baseline.

## Getting started

Install PyTorch, torchvision, NumPy, pandas, Matplotlib, scikit-learn and Jupyter. Download the official `cifar-10-python.tar.gz` archive, place it next to [cifar10_experiments.ipynb](cifar10_experiments.ipynb), and run the notebook. CUDA is recommended. Pretrained weights download on first use; data and checkpoints are not included.

## Limitations

Results are historical single runs. Several architecture changes are combined in the improved model, so individual effects cannot be isolated. Repeated test evaluation prevents treating it as a strictly single-use final holdout.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the directory containing the input data; `data/` is the standard location (legacy paths remain supported where applicable). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests validate notebook syntax and selected numerical/model behavior without full dataset training.
