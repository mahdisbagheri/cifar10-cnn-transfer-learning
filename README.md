# CIFAR-10 CNN and Transfer Learning

PyTorch image classification experiments comparing custom CNN architectures and pretrained EfficientNet-B0 and ResNet-50.

## Experiments
CNN depth, dropout, batch normalization, learning rate, activation, optimizer, batch size, augmentation, feature visualization and fine-tuning.

## Recorded test accuracy
| Model | Accuracy |
|---|---:|
| Baseline CNN | 61.84% |
| Improved CNN | 87.17% |
| EfficientNet-B0 fine-tuned | 93.62% |
| ResNet-50 fine-tuned | 94.98% |

## Run
Install PyTorch, torchvision and the other notebook dependencies. Download `cifar-10-python.tar.gz` from the [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html), place it beside `cifar10_experiments.ipynb`, and run the notebook. GPU recommended; data and checkpoints are not included.
