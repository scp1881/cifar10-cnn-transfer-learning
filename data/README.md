# Data

**CIFAR-10** (Krizhevsky, Nair & Hinton): 60,000 colour images of 32 × 32 pixels in 10 balanced classes
(airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck); official split 50,000 train / 10,000 test.

| | |
|---|---|
| Source | [CIFAR-10 dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) — cite: A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 |
| Licence | No licence is stated on the dataset page; the data is not redistributed here |
| Size | ~170 MB download |

## Download

Nothing to do manually: the notebook calls `keras.datasets.cifar10.load_data()`, which downloads and caches the
data in `~/.keras/datasets/` on first run.

The MobileNetV2 ImageNet weights used for transfer learning are downloaded the same way by Keras.
