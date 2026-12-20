# Dense networks vs. CNNs on MNIST and Fashion-MNIST

How much does the right architecture matter? I trained a dense network and a small CNN in PyTorch with the same data split, optimizer and number of epochs. This was a lab for my Neural Networks and Deep Learning course.

## Results

| Model | Dataset | Test accuracy | Parameters |
|---|---|---|---|
| Dense | MNIST | 97.42% | 101,770 |
| Dense | Fashion-MNIST | 87.16% | 101,770 |
| CNN | Fashion-MNIST | **89.01%** | **20,490** |

- The CNN beat the dense network on Fashion-MNIST with 5 times fewer parameters.
- The 89% average hides a weak class: shirts got an F1 of 0.71, while trousers got 0.98. Shirts, T-shirts, pullovers and coats look alike at 28x28 pixels.

## Does dropout help here?

In a single run, dropout 0.2 looked better (89.90%). I repeated the test with 5 seeds to see if that was real:

| Dropout | Mean accuracy | Std. dev. | Difference vs. 0.0 (95% CI) |
|---|---|---|---|
| 0.0 | 89.35% | 0.46 | |
| 0.2 | 89.52% | 0.42 | +0.17 [-0.56, +0.90] |
| 0.4 | 89.41% | 0.20 | +0.06 [-0.61, +0.72] |
| 0.6 | 89.10% | 0.13 | -0.25 [-0.84, +0.34] |

Every interval includes 0, so with 5 seeds I can't say dropout changes the result. The numbers for each run are in `codigo_python/resultados_dropout_seeds.csv`.

## What's in the repo

- `Lab2_DenseNet_CNN.ipynb`: the full lab with outputs and loss curves.
- `codigo_python/`: the same experiments as scripts. Models and training code are in `common.py`.
- `informe.md`: my written report, in Spanish.

## How to run it

```bash
pip install torch numpy pandas scikit-learn matplotlib scipy python-dotenv
```

The datasets are not included. Each one is a `.npz` file with two arrays, `images` (N, 28, 28) and `labels` (N). Create a `.env` file in the root folder with the paths:

```text
MNIST_TRAIN_FILEPATH=...
MNIST_TEST_FILEPATH=...
FMNIST_TRAIN_FILEPATH=...
FMNIST_TEST_FILEPATH=...
```

Then run any part from the root folder:

```bash
python codigo_python/parte3_cnn_fashionmnist.py
python codigo_python/parte4b_dropout_seeds.py --seeds 5
```

The 5-seed test trains 20 models and took about 1 hour 50 minutes on my laptop's CPU.
