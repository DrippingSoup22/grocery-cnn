# Grocery Store images classifier

A CNN built from zero and a fine-tuned ResNet-18 on the [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset), with 43 coarse and 81 fine labels. It started as my exam project (done on Kaggle, with a tight deadline); this version was improved and re-run with Claude's help: the same notebook and story, with the mistakes fixed, one change per step, 3 seeds per model, and the changes that bring no gain left out of the final networks.

Everything is in [`grocery_cnn.ipynb`](grocery_cnn.ipynb): the code, the results of every step and the reasoning behind it.

## Results

Accuracy on the test set (2485 images, mean and standard deviation of 3 seeds):

| Model | Parameters | Coarse labels | Fine labels |
|---|---|---|---|
| Custom CNN, trained from zero | 2.4 million | 85.2% ± 0.2 | 79.9% ± 2.8 |
| ResNet-18, pretrained on ImageNet and fine-tuned | 11.3 million | 84.8% ± 1.8 | 78.4% ± 0.4 |

The two are practically equal, but the comparison is not completely fair: the custom CNN got more tuning, more epochs and weight decay. The custom CNN started from 31% and 16% on the validation set and arrived at 81% and 73%, one change at a time; the notebook shows every step, also the ones that didn't help.

## Setup

I used Linux, Python 3.14 and an NVIDIA GPU (Keras runs on the PyTorch backend).

```
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv/bin/pip install -r requirements.txt
```

Download the dataset and set `dataset_dir` at the top of the notebook to its `dataset` folder, the one with `train.txt`. Then open the notebook in VS Code or Jupyter, or run it from the terminal:

```
.venv/bin/jupyter nbconvert --to notebook --execute --inplace grocery_cnn.ipynb --ExecutePreprocessor.timeout=-1
```

- The first run trains more than 100 models: about 10 hours on an RTX 5080. Every finished run is saved in `runs_dir` and never repeated, so the notebook can be stopped and executed again. The outputs in this repository come from a last execution that loaded all the saved runs ("from cache").
- A new training gives slightly different numbers, because not all the GPU operations are deterministic.
- `SMOKE=1` before the command runs everything on tiny data, only to check that the code works. Use it on a copy, because `--inplace` replaces the outputs.
- The split is the official one (2640 train, 296 validation, 2485 test images). The test set is used only once, at the end.

## Dataset

M. Klasson, C. Zhang, H. Kjellström, [*A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*](https://arxiv.org/abs/1901.00711), WACV 2019. The dataset is not included here.
