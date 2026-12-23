# Grocery Store images classifier

A CNN built from zero and a fine-tuned ResNet-18 on the [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset), with 43 coarse and 81 fine labels. It started as my exam project (done on Kaggle, with a tight deadline); this version was improved and re-run with Claude's help: the same notebook and story, with the mistakes fixed, one change per step, 3 seeds per model, and the changes that bring no gain removed.

Everything is in `grocery_cnn.ipynb`.

## Results

Accuracy on the test set (2485 images, mean and standard deviation of 3 seeds):

| Model | Parameters | Coarse labels | Fine labels |
|---|---|---|---|
| Custom CNN, trained from zero | 2.4 million | 85.2% ± 0.2 | 79.9% ± 2.8 |
| ResNet-18, pretrained on ImageNet and fine-tuned | 11.3 million | 84.8% ± 1.8 | 78.4% ± 0.4 |

The two are practically equal. The custom CNN started from 31% and 16% on the validation set and arrived at 81% and 73%, one change at a time; the notebook shows every step, also the ones that didn't help.

## Setup

```
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv/bin/pip install -r requirements.txt
```

Download the dataset and set `dataset_dir` at the top of the notebook (the runs are saved in `runs_dir`; a finished run is never repeated, so the notebook can be stopped and executed again).
It uses the official split (2640 train, 296 validation, 2485 test images); the test set is used only once, at the end.
The notebook runs on a GPU with Keras on the PyTorch backend. `SMOKE=1` runs it on tiny data in a minute as a check of the code.
