# EcoSort

## Overview

EcoSort is a machine learning image classification project that classifies household waste images into 12 recycling-related categories. The project compares three model architectures trained on the same dataset: an MLP from scratch, a CNN from scratch, and a fine-tuned ResNet-18.

The goal is to show how architecture choice affects image classification performance, and why transfer learning is often more effective than training from scratch on a moderately sized dataset.

## Problem

Correctly sorting household waste is important for effective recycling. EcoSort investigates whether a computer vision model can distinguish between different waste categories from images and return a reliable prediction.

The project also demonstrates a practical machine learning workflow: data exploration, preprocessing, model training, model comparison, evaluation, and saving the best model for later inference.

## Dataset

The project uses a household garbage image dataset with 12 classes:

| Class     | Class      | Class       |
| --------- | ---------- | ----------- |
| battery   | biological | brown-glass |
| cardboard | clothes    | green-glass |
| metal     | paper      | plastic     |
| shoes     | trash      | white-glass |

Images are resized to 224×224 pixels for the fine-tuned ResNet-18 model and normalized with ImageNet-standard normalization.

## Models Compared

| Model     | Description                                                               |
| --------- | ------------------------------------------------------------------------- |
| MLP       | A fully connected neural network trained on flattened pixel values.       |
| CNN       | A convolutional neural network trained from scratch on the image dataset. |
| ResNet-18 | An ImageNet-pretrained ResNet-18 model fine-tuned for 12 waste classes.   |

## Results

The best-performing model was the fine-tuned ResNet-18, which achieved **95.5% validation accuracy**.

The full training workflow, evaluation, model comparison, and visual results are documented in `images.ipynb`.

Transfer learning performed best because ResNet-18 starts with useful visual feature detectors already learned from a large image dataset. The MLP and CNN had to learn image features from scratch, which made them less effective for this task.

## Tech Stack

* Python
* PyTorch
* torchvision
* Jupyter Notebook
* ResNet-18
* Transfer learning

## Project Structure

```text
EcoSort/
├── images.ipynb
├── models/
│   ├── resnet18_garbage.pth
│   └── model_metadata.json
└── deployment/
    └── app/
```

## Setup

**Requirements:** Python 3.9+, PyTorch, torchvision, Jupyter

```bash
git clone https://github.com/AIbyAhmed/EcoSort.git
cd EcoSort
pip install torch torchvision jupyter
jupyter notebook images.ipynb
```

## Usage

Open `images.ipynb` to walk through the full machine learning workflow:

1. Data exploration and preprocessing
2. MLP training and evaluation
3. CNN training and evaluation
4. ResNet-18 fine-tuning
5. Model comparison and results

To load the saved ResNet-18 model for inference:

```python
import json
import torch
import torchvision.models as models

with open("models/model_metadata.json") as f:
    meta = json.load(f)

model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, meta["num_classes"])
model.load_state_dict(torch.load("models/resnet18_garbage.pth", map_location="cpu"))
model.eval()
```

## Model File

| File                          |  Size | Best validation accuracy |
| ----------------------------- | ----: | -----------------------: |
| `models/resnet18_garbage.pth` | 43 MB |                    95.5% |

The model file is tracked directly in this repository, so no external download is required. Metadata is stored in `models/model_metadata.json` and includes class names, input image size, normalization values, and model configuration.

## Limitations

* The model is evaluated on a single dataset split, so performance may differ on images with different lighting, backgrounds, or quality.
* The `deployment/` directory currently contains only a placeholder.
* Only the ResNet-18 weights are included. MLP and CNN checkpoints are not included.
* The repository focuses on the training and evaluation workflow, not a complete production deployment.

## What I Learned

* Transfer learning provides a strong accuracy advantage on image classification tasks with moderately sized datasets.
* CNN-based architectures are much better suited for image data than MLPs because they can learn spatial patterns.
* Fine-tuning a pretrained model is often more efficient than training a deep model from scratch.
* Saving model metadata together with model weights is important for reliable inference, because preprocessing must match the training setup.

## License

MIT
