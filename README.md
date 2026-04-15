**Covers:** L9-L12
**Grading:** G (pass/fail)
**Deadline:** Look at the discord channel for assignment 3
**Submit via:** GitHub Classroom by making commits WHERE YOU MAKE SURE YOU FOLLOW THE INSTRUCTIONS ON THE FILE NAMES, and posting your deployed link (or documented deployment exemption proof, if approved by the requirements below) in a **thread** in the assignment_3 channel on discord

## What are we doing?

Pick an image dataset, build three models on it (MLP, CNN, fine-tuned pretrained model), compare them, and deploy your best model behind an API.

This is the full image ML journey from L9-L12 applied to a new problem. You'll see firsthand why architecture matters: the MLP will usually struggle, the CNN should do better, and the fine-tuned model will often perform best with less training. By the end, you'll have a working image classifier accessible via an API - the same pattern used in production ML systems.

Compared to tabular data, the input is now raw pixels rather than meaningful columns, so the architecture matters much more. The goal of this assignment is not to squeeze out the highest possible metric - it's to understand why different neural network designs behave differently on the same image task.

Start this assignment **now**. Do **not** wait until we've gone through every lesson in this block. The assignment is meant to be built up over the lessons: pick the dataset, do the exploration, and get the MLP/CNN parts moving early, then add fine-tuning and deployment as we cover the later material.

## The assignment

### 1. Pick a dataset

Choose an image classification dataset that:

- Was **not** used in any lesson notebook (not the bird dataset, not MNIST, not CIFAR-10, not Oxford Pets, not Flowers102)
- Has **5-20 classes**
- Has at least **500 images total** (more is better, but don't go over ~50K or training will take forever)
- Images should be **color (RGB)**

Some options to get you started (or find your own):

| Dataset | Images | Classes | Source |
| --- | --- | --- | --- |
| EuroSAT | 27K | 10 (satellite land use) | `torchvision.datasets.EuroSAT` |
| FGVCAircraft | 10K | 30 (aircraft manufacturers) | `torchvision.datasets.FGVCAircraft` |
| DTD (textures) | 5.6K | 47 (subset to 10-15) | `torchvision.datasets.DTD` |
| Food-101 | 101K | 101 (subset to 10-15) | `torchvision.datasets.Food101` |
| Intel Image Classification | 25K | 6 (buildings, forest, glacier, mountain, sea, street) | Kaggle |
| Stanford Dogs | 20K | 120 (subset to 10-20) | Kaggle |
| Garbage Classification | 15K | 12 (cardboard, glass, metal, paper, plastic, trash, ...) | Kaggle |

Torchvision datasets are the easiest - one line to download. Kaggle datasets work fine too. If you find something interesting on your own, even better.

### 2. Build the MLP (PyTorch)

Follow the same approach from L9:

- **Explore** - visualize sample images, check class balance, image sizes
- **Preprocess** - resize all images to a fixed size (e.g. 128x128), normalize per-channel, set up data augmentation for training (flips, rotations, color jitter)
- **Build a Dataset and DataLoader** - custom PyTorch Dataset (or use torchvision's ImageFolder), batched DataLoaders
- **Build the MLP** - `nn.Flatten()` followed by linear layers. This will have a huge number of parameters - that's the point
- **Train** - training loop with validation tracking, CrossEntropyLoss, Adam optimizer
- **Evaluate** - accuracy, confusion matrix, per-class accuracy, loss curves

The MLP will probably plateau at a mediocre accuracy. That's expected - document what you observe.

### 3. Build a CNN (PyTorch)

Using the same dataset and preprocessing:

- **Build a CNN from scratch** - use the Conv -> BatchNorm -> ReLU pattern from L11. Stride-2 layers to reduce spatial dimensions, growing channels
- **Train** - same training loop, but the CNN should train faster and reach higher accuracy
- **Evaluate** - same metrics as the MLP. Compare parameter counts

### 4. Fine-tune a pretrained model

Now use transfer learning:

- **Load a pretrained model** - ResNet-18 is a perfectly fine default, but you are encouraged to try a more modern torchvision model if you want. Good practical options include EfficientNet-B0, EfficientNet-V2-S, MobileNetV3-Large, or ConvNeXt-Tiny with pretrained weights
- **Replace the classification head** for your number of classes
- **Use the preprocessing that matches the pretrained weights** - the safest approach is to use the weights object's transforms. If you use a classic ImageNet model where that matches `mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`, that's fine too
- **Phase 1** - freeze the backbone, train only the head for 3-5 epochs
- **Phase 2** - unfreeze everything, fine-tune with a lower learning rate for 5-10 epochs
- **Evaluate** - same metrics

You do **not** need to pick an extremely heavy model. In many cases, a smaller modern model such as MobileNetV3-Large, EfficientNet-B0, or ConvNeXt-Tiny is a better choice than jumping to the biggest model you can find.

### 5. Compare all three

Show a comparison table:

```
Model                     Params        Best Val Accuracy
MLP (from scratch)        ~12,000,000   0.48
CNN (from scratch)        ~400,000      0.71
ResNet-18 (fine-tuned)    ~11,700,000   0.93
```

Your numbers will be different, but the pattern should usually be clear: the MLP often struggles, the CNN usually does better with fewer parameters, and the fine-tuned model often performs best. If your results differ, explain why you think that happened.

Include learning curves (train/val accuracy over epochs) for all three on the same plot if possible.

Write a brief reflection (a few sentences, in your own words): why did the fine-tuned model win? What did the MLP fail to learn?

### 6. Deploy your best model

Build a **FastAPI app** that serves predictions from your best model:

```
POST /predict  ->  {"prediction": "glacier", "confidence": 0.91}
```

It should:

- Accept an image (file upload or base64-encoded)
- Return the predicted class and confidence score
- Run locally with `docker-compose up`
- Run in a Docker container on **your own server** so it is reachable from a public link
- Include a **visual way to test the model** - Streamlit is the easiest option, but a simple frontend or upload page is also fine
- Include a README explaining how to run it locally and how to send an image to the endpoint

You only need to deploy one model (your best one). If you want to deploy all three behind separate endpoints (`/predict/mlp`, `/predict/cnn`, `/predict/finetuned`), that's a nice bonus but not required.

If your best model turns out to be too heavy to deploy on your own server, you can be exempt from the **public deployment** requirement, but only if you provide proof. That proof must include:

- The specs of the server you tried to deploy to
- The model size or artifact size
- Evidence that the deployment failed because the model was too heavy (logs, screenshots, OOM messages, or similar)
- A short video showing the Dockerized app working locally, including the visual testing interface

This exemption is only for the public deployment part. You should still containerize the app and show that it works locally.

### 7. Post your Discord thread

Create a thread in the **assignment_3** Discord channel. Your thread must include:

1. **Your dataset** - name, source link, and which classes you used if you filtered the dataset or picked a subset
2. **Screenshot of your comparison table** - actual notebook output showing metrics for all three models
3. **Screenshot of your best model's confusion matrix** - actual notebook output
4. **Screenshot of example predictions** - show 3-6 predictions from your best model, including at least one incorrect prediction if possible
5. **Your deployed link** - a public URL to the Dockerized app running on **your own server**. It should include the visual testing interface
6. **If you are claiming a deployment exemption** - include your proof instead of a public link: server specs, model size, failed deployment evidence, and a short video showing the Dockerized app working locally
7. **Try 1-2 classmates' projects** - reply to their thread with what you tested, what prediction you got, and whether the result seemed reasonable.

### 8. Ask an agent to verify that you've followed the instructions as part of this assignment - IMPORTANT!

- You should have a notebook showcasing the process
- The deployed app should be available and running, or your deployment exemption proof should be complete

### 9. BONUS (Optional) - Object Detection

If you finish the main assignment and want to explore detection:

- Pick a detection dataset (Construction PPE, Brain Tumor, or anything from Roboflow Universe)
- Fine-tune a YOLO model using ultralytics (`model.train(data='your-dataset.yaml', epochs=15)`)
- Evaluate with mAP metrics
- Add a `/detect` endpoint to your API that accepts an image and returns bounding boxes with labels and confidence scores
- Show a few example predictions with boxes drawn on the images in your notebook

This is entirely optional. It uses a different library (ultralytics) and a different task (detection vs classification), but the transfer learning principle is the same.

## How to work

Same as previous assignments - use Claude Code, Cursor, or any AI coding tool. It's encouraged. But don't just accept what the agent gives you. The goal is understanding.

Some specific things to watch out for in this assignment:

- **Image size matters.** Larger images = more parameters in the MLP = slower training. Start with 128x128 or even 64x64 for the MLP. For the fine-tuned model, use 224x224 (that's what ImageNet models expect).
- **Use the preprocessing that matches your pretrained weights.** This is one of the most common mistakes. Prefer `weights.transforms()` from torchvision instead of assuming every pretrained model uses exactly the same preprocessing. For the MLP and CNN from scratch, you can compute your own stats or use ImageNet's.
- **Augmentation is critical for small datasets.** With only a few hundred images per class, the model will memorize without augmentation. At minimum: random horizontal flip, random rotation, color jitter. Only augment training data.
- **The MLP will be slow and bad.** That's the point. Don't spend hours tuning it - get a baseline, document the accuracy, and move on. The comparison is the learning.
- **Freeze before you fine-tune.** Always train the head first with the backbone frozen. If you unfreeze everything immediately with a high learning rate, you'll destroy the pretrained weights.
- You should not rely on fastai - use pure PyTorch. Bring in external dependencies only when it makes sense (e.g. ultralytics for the YOLO bonus).
- **Test your deployment early.** Get a basic FastAPI endpoint accepting an image before you finish the notebook, then add the visual testing interface and get it running in Docker on your own server before the last day.

## What to submit

Your GitHub Classroom repo should contain:

- **A notebook** called **images.ipynb** showing the full pipeline: data exploration, MLP training, CNN training, fine-tuning, comparison table, evaluation metrics for all three models
- **A working deployment** (FastAPI app with at least one prediction endpoint) containerized with Docker, deployed on your own server, and paired with a visual testing interface such as Streamlit or a simple frontend, plus a README explaining how to run it locally and how to send images
- **Your saved model(s)** - at minimum the fine-tuned model's state dict. If too large for git, include download instructions.

## Godkänd

To pass, you must do ALL of the following:

**Notebook:**

- You used an image dataset not used in class
- Your notebook is called **images.ipynb** and shows data exploration, preprocessing, augmentation, and train/val split
- You trained a PyTorch MLP from scratch on the images
- You trained a PyTorch CNN from scratch on the same images
- You fine-tuned a pretrained model (ResNet, EfficientNet, MobileNet, ConvNeXt, or similar) using the two-phase approach (freeze head, then unfreeze)
- All three models are evaluated with accuracy, confusion matrix, and per-class metrics
- Your notebook shows a comparison table with metrics from all three models
- Your work shows understanding - you can explain what your code does if asked

**Deployment:**

- You have a working FastAPI app that accepts an image and returns a prediction with confidence, running in Docker and deployed on your own server
- You provide a visual way to test the model, such as a Streamlit app or similar frontend
- If the model was too heavy to deploy publicly, you provided the full proof bundle described in step 6 and showed the Dockerized app working locally

**Discord thread:**

- You posted a thread in the assignment_3 channel with all 7 items from step 7, including either a public deployed link or a valid deployment exemption proof bundle
