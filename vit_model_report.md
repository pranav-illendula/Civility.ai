# ViT-Based NSFW Image Classification --- Final Model Report

## 1. Project overview

This report documents the model architecture, dataset, training
procedure, software environment, and reported image-level evaluation of
a binary NSFW classifier based on Vision Transformer (ViT).

  -----------------------------------------------------------------------
  Item                              Value
  --------------------------------- -------------------------------------
  Task                              Binary image classification

  Classes                           NSFW, Neutral

  Model implementation              `ViTForImageClassification`

  Pretrained checkpoint             `google/vit-base-patch16-224-in21k`

  Total dataset                     27,731 images

  Training subset                   16,638 images (60%)

  Validation subset                 5,546 images (20%)

  Test subset                       5,547 images (20%)

  Training framework                PyTorch + Hugging Face Transformers

  Optimizer                         AdamW

  Batch size                        16

  Training duration reported        5 epochs (3 initial + 2 resumed from
                                    checkpoint)

  Training hardware                 Kaggle, 2 × NVIDIA Tesla T4

  Reported test accuracy            **96.79%**
  -----------------------------------------------------------------------

Model initialization:

``` python
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    num_labels=2
)
```

## 2. Dataset composition

The complete dataset contains **27,731 images**.

  Subset             Images   Percentage
  ------------ ------------ ------------
  Training           16,638          60%
  Validation          5,546          20%
  Test                5,547          20%
  **Total**      **27,731**     **100%**

The earlier approximate figure of 20,000 referred to the combined
training and validation subsets (22,184 images), not the complete
dataset.

### Training class distribution

The uploaded notebook records the following training-label counts:

  Class         Label   Training images
  ----------- ------- -----------------
  NSFW              0            10,051
  Neutral           1             6,587
  **Total**                  **16,638**

### Validation class distribution

The project owner supplied the following validation-label counts:

  Class         Label   Validation images     Share
  ----------- ------- ------------------- -------------
  NSFW              0               3,350    60.40%
  Neutral           1               2,196    39.60%
  **Total**                     **5,546**  **100.00%**

### Test class distribution

  Class         Test images         Share
  ----------- ------------- -------------
  NSFW                3,351        60.41%
  Neutral             2,196        39.59%
  **Total**       **5,547**   **100.00%**

### Dataset provenance and integrity

-   The train, validation, and test folders were already separated when
    the dataset was downloaded.
-   Verified that duplicate and near-duplicate images were checked across
    the training, validation, and test splits.

## 3. Model architecture and training configuration

### Architecture

-   Vision Transformer Base, Patch16, 224 × 224.
-   Pretrained checkpoint: `google/vit-base-patch16-224-in21k`.
-   Two output classes: NSFW (0) and Neutral (1).

### Two-stage training procedure

**Stage 1 --- classifier training (3 epochs)**

The ViT backbone was frozen and the classification head was trained:

``` python
for param in model.vit.parameters():
    param.requires_grad = False

model.classifier = nn.Linear(model.config.hidden_size, 2)
```

The optimizer was configured for the classifier parameters:

``` python
optimizer = optim.AdamW(
    model.classifier.parameters(),
    lr=5e-5
)
```

The notebook uses weighted cross-entropy loss. The class counts used to
calculate the weights are `[10051, 6587]`, in `[NSFW, Neutral]` order.

**Stage 2 --- checkpoint-resumed fine-tuning (2 additional epochs)**

The last two ViT encoder layers were unfrozen:

``` python
for param in model.vit.encoder.layer[-2:].parameters():
    param.requires_grad = True
```

The optimizer was configured as:

``` python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-5
)
```

### Training settings

  ---------------------------------------------------------------------
  Setting                            Value
  ---------------------------------- ----------------------------------
  Initial-stage optimizer            AdamW

  Initial-stage learning rate        `5e-5`

  Resumed-stage optimizer            AdamW

  Resumed-stage learning rate        `1e-5`

  Batch size                         16

  Training DataLoader shuffle        `True`

  Validation DataLoader shuffle      `False`

  Test DataLoader shuffle            `False`

  Loss                               Weighted `CrossEntropyLoss`

  Initial trainable parameters       Classification head

  Resumed trainable parameters       Classification head and last two
                                     ViT encoder layers

  Total epochs reported              5
  ---------------------------------------------------------------------

Training DataLoader:

``` python
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)
```

## 4. Image preprocessing and augmentation

The training notebook defines:

``` python
basic_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
```

Therefore, the documented training preprocessing is:

-   Resize images to 224 × 224.
-   Convert images to PyTorch tensors.
-   No ImageNet mean/std normalization in the shown training transform.
-   No additional augmentation operations are shown in the notebook.


## 5. Training progress available

The first three epochs were completed in one training run. Training then
resumed from a checkpoint for two additional epochs.

  Epoch     Training loss   Validation accuracy
  ------- --------------- ---------------------
  1                0.5416                94.48%
  2                0.3665                95.80%
  3                0.2756                96.56%
  4         Not available         Not available
  5         Not available         Not available

The resumed epochs' per-epoch training loss and validation accuracy are
unavailable for epoch 4 and 5.

The available first-three-epoch logs show decreasing training loss
(0.5416 → 0.3665 → 0.2756) and increasing validation accuracy (94.48% →
95.80% → 96.56%).

## 6. Software environment

Versions visible in the uploaded notebook's execution outputs and
metadata:

  Component                   Version / value
  --------------------------- -----------------
  Python                      3.12.12
  PyTorch                     2.10.0+cu128
  Torchvision                 0.25.0+cu128
  Transformers                5.0.0
  Scikit-learn                1.6.1
  NumPy                       2.0.2
  Pandas                      2.3.3
  Matplotlib                  3.10.0
  NVIDIA driver CUDA report   13.0
  PyTorch CUDA build          12.8

## 7. Hardware

The notebook's GPU output identifies two NVIDIA Tesla T4 GPUs in the
Kaggle environment.

  Device   GPU
  -------- -----------------
  GPU 0    NVIDIA Tesla T4
  GPU 1    NVIDIA Tesla T4


## 8. Reported test evaluation

The later evaluation result supplied by the project owner covers 5,547
test images.

**Reported overall test accuracy: 96.79%**

### Classification report

  ------------------------------------------------------------------------
  Class             Precision         Recall       F1-score        Support
  ------------ -------------- -------------- -------------- --------------
  NSFW                 0.9818         0.9648         0.9732          3,351

  Neutral              0.9476         0.9727         0.9600          2,196

  **Macro          **0.9647**     **0.9687**     **0.9666**      **5,547**
  average**                                                 

  **Weighted       **0.9683**     **0.9679**     **0.9680**      **5,547**
  average**                                                 
  ------------------------------------------------------------------------

### Confusion matrix

Rows are actual labels; columns are predicted labels.

  Actual / Predicted      NSFW   Neutral
  -------------------- ------- ---------
  **NSFW**               3,233       118
  **Neutral**               60     2,136

-   NSFW correctly classified as NSFW: **3,233**
-   NSFW false negatives: **118**
-   Neutral false positives: **60**
-   Neutral correctly classified as Neutral: **2,136**

### Class-specific metrics

  Metric          NSFW   Neutral
  ----------- -------- ---------
  Precision     98.18%    94.76%
  Recall        96.48%    97.27%
  F1-score      97.32%    96.00%
  Support        3,351     2,196

-   Macro F1-score: **96.66%**
-   Weighted F1-score: **96.80%**
-   NSFW false-negative rate: `118 / 3351` = **3.52%**
-   Neutral false-positive rate: `60 / 2196` = **2.73%**

The evaluation code uses:

``` python
predictions = probabilities.argmax(dim=1)
```

Thus, the reported predictions use the argmax decision rule, not a
separately tuned NSFW probability threshold.

**Evaluation-output provenance:** The uploaded notebook includes an
earlier test-loop output of 96.23%. The later evaluation run and
detailed metrics supplied in the conversation report 96.79%. These are
distinct recorded outputs. This report identifies 96.79% as the later
reported result; the preprocessing caveat above should be resolved by a
consistent rerun.


