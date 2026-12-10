# Tabletop Object Perception

A PyTorch object detector that finds 7 everyday objects on a table (book, bottle, cell phone, charger, cup, pen, remote) and draws a labelled box around each one. Fine-tuned on my own labelled photos, it found **52 of 52 objects with 96% of its boxes correct** on 10 unseen test photos.

It is my first project towards **embodied AI**: the perception part of a robot, before any planning or movement. Built in Google Colab with my own phone photos plus public COCO data.


<img width="562" height="417" alt="demo_example" src="https://github.com/user-attachments/assets/9196597a-98a1-4a2b-a19c-c6f94f869ea1" />

*Detector output at confidence threshold 0.5 on a new photo that is not in the training or test set (pen and book 1.00, bottle 0.99, remote 0.80, charger 0.79).*

## What it does

Given a photo of a table, it draws a box around each of 7 objects and names it: **book, bottle, cell phone, charger, cup, pen, remote**.

The project has two stages:

1. **Classifier:** looks at one object in a photo and names it.
2. **Detector:** finds several objects in a cluttered photo, with a box and a label for each.

## Results

### Stage 1: classifier (7 classes, tested on 70 of my own photos)

Trained a pretrained ResNet18 on public COCO object crops plus a few of my own photos, and tested it only on my own photos.

| | Result |
|---|---|
| Test accuracy (70 photos, 10 per class) | **94.3%** |
| Weakest classes | cup and remote (8/10 each) |

Earlier steps: a small CNN on Fashion-MNIST (90.3%), transfer learning on Flowers102 (80.2%), and a 3-object pilot on my own photos (about 90 to 93%, a one-photo difference between two runs, so not significant).

### Stage 2: detector (Faster R-CNN, fine-tuned)

COCO-pretrained Faster R-CNN with a new head for my 7 classes, trained on 36 labelled photos (158 boxes) and tested on 10 photos (52 boxes) it never saw.

| Overlap rule | Recall (real objects found) | Precision (its boxes that were right) |
|---|---|---|
| IoU ≥ 0.5 | **100%** (52 of 52) | **96%** |
| IoU ≥ 0.75 (stricter) | 94% | 91% |

IoU = how much a predicted box overlaps the box I drew by hand (1.0 = identical).

For comparison, the COCO-pretrained detector before fine-tuning (notebook 06) could not see pen or charger at all: it called a pen a "knife" and a charger cable a "toothbrush".

## Dataset (detector)

The detector is trained on a dataset I collected and labelled myself.

- **46 phone photos** of my objects on a table (36 train, 10 test), with 3 to 6 objects per photo in different arrangements.
- **210 hand-drawn boxes** in makesense.ai (158 train, 52 test), exported as COCO JSON. The code reads the JSON and scales the boxes along with the resized photo.
- **Labelling rules:** one tight box per visible object; for the charger, the white adapter only, not the cable.
- **Augmentation** (training photos only): random horizontal flip and colour jitter.

| class | train boxes | test boxes |
|---|---|---|
| book | 28 | 9 |
| bottle | 18 | 6 |
| cell_phone | 19 | 6 |
| charger | 24 | 9 |
| cup | 29 | 10 |
| pen | 29 | 8 |
| remote | 11 | 4 |
| **Total** | 158 | 52 |

The classifier (Stage 1) also uses public COCO crops; see the Data section below.

### Demo on new photos

Tested on photos that are in neither the train nor the test set. It found phone, charger, bottle, pen, book and remote correctly at 0.79 to 1.00. One failure: a computer mouse, an object it has never seen, was labelled `cell_phone` (0.53), because the model can only name the 7 classes it knows. A higher confidence threshold (0.8) removed that box in this photo, but I have not measured what a higher threshold does to recall on the test set.

## Limits

- **One main table, same objects.** The training and test photos are all of my own objects on one study table, so the model has learned *my* pen, mug and bottle, not pens, mugs and bottles in general. A few informal demo photos on other surfaces worked, but I have not measured performance on other surfaces, lighting or other examples of these objects.
- **Small test sets.** 70 photos for the classifier and 10 photos (52 objects) for the detector. The numbers are an encouraging sign, not a precise score, and some classes have only 4 to 10 test objects.
- **Run-to-run variation.** I trained the same setup twice. At IoU 0.5 both runs found 52 of 52 objects, with precision 96% and 98%. At IoU 0.75, recall was 94% and 92%. The differences are small, but they show these numbers are not exact, and I did not average over many runs.
- **Unknown objects may get forced into a known class.**
- Not a robot: it finds objects in photos, and does not plan or move anything.

## Repository

| Notebook | What it does |
|---|---|
| `01_pytorch_basics.ipynb` | Tensors, autograd, a training loop, a small CNN |
| `02_transfer_learning.ipynb` | Pretrained ResNet18 on Flowers102 |
| `03_own_dataset.ipynb` | 3 custom objects, augmentation, failure analysis |
| `04_coco_data.ipynb` | Building a dataset from COCO object crops |
| `05_merge_and_transfer.ipynb` | 7-class classifier: COCO crops + my photos, tested on my photos |
| `06_pretrained_detector.ipynb` | A ready-made COCO detector on my photos (it cannot see pen or charger) |
| `07_detector_train_test.ipynb` | Fine-tuning the detector on my labelled photos, precision and recall per class |
| `08_demo.ipynb` | Upload a new photo and see the boxes |

## Data and model

- **My photos and labels are private** and are not in this repo. Labels were drawn by hand in makesense.ai (COCO JSON export). The charger box covers the white adapter only, not the cable.
- **Public data:** object crops from COCO (cocodataset.org), downloaded inside the notebook, not stored here. Check COCO's terms before reuse.
- **Model weights (166 MB) are stored privately** and are not in this repo. They can be rebuilt by running notebook 07 on a GPU.

## Running it

Built for Google Colab (GPU recommended for notebook 07, CPU is fine for the demo). To run the detector notebook with your own photos, create:

```
detect_labeled/
  train/   photos + labels (COCO JSON from makesense.ai)
  test/    photos + labels (COCO JSON)
```

and set the path at the top of the notebook. Class names: book, bottle, cell_phone, charger, cup, pen, remote.

## Next

- Test on other surfaces, lighting and other examples of each object
- Measure the effect of the confidence threshold on the test set
- A lighter detector for a live camera demo
- Simulation and ROS 2, towards connecting perception to a robot

## Tools

Python, PyTorch, torchvision, Google Colab, makesense.ai

## What I learned
- A validation set taken from the same photo session as the training set scored 100%, while the held-out test photos exposed the real weaknesses. The held-out test set is what counts.
- Class definitions matter: COCO's "cup" includes drinking glasses, so my classifier confused cups with bottles until I fine-tuned deeper layers (cup 47% to 83% on COCO crops).
- Looking at the mistakes taught me more than the accuracy: in the 3-object pilot, brightness differed between classes, so the model might have used lighting as a shortcut. I could not confirm this with so few photos.
- Fine-tuning a detector needs labelled boxes, which meant labelling 46 photos by hand. A ready-made detector could not see pen or charger at all.

##

Asmi Jain, B.Tech (Computer Science and Business Systems), Pandit Deendayal Energy University
