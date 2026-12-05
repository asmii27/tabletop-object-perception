# Tabletop Object Perception

A computer vision project to learn PyTorch and build the "eyes" of a robot: recognising everyday objects from phone photos. Part of my path towards embodied AI.

**Status:** work in progress

## Done so far
- PyTorch basics and a small CNN on Fashion-MNIST (90.3% test accuracy)
- Transfer learning with ResNet18 on Flowers102 (80.2%)
- Custom 3-object dataset (book, charger, pen): 93.3% test accuracy on 30 photos, with a failure analysis

## Next
- More objects, varied lighting, a fresh test set
- Mix in public data, fine-tune deeper layers, object detection

## Run it
Google Colab with a GPU. The dataset is my own photos and is private, so set `DATA_ROOT` in the notebook to your own folder of photos (one subfolder per object).
