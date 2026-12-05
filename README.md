# Tabletop Object Perception

A computer vision project to learn PyTorch and build the "eyes" of a robot: a system that identifies everyday objects on a table and where they are.


## Status

Work in progress.

- [x] Stage 1: PyTorch fundamentals (tensors, autograd, training loop)
- [x] Stage 1: Simple network and a small CNN on Fashion-MNIST
- [ ] Stage 2: Custom dataset of everyday objects and transfer learning
- [ ] Stage 3: Honest evaluation (confusion matrix, failure analysis, unseen environment)
- [ ] Stage 4: Object detection and a demo app

## Results so far (Fashion-MNIST, 5 epochs)

| Model | Test accuracy |
|---|---|
| Fully connected network (SGD) | 86.52% |
| Small CNN (Adam) | 90.31% |

#

## Tools

Python, PyTorch, torchvision, matplotlib, Google Colab.
