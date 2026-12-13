# MRI ↔ CT Synthesis (DDPM)

This repository provides code for generating **CT from MRI**. The models are trained and validated on the public **SynthRAD2023 brain dataset** and an in-house **head-and-neck cancer** dataset. The code can also be used for **MRI generation from CT**.

## Data Organization

Organize your data as follows:

- `imagesTr/` and `labelsTr/` for **training**
- `imagesVal/` and `labelsVal/` for **validation**

## Training

Use the following scripts:

- `trainMri2CT.py` — CT generation from MRI  
- `trainCT2Mri.py` — MRI generation from CT

## Paper

Original paper: https://aapm.onlinelibrary.wiley.com/doi/abs/10.1002/mp.16847

## Visualization & Metrics

Use `ddpm.ipynb` to visualize final results and compute evaluation metrics.

---

## Author

**Shima Sargordi**, AI / ML Engineer, Montreal

[Website](https://shsargordi.github.io) | [LinkedIn](https://www.linkedin.com/in/shima-sargordi-6486597a) | [GitHub](https://github.com/shsargordi)
