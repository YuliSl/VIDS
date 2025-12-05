# Quantifying Uncertainty in the Presence of Distribution Shifts

This repository accompanies the paper
Quantifying Uncertainty in the Presence of Distribution Shifts https://arxiv.org/abs/2506.18283

#### Requirements
The file `requirements.txt` lists the package requirements. 

For convenience, each experiment presented in the paper is accompanied by a self-contained, executable Colab notebook, running a single repetition of the corresponding setup.
No installation or setup is needed — open in Colab and click Run all.
_______________________________________________________

##### Simulations
- `Hetroscedastic.ipynb` 
- `Logistic.ipynb`

##### Classification Experiments
- `CIFAR_C.ipynb`
- `CELEB_A.ipynb` 

##### Reression Experiments
- `UCI.ipynb` 

##### Code Files
All notebooks rely on the following core implementation files:
- `uncertainty.py`: our method (VIDS)
- `utils.py`: helper functions
- `previous_methods.py`: adapted code for DUE, SNGP, DUL

