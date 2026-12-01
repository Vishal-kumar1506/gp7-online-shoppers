# GP7 — The Conversion Catalysts

## Online Shoppers Purchasing Intention

This repository contains the GP7 project notebooks and proposal presentation for the Online Shoppers Purchasing Intention Dataset.

Dataset: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

## Contents

- `practice_notebooks/P1_initial_exploration.ipynb` — initial data exploration
- `practice_notebooks/P2_EDA_questions.ipynb` — EDA questions and visual analysis
- `practice_notebooks/P3_interactive.ipynb` — interactive Plotly and Panel exploration
- `GP7_Online_Shoppers_Final.pptx` — final project presentation with model results and conclusions

## Running the notebooks

The notebooks load the dataset directly from the UCI repository. Run them in order with Python 3 and Jupyter or Google Colab. P3 installs and uses Panel for the interactive dashboard cells.

### Run from GitHub with Google Colab

Open the repository, open a notebook inside `practice_notebooks`, and choose **Open in Colab** if the option is available. If it is not visible, copy the notebook's GitHub URL and replace the beginning with:

`https://colab.research.google.com/github/`

For example, the P3 notebook can be opened at:

`https://colab.research.google.com/github/Vishal-kumar1506/gp7-online-shoppers/blob/main/practice_notebooks/P3_interactive.ipynb`

In Colab, run the cells from top to bottom. P3 installs Panel in its first cell. The notebooks download the dataset automatically, so a separate dataset download is not required.

### Run locally with Jupyter

Clone the repository, install the notebook dependencies, and start Jupyter:

```bash
git clone https://github.com/Vishal-kumar1506/gp7-online-shoppers.git
cd gp7-online-shoppers
python -m pip install pandas seaborn matplotlib plotly panel scikit-learn jupyter
jupyter notebook
```
