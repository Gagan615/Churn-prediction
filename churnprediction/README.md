## IBM Telco Customer Churn – EDA & Insights

This repository contains an exploratory data analysis (EDA) project on a **synthetic IBM Telco customer churn dataset**. The goal is to understand customer behaviour, quantify churn, and surface the key drivers that distinguish customers who churn from those who stay.

The main work is implemented in the Jupyter notebook `churnprediction.ipynb`.

---

## Project Structure

- **`churnprediction.ipynb`**: Main notebook with data loading, cleaning checks, EDA and churn analysis.
- **`synthetic_ibm_telco_50k.csv` / `synthetic_ibm_telco_50k_v2.csv`**: Synthetic customer-level telco churn data (50,000 rows, ~34 columns).  
  The notebook automatically tries to load `synthetic_ibm_telco_50k_v2.csv` first, then falls back to `synthetic_ibm_telco_50k.csv`.
- *(Optional)* **GUI folder** (for example `gui/app.py` and `gui/requirements.txt` if you include the interactive app described below).

> If you are viewing this on GitHub and do not see the CSV file, you will need to download the synthetic IBM Telco churn dataset separately and place it in the project root with one of the filenames above.

---

## Environment & Dependencies

The notebook uses standard Python data-science libraries:

- `python` (3.8+ recommended)
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`

You can install them into a virtual environment with:

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install pandas numpy matplotlib seaborn
```

If you already have a `requirements.txt` for this project, you can alternatively run:

```bash
pip install -r requirements.txt
```

---

## GUI Application (Optional)

You can also add / run a small GUI around this project to interactively explore predictions or visualisations.

- **Location**: typically a separate `gui` folder alongside this notebook, e.g.:
  - `gui/app.py` – main GUI application (for example, built with `streamlit`, `tkinter` or another framework).
  - `gui/requirements.txt` – additional dependencies required by the GUI.

### Running the GUI (example)

From the project root:

```bash
cd gui
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Adjust the commands if your GUI uses a different framework (for example, `streamlit run app.py`).

---

## How to Run the Notebook

1. **Clone or download** this repository.
2. Ensure the dataset file is in the project root as `synthetic_ibm_telco_50k.csv` or `synthetic_ibm_telco_50k_v2.csv`.
3. Create and activate a virtual environment (optional but recommended).
4. Install dependencies (see above).
5. Launch Jupyter:

```bash
jupyter notebook
```

6. Open `churnprediction.ipynb` and run the cells in order.

You can also use other notebook frontends such as **JupyterLab**, **VS Code**, or **Google Colab** by uploading the notebook and dataset there.

---

## Analysis Overview

The notebook is structured roughly as follows:

- **1. Setup & Loading**
  - Imports libraries, configures plotting style.
  - Loads the synthetic IBM Telco churn dataset and prints the shape (50,000 × 34).
  - Displays sample rows and column information.

- **2. Data Quality Checks**
  - Confirms column types (customer demographics, services, contract information, charges, churn labels and scores).
  - Checks for missing values and reports that **no missing values** are present.

- **3. Univariate Analysis**
  - Visualises distributions of key variables (e.g. tenure, monthly charges, churn score).
  - Summarises the target variable and computes the **overall churn rate (≈ 48%)**.

- **4. Churn Patterns & Drivers**
  - Explores how churn varies across:
    - Demographic features (e.g. gender, senior citizen, dependents).
    - Service usage (phone service, internet service, add-ons such as security, backup, streaming).
    - Contract type, billing method, and payment method.
  - Uses plots (countplots, histograms, boxplots, etc.) to visualise relationships.

- **5. Business Insights**
  - Identifies profiles of high-risk customers (e.g. certain contract/billing combinations, high support ticket counts, specific churn reasons).
  - Highlights opportunities for retention strategies based on the engineered churn scores and CLTV.

> Note: The dataset is synthetic and engineered for educational/analytical purposes. Insights are illustrative and not from real customers.

---

## Reproducibility & Customisation

- You can plug in your **own customer churn dataset** (with similar structure) by updating the data loading cell in the notebook.
- All visualisations are generated with `matplotlib` and `seaborn`, so you can easily:
  - Change styles and colour palettes.
  - Add new plots or metrics.
  - Extend the notebook into a full modelling workflow (e.g. training classification models).

---

## Authors

This analysis was prepared as a group project by:

- Gagandeep Singh 
- Kyna Sood  
- Yash Jadhav  
- Manya Sabhrewal     
- Yukti Rani 

---

## License

If you plan to make this project public, you may add a license (for example, MIT) here. Otherwise, keep the default GitHub settings for a private or classroom project.

