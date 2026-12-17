# Network Intrusion Detection in IoT Networks Using Machine Learning and Apache Spark

## Project Overview

This project focuses on detecting network intrusions using Machine Learning algorithms and Apache Spark (PySpark). It uses the NSL-KDD dataset to classify network traffic as either normal or malicious.

The objective is to build an efficient intrusion detection system, reduce the number of input features, and compare the performance of different classification algorithms.

## Technologies Used

- Python
- Apache Spark
- PySpark
- Jupyter Notebook
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset

The project uses the **NSL-KDD** dataset.

- Training dataset: `KDDTrain+.txt`
- Number of training records: 125,973
- Original features: 41

The target labels are converted into binary classes:

- `0` – Normal traffic
- `1` – Attack traffic

Note: The dataset contains multiple types of network attacks, not only DDoS attacks.

## Methodology

1. Load and explore the NSL-KDD dataset.
2. Clean and prepare the data.
3. Convert categorical features into numerical values.
4. Assemble and normalize the feature vectors.
5. Use Random Forest feature importance to select the 18 most relevant features.
6. Train and evaluate three Machine Learning models:
   - Random Forest
   - Logistic Regression
   - Naive Bayes
7. Compare models using accuracy, precision, recall, and F1-score.
8. Compare the results using 41 features and 18 features.
9. Perform 10-fold cross-validation.

## Results

The Random Forest model achieved the best overall performance using the 18 selected features.

| Metric | Result |
|---|---:|
| Accuracy | 99.70% |
| Attack Precision | 99.88% |
| Attack Recall | 99.48% |
| Attack F1-score | 99.68% |
| Number of selected features | 18 |

Feature selection reduced the input features from 41 to 18, approximately 56.1% fewer features.

## Project Structure

```text
bigdata/
├── data/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── notebooks/
│   └── 01_data_exploration.ipynb
├── outputs/
│   ├── figures/
│   └── results/
├── src/
├── README.md
└── requirements.txt
```

*Adjust the structure above if your actual folders differ.*

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/bahabh/ML-IDS-pyspark.git
cd ML-IDS-pyspark
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate it on Windows

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the notebook

```bash
jupyter notebook
```

Open `notebooks/01_data_exploration.ipynb`.

Make sure the NSL-KDD dataset files are placed in the `data/` directory before running the project.

## Authors

- **Baha Benhassine**
- **Ramzi Ben Romdhane**

## Reference

Nawaz, M., Tahira, S., Shah, D., Ali, S., & Tahir, M. (2025). *Lightweight machine learning framework for efficient DDoS attack detection in IoT networks.* Scientific Reports, 15, 24961.

https://doi.org/10.1038/s41598-025-10092-0