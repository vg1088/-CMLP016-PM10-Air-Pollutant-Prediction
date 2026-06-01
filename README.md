# CMLP016 – PM10 Air Pollutant Prediction

## Repository Name
`pm10-prediction-svm`

## Dataset
Kaggle Dataset: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

## Project Objective

Develop a Machine Learning model using Support Vector Machine (SVM) to predict PM10 air pollutant concentrations based on environmental and air quality parameters to support environmental monitoring and pollution forecasting.

---

## Milestone 1: Project Setup and Dataset Preparation

### Tasks
- Create GitHub repository structure
- Create a `data/` folder for dataset storage
- Download air quality dataset from Kaggle
- Place dataset files inside the `data/` folder
- Organize project folders and files
- Install required Python libraries
- Configure development environment
- Explore dataset structure and pollutant attributes
- Define project workflow and objectives

### Deliverable
Project environment configured and dataset prepared inside the `data/` folder.

---

## Milestone 2: Data Preprocessing and Exploratory Analysis

### Tasks
- Load dataset from the `data/` folder into Python
- Handle missing and duplicate records
- Select PM10 as the target variable
- Normalize numerical feature values
- Perform feature engineering
- Conduct exploratory data analysis (EDA)
- Visualize PM10 trends and pollutant relationships
- Analyze environmental factors affecting PM10 levels
- Split dataset into training and testing datasets

### Deliverable
Processed dataset ready for model training.

---

## Milestone 3: Model Development and Training

### Tasks
- Select Support Vector Regression (SVR) model
- Configure SVM kernel and model parameters
- Train PM10 prediction model
- Monitor training performance
- Perform hyperparameter tuning
- Save trained model checkpoints
- Compare model performance iterations
- Improve prediction accuracy

### Deliverable
Trained PM10 air pollutant prediction model.

---

## Milestone 4: Model Evaluation and Results Analysis

### Tasks
- Evaluate model performance
- Calculate MAE (Mean Absolute Error)
- Calculate RMSE (Root Mean Square Error)
- Measure R² score
- Compare predicted vs actual PM10 values
- Visualize prediction performance
- Identify model limitations
- Document findings and observations
- Update README documentation

### Deliverable
Final PM10 prediction system with performance evaluation.

---

## Expected Outcome

Develop an AI-powered PM10 forecasting system capable of predicting air pollutant concentrations and supporting environmental quality monitoring.

---

## Technologies Used

- Python
- Scikit-learn
- Support Vector Machine (SVM)
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Project Structure

```text
├── data/                    # Kaggle dataset storage (city_day.csv)
├── results/
│   ├── figures/             # EDA and evaluation plots
│   └── reports/             # Metrics and predictions CSV
├── models/                  # Trained SVR model and scaler
├── src/                     # Preprocessing, training, evaluation modules
├── scripts/                 # Kaggle download and sample data utilities
├── notebooks/               # Optional Jupyter notebooks
├── docs/                    # Methodology documentation
├── main.py                  # Main execution entry point
├── requirements.txt
├── HOW_TO_RUN.md            # Step-by-step run instructions
└── README.md
```

## Quick Start

See **[HOW_TO_RUN.md](HOW_TO_RUN.md)** for setup, dataset download, and running `main.py`.

---

## Future Improvements

- Improve PM10 prediction accuracy
- Integrate real-time environmental sensor data
- Add weather-based forecasting features
- Optimize SVM hyperparameters
- Deploy as an environmental monitoring application
