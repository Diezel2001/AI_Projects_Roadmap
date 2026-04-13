# Titanic - Machine Learning from Disaster

This project predicts Titanic passenger survival using the Kaggle dataset: [Titanic Competition](https://www.kaggle.com/competitions/titanic).


## What I Did

- **Data Cleaning & Feature Engineering:**  
  - Filled missing Age and Fare with medians.  
  - Filled missing Embarked with the most common port.  
  - Extracted and standardized titles (Mr, Mrs, Miss, Master) from Name.  
  - Encoded categorical features (Sex, Embarked, Cabin, Title) into numbers.  
  - Created FamilySize from SibSp and Parch.

- **Model Training:**  
  - Tested multiple models: Logistic Regression, Random Forest, Gradient Boosting, SVM, and KNN.  
  - Evaluated using validation accuracy and precision.  
  - Generated predictions and submission files for each model.


## Tools Used

- Python  
- pandas  
- scikit-learn  
- Jupyter Notebook 


## Results

- .csv files are results submitted to Kaggle
- Achieved a **public leaderboard accuracy of 76.315%**.  
- Comparing models helped identify effective approaches and set a solid baseline.


## Prerequisites

Install dependencies:

```bash
pip install -r requirements.txt

|

