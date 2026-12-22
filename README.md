# Predicting Credit Card Customer Churn: Logistic Regression vs Random Forest

A machine learning project that predicts which credit card customers are likely to leave a bank. The project compares two machine learning models, Logistic Regression and Random Forest, to see which one performs better. It also looks at the factors that may be related to customers leaving and the limitations of the models.

## Project Overview

Banks want to identify customers who may close their credit card accounts so they can contact them before they leave.

This project uses customer information and previous card activity to predict whether a customer will stay or leave. Since the dataset already contains the actual outcomes, this is a **supervised binary classification** problem.

The dataset is also imbalanced because only 16.1% of the customers left the bank.

**Main question:** Can customer information and credit card activity help predict which customers are likely to leave? Also, does Random Forest perform better than Logistic Regression?

## Dataset and Attribution

Dataset: [Credit Card Customers](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) on Kaggle.

Uploaded by: [CHECK: uploader name on the Kaggle page]

License: CC0 1.0 Universal (public domain dedication).

The CSV file is not included in this repository. Instructions for downloading it can be found in `data/README.md`.

- 10,127 customers and 23 columns.
- Target column: `Attrition_Flag` (8,500 existing customers and 1,627 customers who left the bank, which is 16.1%).
- The dataset contains customer details such as age, gender, education and income. It also includes information about their relationship with the bank, credit limits, account activity and transaction behaviour.

## Methodology

### 1. Data Inspection

- Checked the number of rows and columns, data types, missing values and duplicate records.
- There were no missing values or duplicate records, and all numerical columns were read correctly.
- Education, marital status and income had an "Unknown" category. This means that even though there were no missing values, some customer information was still unavailable.
- Found two extra columns at the end of the dataset that contained predictions from a Naive Bayes model. Since these columns already contained information about the target, keeping them could allow the model to learn the answers instead of making its own predictions. Therefore, they were removed.

### 2. Data Cleaning

- Removed the two extra Naive Bayes columns and `CLIENTNUM`, which is only a customer ID and does not help with prediction. This left 19 features and one target column.
- Changed the target values to 1 = customer left and 0 = customer stayed. This makes it easier to measure how well the models identify customers who leave.
- Kept the "Unknown" categories because their churn rates were similar to the other categories. Removing them would also mean losing around 30% of the customers.
- Checked the data for unusual values. Customer relationships with the bank ranged from 1.1 to 4.7 years. The youngest age at account opening was 23. Only a few records had zero values in the two activity change columns, and these values seemed reasonable, so they were kept.

### 3. Exploratory Data Analysis

- Compared customer churn rates across different categories.
- Compared numerical features between customers who stayed and those who left.
- Looked at how churn rates changed with different customer activity levels.
- Created a correlation matrix to understand the relationships between features.
- Found that some features were closely related. For example, the average available credit is calculated using the credit limit and revolving balance. Transaction amount and transaction count were also strongly related, with a correlation of 0.81.

### 4. Train/Test Split

- Divided the dataset into 80% training data and 20% testing data.
- Used stratified splitting to keep the percentage of customers who left similar in both datasets.
- The training set contained 8,101 customers, while the test set contained 2,026 customers.
- The test set contained 325 customers who left the bank.
- The test data was kept separate and used only for the final model evaluation. Model selection and threshold decisions were made using the training data.

### 5. Preprocessing

- Used Standard Scaling to bring numerical features to a similar scale. This is important for Logistic Regression.
- Used One-Hot Encoding to convert the five categorical columns into numerical values that the models could understand.
- Removed `Avg_Open_To_Buy` because it could already be calculated using two other features in the dataset.
- Used a Scikit-learn Pipeline to keep the preprocessing steps organised and prevent information from the test data from affecting the training process.
- After preprocessing, there were 35 input features for the models.

### 6. Baseline Model: Logistic Regression

- First, tested a simple model that always predicted that customers would stay. It achieved 0.839 accuracy but could not identify any customers who left.
- This showed why accuracy alone is not enough when the dataset has more customers who stayed than customers who left.
- Logistic Regression achieved 0.905 accuracy and 0.585 recall during 5-fold cross-validation.
- This means that with the default 0.5 threshold, the model missed around 4 out of every 10 customers who actually left.

### 7. Evaluating Models with Imbalanced Data

- Compared the normal Logistic Regression model with another version using `class_weight="balanced"`.
- The balanced version identified more customers who left, increasing recall from 0.58 to 0.85. However, its precision dropped from 0.77 to 0.52, meaning it also made more incorrect predictions.
- Both versions had almost the same ROC-AUC score (0.924 and 0.925). This showed that the balanced version did not actually improve the model's overall ability to separate customers who stayed from those who left.
- Instead of using class weights, the decision threshold was adjusted to control the balance between precision and recall.
- Average Precision was also used because it gives a better picture of model performance when the dataset has an imbalanced target.
- **Threshold rule:** The threshold was selected to achieve at least 0.80 recall using training data. The same rule was applied to both models to make the comparison fair.

### 8. Random Forest and Model Comparison

- Built a Random Forest model using 300 trees.
- Tested different settings for tree depth and minimum samples per leaf to find a better model.
- Used Average Precision to compare the different settings.
- The best settings were `max_depth=16` and `min_samples_leaf=1`.
- The model achieved an average precision of 0.941 during cross-validation.
- Compared Random Forest with Logistic Regression using the same cross-validation folds and recall target.

### 9. Model Interpretation

- Used Permutation Importance to understand which features had the biggest impact on model predictions.
- Also compared the results with Random Forest's built-in feature importance and Logistic Regression coefficients.
- This helped identify which customer details and behaviours were most important to both models.

## Key Findings

### Who Is More Likely to Leave?

- Customer behaviour was more strongly related to churn than personal details such as age and gender.
- Transaction count had the strongest relationship with churn. Customers who made fewer transactions were more likely to leave.
- Customers who left made around 43 transactions on average, compared to around 71 transactions for customers who stayed.
- Customers who left also spent less, with a median transaction amount of around 2,300 compared to 4,100 for customers who stayed.
- Customers with only 1–2 products had higher churn rates (around 26–28%) compared to customers with 4 or more products (around 10–12%).
- Churn rates increased as the number of contacts with customers increased. All 54 customers who had 6 contacts within 12 months left the bank.
- Customers who were inactive for 4 months had the highest churn rate, around 30%. Those inactive for only 1 month had the lowest rate, around 4%.
- Differences between demographic groups were small. For example, women had a slightly higher churn rate than men (17.4% compared to 14.6%). However, some categories had very few customers, so their results should be treated carefully.

### Model Comparison

The following results were obtained from the test dataset after applying the same recall-based threshold rule to both models.

| Model | Test Average Precision | Test ROC-AUC | Test Precision | Test Recall | Customers Flagged | False Alarms | Missed Churners |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.737 | 0.917 | 0.606 | 0.766 | 20.3% | 162 | 76 |
| Random Forest | 0.941 | 0.984 | 0.923 | 0.775 | 13.5% | 21 | 73 |

- Both models identified almost the same number of customers who left (249 and 252 out of 325).
- However, Random Forest made far fewer incorrect predictions. It produced only 21 false alarms, compared to 162 from Logistic Regression.
- Around 92% of the customers flagged by Random Forest had actually left, compared to around 61% for Logistic Regression.
- The cross-validation results were also similar to the test results, suggesting that Random Forest performed consistently.
- Both models achieved a test recall of around 0.77 instead of the target of 0.80. This small difference is normal and the threshold was not changed after testing the models.

### Which Features Were Most Important?

- Both models mainly relied on customer behaviour, especially transaction count, transaction amount, revolving balance and the number of products.
- Customer demographics and card category had much less influence on the predictions.
- Logistic Regression depended more heavily on transaction count than Random Forest.
- Random Forest also used other features, such as changes in transaction amounts, customer age and credit utilisation.
- Logistic Regression relied more on the number of customer contacts and months of inactivity.
- Some Logistic Regression coefficients were difficult to interpret because certain features were closely related. For example, transaction amount had an unexpected relationship with churn when looking at its coefficient. This may be because transaction amount and transaction count are strongly related.
- Random Forest's built-in feature importance gave slightly different results from Permutation Importance. Therefore, Permutation Importance was used as the main method for understanding which features mattered most when making predictions.

## Limitations

1. **Relationship does not mean cause:** Transaction count had a negative correlation of -0.37 with churn. This means customers who made fewer transactions were more likely to leave. However, it does not prove that making fewer transactions directly causes customers to leave.

2. **When the prediction happens:** The model may be identifying customers who have already started reducing their card activity instead of identifying customers who are likely to leave much earlier. To test this properly, data with dates would be needed.

3. **Customers with 6 contacts:** All 54 customers who had 6 contacts within 12 months left the bank. However, this group makes up only around 0.5% of the dataset, and the reason for this pattern is unknown. Therefore, no special conclusions were made about this group.

4. **Customers included in the dataset:** All customers had been with the bank for more than a year, with their relationship lasting between 1.1 and 4.7 years. This means we cannot tell how well the models would work for customers who have been with the bank for less than a year. There were also only 20 Platinum card customers, so their 25% churn rate may not be reliable.

5. **Model reliability:** Both models achieved a test recall of around 0.77, which was slightly below the 0.80 target. Random Forest made much fewer false predictions than Logistic Regression. However, Logistic Regression used its default settings while Random Forest was slightly tuned. This may have affected the difference in their results.

6. **Limited testing:** The results are based on one train/test split and 325 customers who left the bank in the test set. The predicted probabilities were also not checked to see how closely they matched the actual chances of customers leaving.

## Future Improvements

- Tune Logistic Regression as well to make the comparison fairer.
- Try creating new features, such as the amount spent per transaction, to see if they improve the models.
- Use nested cross-validation and repeat the train/test split with different random states to check whether the results remain consistent.
- Choose the decision threshold based on the actual cost of contacting customers and the value of keeping them.
- Check how reliable the predicted probabilities are.
- Try other machine learning models, such as Gradient Boosting.
- Use data with dates to check whether the model can identify customers who may leave before their card activity starts decreasing.

## Figures

![Churn rate by category](figures/01_churn_rate_by_category.png)

![Numeric features by churn](figures/02_churn_rate_by_numeric_features.png)

![Churn rate by count features](figures/02b_churn_rate_by_count_features.png)

![Correlation matrix](figures/03_correlation_matrix.png)

![Precision-recall curve](figures/04_precision_recall_curve.png)

![Permutation importance](figures/05_permutation_importance.png)

## Tools Used

Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn. The project was developed using Google Colab.

## How to Run

1. Install the required libraries using `pip install -r requirements.txt`.
2. Download `BankChurners.csv` from the Kaggle link provided above.
3. Save the CSV file inside the `data/` folder.
4. Open `notebooks/churn_prediction.ipynb` using Jupyter, VS Code or Google Colab.
5. Update the file path in the data-loading section and run all the cells.

The Google Drive mounting cell at the beginning is only needed if the dataset is stored in Google Drive.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── customer_churn_prediction.ipynb
└── figures/
    ├── 01_churn_rate_by_category.png
    ├── 02_churn_rate_by_numeric_features.png
    ├── 02b_churn_rate_by_count_features.png
    ├── 03_correlation_matrix.png
    ├── 04_precision_recall_curve.png
    └── 05_permutation_importance.png
```

## Author

Aashka Tamrakar
