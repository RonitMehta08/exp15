# Experiment 15: Data Normalization and Data Type Conversion

**Author:** Ronit Mehta  
**PRN:** 25070123094  

---


## AIM
To study and implement data scaling techniques through **Normalization** (Simple Feature Scaling, Min-Max, Z-score) and to convert categorical variables into numerical format using **One-Hot Encoding** (Dummy Variables).

---

## Theory & Command Reference

### 1. DataFrame Setup
Before processing, datasets are imported and initialized.
* `import pandas as pd`, `import numpy as np`: Importing core libraries.
* `pd.DataFrame(data)`: Creating the initial dataset from a dictionary.
* `df.head()`: Displaying the top rows to verify the raw data structure.

---

### Part A: Data Normalization Techniques
Normalization ensures that numerical features contribute equally to the analysis by scaling them to a standard range.

#### 1. Simple Feature Scaling
Scales the data by dividing by the maximum value.
* **Logic:** `x_new = x_old / x_max`
* **Command:** `df['Price'] = df['Price'] / df['Price'].max()`

#### 2. Min-Max Scaling
Rescales data into a fixed 0-to-1 range based on the minimum and maximum.
* **Logic:** `x_new = (x_old - x_min) / (x_max - x_min)`
* **Command:** `df['Units_Sold'] = (df['Units_Sold'] - df['Units_Sold'].min()) / (df['Units_Sold'].max() - df['Units_Sold'].min())`

#### 3. Z-Score (Standardization)
Scales data based on the mean ($\mu$) and standard deviation ($\sigma$).
* **Logic:** `x_new = (x_old - μ) / σ`
* **Command:** `df['Rating'] = (df['Rating'] - df['Rating'].mean()) / df['Rating'].std()`

---

### Part B: Categorical Encoding (Dummy Variables)
Most algorithms cannot process text labels like "IT" or "HR." We transform these into binary numbers.

#### 1. Generating Dummies
* `pd.get_dummies(df['Department'])`: Creates a new DataFrame where each unique category becomes a column header with values `1` (Presence) or `0` (Absence).

#### 2. Merging and Final Cleanup
To keep the data in one place, we must concatenate the new columns and remove the old ones.
* `pd.concat([df, dummy_df], axis=1)`: Joins the original DataFrame and the dummy DataFrame horizontally.
* `df.drop('Department', axis=1, inplace=True)`: Deletes the original text column to prevent data redundancy and the "Dummy Variable Trap."
* `df.replace({True: 1, False: 0})`: A cleanup step to ensure boolean outputs from `get_dummies` are converted into numerical `1`s and `0`s.

---

## Conclusion
In this experiment, we successfully implemented two critical data preprocessing workflows: **Scaling** and **Encoding**. By applying **Simple Feature Scaling**, **Min-Max**, and **Z-Score** methods, we ensured that numerical features are comparable despite different units. Furthermore, we used **One-Hot Encoding** via `pd.get_dummies` and `pd.concat` to transform categorical text data into a binary numerical format. These steps are essential for improving the convergence and accuracy of statistical models and machine learning algorithms.
