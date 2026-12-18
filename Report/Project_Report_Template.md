# Project Report: Data Cleaning & Visualization

## 1. Introduction
This project demonstrates the process of preparing a raw hotel booking dataset for analysis and communicating patterns through visualizations.

## 2. Problem Statement
Raw datasets may contain missing values, duplicate records, invalid values, and extreme observations. These issues can affect the reliability of analysis.

## 3. Objectives
- Inspect a raw dataset and understand its structure.
- Identify and handle missing values.
- Detect and remove exact duplicate records.
- Detect outliers using the IQR method.
- Create useful derived features.
- Visualize booking patterns and summarize evidence-based findings.

## 4. Dataset Description
Dataset: Hotel Booking Demand  
Source: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand  
File used: `Dataset/hotel_bookings.csv`  
Add the row count, column count, and a short description after running the program.

## 5. Tools and Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, and Visual Studio Code.

## 6. Data Exploration
Insert the dataset dimensions, column information, and descriptive statistics from the program output.

## 7. Data Cleaning
Explain the actual missing-value counts and the treatments performed. Explain that exact duplicate rows were removed.

## 8. Outlier Detection
Explain the IQR method and include `02_adr_outliers_before_after.png`. The original ADR column is retained; `adr_capped` is added for analysis.

## 9. Data Processing
Explain the created columns:
- `total_guests`
- `total_nights`
- `adr_capped`

## 10. Data Visualization
Insert and explain the generated charts from the `Visualizations` folder.

## 11. Key Findings
Copy the actual findings from `Report/run_summary.txt`. Explain what each chart shows. Do not invent results.

## 12. Conclusion
Summarize how cleaning and visualization made the dataset easier to analyze. Mention any limitations, such as values labelled Unknown and the use of IQR capping for ADR.

## 13. References
1. Hotel Booking Demand dataset, Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
2. Pandas documentation: https://pandas.pydata.org/docs/
3. Matplotlib documentation: https://matplotlib.org/stable/
4. Seaborn documentation: https://seaborn.pydata.org/
