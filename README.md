# Data Cleaning & Visualization Project

## Project overview
This project explores and cleans the Hotel Booking Demand dataset, performs data preprocessing, detects unusual ADR values using the IQR method, and creates visualizations to communicate findings.

## Dataset
Download the **Hotel Booking Demand** dataset from Kaggle:
https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

Place the CSV file at `Dataset/hotel_bookings.csv`.

## Tools
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- VS Code

## How to run
1. Install Python 3.
2. Open this project folder in VS Code.
3. Open the VS Code terminal.
4. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
5. Run:
   ```bash
   python main.py
   ```

## What the program does
1. Loads and explores the raw dataset.
2. Reports missing values.
3. Detects and removes exact duplicate rows.
4. Handles selected missing values.
5. Detects ADR outliers using the Interquartile Range (IQR).
6. Preserves the original `adr` and adds `adr_capped` to limit extreme values for analysis.
7. Creates `total_guests` and `total_nights` features.
8. Generates charts and a dashboard.
9. Saves the cleaned dataset and run summary.

## Output folders
- `Dataset/cleaned_hotel_bookings.csv`
- `Visualizations/`
- `Report/run_summary.txt`

## Important
The project uses a real dataset. The final insights are generated from the data when `main.py` is run. Do not report assumed findings; use the generated `Report/run_summary.txt` and charts.
