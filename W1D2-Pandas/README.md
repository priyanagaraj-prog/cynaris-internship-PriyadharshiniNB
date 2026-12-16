# W1D2: Pandas for Data Manipulation

## Overview

This project demonstrates data manipulation and analysis using Python Pandas with a real Indian district-wise rainfall dataset.

**Dataset:** IMD District-wise Daily Rainfall  
**Records:** 85,838  
**Columns:** 22  
**Tools:** Python, Pandas, NumPy, PyArrow

## Learning Objectives

- Load and inspect real-world CSV datasets.
- Clean column names and convert data types.
- Perform filtering, grouping, merging and pivot table operations.
- Export DataFrames into CSV and Parquet formats.
- Compare storage sizes of different file formats.
- Practise list comprehensions and lambda functions.

## Project Structure

```text
W1D2-Pandas/
│
├── data/
│   └── imd_rainfall.csv
│
├── output/
│   ├── cleaned_rainfall.csv
│   └── cleaned_rainfall.parquet
│
├── pandas_basics.py
└── README.md
```

## Dataset Description

The dataset contains Indian district-wise rainfall information, including:

- State and district names
- Daily actual and normal rainfall
- Daily rainfall departure and category
- Weekly rainfall statistics
- Cumulative rainfall statistics
- Monthly rainfall statistics

## Operations Implemented

### 1. Data Loading and Inspection

- Loaded the CSV file into a Pandas DataFrame.
- Displayed dataset shape, data types and first 10 records.
- Checked missing values.

### 2. Data Cleaning

- Removed unnecessary spaces and newline characters from column names.
- Standardised inconsistent column spellings.
- Converted the Date column into datetime format.
- Normalised daily rainfall category values.

### 3. Filtering

Selected records where daily rainfall exceeded 50 mm.

**Result:** 705 records.

### 4. GroupBy

Grouped records by state and calculated:

- Average daily rainfall
- Maximum daily rainfall
- Total number of records

### 5. Merge

Combined district reference data with district-level rainfall summaries using State and District as common keys.

**Result:** 728 rows and 4 columns.

### 6. Pivot Table

Created a state-wise rainfall analysis using:

- Index: State
- Columns: Daily Category
- Values: Daily Actual
- Aggregation: Mean

### 7. Export and File Size Comparison

Exported the cleaned DataFrame into CSV and Parquet formats.

| Format  |    File Size |
| ------- | -----------: |
| CSV     | 14,140.06 KB |
| Parquet |  1,400.10 KB |

Parquet required approximately 90.1% less storage than CSV for this dataset.

## Technologies Used

- Python
- Pandas
- NumPy
- PyArrow
- Visual Studio Code
- Git and GitHub

## How to Run

Install the required packages:

```bash
pip install pandas numpy pyarrow
```

Run the Python script from the W1D2-Pandas directory:

```bash
python pandas_basics.py
```

The script reads the source dataset from the `data` directory and generates the cleaned CSV and Parquet files inside `output`.

## Key Learnings

- DataFrame creation, inspection and cleaning.
- Boolean filtering and aggregation.
- Combining datasets using merge.
- Summarising data with pivot tables.
- Using list comprehensions and lambda functions.
- Exporting and comparing data storage formats.

## Conclusion

This assignment provided practical experience in manipulating and analysing a real-world Indian rainfall dataset using Pandas. It covered essential data preparation, aggregation, transformation and export operations used in data analytics and machine learning workflows.
