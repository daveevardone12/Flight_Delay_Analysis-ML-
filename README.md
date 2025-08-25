# ✈️ Flight Delay Analysis & Prediction

This project analyzes and predicts flight delays using **Python (Pandas, Scikit-learn)**, **SQL**, and **Power BI** for visualization.  
It includes a **machine learning model** to predict delays and a **Streamlit app** for interactive predictions.

---

## 🚀 Features
- Exploratory Data Analysis (EDA) on flight delay dataset  
- Machine learning model to predict delays  
- Interactive **Streamlit app** for predictions  
- Power BI dashboard for insights and visualization  
- SQL queries for data preprocessing and analysis  

---

## 🛠️ Tech Stack
- **Python**: Pandas, NumPy, Scikit-learn, Streamlit  
- **SQL**: Data extraction & transformation  
- **Power BI**: Data visualization dashboard  
- **Git/GitHub**: Version control & project sharing  

---

## 📂 Project Structure
Flight_Delay_Analysis/
│── venv/ 
│── .gitignore 
│── Airlines.csv 
│── Analysis_of_Flight_Delay_Predic...ipynb 
│── app.py # Streamlit app
│── flight_delay_model.pkl 
│── model_columns.pkl 
│── README.md 
│── train_model.py 


---

## ▶️ How to Run Locally

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/Flight_Delay_Analysis-ML-.git
   cd Flight_Delay_Analysis-ML-
   Create & activate virtual environment:

python -m venv venv
source venv/Scripts/activate    # On Windows
source venv/bin/activate        # On Mac/Linux


Install dependencies:

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py

Power BI Dashboard
![Preview](SS_PowerBI.png)

Streamlit App Preview
![Preview](image.png)

Notes

The model file flight_delay_model.pkl is >100MB and not stored on GitHub.

Use .gitignore to avoid pushing large/binary files.

If needed, re-train the model using train_model.py.
