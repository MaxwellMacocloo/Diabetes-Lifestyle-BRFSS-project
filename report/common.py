"""Shared data loading, feature lists and plotting style for the diabetes analysis."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "diabetes_binary_health_indicators_BRFSS2015.csv")
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)

TARGET = "Diabetes_binary"
NUMERICAL = ["BMI", "MentHlth", "PhysHlth"]
BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
          "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]
ORDINAL = ["GenHlth", "Age", "Education", "Income"]
FEATURES = NUMERICAL + BINARY + ORDINAL

LIFESTYLE = ["BMI", "Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"]
DEMOGRAPHIC = ["Age", "Sex", "Education", "Income"]
CLINICAL = ["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk", "GenHlth",
            "MentHlth", "PhysHlth", "AnyHealthcare", "NoDocbcCost"]

LABEL = {"HighBP": "High blood pressure", "HighChol": "High cholesterol", "CholCheck": "Cholesterol check (5 y)",
         "Smoker": "Ever smoked (100+ cig.)", "Stroke": "Prior stroke", "HeartDiseaseorAttack": "CHD / MI",
         "PhysActivity": "Physical activity (30 d)", "Fruits": "Fruit daily", "Veggies": "Vegetables daily",
         "HvyAlcoholConsump": "Heavy alcohol use", "AnyHealthcare": "Any health coverage",
         "NoDocbcCost": "Skipped doctor (cost)", "DiffWalk": "Difficulty walking", "Sex": "Male",
         "BMI": "BMI", "MentHlth": "Poor mental-health days", "PhysHlth": "Poor physical-health days",
         "GenHlth": "General health (1-5)", "Age": "Age group (1-13)", "Education": "Education (1-6)",
         "Income": "Income (1-8)"}

AGE_LAB = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
INC_LAB = ["<10k", "10-15k", "15-20k", "20-25k", "25-35k", "35-50k", "50-75k", "75k+"]
EDU_LAB = ["Never", "Gr 1-8", "Gr 9-11", "HS grad", "Some coll.", "Coll. grad"]
GEN_LAB = ["Excellent", "Very good", "Good", "Fair", "Poor"]
BMI_BINS = [0, 18.5, 25, 30, 35, 40, 200]
BMI_LAB = ["<18.5", "18.5-24.9", "25-29.9", "30-34.9", "35-39.9", "40+"]

def load(drop_duplicates=True):
    df = pd.read_csv(DATA).astype(int)
    return df.drop_duplicates() if drop_duplicates else df

def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1.2,
        "savefig.bbox": "tight", "savefig.pad_inches": .02, "pdf.fonttype": 42})

COL1, COL2 = 3.45, 7.1
BLUE, RED, GREEN, GREY, ORANGE, PURPLE = "#3b6ea5", "#c0392b", "#55A868", "#8c8c8c", "#DD8452", "#8172B3"
