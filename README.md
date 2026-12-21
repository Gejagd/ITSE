<div align="center">
    <h1> ITSE </h1>
    Mini project from one of our CS classes. 
</div>

---

## Overview
A mini project to predict/classifying robot health by its cpu, ram, battrey usage. And also 
its current operational mode. So based on dataset from Kaggle, this is just for an assignment 
and fun project, especially for an learning platform to make a prediction & classifier model.


## How to run?
So this will be simple as the following command :
- Make venv
```bash
python -m venv .venv
```
- Install the requirement
```bash
pip install -r requirement
```
- Run locally?
```bash
streamlit run app.py
```


## Our research results
So by so far, our best model were Decision Tree as the lowest MAE value than the other models, 
and maybe the closest the dataset itself perhaps?



# Citation
## Dataset & Attribution
This project uses the **Advanced Signal Processing Dataset from Next-Generation AI Sensors**, 
created by **Emirhan Bulut (2024)** and published on Kaggle.

**Dataset Information:**
- **Title:** Advanced Signal Processing Dataset from Next-Generation AI Sensors
- **Author:** Emirhan Bulut
- **Year:** 2024
- **Source:** [Kaggle Dataset](https://www.kaggle.com/emirhanai/advanced-ai-sensor-data)
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

**Usage in This Project:**
The `system_states_train.csv` file is used as the primary dataset for training and evaluating 
the Robot System Health Classification models. The `system_health` column is used as the target 
variable, while `power_level`, `cpu_usage`, `memory_usage`, and `operational_mode` are used as 
input features.

**Citation (APA 7th Edition):**
Bulut, E. (2024). *Advanced Signal Processing Dataset from Next-Generation AI Sensors* [Dataset]. 
Kaggle. https://www.kaggle.com/emirhanai/advanced-ai-sensor-data

---

<div align="center">
    Made with idk.
</div>