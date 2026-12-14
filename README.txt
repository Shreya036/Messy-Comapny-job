Company job dataset - Employee Left Count model

train_model.py       -> cleans data, trains/compares 3 models, saves best
company_model.pkl -> new model (dict: model, features, name)
cleaning.ipynb       -> your original notebook
messy_company_job_dataset_500_rows.csv -> dataset

Retrain: python train_model.py
App:     pip install streamlit
         streamlit run app.py   (run from inside this folder)
