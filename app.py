from flask import Flask, render_template, request
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

app = Flask(__name__)

#Load the trained models
district_model = CatBoostClassifier()
district_model.load_model('district_model (1).cbm')

count_model = CatBoostRegressor()
count_model.load_model('count_model (1).cbm')

@app.route('/')
def index():
    # List of categories from your notebook mapping
    categories = [
        'Abduction', 'Arson', 'Mischief', 'HB & Theft', 'Grievous Hurt',
        'Hurt by Knife', 'Homicide', 'Attempted Homicide', 'Rape/Incest',
        'Riot', 'Robbery', 'Unnatural/Sexual Abuse', 'Extortion',
        'Cheating', 'Theft Property', 'Counterfeiting', 'State Offences',
        'Child Cruelty/Exploit', 'Trafficking', 'Offensive Weapons Act'
    ]
    return render_template('index.html', categories=categories)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get data from form
        year = int(request.form['year'])
        category = request.form['category']
        prev_count = float(request.form['prev_count'])

        # 2. Stage 1: Predict District
        df_dist = pd.DataFrame({
            'Year': [year],
            'Crime Category': [category],
            'previous_crime_count': [prev_count]
        })
        pred_district = district_model.predict(df_dist)[0][0]

        # 3. Stage 2: Predict Crime Count
        df_count = pd.DataFrame({
            'Year': [year],
            'Crime Category': [category],
            'District': [pred_district],
            'previous_crime_count': [prev_count]
        })
        pred_count = count_model.predict(df_count)[0]

        return render_template('result.html',
                               year=year,
                               category=category,
                               district=pred_district,
                               count= pred_count)
    except Exception as e:
        return f"Error during prediction: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)
