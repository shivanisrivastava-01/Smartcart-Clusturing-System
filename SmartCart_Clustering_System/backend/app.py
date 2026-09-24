from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / 'frontend'
MODEL_FILE = BASE_DIR / 'smartcart_model.pkl'
SUMMARY_FILE = BASE_DIR / 'cluster_summary.json'
DATA_FILE = BASE_DIR / 'smartcart_customers.csv'

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path='')
artifact = joblib.load(MODEL_FILE)
summary = json.loads(SUMMARY_FILE.read_text(encoding='utf-8'))

DROP_COLUMNS = ['ID', 'Year_Birth', 'Marital_Status', 'Kidhome', 'Teenhome', 'Dt_Customer',
                'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts',
                'MntSweetProducts', 'MntGoldProds']
CAT_COLS = ['Education', 'Living_With']


def engineer_one(payload):
    # Build a one-row dataframe using the exact raw-column vocabulary of the dataset.
    row = {
        'ID': payload.get('ID', 0),
        'Year_Birth': float(payload['Year_Birth']),
        'Education': payload['Education'],
        'Marital_Status': payload['Marital_Status'],
        'Income': float(payload['Income']),
        'Kidhome': float(payload['Kidhome']),
        'Teenhome': float(payload['Teenhome']),
        'Dt_Customer': payload['Dt_Customer'],
        'Recency': float(payload['Recency']),
        'MntWines': float(payload['MntWines']),
        'MntFruits': float(payload['MntFruits']),
        'MntMeatProducts': float(payload['MntMeatProducts']),
        'MntFishProducts': float(payload['MntFishProducts']),
        'MntSweetProducts': float(payload['MntSweetProducts']),
        'MntGoldProds': float(payload['MntGoldProds']),
        'NumDealsPurchases': float(payload['NumDealsPurchases']),
        'NumWebPurchases': float(payload['NumWebPurchases']),
        'NumCatalogPurchases': float(payload['NumCatalogPurchases']),
        'NumStorePurchases': float(payload['NumStorePurchases']),
        'NumWebVisitsMonth': float(payload['NumWebVisitsMonth']),
        'Complain': float(payload['Complain']),
        'Response': float(payload['Response']),
    }
    df = pd.DataFrame([row])
    df['Income'] = df['Income'].fillna(df['Income'].median())
    df['Age'] = 2026 - df['Year_Birth']
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
    reference_date = pd.Timestamp(artifact['reference_date'])
    df['Customer_Tenure_Days'] = (reference_date - df['Dt_Customer']).dt.days
    df['Total_Spending'] = (
        df['MntWines'] + df['MntFruits'] + df['MntMeatProducts'] +
        df['MntFishProducts'] + df['MntSweetProducts'] + df['MntGoldProds']
    )
    df['Total_Children'] = df['Kidhome'] + df['Teenhome']
    df['Education'] = df['Education'].replace({
        'Basic': 'Undergraduate', '2n Cycle': 'Undergraduate',
        'Graduation': 'Graduate', 'Master': 'Postgraduate', 'PhD': 'Postgraduate'
    })
    df['Living_With'] = df['Marital_Status'].replace({
        'Married': 'Partner', 'Together': 'Partner', 'Single': 'Alone',
        'Divorced': 'Alone', 'Widow': 'Alone', 'Absurd': 'Alone', 'YOLO': 'Alone'
    })
    df = df.drop(columns=DROP_COLUMNS)
    if not ((df['Age'] < 90).all() and (df['Income'] < 600_000).all()):
        raise ValueError('Customer is outside the notebook\'s supported outlier-filter range (Age < 90 and Income < 600000).')

    enc = artifact['ohe'].transform(df[CAT_COLS])
    enc_df = pd.DataFrame(enc, columns=artifact['ohe'].get_feature_names_out(CAT_COLS), index=df.index)
    encoded = pd.concat([df.drop(columns=CAT_COLS), enc_df], axis=1)
    encoded = encoded.reindex(columns=artifact['feature_columns'], fill_value=0)
    scaled = artifact['scaler'].transform(encoded)
    pca_point = artifact['pca'].transform(scaled)[0]
    distances = np.linalg.norm(artifact['centroids'] - pca_point, axis=1)
    cluster = int(np.argmin(distances))
    return cluster, pca_point, distances


@app.get('/')
def home():
    return send_from_directory(FRONTEND_DIR, 'index.html')


@app.get('/api/health')
def health():
    return jsonify({'status': 'ok', 'model': 'AgglomerativeClustering', 'clusters': artifact['n_clusters']})


@app.get('/api/stats')
def stats():
    return jsonify({
        'rows': artifact['training_rows_after_filter'],
        'clusters': artifact['n_clusters'],
        'explained_variance_ratio': artifact['explained_variance_ratio'],
        'cluster_summary': summary['clusters'],
    })


@app.post('/api/cluster')
def cluster_customer():
    try:
        payload = request.get_json(force=True)
        cluster, pca_point, distances = engineer_one(payload)
        info = next(x for x in summary['clusters'] if x['cluster'] == cluster)
        return jsonify({
            'cluster': cluster,
            'cluster_info': info,
            'pca_coordinates': [round(float(x), 4) for x in pca_point],
            'distances': {str(i): round(float(d), 4) for i, d in enumerate(distances)},
            'assignment_method': 'Nearest learned cluster centroid in the PCA space after AgglomerativeClustering training',
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 400


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
