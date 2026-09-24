from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / 'smartcart_customers.csv'
MODEL_FILE = BASE_DIR / 'smartcart_model.pkl'
SUMMARY_FILE = BASE_DIR / 'cluster_summary.json'

# This deployment training pipeline follows the uploaded smartcart.ipynb.
# The notebook itself is included unchanged in the project root.
DROP_COLUMNS = ['ID', 'Year_Birth', 'Marital_Status', 'Kidhome', 'Teenhome', 'Dt_Customer',
                'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts',
                'MntSweetProducts', 'MntGoldProds']
CAT_COLS = ['Education', 'Living_With']
BASE_NUMERIC = ['Income', 'Recency', 'NumDealsPurchases', 'NumWebPurchases',
                'NumCatalogPurchases', 'NumStorePurchases', 'NumWebVisitsMonth',
                'Complain', 'Response', 'Age', 'Customer_Tenure_Days',
                'Total_Spending', 'Total_Children']
N_CLUSTERS = 4


def engineer(df: pd.DataFrame, reference_date=None):
    df = df.copy()
    df['Income'] = df['Income'].fillna(df['Income'].median())
    df['Age'] = 2026 - df['Year_Birth']
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
    if reference_date is None:
        reference_date = df['Dt_Customer'].max()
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
    # Match notebook's outlier filters.
    df = df[(df['Age'] < 90) & (df['Income'] < 600_000)].copy()
    return df


def main():
    raw = pd.read_csv(DATA_FILE)
    reference_date = pd.to_datetime(raw['Dt_Customer'], dayfirst=True).max()
    cleaned = engineer(raw, reference_date)

    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    enc = ohe.fit_transform(cleaned[CAT_COLS])
    enc_df = pd.DataFrame(enc, columns=ohe.get_feature_names_out(CAT_COLS), index=cleaned.index)
    encoded = pd.concat([cleaned.drop(columns=CAT_COLS), enc_df], axis=1)

    feature_columns = encoded.columns.tolist()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(encoded[feature_columns])

    # Preserve the notebook's PCA and Agglomerative configuration.
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
    agg = AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage='ward')
    labels = agg.fit_predict(X_pca)

    # AgglomerativeClustering has no predict() for unseen customers. For the web app,
    # assign a new customer to the nearest learned cluster centroid in PCA space.
    centroids = np.vstack([X_pca[labels == k].mean(axis=0) for k in range(N_CLUSTERS)])

    profile_df = encoded.copy()
    profile_df['cluster'] = labels
    cluster_means = profile_df.groupby('cluster').mean(numeric_only=True)
    counts = pd.Series(labels).value_counts().sort_index()

    # Human-readable, data-derived profile tags.
    spend_med = cluster_means['Total_Spending'].median()
    income_med = cluster_means['Income'].median()
    visits_med = cluster_means['NumWebVisitsMonth'].median()
    recency_med = cluster_means['Recency'].median()
    tags = {}
    for k, row in cluster_means.iterrows():
        parts = []
        parts.append('Higher spending' if row['Total_Spending'] >= spend_med else 'Lower spending')
        parts.append('Higher income' if row['Income'] >= income_med else 'Lower income')
        parts.append('More recent' if row['Recency'] <= recency_med else 'Less recent')
        parts.append('Higher web activity' if row['NumWebVisitsMonth'] >= visits_med else 'Lower web activity')
        tags[str(int(k))] = parts

    summary = []
    for k in range(N_CLUSTERS):
        row = cluster_means.loc[k]
        summary.append({
            'cluster': int(k),
            'customers': int(counts.loc[k]),
            'percentage': round(float(counts.loc[k] / len(labels) * 100), 2),
            'avg_income': round(float(row['Income']), 2),
            'avg_spending': round(float(row['Total_Spending']), 2),
            'avg_recency': round(float(row['Recency']), 2),
            'avg_web_visits': round(float(row['NumWebVisitsMonth']), 2),
            'avg_web_purchases': round(float(row['NumWebPurchases']), 2),
            'avg_store_purchases': round(float(row['NumStorePurchases']), 2),
            'avg_catalog_purchases': round(float(row['NumCatalogPurchases']), 2),
            'avg_children': round(float(row['Total_Children']), 2),
            'profile_tags': tags[str(k)],
        })

    artifact = {
        'scaler': scaler,
        'ohe': ohe,
        'pca': pca,
        'agg': agg,
        'centroids': centroids,
        'feature_columns': feature_columns,
        'reference_date': reference_date.isoformat(),
        'n_clusters': N_CLUSTERS,
        'training_rows_after_filter': int(len(encoded)),
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'raw_columns': raw.columns.tolist(),
    }
    joblib.dump(artifact, MODEL_FILE)
    SUMMARY_FILE.write_text(json.dumps({'clusters': summary}, indent=2), encoding='utf-8')

    print('SmartCart Agglomerative model trained.')
    print('Rows used:', len(encoded))
    print('Clusters:', N_CLUSTERS)
    print('PCA explained variance:', pca.explained_variance_ratio_)
    print('Cluster sizes:', counts.to_dict())
    print('Saved:', MODEL_FILE)


if __name__ == '__main__':
    main()
