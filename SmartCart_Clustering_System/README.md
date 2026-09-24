# SmartCart Clustering System

A customer segmentation web application based on the uploaded SmartCart problem statement, dataset, and `smartcart.ipynb`.

## Model
- Unsupervised learning
- PCA with 3 components, matching the notebook
- Agglomerative Clustering
- `n_clusters=4`
- `linkage='ward'`
- Feature engineering, encoding, outlier filtering, and scaling follow the notebook's workflow.

The original notebook is included as `smartcart.ipynb` and is not modified.

## Important deployment detail
`sklearn.cluster.AgglomerativeClustering` does not provide `predict()` for a new customer. The app therefore trains the required Agglomerative model and stores the four learned cluster centroids in PCA space. A new customer is transformed through the same pipeline and assigned to the nearest learned centroid. This keeps Agglomerative Clustering as the training/segmentation model while providing a practical web inference path.

## Project structure
```
SmartCart_Clustering_System/
├── smartcart.ipynb
├── requirements.txt
├── README.md
├── backend/
│   ├── app.py
│   ├── train_model.py
│   ├── smartcart_customers.csv
│   ├── smartcart_model.pkl
│   └── cluster_summary.json
└── frontend/
    ├── index.html
    ├── style.css
    └── script.js
```

## Run on Windows
1. Open PowerShell in the project folder.
2. Create a virtual environment:
   `python -m venv venv`
3. Activate it:
   `venv\Scripts\activate`
4. Install packages:
   `pip install -r requirements.txt`
5. If you want to retrain from the included dataset:
   `python backend\train_model.py`
6. Start the web app:
   `python backend\app.py`
7. Open `http://127.0.0.1:5000`

## Dataset
The project uses the supplied 2240-row, 22-column SmartCart customer dataset. The preprocessing follows the supplied notebook: missing-income handling, age/tenure/spending/children feature engineering, category consolidation, dropping identifier/raw spending columns, outlier filtering, one-hot encoding, standardization, PCA, and finally Agglomerative Clustering.
