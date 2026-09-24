# 🛒 SmartCart Clustering System

## 📌 Project Overview

**SmartCart Clustering System** is an intelligent customer segmentation project designed for an e-commerce platform.

The system uses **Unsupervised Machine Learning** to analyze customer demographics, purchasing behavior, website activity, and customer feedback. It groups customers into meaningful segments using **Agglomerative Clustering**.

The objective is to help SmartCart understand different customer behavior patterns and support **personalized marketing, customer engagement, and retention strategies**.

---

## 🎯 Problem Statement

SmartCart has collected customer data containing **2,240 customer records and 22 attributes** covering demographics, purchase behavior, website activity, and customer feedback.

Currently, generic marketing strategies are applied to customers without clearly understanding their different behavioral patterns. This can result in inefficient marketing, missed opportunities to retain high-value customers, and delayed identification of churn-prone customers.

The proposed system performs intelligent customer segmentation using unsupervised learning to discover hidden patterns in customer behavior.

---

## 🚀 Objectives

- Perform customer segmentation using Machine Learning.
- Identify groups of customers with similar purchasing behavior.
- Analyze customer spending and engagement patterns.
- Provide cluster-based customer profiles.
- Support personalized marketing strategies.
- Provide an interactive web interface for customer clustering.

---

## 🧠 Machine Learning

### Algorithm

**Agglomerative Hierarchical Clustering**

Agglomerative Clustering starts by treating each customer as an individual cluster and progressively merges similar customers until the required number of clusters is obtained.

### Clustering Pipeline

```text
Customer Dataset
       ↓
Data Preprocessing
       ↓
Feature Selection
       ↓
Feature Encoding
       ↓
Feature Scaling
       ↓
PCA
       ↓
Agglomerative Clustering
       ↓
Customer Segments
       ↓
Cluster Profiles
```

---

## 📊 Dataset

The dataset contains customer information related to:

### 👤 Customer Demographics

- Customer ID
- Year of Birth
- Education
- Marital Status
- Income
- Number of Children
- Number of Teenagers
- Customer Enrollment Date

### 🛍️ Purchase Behaviour

- Wine spending
- Fruits spending
- Meat products spending
- Fish products spending
- Sweet products spending
- Gold products spending

### 🌐 Purchase Frequency & Activity

- Discount purchases
- Web purchases
- Catalog purchases
- Store purchases
- Website visits per month

### 📢 Customer Feedback

- Recency
- Complaints

---

## 🖥️ Technology Stack

### Frontend

- HTML5
- CSS3
- JavaScript

### Backend

- Python
- Flask

### Machine Learning

- Pandas
- NumPy
- Scikit-learn
- PCA
- Agglomerative Clustering
- Joblib

---

## 📁 Project Structure

```text
SmartCart_Clustering_System/
│
├── smartcart.ipynb
├── README.md
├── requirements.txt
├── run.bat
│
├── backend/
│   ├── app.py
│   ├── train_model.py
│   ├── smartcart_customers.csv
│   ├── smartcart_model.pkl
│   └── cluster_summary.json
│
└── frontend/
    ├── index.html
    ├── style.css
    └── script.js
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/SmartCart-Clustering-System.git
```

### 2. Open the Project

```bash
cd SmartCart-Clustering-System
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Start the Flask backend:

```bash
python backend/app.py
```

The Flask server will start at:

```text
http://127.0.0.1:5000
```

Open this address in your browser.

The frontend is served directly by Flask, so **no separate frontend terminal or npm command is required**.

---

## 🔄 How the System Works

### Step 1 — Enter Customer Information

The user enters customer demographic, purchasing, and activity information through the web interface.

### Step 2 — Send Data to Backend

JavaScript sends the customer information to the Flask API.

### Step 3 — Data Processing

The backend preprocesses the input using the same feature-processing approach used during model training.

### Step 4 — PCA Transformation

The processed customer information is transformed into a lower-dimensional representation using PCA.

### Step 5 — Clustering

The customer is assigned to the nearest learned cluster representation based on the trained Agglomerative Clustering model.

### Step 6 — Display Result

The frontend displays:

- Assigned cluster
- Customer segment
- Cluster characteristics
- Customer insights

---

## 📈 Customer Segmentation

The system creates **4 customer clusters** using Agglomerative Clustering.

Each cluster represents customers with similar characteristics and purchasing behavior.

The exact characteristics of a cluster are determined from the trained dataset rather than manually assigning customer categories.

```text
Cluster 0 → Customer Segment
Cluster 1 → Customer Segment
Cluster 2 → Customer Segment
Cluster 3 → Customer Segment
```

The cluster profiles can be used to understand differences in spending, engagement, and purchasing behavior.

---

## 🌐 Web Application

The web application provides an interactive interface where users can enter customer information and obtain the corresponding customer cluster.

### Frontend

```text
HTML → Structure
CSS → Design & Layout
JavaScript → API Communication & Dynamic Results
```

### Backend

```text
Flask → REST API
Python → Data Processing
Scikit-learn → Machine Learning
```

---

## 📌 Key Features

- 🧑 Customer information input
- 🛍️ Purchase behavior analysis
- 📊 Customer segmentation
- 🤖 Agglomerative Clustering
- 📉 PCA-based dimensionality reduction
- 🌐 Interactive web interface
- ⚡ Flask backend API
- 📋 Cluster profile visualization
- 🔍 Customer behavior insights

---

## 🔬 Machine Learning Model

The trained model and preprocessing components are stored in:

```text
backend/smartcart_model.pkl
```

The model is used by the Flask backend to process customer information and determine the corresponding cluster.

---

## 📚 Notebook

The original machine-learning workflow is provided in:

```text
smartcart.ipynb
```

It contains the data analysis, preprocessing, dimensionality reduction, and clustering workflow used for the project.

---

## 🛠️ Future Improvements

- Add interactive cluster visualization.
- Add customer segmentation charts.
- Add automatic marketing recommendations for each cluster.
- Add customer churn-risk analysis.
- Add downloadable customer reports.
- Add database integration.
- Deploy the application using a production WSGI server.
- Add authentication for business users.

---

## 👨‍💻 Project

**SmartCart Clustering System**

**Domain:** Machine Learning / Customer Segmentation  
**Learning Type:** Unsupervised Learning  
**Algorithm:** Agglomerative Clustering  
**Frontend:** HTML, CSS, JavaScript  
**Backend:** Python, Flask

---

## ⭐ Conclusion

SmartCart Clustering System demonstrates how **unsupervised machine learning** can be used to discover meaningful customer segments from e-commerce customer data.

By grouping customers according to similarities in demographics, purchasing behavior, engagement, and feedback, the system provides a foundation for more targeted customer analysis and personalized marketing strategies.
