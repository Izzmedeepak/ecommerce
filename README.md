# AnalytiQ — E-Commerce Intelligence Platform

A professional full-stack analytics dashboard for e-commerce data, featuring interactive charts, ML predictions, and file upload support.

## Features
- **Landing Page** with animated particle background
- **Login Page** with split-panel design  
- **Dashboard** with 12+ interactive charts
- File upload: **CSV** and **XLSX** support
- Drag & drop file upload
- KPI cards: Total Orders, Revenue, AOV, Max Order
- Revenue by Product (Bar Chart)
- Revenue by Category (Donut Chart)
- Daily Revenue + 7-Day Moving Average (Line Chart)
- Monthly Revenue Trend
- Revenue & Quantity Distributions (Histograms)
- Correlation Heatmap
- Top 10 Orders Table
- Linear Regression & Random Forest ML Models
- Actual vs Predicted Scatter Plot

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## Demo Login
- **Email:** admin@analytiq.com  
- **Password:** admin123

## File Format
Your CSV/XLSX should have these columns:
- `OrderID` — Unique order identifier
- `CustomerName` — Customer name
- `Product` — Product name
- `Category` — Product category
- `Quantity` — Units ordered
- `Price` — Unit price
- `OrderDate` — Date of order (YYYY-MM-DD)

## Project Structure
```
ecommerce_app/
├── app.py              # Flask backend
├── requirements.txt    # Python dependencies
├── README.md
├── templates/
│   ├── landing.html    # Landing page
│   ├── login.html      # Login page
│   └── dashboard.html  # Analytics dashboard
└── uploads/
    └── demo_data.csv   # Sample dataset (500 orders)
```
