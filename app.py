from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import json
import os
from werkzeug.utils import secure_filename
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'ecommerce_secret_2024'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DEMO_USER = {'email': 'admin@analytiq.com', 'password': 'admin123', 'name': 'Alex Morgan'}


# ── Custom JSON encoder to handle numpy scalar types ──────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def to_json(obj):
    """Safe JSON serialisation that handles numpy scalars."""
    return json.dumps(obj, cls=NumpyEncoder)


def safe_jsonify(obj):
    """Flask-compatible jsonify that handles numpy scalars."""
    return app.response_class(
        response=to_json(obj),
        status=200,
        mimetype='application/json'
    )


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_dataframe(filepath):
    """Load CSV or Excel file into a DataFrame with robust fallbacks."""
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'csv':
        # Try comma-separated first, then tab-separated
        try:
            df = pd.read_csv(filepath)
            if df.shape[1] < 2:          # Likely tab-separated
                df = pd.read_csv(filepath, sep='\t')
        except Exception:
            df = pd.read_csv(filepath, sep='\t')
    elif ext in ('xlsx', 'xlsm'):
        df = pd.read_excel(filepath, engine='openpyxl')
    elif ext == 'xls':
        try:
            df = pd.read_excel(filepath, engine='xlrd')
        except Exception:
            # xlrd not available – try openpyxl anyway
            df = pd.read_excel(filepath, engine='openpyxl')
    else:
        raise ValueError(f'Unsupported file type: {ext}')
    return df


def _safe_float(v):
    """Convert a value to a JSON-safe Python float, rounding to 2 dp."""
    return round(float(v), 2)


def _safe_int(v):
    """Convert a value to a JSON-safe Python int."""
    return int(v)


def process_data(df):
    df = df.drop_duplicates()
    df.columns = [c.strip() for c in df.columns]
    if 'Quantity' in df.columns and 'Price' in df.columns:
        df['Revenue'] = df['Quantity'].astype(float) * df['Price'].astype(float)
    if 'OrderDate' in df.columns:
        df['OrderDate'] = pd.to_datetime(df['OrderDate'])
        df['Year'] = df['OrderDate'].dt.year
        df['Month'] = df['OrderDate'].dt.month
        df['Day'] = df['OrderDate'].dt.day
        df['MonthName'] = df['OrderDate'].dt.strftime('%b')
    return df


def get_analytics(df):
    out = {}
    out['total_orders'] = _safe_int(len(df))
    out['total_revenue'] = _safe_float(df['Revenue'].sum()) if 'Revenue' in df.columns else 0
    out['avg_order_value'] = _safe_float(df['Revenue'].mean()) if 'Revenue' in df.columns else 0
    out['max_order'] = _safe_float(df['Revenue'].max()) if 'Revenue' in df.columns else 0

    if 'Product' in df.columns and 'Revenue' in df.columns:
        ps = df.groupby('Product')['Revenue'].sum().sort_values(ascending=False)
        out['product_sales'] = {
            'labels': ps.index.tolist(),
            'values': [_safe_float(v) for v in ps.values]
        }

    if 'Category' in df.columns and 'Revenue' in df.columns:
        cs = df.groupby('Category')['Revenue'].sum()
        out['category_sales'] = {
            'labels': cs.index.tolist(),
            'values': [_safe_float(v) for v in cs.values]
        }

    if 'Month' in df.columns and 'Revenue' in df.columns:
        monthly = df.groupby(['Month', 'MonthName'])['Revenue'].sum().reset_index()
        monthly = monthly.sort_values('Month')
        out['monthly_revenue'] = {
            'labels': monthly['MonthName'].tolist(),
            'values': [_safe_float(v) for v in monthly['Revenue'].values]
        }

    if 'Revenue' in df.columns:
        hist_vals, hist_bins = np.histogram(df['Revenue'].dropna(), bins=20)
        out['revenue_dist'] = {
            'bins': [_safe_float(b) for b in hist_bins[:-1]],
            'counts': [_safe_int(c) for c in hist_vals]
        }

    if 'Quantity' in df.columns:
        q_hist, q_bins = np.histogram(df['Quantity'].dropna(), bins=10)
        out['qty_dist'] = {
            'bins': [_safe_float(b) for b in q_bins[:-1]],
            'counts': [_safe_int(c) for c in q_hist]
        }

    if 'OrderDate' in df.columns and 'Revenue' in df.columns:
        daily = df.groupby('OrderDate')['Revenue'].sum().reset_index()
        daily = daily.sort_values('OrderDate')
        ma = daily['Revenue'].rolling(7, min_periods=1).mean()
        out['time_series'] = {
            'dates': daily['OrderDate'].dt.strftime('%Y-%m-%d').tolist(),
            'daily': [_safe_float(v) for v in daily['Revenue'].values],
            'moving_avg': [_safe_float(v) for v in ma.values]
        }

    if 'Product' in df.columns and 'Category' in df.columns and 'Revenue' in df.columns:
        cols = ['OrderID', 'CustomerName', 'Product', 'Category', 'Quantity', 'Price', 'Revenue']
        top10 = df.nlargest(10, 'Revenue')[cols].fillna('')
        records = []
        for _, row in top10.iterrows():
            records.append({
                'OrderID': str(row['OrderID']),
                'CustomerName': str(row['CustomerName']),
                'Product': str(row['Product']),
                'Category': str(row['Category']),
                'Quantity': _safe_int(row['Quantity']),
                'Price': _safe_float(row['Price']),
                'Revenue': _safe_float(row['Revenue']),
            })
        out['top_orders'] = records

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr().round(3)
        out['correlation'] = {
            'labels': corr.columns.tolist(),
            'matrix': [[float(v) for v in row] for row in corr.values]
        }

    return out


def run_ml(df):
    required = ['Product', 'Category', 'Quantity', 'Month', 'Revenue']
    if not all(c in df.columns for c in required):
        return {'error': 'Missing columns for ML'}
    dfc = df.copy()
    le_p = LabelEncoder()
    le_c = LabelEncoder()
    dfc['Product_enc'] = le_p.fit_transform(dfc['Product'].astype(str))
    dfc['Category_enc'] = le_c.fit_transform(dfc['Category'].astype(str))
    X = dfc[['Product_enc', 'Category_enc', 'Quantity', 'Month']]
    y = dfc['Revenue']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)

    comparison = []
    for actual, plr, prf in zip(y_test.values[:20], pred_lr[:20], pred_rf[:20]):
        comparison.append({
            'Actual': _safe_float(actual),
            'Predicted_LR': _safe_float(plr),
            'Predicted_RF': _safe_float(prf),
        })

    return {
        'lr': {
            'mae': _safe_float(mean_absolute_error(y_test, pred_lr)),
            'r2': round(float(r2_score(y_test, pred_lr)), 4),
        },
        'rf': {
            'mae': _safe_float(mean_absolute_error(y_test, pred_rf)),
            'r2': round(float(r2_score(y_test, pred_rf)), 4),
        },
        'comparison': comparison,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def landing():
    return render_template('landing.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()
        if data['email'] == DEMO_USER['email'] and data['password'] == DEMO_USER['password']:
            session['user'] = DEMO_USER['name']
            return jsonify({'success': True})
        return jsonify({'success': False, 'error': 'Invalid credentials'})
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('landing'))


@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))

    preload = None
    # Try xlsx demo first, fall back to csv
    for demo_name in ('ecommerce_data.xlsx', 'demo_data.csv'):
        fpath = os.path.join(UPLOAD_FOLDER, demo_name)
        if not os.path.exists(fpath):
            continue
        try:
            df = load_dataframe(fpath)
            df = process_data(df)
            analytics = get_analytics(df)
            ml = run_ml(df)
            preload = to_json({
                'success': True,
                'analytics': analytics,
                'ml': ml,
                'rows': len(df),
                'cols': list(df.columns),
            })
            break
        except Exception:
            pass

    return render_template('dashboard.html', user=session['user'], preload=preload)


@app.route('/api/upload', methods=['POST'])
def upload():
    if 'user' not in session:
        return safe_jsonify({'error': 'Unauthorized'}), 401
    if 'file' not in request.files:
        return safe_jsonify({'error': 'No file'}), 400
    f = request.files['file']
    if not f.filename or not allowed_file(f.filename):
        return safe_jsonify({'error': 'Invalid file type. Use CSV or XLSX.'}), 400
    fname = secure_filename(f.filename)
    fpath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    f.save(fpath)
    try:
        df = load_dataframe(fpath)
        df = process_data(df)
        analytics = get_analytics(df)
        ml = run_ml(df)
        return safe_jsonify({
            'success': True,
            'analytics': analytics,
            'ml': ml,
            'rows': len(df),
            'cols': list(df.columns),
        })
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/demo-data')
def demo_data():
    for demo_name in ('ecommerce_data.xlsx', 'demo_data.csv'):
        fpath = os.path.join(UPLOAD_FOLDER, demo_name)
        if not os.path.exists(fpath):
            continue
        try:
            df = load_dataframe(fpath)
            df = process_data(df)
            analytics = get_analytics(df)
            ml = run_ml(df)
            return safe_jsonify({
                'success': True,
                'analytics': analytics,
                'ml': ml,
                'rows': len(df),
                'cols': list(df.columns),
            })
        except Exception as e:
            continue
    return safe_jsonify({'error': 'Demo data not found'}), 404


if __name__ == '__main__':
    app.run(debug=True, port=5000)
