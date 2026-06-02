import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image
import joblib

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
clf = joblib.load('model.pkl')
le  = joblib.load('label_encoder.pkl')

IMG_SIZE = (64, 64)

LABEL_MAP = {
    'freshapples'  : {'label': 'Apel Segar',    'status': 'matang',  'emoji': '🍎'},
    'freshbanana'  : {'label': 'Pisang Segar',   'status': 'matang',  'emoji': '🍌'},
    'freshoranges' : {'label': 'Jeruk Segar',    'status': 'matang',  'emoji': '🍊'},
    'rottenapples' : {'label': 'Apel Busuk',     'status': 'busuk',   'emoji': '🍎'},
    'rottenbanana' : {'label': 'Pisang Busuk',   'status': 'busuk',   'emoji': '🍌'},
    'rottenoranges': {'label': 'Jeruk Busuk',    'status': 'busuk',   'emoji': '🍊'},
    'unripe apple' : {'label': 'Apel Mentah',    'status': 'mentah',  'emoji': '🍎'},
    'unripe banana': {'label': 'Pisang Mentah',  'status': 'mentah',  'emoji': '🍌'},
    'unripe orange': {'label': 'Jeruk Mentah',   'status': 'mentah',  'emoji': '🍊'},
}

STATUS_COLOR = {
    'matang': '#2ecc71',
    'busuk' : '#e74c3c',
    'mentah': '#f39c12',
}

def predict_image(filepath):
    img = Image.open(filepath).convert('RGB').resize(IMG_SIZE)
    features = np.array(img).flatten().reshape(1, -1)
    proba = clf.predict_proba(features)[0]
    classes = le.classes_
    top3_idx = proba.argsort()[::-1][:3]
    top3 = [
        {
            'class'     : classes[i],
            'label'     : LABEL_MAP[classes[i]]['label'],
            'emoji'     : LABEL_MAP[classes[i]]['emoji'],
            'status'    : LABEL_MAP[classes[i]]['status'],
            'confidence': round(proba[i] * 100, 2),
            'color'     : STATUS_COLOR[LABEL_MAP[classes[i]]['status']],
        }
        for i in top3_idx
    ]
    return top3

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'File kosong'}), 400
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    results = predict_image(filepath)
    return jsonify({
        'results'   : results,
        'image_path': f'/static/uploads/{file.filename}'
    })

# ... (kode import dan konfigurasi lainnya)

# Tambahkan ini agar aplikasi bisa dibaca oleh Gunicorn
application = app 

if __name__ == '__main__':
    # Railway akan menggunakan environment variable PORT
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)