import os
import sqlite3
import hashlib
from datetime import datetime
from functools import wraps
import io
from flask import Flask, render_template, send_from_directory, request, jsonify, session, redirect, url_for
from model_utils import predict_disease, load_model, get_disease_info

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'krishiai_secret_key_2026_dev_only')
DB = 'krishiai.db'

# ── DB SETUP ──
def get_db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as db:
        db.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            phone TEXT,
            location TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            is_active INTEGER DEFAULT 1
        )''')
        db.execute('''CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )''')
        pw = hashlib.sha256('admin123'.encode()).hexdigest()
        db.execute('INSERT OR IGNORE INTO admins (username, password) VALUES (?, ?)', ('admin', pw))
        db.commit()

init_db()

def hash_pw(pw): return hashlib.sha256(pw.encode()).hexdigest()

# ── AUTH DECORATORS ──
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'admin_id' not in session:
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated

# ── USER AUTH ──
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name     = request.form.get('name', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        phone    = request.form.get('phone', '').strip()
        location = request.form.get('location', '').strip()
        if not name or not email or not password:
            return render_template('register.html', error='Sab fields fill karo!')
        if len(password) < 6:
            return render_template('register.html', error='Password kam se kam 6 characters ka hona chahiye!')
        try:
            with get_db() as db:
                db.execute('INSERT INTO users (name, email, password, phone, location) VALUES (?,?,?,?,?)',
                           (name, email, hash_pw(password), phone, location))
                db.commit()
            return redirect(url_for('login') + '?registered=1')
        except sqlite3.IntegrityError:
            return render_template('register.html', error='Yeh email already registered hai!')
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        with get_db() as db:
            user = db.execute('SELECT * FROM users WHERE email=? AND password=? AND is_active=1',
                              (email, hash_pw(password))).fetchone()
        if user:
            session['user_id']    = user['id']
            session['user_name']  = user['name']
            session['user_email'] = user['email']
            return redirect(url_for('home'))
        return render_template('login.html', error='Email ya password galat hai!')
    registered = request.args.get('registered')
    return render_template('login.html', success='Account ban gaya! Ab login karo.' if registered else None)

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('user_name', None)
    session.pop('user_email', None)
    return redirect(url_for('login'))

# ── ADMIN AUTH ──
@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        with get_db() as db:
            admin = db.execute('SELECT * FROM admins WHERE username=? AND password=?',
                               (username, hash_pw(password))).fetchone()
        if admin:
            session['admin_id']       = admin['id']
            session['admin_username'] = admin['username']
            return redirect(url_for('admin_dashboard'))
        return render_template('admin_login.html', error='Username ya password galat hai!')
    return render_template('admin_login.html')

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_id', None)
    session.pop('admin_username', None)
    return redirect(url_for('admin_login'))

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    with get_db() as db:
        users     = db.execute('SELECT * FROM users ORDER BY created_at DESC').fetchall()
        total     = db.execute('SELECT COUNT(*) as c FROM users').fetchone()['c']
        active    = db.execute('SELECT COUNT(*) as c FROM users WHERE is_active=1').fetchone()['c']
        today     = datetime.now().strftime('%Y-%m-%d')
        new_today = db.execute("SELECT COUNT(*) as c FROM users WHERE created_at LIKE ?", (today+'%',)).fetchone()['c']
    return render_template('admin_dashboard.html',
                           users=users, total=total, active=active,
                           new_today=new_today, admin=session['admin_username'])

@app.route('/admin/toggle_user/<int:uid>', methods=['POST'])
@admin_required
def toggle_user(uid):
    with get_db() as db:
        user = db.execute('SELECT is_active FROM users WHERE id=?', (uid,)).fetchone()
        if user:
            db.execute('UPDATE users SET is_active=? WHERE id=?', (0 if user['is_active'] else 1, uid))
            db.commit()
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/delete_user/<int:uid>', methods=['POST'])
@admin_required
def delete_user(uid):
    with get_db() as db:
        db.execute('DELETE FROM users WHERE id=?', (uid,))
        db.commit()
    return redirect(url_for('admin_dashboard'))

# ── MAIN PAGES ──
@app.route('/')
@app.route('/home')
def home():
    return render_template('home.html', user=session.get('user_name'))

@app.route('/media')
def media():
    return render_template('main.html')

@app.route('/finance')
def finance():
    return render_template('finance.html')

@app.route('/financepop')
def financepop():
    return render_template('financepop.html')

@app.route('/aimodal')
def aimodal():
    return render_template('aimodal.html')

@app.route('/learnpopup')
def learnpopup():
    return render_template('learnpopup.html')

@app.route('/weather')
def weather():
    return render_template('weather.html')

@app.route('/media/tomato-blight')
def media_tomato():
    return render_template('mediafor tomatobilght.html')

@app.route('/media/wheat-rust')
def media_wheat():
    return render_template('mediaforwheatrust.html')

@app.route('/media/corn-smut')
def media_corn():
    return render_template('mediaforcornsmut.html')

@app.route('/media/potato-blight')
def media_potato():
    return render_template('mediapotatoblight.html')

@app.route('/media/rice-blast')
def media_rice():
    return render_template('mediaforriceblast.html')

@app.route('/media/apple-scab')
def media_apple():
    return render_template('mediaforapplesacb.html')

# ── AI MODEL PREDICTION ──
@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for plant disease prediction.
    Accepts image upload via multipart/form-data, runs ML inference,
    and returns JSON with disease name, confidence, treatment, etc.
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded. Please select a crop leaf image.'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected. Please choose a file.'}), 400
    
    # Validate file type
    allowed_extensions = {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tiff'}
    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if ext not in allowed_extensions:
        return jsonify({'error': f'Unsupported file format: .{ext}. Please upload JPG, PNG, or WEBP images.'}), 400
    
    try:
        # Read image file into memory
        img_bytes = file.read()
        
        # Check file size (max 10MB)
        max_size = 10 * 1024 * 1024  # 10MB
        if len(img_bytes) > max_size:
            return jsonify({'error': 'Image too large. Maximum size is 10MB.'}), 400
        
        # Run prediction
        result = predict_disease(img_bytes)
        
        if result is None:
            return jsonify({'error': 'Model prediction failed. Please try a different image or try again later.'}), 500
        
        # Format response for frontend
        response = {
            'success': True,
            'disease': result.get('disease', 'Unknown'),
            'confidence': result.get('confidence', 0),
            'is_healthy': result.get('is_healthy', False),
            'description': result.get('description', ''),
            'treatment': result.get('treatment', ''),
            'severity': result.get('severity', 'Unknown'),
            'crop_type': result.get('crop_type', 'Unknown'),
            'affected_area': result.get('affected_area', 'Unknown'),
            'spread_risk': result.get('spread_risk', 'Unknown')
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"[app.py] Predict error: {e}")
        return jsonify({'error': f'Server error processing image: {str(e)}'}), 500

# ── CHATBOT ──
@app.route('/chat', methods=['POST'])
def chat():
    msg = request.json.get('message', '').lower().strip()
    responses = [
        (['hello','hi','hey','namaste','helo','hii'], "Namaste! Main KrishiAI ka farming assistant hoon. Crop diseases, weather, finance ya kisi bhi farming topic ke baare mein poochho!"),
        (['how are you','kaise ho','kaisa hai'], "Main bilkul theek hoon aur aapki madad ke liye taiyaar hoon! Batao kya jaanna chahte ho?"),
        (['your name','tumhara naam','who are you'], "Main KrishiAI Assistant hoon - aapka AI-powered farming guide!"),
        (['tomato blight','tomato late blight','late blight'], "Tomato Late Blight (Phytophthora infestans):\n\n- Symptoms: Dark water-soaked spots on leaves & fruit\n- Cause: Fungal, spreads in cool wet weather\n- Treatment: Mancozeb / Copper fungicide spray\n- Prevention: Crop rotation, resistant varieties"),
        (['tomato early blight','early blight'], "Tomato Early Blight (Alternaria solani):\n\n- Symptoms: Dark circular spots with target-ring pattern\n- Treatment: Chlorothalonil ya Mancozeb fungicide\n- Prevention: Remove infected leaves, crop rotation"),
        (['tomato bacterial','bacterial spot'], "Tomato Bacterial Spot:\n\n- Symptoms: Small dark spots on leaves & fruit\n- Treatment: Copper-based bactericide spray\n- Prevention: Clean seeds, field sanitation"),
        (['tomato leaf mold','leaf mold'], "Tomato Leaf Mold:\n\n- Symptoms: Yellow spots upar, olive-green mold neeche\n- Treatment: Fungicide spray + air circulation\n- Prevention: Avoid overhead watering"),
        (['tomato','tamatar'], "Tomato ke common diseases:\n1. Early Blight\n2. Late Blight\n3. Bacterial Spot\n4. Leaf Mold\n\nKaunsi disease detail chahiye?"),
        (['wheat rust','gehun rust'], "Wheat Rust:\n\n- Types: Stem, Leaf, Yellow rust\n- Symptoms: Orange/brown powdery pustules\n- Treatment: Propiconazole / Tebuconazole\n- Prevention: Resistant varieties, early sowing"),
        (['wheat','gehun'], "Wheat ki common problems:\n1. Wheat Rust\n2. Powdery Mildew\n3. Loose Smut"),
        (['potato blight','aloo blight'], "Potato Blight:\n\n- Symptoms: Dark brown spots, tubers rot\n- Treatment: Metalaxyl + Mancozeb spray\n- Prevention: Certified seed, proper drainage"),
        (['potato','aloo'], "Potato ki common diseases:\n1. Late Blight\n2. Early Blight\n3. Black Scurf"),
        (['corn smut','maize smut'], "Corn Smut:\n\n- Symptoms: Grayish-white galls on plant\n- Treatment: Infected plants turant hatao\n- Prevention: Resistant hybrids, crop rotation"),
        (['corn','maize','makka'], "Corn ki common diseases:\n1. Corn Smut\n2. Northern Leaf Blight\n3. Gray Leaf Spot"),
        (['rice blast','chawal blast'], "Rice Leaf Blast:\n\n- Symptoms: Diamond-shaped lesions on leaves\n- Treatment: Tricyclazole fungicide\n- Prevention: Balanced fertilizer, avoid excess nitrogen"),
        (['rice','chawal','paddy'], "Rice ki common diseases:\n1. Rice Blast\n2. Brown Spot\n3. Bacterial Leaf Blight"),
        (['apple scab'], "Apple Scab:\n\n- Symptoms: Olive-green scabby spots on fruit\n- Treatment: Captan / Myclobutanil fungicide\n- Prevention: Remove fallen leaves, resistant varieties"),
        (['weather','mausam','barish','rain'], "Weather ke liye /weather page visit karo. City naam enter karo aur paoge real-time temperature, humidity, wind speed aur farming advisory!"),
        (['finance','paisa','budget','kharcha','income','expense'], "Farm Finance ke liye /finance page visit karo. Wahan income & expenses track karo, records add karo aur CSV export karo!"),
        (['scan','image','photo','upload'], "Crop disease detect karne ke liye /aimodal page pe jao. Photo upload karo aur AI instantly disease identify karega!"),
        (['fertilizer','khad','urea','dap','npk'], "Fertilizer Tips:\n\n- NPK balanced use karo\n- Urea: Nitrogen ke liye\n- DAP: Phosphorus ke liye\n- Soil test karke decide karo"),
        (['irrigation','paani','water','sinchai'], "Irrigation Tips:\n\n- Drip irrigation 40-50% paani bachata hai\n- Subah ya shaam ko paani do\n- Overwatering se fungal diseases badhti hain"),
        (['soil','mitti','ph'], "Soil Health Tips:\n\n- Ideal pH: 6.0-7.0\n- Organic matter badhao\n- Crop rotation karo\n- Soil test har 2 saal mein"),
        (['kharif','rabi','season','fasal'], "Indian Crop Seasons:\n\nKharif (June-Nov): Rice, Maize, Cotton\nRabi (Nov-Apr): Wheat, Mustard, Gram\nZaid (Apr-Jun): Watermelon, Vegetables"),
        (['help','madad'], "Main in topics pe help kar sakta hoon:\n- Crop Diseases (Tomato, Wheat, Rice, Potato, Corn, Apple)\n- Weather & Farming Advisory\n- Finance Tips\n- Fertilizer & Irrigation\n- Soil Health\n- Crop Seasons"),
        (['thank','thanks','shukriya'], "Aapka swagat hai! Kheti mein safalta mile aapko!"),
        (['bye','goodbye','alvida'], "Alvida! Apni fasal ka khayal rakhna. KrishiAI hamesha aapke saath hai!"),
    ]
    for keywords, reply in responses:
        if any(k in msg for k in keywords):
            return jsonify({'reply': reply})
    return jsonify({'reply': "Mujhe is sawaal ka jawab abhi nahi pata. Type karo 'help' for full list of topics!"})

# ── FAVICON ──
@app.route('/favicon.ico')
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, 'static'),
        'aarablelogo.jpg',
        mimetype='image/jpeg'
    )

if __name__ == '__main__':
    app.run(debug=True)
