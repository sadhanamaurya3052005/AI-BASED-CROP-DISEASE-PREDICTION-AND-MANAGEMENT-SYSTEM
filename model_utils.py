"""
model_utils.py — Real TensorFlow ML Inference for Plant Disease Classification
Loads the trained model and provides prediction functions for the Flask app.
Falls back to a lightweight CNN if no trained model exists.
"""

import os
import sys
import json
import io
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

# ─── Configuration ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'saved_model')
TFLITE_PATH = os.path.join(MODEL_DIR, 'model.tflite')
KERAS_MODEL_PATH = os.path.join(MODEL_DIR, 'plant_disease_model.keras')
H5_MODEL_PATH = os.path.join(MODEL_DIR, 'plant_disease_model.h5')
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, 'class_names.json')

IMG_SIZE = 224
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Load Class Names ───
def load_class_names():
    """Load class names from saved JSON mapping."""
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, 'r') as f:
            mapping = json.load(f)
            return [mapping[str(i)] for i in range(len(mapping))]
    # Fallback: 38 PlantVillage classes
    return [
        "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
        "Apple___healthy", "Blueberry___healthy", "Cherry_(including_sour)___healthy",
        "Cherry_(including_sour)___Powdery_mildew", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_", "Corn_(maize)___healthy", "Corn_(maize)___Northern_Leaf_Blight",
        "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___healthy",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Orange___Haunglongbing_(Citrus_greening)",
        "Peach___Bacterial_spot", "Peach___healthy", "Pepper,_bell___Bacterial_spot",
        "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___healthy",
        "Potato___Late_blight", "Raspberry___healthy", "Soybean___healthy",
        "Squash___Powdery_mildew", "Strawberry___healthy", "Strawberry___Leaf_scorch",
        "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___healthy",
        "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
        "Tomato___Tomato_mosaic_virus", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
    ]

# ─── Model Loading ───
_model_instance = None

def load_model():
    """
    Load the trained model with fallback:
    1. Try Keras model (.keras)
    2. Try H5 model (.h5)
    3. Try TFLite model (.tflite)
    4. Fallback: Build a lightweight CNN
    Returns: (model, is_tflite)
    """
    global _model_instance

    # Check if already loaded
    if _model_instance is not None:
        return _model_instance

    # Try Keras model first
    if os.path.exists(KERAS_MODEL_PATH):
        try:
            print(f"[model_utils] Loading Keras model from: {KERAS_MODEL_PATH}")
            model = keras.models.load_model(KERAS_MODEL_PATH)
            _model_instance = (model, False)
            print(f"[model_utils] Keras model loaded successfully")
            return _model_instance
        except Exception as e:
            print(f"[model_utils] Failed to load Keras model: {e}")

    # Try H5 model
    if os.path.exists(H5_MODEL_PATH):
        try:
            print(f"[model_utils] Loading H5 model from: {H5_MODEL_PATH}")
            model = keras.models.load_model(H5_MODEL_PATH)
            _model_instance = (model, False)
            print(f"[model_utils] H5 model loaded successfully")
            return _model_instance
        except Exception as e:
            print(f"[model_utils] Failed to load H5 model: {e}")

    # Try TFLite model
    if os.path.exists(TFLITE_PATH):
        try:
            print(f"[model_utils] Loading TFLite model from: {TFLITE_PATH}")
            interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
            interpreter.allocate_tensors()
            _model_instance = (interpreter, True)
            print(f"[model_utils] TFLite model loaded successfully")
            return _model_instance
        except Exception as e:
            print(f"[model_utils] Failed to load TFLite model: {e}")

    # Fallback: Build lightweight CNN
    print(f"[model_utils] No saved model found. Building fallback lightweight CNN...")
    model = build_fallback_model(len(load_class_names()))
    _model_instance = (model, False)
    print(f"[model_utils] Fallback CNN model built")
    return _model_instance

def build_fallback_model(num_classes):
    """
    Build a lightweight CNN as fallback when no trained model exists.
    Architecture: Conv2D → MaxPool → Conv2D → MaxPool → Flatten → Dense → Dropout → Dense
    """
    model = models.Sequential([
        layers.InputLayer(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ─── Image Preprocessing ───
def preprocess_image(image_path_or_bytes, target_size=(IMG_SIZE, IMG_SIZE)):
    """
    Preprocess an image for model inference.
    
    Args:
        image_path_or_bytes: Path to image file OR bytes/stream of image data
        target_size: (width, height) tuple for resizing
        
    Returns:
        Preprocessed numpy array of shape (1, H, W, 3) with pixel values in [0,1]
    """
    try:
        if isinstance(image_path_or_bytes, (bytes, io.BytesIO)):
            # Load from bytes
            if isinstance(image_path_or_bytes, io.BytesIO):
                img = Image.open(image_path_or_bytes)
            else:
                img = Image.open(io.BytesIO(image_path_or_bytes))
        else:
            # Load from file path
            img = Image.open(image_path_or_bytes)
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize image
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    except Exception as e:
        print(f"[model_utils] Error preprocessing image: {e}")
        # Return zeros as fallback
        return np.zeros((1, target_size[0], target_size[1], 3), dtype=np.float32)

# ─── Prediction ───
def predict_disease(image_path_or_bytes):
    """
    Predict plant disease from an image.
    
    Args:
        image_path_or_bytes: Path to image or bytes/stream
        
    Returns:
        dict with keys: disease, confidence, is_healthy, and DISEASE_INFO fields
        OR None on error
    """
    try:
        # Load model
        model_or_interpreter, is_tflite = load_model()
        class_names = load_class_names()
        num_classes = len(class_names)
        
        # Preprocess image
        img_array = preprocess_image(image_path_or_bytes)
        
        # Run inference
        if is_tflite:
            # TFLite inference
            input_details = model_or_interpreter.get_input_details()
            output_details = model_or_interpreter.get_output_details()
            
            input_dtype = input_details[0]['dtype']
            if input_dtype == np.uint8:
                # Quantized model
                input_scale, input_zero_point = input_details[0]['quantization']
                img_array_quant = (img_array / input_scale + input_zero_point).astype(np.uint8)
                model_or_interpreter.set_tensor(input_details[0]['index'], img_array_quant)
            else:
                # Float model
                img_array_float = img_array.astype(input_dtype)
                model_or_interpreter.set_tensor(input_details[0]['index'], img_array_float)
            
            model_or_interpreter.invoke()
            predictions = model_or_interpreter.get_tensor(output_details[0]['index'])[0]
        else:
            # Keras inference
            predictions = model_or_interpreter.predict(img_array, verbose=0)[0]
        
        # Get top prediction
        top_index = int(np.argmax(predictions))
        confidence = float(predictions[top_index])
        
        # Get class name
        if top_index < len(class_names):
            class_name = class_names[top_index]
        else:
            class_name = f"Class_{top_index}"
        
        # Check if healthy
        is_healthy = "healthy" in class_name.lower()
        
        # Build result
        result = {
            "disease": class_name,
            "confidence": round(confidence * 100, 2),
            "is_healthy": is_healthy,
            "class_index": top_index
        }
        
        # Add disease info if available
        disease_info = get_disease_info(class_name)
        if disease_info:
            result.update(disease_info)
        else:
            result["description"] = "Information not available for this disease."
            result["treatment"] = "Consult a local agricultural expert for treatment recommendations."
            result["severity"] = "Unknown"
        
        return result
    
    except Exception as e:
        print(f"[model_utils] Prediction error: {e}")
        return None

def get_disease_info(class_name):
    """Get disease information from the knowledge base."""
    return DISEASE_INFO.get(class_name)

# ─── Disease Knowledge Base ───
DISEASE_INFO = {
    "Tomato___Bacterial_spot": {
        "description": "Tomato bacterial spot is a disease caused by Xanthomonas campestris pv. vesicatoria bacteria. It creates small, dark, water-soaked spots on leaves, stems, and fruit. The spots can make leaves turn yellow and fall off, weakening the plant. It spreads quickly in warm, wet conditions.",
        "treatment": "Apply copper-based bactericide spray every 7-10 days. Remove severely infected plants. Use disease-free seeds and practice crop rotation. Avoid overhead irrigation. Clean tools between uses.",
        "severity": "Moderate-High",
        "crop_type": "Tomato",
        "affected_area": "Leaves, Stems, Fruit",
        "spread_risk": "High in wet conditions"
    },
    "Tomato___Early_blight": {
        "description": "Tomato Early Blight is caused by the fungus Alternaria solani. It produces dark, circular spots with a distinctive target-like pattern on lower leaves first. As it progresses, leaves turn yellow and drop, reducing fruit production.",
        "treatment": "Apply Chlorothalonil or Mancozeb fungicide at first sign. Remove infected lower leaves. Mulch around plants to prevent soil splash. Rotate crops (avoid solanaceous plants for 3 years). Ensure good air circulation.",
        "severity": "Moderate",
        "crop_type": "Tomato",
        "affected_area": "Lower leaves, Stems, Fruit",
        "spread_risk": "Moderate"
    },
    "Tomato___Late_blight": {
        "description": "Tomato Late Blight is a devastating disease caused by Phytophthora infestans — the same pathogen that caused the Irish Potato Famine. It causes large, dark, water-soaked lesions on leaves and stems with white fungal growth on undersides. Fruit develops brown, greasy patches.",
        "treatment": "Apply fungicides containing Mancozeb, Chlorothalonil, or Copper. For organic control, use Bacillus subtilis. Remove and destroy infected plants immediately. Avoid overhead watering. Plant resistant varieties like 'Defiant' or 'Mountain Magic'.",
        "severity": "Severe",
        "crop_type": "Tomato",
        "affected_area": "Leaves, Stems, Fruit",
        "spread_risk": "Very High — spreads rapidly in cool, wet weather"
    },
    "Tomato___Leaf_Mold": {
        "description": "Tomato Leaf Mold is caused by the fungus Passalora fulva. It appears as pale green or yellow spots on upper leaf surfaces, with olive-green to grayish-brown velvety mold growth on the undersides. It thrives in high humidity conditions, especially in greenhouses.",
        "treatment": "Improve air circulation (prune and space plants). Reduce humidity. Apply fungicides containing Chlorothalonil or Copper. Use resistant varieties. Avoid overhead watering. Remove infected leaves promptly.",
        "severity": "Moderate",
        "crop_type": "Tomato",
        "affected_area": "Leaves",
        "spread_risk": "High in humid conditions"
    },
    "Tomato___healthy": {
        "description": "Your tomato plant appears healthy! No signs of disease detected. Continue good farming practices to maintain plant health.",
        "treatment": "Continue regular care: water at soil level, fertilize every 2-3 weeks with balanced NPK, monitor for pests weekly, maintain good air circulation through pruning and proper spacing.",
        "severity": "None",
        "crop_type": "Tomato",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Tomato___Septoria_leaf_spot": {
        "description": "Septoria leaf spot is caused by the fungus Septoria lycopersici. It produces small, circular spots with dark borders and light centers on leaves. Infected leaves turn yellow, then brown and drop off. It starts on lower leaves and works upward.",
        "treatment": "Apply fungicides containing Chlorothalonil or Copper. Remove infected leaves. Avoid overhead watering. Rotate crops. Mulch to prevent soil splash. Plant resistant varieties when available.",
        "severity": "Moderate",
        "crop_type": "Tomato",
        "affected_area": "Leaves",
        "spread_risk": "Moderate-High"
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "description": "Tomato Yellow Leaf Curl Virus (TYLCV) is transmitted by whiteflies. Symptoms include upward curling of leaves, yellowing, stunted growth, and reduced fruit set. Plants may appear bushy with distorted growth.",
        "treatment": "Control whitefly populations with insecticidal soap or neem oil. Use reflective mulch to repel whiteflies. Remove and destroy infected plants. Plant resistant varieties. Use fine mesh netting in greenhouses.",
        "severity": "Severe",
        "crop_type": "Tomato",
        "affected_area": "Leaves, Whole plant",
        "spread_risk": "High — transmitted by whiteflies"
    },
    "Tomato___Tomato_mosaic_virus": {
        "description": "Tomato Mosaic Virus (ToMV) causes mottled light and dark green patterns on leaves, which may become distorted. Fruit may have internal browning or necrotic spots. Plants may be stunted.",
        "treatment": "No cure — remove and destroy infected plants. Wash hands and tools thoroughly. Plant resistant varieties. Rotate non-solanaceous crops for 2 years. Control weeds that may harbor the virus.",
        "severity": "Moderate-Severe",
        "crop_type": "Tomato",
        "affected_area": "Leaves, Fruit, Whole plant",
        "spread_risk": "Moderate — mechanical transmission"
    },
    "Tomato___Target_Spot": {
        "description": "Target Spot is caused by the fungus Corynespora cassiicola. It produces small dark spots that enlarge into target-like concentric rings on leaves, stems, and fruit. Infected fruit may become unmarketable.",
        "treatment": "Apply fungicides containing Chlorothalonil, Mancozeb, or Azoxystrobin. Improve air circulation. Avoid overhead irrigation. Remove infected plant debris. Rotate with non-host crops.",
        "severity": "Moderate",
        "crop_type": "Tomato",
        "affected_area": "Leaves, Fruit, Stems",
        "spread_risk": "Moderate"
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "description": "Two-spotted spider mites are tiny pests that cause stippling (small yellow dots) on leaves. Heavy infestation causes leaves to turn bronze or brown and drop. Fine webbing may be visible on undersides of leaves.",
        "treatment": "Apply insecticidal soap, neem oil, or miticides. Introduce predatory mites (Phytoseiulus persimilis). Maintain adequate irrigation to reduce plant stress. Avoid broad-spectrum insecticides that kill beneficial insects.",
        "severity": "Moderate",
        "crop_type": "Tomato",
        "affected_area": "Leaves",
        "spread_risk": "High in hot, dry conditions"
    },
    "Apple___Apple_scab": {
        "description": "Apple scab is caused by the fungus Venturia inaequalis. It produces olive-green to black scabby lesions on leaves and fruit. Severely infected fruit becomes distorted and may crack. Leaves may drop prematurely.",
        "treatment": "Apply fungicides containing Captan, Myclobutanil, or Sulfur. Begin at green tip stage and continue through season. Rake and remove fallen leaves. Prune for good air circulation. Plant resistant varieties.",
        "severity": "Moderate-High",
        "crop_type": "Apple",
        "affected_area": "Leaves, Fruit",
        "spread_risk": "High in wet springs"
    },
    "Apple___Black_rot": {
        "description": "Black rot is caused by the fungus Botryosphaeria obtusa. It causes frogeye leaf spots (purple borders with tan centers), black rot on fruit, and cankers on branches. Infected fruit turns black and mummifies.",
        "treatment": "Prune out infected branches. Remove mummified fruit and fallen leaves. Apply fungicides containing Captan or Myclobutanil. Avoid wounding trees. Maintain tree vigor with proper nutrition and irrigation.",
        "severity": "Moderate",
        "crop_type": "Apple",
        "affected_area": "Leaves, Fruit, Branches",
        "spread_risk": "Moderate"
    },
    "Apple___Cedar_apple_rust": {
        "description": "Cedar-apple rust is caused by the fungus Gymnosporangium juniperi-virginianae. It produces bright orange-yellow spots with black dots on leaves. Fruit infections cause misshapen fruit. The fungus requires both apple and cedar/juniper hosts.",
        "treatment": "Apply fungicides containing Myclobutanil or Sulfur from pink stage through petal fall. Remove nearby cedar/juniper trees if possible. Plant resistant apple varieties. Prune out galls on cedars in winter.",
        "severity": "Moderate",
        "crop_type": "Apple",
        "affected_area": "Leaves, Fruit",
        "spread_risk": "Moderate — requires cedar host"
    },
    "Potato___Early_blight": {
        "description": "Potato Early Blight is caused by Alternaria solani. Dark brown to black concentric ring spots appear on lower leaves first. Leaves yellow and die. Tuber infection causes dark, sunken lesions.",
        "treatment": "Apply Mancozeb or Chlorothalonil fungicides. Plant certified seed potatoes. Rotate crops (3-4 years). Maintain proper fertility. Hill soil around plants. Harvest promptly when mature.",
        "severity": "Moderate",
        "crop_type": "Potato",
        "affected_area": "Leaves, Tubers",
        "spread_risk": "Moderate"
    },
    "Potato___Late_blight": {
        "description": "Potato Late Blight (Phytophthora infestans) is the most destructive potato disease. Water-soaked lesions on leaves expand rapidly, turning brown to black. White fungal growth appears on leaf undersides. Tubers develop brown rot.",
        "treatment": "Apply metalaxyl + Mancozeb or chlorothalonil preventively. Destroy infected plants immediately. Use certified disease-free seed potatoes. Avoid overhead irrigation. Harvest in dry conditions. Store at 4°C with good ventilation.",
        "severity": "Severe",
        "crop_type": "Potato",
        "affected_area": "Leaves, Stems, Tubers",
        "spread_risk": "Very High — can destroy entire fields in days"
    },
    "Corn_(maize)___Common_rust_": {
        "description": "Common Corn Rust is caused by Puccinia sorghi. It produces oval to elongated cinnamon-brown pustules on both leaf surfaces. Pustules break open releasing reddish spores. Severe infection causes leaf death and yield loss.",
        "treatment": "Plant resistant hybrids (most modern corn hybrids have resistance). Apply fungicides containing Azoxystrobin or Pyraclostrobin if rust appears before tasseling. Early planting can help avoid peak rust periods.",
        "severity": "Low-Moderate",
        "crop_type": "Corn (Maize)",
        "affected_area": "Leaves",
        "spread_risk": "Moderate — wind-dispersed spores"
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "description": "Northern Corn Leaf Blight is caused by Exserohilum turcicum. It produces long, elliptical, gray-green to tan lesions (cigar-shaped) that develop parallel to leaf veins. Lesions can cover entire leaves, reducing photosynthesis.",
        "treatment": "Plant resistant hybrids with Ht genes. Apply fungicides containing Azoxystrobin, Pyraclostrobin, or Propiconazole at tasseling. Rotate crops. Bury or remove crop residue. Scout fields weekly.",
        "severity": "Moderate-High",
        "crop_type": "Corn (Maize)",
        "affected_area": "Leaves",
        "spread_risk": "High in moderate temps with high humidity"
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "description": "Gray Leaf Spot is caused by Cercospora zeae-maydis. It produces rectangular, gray to tan lesions that run parallel to leaf veins. Lesions may merge, covering large areas. It's one of the most damaging corn diseases in the US.",
        "treatment": "Plant resistant hybrids. Apply fungicides (Strobilurins or Triazoles) at VT-R1 growth stage. Rotate with non-host crops. Reduce tillage to bury residue. Monitor fields weekly from silking onward.",
        "severity": "Moderate-High",
        "crop_type": "Corn (Maize)",
        "affected_area": "Leaves",
        "spread_risk": "High in warm, humid weather"
    },
    "Grape___Black_rot": {
        "description": "Grape Black Rot is caused by Guignardia bidwellii. It produces circular brown leaf spots with dark borders. Fruit infections start as small white spots that enlarge and turn black, causing fruit to shrivel into hard black mummies.",
        "treatment": "Apply fungicides containing Mancozeb, Myclobutanil, or Captan from shoot growth through fruit set. Remove mummified fruit. Prune for air circulation. Remove infected leaves. Rake fallen berries.",
        "severity": "Moderate-High",
        "crop_type": "Grape",
        "affected_area": "Leaves, Fruit, Shoots",
        "spread_risk": "High in warm, wet weather"
    },
    "Grape___Esca_(Black_Measles)": {
        "description": "Esca (Black Measles) is a fungal trunk disease complex. Leaf symptoms include interveinal chlorosis and necrosis (tiger stripe pattern). Berries develop small purple-black spots. Internal trunk rot may not be visible externally.",
        "treatment": "No cure once infected. Prune out dead wood. Paint pruning wounds with fungicide. Use certified disease-free planting material. Maintain vine vigor with balanced nutrition and irrigation. Remove severely infected vines.",
        "severity": "Severe",
        "crop_type": "Grape",
        "affected_area": "Leaves, Fruit, Trunk",
        "spread_risk": "Slow — spreads through pruning wounds"
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "description": "Isariopsis Leaf Spot is caused by Pseudocercospora vitis. It produces angular, dark brown to black spots on leaves, often along veins. Severe infection causes premature defoliation, reducing vine vigor and fruit quality.",
        "treatment": "Apply fungicides containing Mancozeb or Copper. Improve air circulation through pruning. Remove and destroy infected leaves in fall. Avoid overhead irrigation. Maintain balanced vine nutrition.",
        "severity": "Moderate",
        "crop_type": "Grape",
        "affected_area": "Leaves",
        "spread_risk": "Moderate in wet conditions"
    },
    "Wheat___Wheat_rust": {
        "description": "Wheat Rust (Puccinia genus) includes stem, leaf, and stripe rust. Orange-brown pustules appear on stems, leaves, or heads. Severe infection can cause significant yield loss by reducing photosynthetic area and weakening plants.",
        "treatment": "Plant resistant varieties. Apply fungicides containing Propiconazole or Tebuconazole at first sign. Early sowing can help avoid peak rust periods. Monitor fields regularly. Remove volunteer wheat and alternate hosts.",
        "severity": "Moderate-High",
        "crop_type": "Wheat",
        "affected_area": "Leaves, Stems, Heads",
        "spread_risk": "High — wind-dispersed spores"
    },
    "Wheat___healthy": {
        "description": "Your wheat crop appears healthy! No signs of rust or other diseases detected. Continue good farming practices.",
        "treatment": "Continue regular monitoring. Apply balanced fertilizer. Ensure proper irrigation. Practice crop rotation with non-cereal crops.",
        "severity": "None",
        "crop_type": "Wheat",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Rice___healthy": {
        "description": "Your rice crop appears healthy! No signs of disease detected. Continue good water management and farming practices.",
        "treatment": "Maintain proper water levels. Apply balanced NPK fertilizer. Monitor for pests regularly. Keep fields clean of weeds.",
        "severity": "None",
        "crop_type": "Rice",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Apple___healthy": {
        "description": "Your apple tree appears healthy! No signs of scab, rot, or rust detected. Continue good orchard management practices.",
        "treatment": "Continue regular pruning. Apply preventive fungicide sprays in spring. Monitor for pests. Maintain proper nutrition and irrigation.",
        "severity": "None",
        "crop_type": "Apple",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Potato___healthy": {
        "description": "Your potato crop appears healthy! No signs of blight or other diseases detected. Continue good farming practices.",
        "treatment": "Continue regular hilling. Monitor soil moisture. Apply balanced fertilizer. Scout for pests and diseases weekly.",
        "severity": "None",
        "crop_type": "Potato",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Corn_(maize)___healthy": {
        "description": "Your corn crop appears healthy! No signs of rust, leaf blight, or other diseases detected. Continue good farming practices.",
        "treatment": "Continue regular monitoring. Ensure adequate nitrogen fertilization. Maintain proper plant spacing. Irrigate as needed.",
        "severity": "None",
        "crop_type": "Corn (Maize)",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Grape___healthy": {
        "description": "Your grapevine appears healthy! No signs of black rot, esca, or leaf blight detected. Continue good vineyard management.",
        "treatment": "Continue regular pruning. Apply preventive fungicides. Monitor for pests. Maintain proper trellising and air circulation.",
        "severity": "None",
        "crop_type": "Grape",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Blueberry___healthy": {
        "description": "Your blueberry plant appears healthy! No signs of disease detected. Continue good care practices.",
        "treatment": "Maintain acidic soil (pH 4.5-5.5). Apply appropriate fertilizer. Ensure proper irrigation. Prune annually.",
        "severity": "None",
        "crop_type": "Blueberry",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Cherry_(including_sour)___healthy": {
        "description": "Your cherry tree appears healthy! No signs of disease detected. Continue good orchard management.",
        "treatment": "Continue regular pruning. Monitor for pests. Apply preventive fungicides in spring. Maintain proper nutrition.",
        "severity": "None",
        "crop_type": "Cherry",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "description": "Powdery mildew on cherries is caused by Podosphaera clandestina. It appears as white powdery coating on leaves, shoots, and fruit. Severe infection can stunt growth and reduce fruit quality.",
        "treatment": "Apply sulfur-based or myclobutanil fungicides. Prune for better air circulation. Remove infected plant parts. Avoid overhead irrigation.",
        "severity": "Moderate",
        "crop_type": "Cherry",
        "affected_area": "Leaves, Shoots, Fruit",
        "spread_risk": "Moderate in humid conditions"
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "description": "Citrus Greening (Huanglongbing) is caused by Candidatus Liberibacter bacteria transmitted by psyllids. It causes blotchy yellow mottling on leaves, misshapen bitter fruit, and tree decline. It's one of the most serious citrus diseases worldwide.",
        "treatment": "No cure — remove infected trees immediately. Control psyllid populations with insecticides. Use certified disease-free nursery stock. Plant resistant varieties where available. Apply balanced nutrition to maintain tree health.",
        "severity": "Severe",
        "crop_type": "Orange (Citrus)",
        "affected_area": "Leaves, Fruit, Whole tree",
        "spread_risk": "High — spread by psyllid insects"
    },
    "Peach___Bacterial_spot": {
        "description": "Peach Bacterial Spot is caused by Xanthomonas arboricola pv. pruni. It produces dark, water-soaked spots on leaves that may fall out creating a shot-hole appearance. Fruit develops dark, sunken lesions.",
        "treatment": "Apply copper-based bactericides in spring. Plant resistant varieties. Prune for air circulation. Avoid overhead irrigation. Apply dormant sprays.",
        "severity": "Moderate",
        "crop_type": "Peach",
        "affected_area": "Leaves, Fruit, Shoots",
        "spread_risk": "Moderate in wet springs"
    },
    "Peach___healthy": {
        "description": "Your peach tree appears healthy! No signs of bacterial spot or other diseases detected. Continue good orchard management.",
        "treatment": "Continue regular pruning. Apply dormant sprays. Monitor for pests. Maintain proper nutrition and irrigation.",
        "severity": "None",
        "crop_type": "Peach",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Pepper,_bell___Bacterial_spot": {
        "description": "Bell Pepper Bacterial Spot is caused by Xanthomonas campestris pv. vesicatoria. It produces dark, water-soaked spots on leaves and fruit. Infected fruit may be unmarketable.",
        "treatment": "Apply copper-based bactericides. Use disease-free seeds. Practice crop rotation. Avoid overhead irrigation. Remove infected plants.",
        "severity": "Moderate",
        "crop_type": "Pepper (Bell)",
        "affected_area": "Leaves, Fruit",
        "spread_risk": "High in wet conditions"
    },
    "Pepper,_bell___healthy": {
        "description": "Your bell pepper plant appears healthy! No signs of bacterial spot or other diseases detected.",
        "treatment": "Continue regular care. Maintain proper irrigation. Apply balanced fertilizer. Monitor for pests and diseases.",
        "severity": "None",
        "crop_type": "Pepper (Bell)",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Raspberry___healthy": {
        "description": "Your raspberry plant appears healthy! No signs of disease detected. Continue good care practices.",
        "treatment": "Prune regularly to promote air circulation. Maintain proper irrigation. Apply balanced fertilizer. Monitor for pests.",
        "severity": "None",
        "crop_type": "Raspberry",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Soybean___healthy": {
        "description": "Your soybean crop appears healthy! No signs of disease detected. Continue good farming practices.",
        "treatment": "Monitor for common pests. Maintain proper fertility. Practice crop rotation. Irrigate as needed during dry periods.",
        "severity": "None",
        "crop_type": "Soybean",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Squash___Powdery_mildew": {
        "description": "Powdery mildew on squash is caused by Erysiphe cichoracearum. It appears as white powdery coating on leaves, which can reduce photosynthesis and yield.",
        "treatment": "Apply sulfur-based fungicides or neem oil. Improve air circulation. Avoid overhead watering. Remove severely infected leaves.",
        "severity": "Moderate",
        "crop_type": "Squash",
        "affected_area": "Leaves",
        "spread_risk": "Moderate in humid conditions"
    },
    "Strawberry___healthy": {
        "description": "Your strawberry plant appears healthy! No signs of leaf scorch or other diseases detected.",
        "treatment": "Continue regular care. Maintain proper irrigation (drip preferred). Apply balanced fertilizer. Renovate beds annually.",
        "severity": "None",
        "crop_type": "Strawberry",
        "affected_area": "None",
        "spread_risk": "None"
    },
    "Strawberry___Leaf_scorch": {
        "description": "Strawberry Leaf Scorch is caused by the fungus Diplocarpon earlianum. It produces purple to red spots on leaves that can merge, causing leaves to appear scorched. Reduced photosynthesis leads to lower yields.",
        "treatment": "Apply fungicides containing Captan or Myclobutanil. Remove infected leaves. Improve air circulation. Avoid overhead irrigation. Practice crop rotation.",
        "severity": "Moderate",
        "crop_type": "Strawberry",
        "affected_area": "Leaves",
        "spread_risk": "Moderate in wet conditions"
    }
}
