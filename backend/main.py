import os
import io

import numpy as np
import tensorflow as tf

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "skin_disease_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR,
    "model",
    "class_names.txt"
)


# ============================================================
# DISEASE INFORMATION
# ============================================================

DISEASE_INFO = {

    "AKIEC": {
        "name": "Actinic Keratosis / Bowen's Disease",
        "cause": (
            "Usually associated with long-term ultraviolet (UV) "
            "exposure."
        ),
        "precaution": (
            "Use sun protection and consult a qualified "
            "dermatologist."
        )
    },

    "BCC": {
        "name": "Basal Cell Carcinoma",
        "cause": (
            "Often related to long-term UV exposure."
        ),
        "precaution": (
            "Protect skin from UV radiation and seek "
            "professional medical evaluation."
        )
    },

    "BKL": {
        "name": "Benign Keratosis",
        "cause": (
            "Common benign skin growths that can occur "
            "with aging and sun exposure."
        ),
        "precaution": (
            "Monitor changes and consult a dermatologist "
            "if the lesion changes."
        )
    },

    "DF": {
        "name": "Dermatofibroma",
        "cause": (
            "A common benign fibrous skin lesion."
        ),
        "precaution": (
            "Usually harmless, but seek medical evaluation "
            "for unusual changes."
        )
    },

    "MEL": {
        "name": "Melanoma",
        "cause": (
            "A malignant skin tumor involving melanocytes; "
            "UV exposure is an important risk factor."
        ),
        "precaution": (
            "Prompt professional dermatological evaluation "
            "is important."
        )
    },

    "NV": {
        "name": "Melanocytic Nevus",
        "cause": (
            "A common mole formed by melanocytes."
        ),
        "precaution": (
            "Monitor for changes in size, shape, color, "
            "or symptoms."
        )
    },

    "VASC": {
        "name": "Vascular Lesion",
        "cause": (
            "Skin lesions associated with blood vessels."
        ),
        "precaution": (
            "Consult a dermatologist if the lesion changes, "
            "bleeds, or becomes painful."
        )
    }
}


# ============================================================
# LOAD AI MODEL
# ============================================================

print()
print("======================================")
print("LOADING AI MODEL")
print("======================================")

print("Model path:")
print(MODEL_PATH)


if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )


model = tf.keras.models.load_model(
    MODEL_PATH
)


# ============================================================
# LOAD CLASS NAMES
# ============================================================

if not os.path.exists(CLASS_NAMES_PATH):

    raise FileNotFoundError(
        f"Class names file not found: {CLASS_NAMES_PATH}"
    )


with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as file:

    class_names = [
        line.strip()
        for line in file
        if line.strip()
    ]


print("AI model loaded successfully!")

print("Classes:")
print(class_names)

print(
    "Number of classes:",
    len(class_names)
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="AI Skin Disease Detection API",
    description=(
        "AI-powered skin disease classification "
        "using a trained deep learning model."
    ),
    version="2.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",    
        "https://ai-skin-disease-detection-system-h3fk.netlify.app"
    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)


# ============================================================
# HOME API
# ============================================================

@app.get("/")
def home():

    return {
        "status": "success",
        "message": "AI Skin Disease Detection API is running",
        "model": "skin_disease_model.keras",
        "classes": class_names,
        "number_of_classes": len(class_names),
        "prediction_endpoint": "/predict",
        "documentation": "/docs"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "number_of_classes": len(class_names)
    }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/model-info")
def model_info():

    return {

        "model_name": "Skin Disease Classification Model",

        "model_file": "skin_disease_model.keras",

        "input_size": "224x224",

        "number_of_classes": len(class_names),

        "classes": class_names,

        "framework": "TensorFlow / Keras",

        "task": "Skin Disease Image Classification"
    }


# ============================================================
# PREDICTION API
# ============================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # CHECK FILE TYPE
    # --------------------------------------------------------

    if not file.content_type:

        raise HTTPException(
            status_code=400,
            detail="File type could not be detected."
        )


    if not file.content_type.startswith("image/"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )


    # --------------------------------------------------------
    # READ IMAGE
    # --------------------------------------------------------

    try:

        image_data = await file.read()

        if not image_data:

            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )


        image = Image.open(
            io.BytesIO(image_data)
        ).convert("RGB")


    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file."
        )


    # --------------------------------------------------------
    # RESIZE IMAGE
    # --------------------------------------------------------

    image = image.resize(
        (224, 224)
    )


    # --------------------------------------------------------
    # CONVERT IMAGE TO NUMPY
    # --------------------------------------------------------

    image_array = np.array(
        image,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # ADD BATCH DIMENSION
    # Shape:
    # (224, 224, 3)
    #
    # becomes:
    # (1, 224, 224, 3)
    # --------------------------------------------------------

    image_array = np.expand_dims(
        image_array,
        axis=0
    )


    # --------------------------------------------------------
    # IMPORTANT
    #
    # The trained model already contains preprocessing.
    #
    # Therefore DO NOT use:
    #
    # tf.keras.applications.mobilenet_v2.preprocess_input()
    #
    # here.
    # --------------------------------------------------------


    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------

    try:

        predictions = model.predict(
            image_array,
            verbose=0
        )

    except Exception as error:

        print("Prediction error:")
        print(error)

        raise HTTPException(
            status_code=500,
            detail="AI model prediction failed."
        )


    # --------------------------------------------------------
    # GET PROBABILITIES
    # --------------------------------------------------------

    probabilities = predictions[0]


    # --------------------------------------------------------
    # PREDICTED CLASS
    # --------------------------------------------------------

    predicted_index = int(
        np.argmax(probabilities)
    )


    predicted_class = class_names[
        predicted_index
    ]


    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    confidence = float(
        probabilities[predicted_index] * 100
    )


    # --------------------------------------------------------
    # CREATE PROBABILITY DICTIONARY
    # --------------------------------------------------------

    probability_dict = {

        class_names[i]: round(
            float(probabilities[i] * 100),
            2
        )

        for i in range(
            len(class_names)
        )
    }


    # --------------------------------------------------------
    # TOP 3 PREDICTIONS
    # --------------------------------------------------------

    sorted_indices = np.argsort(
        probabilities
    )[::-1]


    top_predictions = []


    for index in sorted_indices[:3]:

        top_predictions.append({

            "class_code": class_names[index],

            "disease": DISEASE_INFO.get(
                class_names[index],
                {
                    "name": class_names[index]
                }
            ).get(
                "name",
                class_names[index]
            ),

            "confidence": round(
                float(
                    probabilities[index] * 100
                ),
                2
            )
        })


    # --------------------------------------------------------
    # DISEASE INFORMATION
    # --------------------------------------------------------

    info = DISEASE_INFO.get(

        predicted_class,

        {
            "name": predicted_class,

            "cause": (
                "Information unavailable."
            ),

            "precaution": (
                "Consult a qualified dermatologist."
            )
        }
    )


    # --------------------------------------------------------
    # CONFIDENCE LEVEL
    # --------------------------------------------------------

    if confidence >= 80:

        confidence_level = "High"

    elif confidence >= 60:

        confidence_level = "Moderate"

    elif confidence >= 40:

        confidence_level = "Low"

    else:

        confidence_level = "Very Low"


    # --------------------------------------------------------
    # DEBUG OUTPUT
    # --------------------------------------------------------

    print()
    print("======================================")
    print("PREDICTION")
    print("======================================")

    print(
        "File:",
        file.filename
    )

    print(
        "Predicted Class:",
        predicted_class
    )

    print(
        "Disease:",
        info["name"]
    )

    print(
        "Confidence:",
        f"{confidence:.2f}%"
    )

    print(
        "Confidence Level:",
        confidence_level
    )

    print()
    print("All Probabilities:")

    for class_code, probability in probability_dict.items():

        print(
            f"{class_code}: {probability:.2f}%"
        )


    print()
    print("Top 3 Predictions:")

    for item in top_predictions:

        print(
            f"{item['disease']}: "
            f"{item['confidence']}%"
        )

    print("======================================")
    print()


    # ========================================================
    # FINAL RESPONSE
    # ========================================================

    return {

        # ----------------------------------------------------
        # FILE INFORMATION
        # ----------------------------------------------------

        "filename": file.filename,

        "file_type": file.content_type,


        # ----------------------------------------------------
        # MAIN PREDICTION
        # ----------------------------------------------------

        "class_code": predicted_class,

        "disease": info["name"],


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        "confidence": round(
            confidence,
            2
        ),

        "confidence_level": confidence_level,


        # ----------------------------------------------------
        # DISEASE INFORMATION
        # ----------------------------------------------------

        "cause": info["cause"],

        "precaution": info["precaution"],


        # ----------------------------------------------------
        # ALL CLASS PROBABILITIES
        # ----------------------------------------------------

        "probabilities": probability_dict,


        # ----------------------------------------------------
        # TOP 3 PREDICTIONS
        # ----------------------------------------------------

        "top_predictions": top_predictions,


        # ----------------------------------------------------
        # MEDICAL DISCLAIMER
        # ----------------------------------------------------

        "disclaimer": (
            "This AI prediction is intended for educational "
            "and screening purposes only. It is not a medical "
            "diagnosis. Please consult a qualified dermatologist "
            "for professional evaluation."
        )
    }