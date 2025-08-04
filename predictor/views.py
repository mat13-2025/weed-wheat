from django.shortcuts import render
from django.conf import settings
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Optional: If you're downloading the model from somewhere
from .utils import download_model

# Labels must match the order from model training
class_names = ['wheat', 'weed', 'unknown']

# Acceptable file extensions
ALLOWED_EXTENSIONS = ('.jpg', '.jpeg', '.png')

def predict_disease(request):
    if request.method == 'POST' and request.FILES.get('leaf_image'):
        img_file = request.FILES['leaf_image']

        # Validate file extension
        if not img_file.name.lower().endswith(ALLOWED_EXTENSIONS):
            return render(request, 'predictor/upload.html', {
                'error': 'Unsupported file type. Please upload a .jpg, .jpeg, or .png image.'
            })

        # Save uploaded image to media/
        media_folder = settings.MEDIA_ROOT
        os.makedirs(media_folder, exist_ok=True)

        file_path = os.path.join(media_folder, img_file.name)
        with open(file_path, 'wb+') as dest:
            for chunk in img_file.chunks():
                dest.write(chunk)

        try:
            # Download model if using external storage (optional)
            download_model()  # comment/remove if not needed

            # Load the model
            model_path = os.path.join(settings.BASE_DIR, 'model', 'maize_disease_model.h5')
            model = load_model(model_path)




