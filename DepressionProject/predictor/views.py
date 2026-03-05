from django.shortcuts import render
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'depression_model.pkl')
model = joblib.load(model_path)

def home(request):
    if request.method == "POST":
        features = []

        for i in range(1, 17):   # 16 features
            value = float(request.POST[f'feature{i}'])
            features.append(value)

        features_array = np.array([features])
        prediction = model.predict(features_array)[0]

        # Convert to 0 or 1
        result = 1 if prediction >= 0.5 else 0

        # 🔥 PUT THE NEW CODE HERE
        if result == 1:
            message = "High Risk of Depression"
            color = "red"
        else:
            message = "Low Risk of Depression"
            color = "green"

        return render(request, 'index.html', {
            'result': message,
            'color': color
        })

    return render(request, 'index.html')