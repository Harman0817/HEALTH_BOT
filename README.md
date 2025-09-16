
🩺 HealthBot – AI-Powered Symptom Checker  An interactive Python chatbot that predicts potential diseases from user-reported symptoms using machine-learning and lightweight NLP.



🚀 Features

Smart Symptom Mapping: 80 + synonym entries with fuzzy string matching to handle typos and informal phrases.
Real-Time Predictions: RandomForestClassifier trained on 200 + symptoms to estimate probabilities for 50 + common conditions.
Interactive Dialogue Flow: Captures age, gender, lifestyle, severity (1–10), and family history for richer context.
Actionable Output: Provides precautionary suggestions and a clear medical disclaimer.
Fast & Portable: Pure-Python implementation; runs locally with minimal setup.


🛠️ Tech Stack

Language: Python 3.x
Libraries: scikit-learn, pandas, NumPy, difflib (fuzzy matching), re (tokenization/cleaning)
Development: Jupyter Notebook / VS Code

📊 How It Works

Input Normalization: User text is lower-cased, tokenized, and mapped to standardized symptom keys via the synonym dictionary.
Feature Vectorization: Cleaned symptoms are converted into a binary feature vector aligned with the training data.
Prediction: The RandomForest model outputs disease probabilities, displayed with a confidence score.
Advice & Disclaimer: Returns precautionary tips and reminds users to consult a licensed physician.

FOLDER LAYOUT

HealthBot/
├─ Data/
│   ├─ dataset.csv
│   ├─ Testing.csv
│   ├─ Training.csv
│   └─ MasterData/
│       ├─ symptom_Description.csv
│       ├─ symptom_precaution.csv
│       └─ symptom_severity.csv
└─ Health_Chatbot.py

🧩 Example Interaction
User: I have a high temperature and body ache
Bot : Got it! Recognized symptoms: high_fever, muscle_pain
Bot : How many days have you experienced these symptoms? ...
...
Prediction: Flu – 76% confidence
Precautions: Stay hydrated, rest, consult a doctor if fever persists.

