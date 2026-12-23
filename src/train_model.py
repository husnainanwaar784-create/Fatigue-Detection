import os
import glob
import numpy as np
import pickle
from data_processing import extract_features
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def load_data(data_dir):
    """
    Loads audio files from the RAVDESS dataset directory,
    extracts features, and creates labels.
    We map low-arousal emotions (Neutral=01, Calm=02, Sad=04) to 'Fatigued' = 1
    and high-arousal emotions (Happy=03, Angry=05, Fearful=06, Disgust=07, Surprised=08) to 'Not Fatigued' = 0
    """
    features_list = []
    labels_list = []
    
    # Emotion mapping based on RAVDESS standard filename
    fatigued_emotions = ['01', '02', '04']
    
    print(f"Traversing directory: {data_dir}")
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.join(root, file)
                
                # Extract emotion from filename (e.g., 03-01-01-01-01-01-01.wav -> '01')
                # Filename is separated by '-', the 3rd element is emotion
                try:
                    parts = file.split('-')
                    if len(parts) >= 3:
                        emotion = parts[2]
                        
                        label = 1 if emotion in fatigued_emotions else 0
                        
                        feats = extract_features(file_path)
                        if feats is not None:
                            features_list.append(feats)
                            labels_list.append(label)
                except Exception as e:
                    print(f"Error parsing filename {file}: {e}")
                    
    return np.array(features_list), np.array(labels_list)

def main():
    print("Loading data and extracting features...")
    data_dir = r"E:\hlo\projects\FatigueApp\Audio_Speech_Actors_01-24"
    X, y = load_data(data_dir)
    
    if len(X) == 0:
        print("No valid data found. Please check the dataset path.")
        return

    print(f"Total samples loaded: {len(X)}")
    
    # 2. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Feature Scaling using StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Model Training & Hyperparameter Tuning
    # RandomForestClassifier with GridSearchCV to find best parameters
    # Also handle class imbalance using class_weight='balanced'
    rf = RandomForestClassifier(class_weight='balanced', random_state=42)
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    
    print("Starting Grid Search for Hyperparameter Tuning...")
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best parameters found: {grid_search.best_params_}")
    
    # 5. Model Evaluation
    y_pred = best_model.predict(X_test_scaled)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Not Fatigued", "Fatigued"]))
    
    # 6. Save Model and Scaler
    models_dir = r"e:\project\models"
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, 'rf_fatigue_model.pkl')
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
        
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
        
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")

if __name__ == "__main__":
    main()
