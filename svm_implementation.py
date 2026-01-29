
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

# Set up output directory for plots
if not os.path.exists('plots'):
    os.makedirs('plots')

def main():
    try:
        df = pd.read_csv('citrus.csv')
        print(f"Data loaded successfully. Shape: {df.shape}")
        print("First 5 rows:")
        print(df.head())
    except FileNotFoundError:
        print("Error: citrus.csv not found.")
        return

    # Basic EDA
    print("\nClass distribution:")
    print(df['name'].value_counts())

    # Separate features and target
    X = df.drop('name', axis=1)
    y = df['name']
    
    # Encode target labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"Classes: {le.classes_}")
    
    # Scale features
    # Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
    
    # Train SVM
    svm_model = SVC(kernel='rbf', random_state=42)
    svm_model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = svm_model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    train_score = svm_model.score(X_train, y_train)
    print(f"\nAccuracy: {acc:.4f}")
    
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    print("\nClassification Report:")
    print(report)
    
    # Grid Search for RBF Hyperparameters
    param_grid = {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto', 0.1, 0.01]}
    grid = GridSearchCV(SVC(kernel='rbf', random_state=42), param_grid, refit=True, verbose=2, cv=5)
    grid.fit(X_train, y_train)
    
    print(f"\nBest Parameters: {grid.best_params_}")
    print(f"Best CV Score: {grid.best_score_:.4f}")
    
    y_pred_grid = grid.predict(X_test)
    acc_grid = accuracy_score(y_test, y_pred_grid)
    print(f"Optimized RBF Accuracy: {acc_grid:.4f}")
    
    # 3. Polynomial Kernel
    poly_model = SVC(kernel='poly', degree=3, random_state=42)
    poly_model.fit(X_train, y_train)
    
    y_pred_poly = poly_model.predict(X_test)
    acc_poly = accuracy_score(y_test, y_pred_poly)
    print(f"Polynomial Kernel Accuracy: {acc_poly:.4f}")
    print(classification_report(y_test, y_pred_poly, target_names=le.classes_))
        
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('plots/confusion_matrix.png')
    
    # 2. Feature Visualization (Diameter vs Weight)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='diameter', y='weight', hue='name', alpha=0.6)
    plt.title('Citrus Diameter vs Weight')
    plt.tight_layout()
    plt.savefig('plots/scatter_diameter_weight.png')

    # 3. Decision Boundary (Simplified 2D projection)
    X_2d = df[['diameter', 'weight']]
    X_2d_scaled = scaler.fit_transform(X_2d)
    X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(X_2d_scaled, y_encoded, test_size=0.2, random_state=42)
    
    svm_2d = SVC(kernel='rbf', random_state=42)
    svm_2d.fit(X_train_2d, y_train_2d)
    
    # Create meshgrid
    h = .1  # step size in the mesh - increased for performance
    x_min, x_max = X_2d_scaled[:, 0].min() - 1, X_2d_scaled[:, 0].max() + 1
    y_min, y_max = X_2d_scaled[:, 1].min() - 1, X_2d_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    bg_color = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    bg_color = bg_color.reshape(xx.shape)
    
    plt.figure(figsize=(10, 6))
    plt.contourf(xx, yy, bg_color, cmap=plt.cm.coolwarm, alpha=0.3)
    
    # Plot also the training points
    scatter = plt.scatter(X_2d_scaled[:, 0], X_2d_scaled[:, 1], c=y_encoded, cmap=plt.cm.coolwarm, edgecolors='k', alpha=0.6)
    plt.xlabel('Diameter (Scaled)')
    plt.ylabel('Weight (Scaled)')
    plt.title('SVM Decision Boundary (Diameter vs Weight)')
    # Add legend manually since we used plt.scatter with c
    handles, _ = scatter.legend_elements()
    plt.legend(handles, le.classes_, title="Classes")
    
    plt.tight_layout()
    plt.savefig('plots/decision_boundary.png')
if __name__ == "__main__":
    main()
