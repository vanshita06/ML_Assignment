import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import os

st.title('ML Assignment 2: Model Comparison Dashboard')
st.markdown('''
**Instructions:**
- Upload your test CSV file (as Streamlit free tier has limited capacity, upload only test data).
- Select the target column.
- Click 'Run All Models' to train and evaluate all required models.
- View the comparison table, confusion matrix, and classification report.
''')

# Upload dataset
df = None
uploaded_file = st.file_uploader('Upload your test CSV file', type=['csv'])
if uploaded_file:
	df = pd.read_csv(uploaded_file)
	st.write('Dataset Preview:', df.head())
else:
	st.info('Please upload a CSV file to proceed.')

if df is not None:
	target_col = st.selectbox('Select target column', df.columns)
	feature_cols = [col for col in df.columns if col != target_col]
	# Always use only the first 10 features for training to avoid memory errors
	selected_features = feature_cols[:10]
	st.info(f'Using only the first 10 features for training: {selected_features}')
	X = df[selected_features]
	y = df[target_col]
	for col in X.select_dtypes(include=['object']).columns:
		X[col] = LabelEncoder().fit_transform(X[col].astype(str))
	if y.dtype == 'object':
		y = LabelEncoder().fit_transform(y)
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
	scaler = StandardScaler()
	X_train = scaler.fit_transform(X_train)
	X_test = scaler.transform(X_test)
	model_dict = {
		'Logistic Regression': LogisticRegression(max_iter=1000),
		'Decision Tree': DecisionTreeClassifier(),
		'kNN': KNeighborsClassifier(),
		'Naive Bayes': GaussianNB(),
		'Random Forest': RandomForestClassifier(),
		'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
	}
	metrics_table = []
	confusion_matrices = {}
	classification_reports = {}
	if st.button('Run All Models'):
		import joblib
		model_dir = 'model'
		os.makedirs(model_dir, exist_ok=True)
		for name, model in model_dict.items():
			try:
				model.fit(X_train, y_train)
				y_pred = model.predict(X_test)
				y_prob = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else None
				acc = accuracy_score(y_test, y_pred)
				auc = roc_auc_score(y_test, y_prob) if y_prob is not None and len(np.unique(y)) == 2 else 'N/A'
				prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
				rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
				f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
				mcc = matthews_corrcoef(y_test, y_pred)
				metrics_table.append({
					'ML Model Name': name,
					'Accuracy': f'{acc:.4f}',
					'AUC': f'{auc:.4f}' if auc != 'N/A' else 'N/A',
					'Precision': f'{prec:.4f}',
					'Recall': f'{rec:.4f}',
					'F1': f'{f1:.4f}',
					'MCC': f'{mcc:.4f}'
				})
				confusion_matrices[name] = confusion_matrix(y_test, y_pred)
				classification_reports[name] = classification_report(y_test, y_pred)
				joblib.dump(model, os.path.join(model_dir, f'{name.replace(" ", "_").lower()}.pkl'))
			except Exception as e:
				metrics_table.append({
					'ML Model Name': name,
					'Accuracy': 'ERROR',
					'AUC': 'ERROR',
					'Precision': 'ERROR',
					'Recall': 'ERROR',
					'F1': 'ERROR',
					'MCC': 'ERROR'
				})
				st.warning(f"{name} failed: {e}")
		st.subheader('Model Comparison Table')
		metrics_df = pd.DataFrame(metrics_table)
		st.dataframe(metrics_df)
		# Save CSV in model folder
		csv_path = os.path.join(model_dir, 'model_metrics.csv')
		metrics_df.to_csv(csv_path, index=False)
		csv = metrics_df.to_csv(index=False).encode('utf-8')
		st.success(f'Comparison table saved as {csv_path}')
		selected_model = st.selectbox('Select model for details', list(model_dict.keys()))
		st.write(f'**Confusion Matrix for {selected_model}:**')
		fig, ax = plt.subplots()
		sns.heatmap(confusion_matrices[selected_model], annot=True, fmt='d', cmap='Blues', ax=ax)
		st.pyplot(fig)
		st.write(f'**Classification Report for {selected_model}:**')
		st.text(classification_reports[selected_model])
		st.subheader('Your Observations')
		st.text_area('Write your observations about model performance here (copy to README):', height=150)
