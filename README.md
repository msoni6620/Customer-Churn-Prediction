# 🏦 Customer Churn Prediction System

A machine learning application that predicts customer churn using an Artificial Neural Network (ANN). Built with TensorFlow, Keras, and Streamlit.

## 📊 Features

- **ANN Model** - 3-layer neural network with 64 and 32 hidden units
- **Data Preprocessing** - Handles categorical encoding and feature scaling
- **Interactive UI** - User-friendly Streamlit dashboard
- **Real-time Predictions** - Instant churn probability predictions
- **Risk Assessment** - Color-coded results (High Risk/Low Risk)

## 🛠️ Technologies Used

- **TensorFlow/Keras** - Deep Learning
- **Scikit-learn** - Data preprocessing
- **Streamlit** - Web UI
- **Pandas & NumPy** - Data manipulation
- **Python 3.x**

## 📋 Prerequisites

- Python 3.8+
- Virtual environment (recommended)

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/msoni6620/Customer-Churn-Prediction.git
cd customer-churn-prediction
```

2. Create & activate virtual environment:
```bash
# Windows
python -m venv tf_env
tf_env\Scripts\Activate.ps1

# Mac/Linux
python -m venv tf_env
source tf_env/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📦 Required Files

Make sure you have these files in the project directory:
- `model.h5` - Trained ANN model
- `scaler.pkl` - Feature scaler
- `label_encoder_gender.pkl` - Gender encoder
- `onehot_encoder_geo.pkl` - Geography encoder
- `Churn_Modelling.csv` - Dataset (optional, for training)

## ▶️ Running the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📈 Model Performance

- **Architecture**: Dense(64) → Dense(32) → Dense(1)
- **Activation**: ReLU (hidden), Sigmoid (output)
- **Optimizer**: Adam (lr=0.01)
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy

## 🔄 Training the Model

To retrain the model:
```bash
jupyter notebook experiments.ipynb
```

## 🌐 Deploy to Cloud

### Option 1: Streamlit Cloud (Easiest)
1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect GitHub account
4. Select this repo → Deploy!

### Option 2: Heroku
```bash
# Create Procfile
echo "web: streamlit run app.py" > Procfile

# Create runtime.txt
echo "python-3.11.0" > runtime.txt

# Deploy
heroku create your-app-name
git push heroku main
```

### Option 3: AWS/GCP/Azure
Deploy using Docker container or cloud platforms.

## 📝 Input Features

- **Geography**: France, Germany, Spain
- **Gender**: Male, Female
- **Age**: 18-100 years
- **Credit Score**: 0-1000
- **Balance**: Account balance ($)
- **Estimated Salary**: Annual salary ($)
- **Tenure**: Years with bank (0-10)
- **Number of Products**: 1-4 products
- **Has Credit Card**: Yes/No
- **Is Active Member**: Yes/No

## 📊 Prediction Output

- **Churn Probability**: 0-100%
- **Risk Level**: 
  - High Risk (>50%)
  - Low Risk (≤50%)

## 👨‍💻 Author

Created with ❤️ by Mayank Soni

**Inspiration & References**: This project is built with reference to [Krish Naik's](https://www.youtube.com/@krishnaik06) machine learning tutorials and concepts. Special thanks for the guidance and learning resources.

## 📄 License

MIT License - Feel free to use this project!

## 🤝 Contributing

Contributions welcome! Fork and submit pull requests.

## 📞 Support

For issues or questions, create a GitHub issue.
