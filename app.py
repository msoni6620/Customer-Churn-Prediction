import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
import pickle

# Page config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .churn-high {
        background-color: #ffcccc;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #ff0000;
    }
    .churn-low {
        background-color: #ccffcc;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #00aa00;
    }
    </style>
""", unsafe_allow_html=True)

#Load the trained model
@st.cache_resource
def load_model_and_encoders():
    model=tf.keras.models.load_model('model.h5') 
    with open('onehot_encoder_geo.pkl','rb') as f:
        onehot_encoder_geo=pickle.load(f)
    with open('label_encoder_gender.pkl','rb') as f:
        label_encoder_gender=pickle.load(f)
    with open('scaler.pkl','rb') as f:  
        scaler=pickle.load(f)
    return model, onehot_encoder_geo, label_encoder_gender, scaler

model, onehot_encoder_geo, label_encoder_gender, scaler = load_model_and_encoders()

#Streamlit app
st.title('🏦 Customer Churn Prediction System')
st.markdown('---')
st.write('🔍 Enter customer details below to predict the likelihood of churn')

# Create two columns for layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader('📋 Personal Information')
    geography=st.selectbox('🌍 Geography',onehot_encoder_geo.categories_[0])
    gender=st.selectbox('👤 Gender',label_encoder_gender.classes_)
    age=st.slider('📅 Age',18,100,30)

with col2:
    st.subheader('💰 Financial Information')
    creditscore=st.number_input('💳 Credit Score',min_value=0,max_value=1000,step=1)
    balance=st.number_input('💵 Balance',min_value=0.0,step=1000.0)
    estimatedsalary=st.number_input('💸 Estimated Salary',min_value=0.0,step=10000.0)

st.markdown('---')
col3, col4 = st.columns([1, 1])

with col3:
    st.subheader('📊 Account Details')
    tenure=st.slider('⏱️ Tenure (Years)',0,10,3)
    numofproducts=st.slider('📦 Number of Products',1,4,1)

with col4:
    st.subheader('✅ Account Status')
    hascrcard=st.selectbox('💳 Has Credit Card', [0,1], format_func=lambda x: 'Yes' if x==1 else 'No')
    isactivemember=st.selectbox('🟢 Is Active Member', [0,1], format_func=lambda x: 'Yes' if x==1 else 'No')

st.markdown('---')

# Predict button
if st.button('🔮 Predict Churn Probability', use_container_width=True):
    with st.spinner('Analyzing customer data...'):
        #prepare input data
        input_data={
            'CreditScore':[creditscore],
            'Gender':[label_encoder_gender.transform([gender])[0]],
            'Age':[age],
            'Tenure':[tenure],  
            'Balance':[balance],
            'NumOfProducts':[numofproducts],
            'HasCrCard':[hascrcard],
            'IsActiveMember':[isactivemember],
            'EstimatedSalary':[estimatedsalary]
        }

        #Convert dictionary to DataFrame
        input_data=pd.DataFrame(input_data)

        #One hot encode 'Geography'
        geo_encoded=onehot_encoder_geo.transform([[geography]]).toarray()
        geo_encoded_df=pd.DataFrame(geo_encoded,columns=onehot_encoder_geo.get_feature_names_out(["Geography"]))

        #combine one hot encoder column with the original data
        input_data=pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

        #scaling the input data
        input_scaled=scaler.transform(input_data)
        prediction=model.predict(input_scaled, verbose=0)
        prediction_prob=prediction[0][0]

    st.markdown('---')
    st.subheader('📊 Prediction Results')
    
    # Display probability as metric
    col_metric1, col_metric2 = st.columns(2)
    with col_metric1:
        st.metric(label="Churn Probability", value=f"{prediction_prob*100:.2f}%")
    
    with col_metric2:
        st.metric(label="Stay Probability", value=f"{(1-prediction_prob)*100:.2f}%")
    
    st.markdown('---')
    
    # Display result with color coding
    if prediction_prob > 0.5:
        st.markdown(f"""
        <div class="churn-high">
            <h2>⚠️ HIGH CHURN RISK</h2>
            <p style="font-size:18px; margin:0;">
            This customer is <b>likely to churn</b> (probability: <b>{prediction_prob*100:.2f}%</b>)
            </p>
            <p style="color:#666; margin:10px 0 0 0;">
            The customer is likely to leave the bank. Consider retention strategies.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="churn-low">
            <h2>✅ LOW CHURN RISK</h2>
            <p style="font-size:18px; margin:0;">
            This customer is <b>unlikely to churn</b> (probability: <b>{prediction_prob*100:.2f}%</b>)
            </p>
            <p style="color:#666; margin:10px 0 0 0;">
            The customer is likely to stay with the bank. Continue good service.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('---')
    
    # Show input summary
    with st.expander('📝 View Input Summary'):
        summary_df = pd.DataFrame({
            'Feature': ['Geography', 'Gender', 'Age', 'Credit Score', 'Balance', 'Estimated Salary', 'Tenure', 'Number of Products', 'Has Credit Card', 'Is Active Member'],
            'Value': [geography, gender, age, creditscore, f"${balance:,.2f}", f"${estimatedsalary:,.2f}", tenure, numofproducts, 'Yes' if hascrcard==1 else 'No', 'Yes' if isactivemember==1 else 'No']
        })
        st.dataframe(summary_df, use_container_width=True)
