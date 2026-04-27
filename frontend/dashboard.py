"""
Streamlit Dashboard for Traffic Accident Prediction
Run: streamlit run frontend/dashboard.py
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import joblib
from utils.config import config

# Page config
st.set_page_config(
    page_title="Traffic Accident Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {background-color: #ff4444; color: white; padding: 1rem; border-radius: 10px;}
    .risk-medium {background-color: #ffaa00; color: white; padding: 1rem; border-radius: 10px;}
    .risk-low {background-color: #44ff44; color: black; padding: 1rem; border-radius: 10px;}
    .metric-card {padding: 1rem; border-radius: 10px; margin: 1rem 0;}
</style>
""", unsafe_allow_html=True)

# API Configuration
API_URL = f"http://localhost:{config.get().api.port}/predict"

# Sidebar
st.sidebar.header("🚦 Input Parameters")
with st.sidebar:
    location = st.selectbox("Location", 
                          ['Urban', 'Suburban', 'Highway', 'Rural'],
                          index=0)
    
    hour = st.slider("Hour of Day", 0, 23, 18)
    
    day = st.selectbox("Day of Week",
                      ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                       'Friday', 'Saturday', 'Sunday'],
                      index=4)
    
    weather = st.selectbox("Weather",
                         ['Sunny', 'Cloudy', 'Rainy', 'Snowy', 'Foggy'],
                         index=0)
    
    traffic_density = st.selectbox("Traffic Density",
                                 ['Low', 'Medium', 'High'],
                                 index=1)
    
    predict_btn = st.button("🔮 Predict Risk", type="primary")

# Main content
st.markdown('<h1 class="main-header">🚗 Traffic Accident Predictor</h1>', unsafe_allow_html=True)
st.markdown("### Powered by LSTM Deep Learning Model")

col1, col2 = st.columns([1, 1])

if predict_btn and col1:
    with col1:
        st.markdown("### 📋 Current Conditions")
        st.metric("Location", location)
        st.metric("Time", f"{hour}:00")
        st.metric("Day", day)
        st.metric("Weather", weather)
        st.metric("Traffic", traffic_density)

    with col2:
        # Make prediction
        try:
            response = requests.post(API_URL, json={
                "location": location,
                "hour": hour,
                "day": day,
                "weather": weather,
                "traffic_density": traffic_density
            })
            
            if response.status_code == 200:
                result = response.json()
                prob = result['probability']
                risk = result['risk_level']
                message = result['message']
                
                # Dynamic risk display
                risk_class = f"risk-{risk.lower()}"
                st.markdown(f'<div class="{risk_class}">Risk Level: **{risk}**<br>Probability: **{prob:.1%}**</div>', 
                           unsafe_allow_html=True)
                st.info(message)
                
                # Risk gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Accident Probability"},
                    delta={'reference': 0.5},
                    gauge={
                        'axis': {'range': [None, 1]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 0.3], 'color': "lightgreen"},
                            {'range': [0.3, 0.7], 'color': "yellow"},
                            {'range': [0.7, 1], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': prob
                        }
                    }
                ))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            else:
                st.error(f"API Error: {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            st.error("❌ API server not running. Start with: `uvicorn api.main:app --reload`")
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

# Visualization section
if st.expander("📈 Risk Analysis Dashboard").button("Load Analytics"):
    try:
        # Load data for visualizations
        from utils.data import load_data
        df = load_data()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig1 = px.histogram(df, x='hour', color='accident', 
                              title="Accidents by Hour",
                              nbins=24)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = px.bar(df.groupby('location')['accident'].mean().reset_index(),
                         x='location', y='accident',
                         title="Risk by Location")
            st.plotly_chart(fig2, use_container_width=True)
        
        with col3:
            fig3 = px.bar(df.groupby('weather')['accident'].mean().reset_index(),
                         x='weather', y='accident',
                         title="Risk by Weather")
            st.plotly_chart(fig3, use_container_width=True)
            
        # Heatmap
        pivot = df.pivot_table(values='accident', index='hour', columns='location', aggfunc='mean')
        fig4 = px.imshow(pivot, title="Risk Heatmap (Hour vs Location)", 
                        color_continuous_scale='RdYlGn_r')
        st.plotly_chart(fig4, use_container_width=True)
        
    except Exception as e:
        st.error(f"Could not load analytics: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    Built with ❤️ using LSTM Deep Learning | 
    <a href='http://localhost:8000/docs'>API Docs</a> | 
    <a href='https://github.com'>Source Code</a>
</div>
""", unsafe_allow_html=True)
