import streamlit as st
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
# Configure page
st.set_page_config(
    page_title="Invoice Analytics System",
    page_icon="📊",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    try:
        model_flag = joblib.load("models/predict_flag_invoice.pkl")
        model_freight = joblib.load("models/predict_freight_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        return model_flag, model_freight, scaler
    except FileNotFoundError:
        st.error("❌ Model files not found! Please ensure all model files are in the 'models' directory.")
        return None, None, None

model_flag, model_freight, scaler = load_models()

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        margin: 0;
    }
    .main-header p {
        color: #e0e0e0;
        margin: 0;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        font-weight: bold;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        transition: all 0.3s ease;
    }
    .risk-high {
        background-color: #ff6b6b;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .risk-safe {
        background-color: #51cf66;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
    <div class="main-header">
        <h1>📊 Invoice Analytics System</h1>
        <p>Advanced Invoice Risk Assessment & Freight Prediction</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar for navigation
with st.sidebar:
    img_path = Path(__file__).parent / "profile.jpg"
    st.image(str(img_path), width=80)
    st.title("Navigation")
    
    prediction_type = st.radio(
        "Select Prediction Type",
        ["🚩 Invoice Flag Prediction", "💰 Freight Cost Prediction"],
        help="Choose which prediction you want to perform"
    )
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info("""
    **Invoice Flag Prediction**: Determines if an invoice is high risk or safe based on various parameters.
    
    **Freight Cost Prediction**: Estimates the freight cost based on invoice dollars.
    """)
    
    st.markdown("---")
    st.markdown("### 📞 Support")
    st.caption("For any issues, please contact support: 8369193176 | ritikmodanwal101@gmail.com")

# Main content area
if model_flag is not None and model_freight is not None:
    
    if prediction_type == "🚩 Invoice Flag Prediction":
        st.subheader("🎯 Invoice Risk Assessment")
        st.markdown("Enter the invoice details below to check if it's high risk or safe:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            invoice_quantity = st.number_input(
                "📦 Invoice Quantity", 
                value=0, 
                min_value=0,
                help="Total quantity of items in the invoice"
            )
            invoice_dollars = st.number_input(
                "💰 Invoice Dollars", 
                value=0, 
                min_value=0,
                help="Total dollar amount of the invoice"
            )
            Freight = st.number_input(
                "🚚 Freight", 
                value=0, 
                min_value=0,
                help="Freight cost for the invoice"
            )
        
        with col2:
            total_item_quantity = st.number_input(
                "📊 Total Item Quantity", 
                value=0, 
                min_value=0,
                help="Total quantity across all items"
            )
            total_item_dollars = st.number_input(
                "💵 Total Item Dollars", 
                value=0, 
                min_value=0,
                help="Total dollar amount across all items"
            )
            avg_receiving_delay = st.number_input(
                "⏱️ Avg Receiving Delay (days)", 
                value=0, 
                min_value=0,
                help="Average delay in receiving days"
            )
        
        # Predict button for flag
        if st.button("🔍 Predict Invoice Risk", use_container_width=True):
            input_data = pd.DataFrame([{
                "invoice_quantity": invoice_quantity,
                "invoice_dollars": invoice_dollars,
                "Freight": Freight,
                "total_item_quantity": total_item_quantity,
                "total_item_dollars": total_item_dollars,
                "avg_receiving_delay": avg_receiving_delay
            }])
            
            # Scale the input
            input_scaled = scaler.transform(input_data)
            
            # Make prediction
            flag = model_flag.predict(input_scaled)[0]
            
            # Display results with animation
            st.markdown("---")
            st.subheader("📋 Prediction Results")
            
            col_result1, col_result2 = st.columns([2, 1])
            
            with col_result1:
                if flag == 1:
                    st.markdown("""
                        <div class="risk-high">
                            <h2 style="color: white;">🚩 HIGH RISK INVOICE</h2>
                            <p style="color: white;">This invoice has been flagged as high risk. Please review carefully.</p>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                        <div class="risk-safe">
                            <h2 style="color: white;">✅ SAFE INVOICE</h2>
                            <p style="color: white;">This invoice appears to be safe with no risk indicators.</p>
                        </div>
                    """, unsafe_allow_html=True)
            
            with col_result2:
                # Show input summary
                st.metric("Invoice Amount", f"${invoice_dollars:,.2f}")
                st.metric("Total Items", total_item_quantity)
    
    else:  # Freight Cost Prediction
        st.subheader("💰 Freight Cost Estimator")
        st.markdown("Estimate the freight cost based on invoice dollars:")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            # Large input for invoice dollars
            freight_invoice_dollars = st.number_input(
                "💵 Invoice Dollars", 
                value=0, 
                min_value=0,
                step=100,
                help="Enter the invoice dollar amount to estimate freight cost",
                key="freight_input"
            )
            
            # Display a sample range
            st.caption("💡 Tip: Higher invoice amounts typically result in higher freight costs")
            
            # Predict button for freight
            if st.button("💰 Estimate Freight Cost", use_container_width=True):
                freight_input = pd.DataFrame([freight_invoice_dollars], columns=["Dollars"])
                
                # Make prediction
                freight_pred = model_freight.predict(freight_input)[0]
                
                # Display result with animation
                st.markdown("---")
                st.subheader("📊 Freight Cost Estimate")
                
                col_result1, col_result2, col_result3 = st.columns([1, 2, 1])
                
                with col_result2:
                    # Create a gauge-like display
                    st.markdown(f"""
                        <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 20px; width: 100%; min-width: 300px; margin: 0 auto;">
                            <h3 style="color: white; margin-bottom: 1rem;">Estimated Freight Cost</h3>
                            <h1 style="color: white; font-size: 3.5rem; margin: 1rem 0;">₹{freight_pred:,.2f}</h1>
                            <p style="color: #e0e0e0; font-size: 1.1rem;">Based on Invoice Amount: ${freight_invoice_dollars:,.2f}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Additional info
                    if freight_invoice_dollars > 0:
                        ratio = freight_pred / freight_invoice_dollars
                        st.info(f"📈 Freight to Invoice Ratio: {ratio:.2%}")
                    
                    if freight_pred > 1000:
                        st.warning("⚠️ High freight cost detected. Consider optimizing shipping methods.")
                    elif freight_pred == 0:
                        st.info("ℹ️ Freight cost is zero. This might be a special case or error.")
                    else:
                        st.success("✅ Freight cost estimate is within normal range.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 1rem;">
            <p>Created by Hritik Modanwal</p>
            <p>Invoice Analytics System v2.0 | Powered by Machine Learning</p>
        </div>
    """, unsafe_allow_html=True)

else:
    st.error("⚠️ Unable to load models. Please check the model files in the 'models' directory.")
    st.info("Required files: \n- predict_flag_invoice.pkl\n- predict_freight_model.pkl\n- scaler.pkl")