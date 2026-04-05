# pip install streamlit torch pytorch-tabnet scikit-learn
import streamlit as st
import torch
import torch.nn as nn
import pickle
import os
import numpy as np

st.set_page_config(page_title="E-Commerce Return Risk Predictor", layout="centered")

# --- MODEL DEFINITION ---
class FusionDNN(nn.Module):
    def __init__(self, num_categories, embed_dim, tabular_dim):
        super().__init__()
        self.embed = nn.Embedding(num_categories, embed_dim)
        combined = embed_dim + tabular_dim
        self.net = nn.Sequential(
            nn.Linear(combined, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x_tab, x_cat):
        emb = self.embed(x_cat)
        return self.net(torch.cat([x_tab, emb], dim=1)).squeeze(-1)

@st.cache_resource
def load_assets():
    if not os.path.exists('fusion_model.pth') or not os.path.exists('scaler.pkl') or not os.path.exists('label_encoder.pkl'):
        return None, None, None
    with open('label_encoder.pkl', 'rb') as f:
        le_cat = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    NUM_CATEGORIES = len(le_cat.classes_)
    EMBED_DIM = 16
    TABULAR_DIM = 5
    model = FusionDNN(NUM_CATEGORIES, EMBED_DIM, TABULAR_DIM)
    model.load_state_dict(torch.load('fusion_model.pth', map_location='cpu'))
    model.eval()
    return model, scaler, le_cat

# --- SIDEBAR GUIDE ---
with st.sidebar:
    st.header("📖 How to Use")
    st.caption("Fill in the 4 order details on the right and click **Predict Return Risk**.")
    st.divider()

    st.markdown("**🏷️ Product Category**")
    st.caption("Select from 73 real Olist product categories. Fashion and electronics historically have higher return rates.")
    st.divider()

    st.markdown("**💰 Price (R\$)**")
    st.caption("The product price in Brazilian Reais. Range: R\$10 – R\$2000.")
    st.divider()

    st.markdown("**🚚 Freight Value (R\$)**")
    st.caption("Shipping charge for the order.")
    st.warning("Freight > R\$40 is a strong return signal — high freight on cheap products drives complaints.")
    st.divider()

    st.markdown("**📅 Delivery Days**")
    st.caption("Days between order placement and delivery.")
    st.warning("> 25 days significantly increases dissatisfaction risk.")
    st.divider()
    st.info("🧠 **Model:** Text Fusion DNN  \n**AUC:** 0.6998  \n**Trained on:** 108,479 real orders")

# --- MAIN APP ---
st.title("🛒 E-Commerce Return Risk Predictor")
st.markdown("**Powered by Text Fusion DNN trained on 108,479 Olist orders**")
st.markdown("Fill in the order details below and click **Predict Return Risk** to get an instant prediction.")
st.markdown("---")

model, scaler, le_cat = load_assets()

if model is None:
    st.error("⚠️ Model files not found. Please run the notebook first to generate `fusion_model.pth`, `scaler.pkl`, and `label_encoder.pkl`.")
    st.stop()

# --- INPUTS ON MAIN PAGE ---
st.subheader("📦 Order Details")

col1, col2 = st.columns(2)

with col1:
    category = st.selectbox("🏷️ Product Category", options=le_cat.classes_)
    price = st.slider("💰 Price (R$)", min_value=10.0, max_value=2000.0, value=150.0, step=10.0)

with col2:
    freight_value = st.slider("🚚 Freight Value (R$)", min_value=5.0, max_value=200.0, value=30.0, step=5.0)
    delivery_days = st.slider("📅 Delivery Days", min_value=1, max_value=60, value=15, step=1)

st.markdown("")
predict_btn = st.button("🔍 Predict Return Risk", type="primary", use_container_width=True)

# --- PREDICTION LOGIC ---
if predict_btn:
    cat_encoded = le_cat.transform([category])[0]
    payment_value = price + freight_value

    # Feature order: 'price', 'freight_value', 'category_encoded', 'delivery_days', 'payment_value'
    features = np.array([[price, freight_value, cat_encoded, delivery_days, payment_value]])
    features_scaled = scaler.transform(features)

    x_tab = torch.tensor(features_scaled, dtype=torch.float32)
    x_cat = torch.tensor([cat_encoded], dtype=torch.int64)

    with torch.no_grad():
        logits = model(x_tab, x_cat)
        prob = torch.sigmoid(logits).item()

    risk_percentage = prob * 100

    st.markdown("---")
    st.subheader("📊 Prediction Result")
    st.markdown(f"## Return Risk: **{risk_percentage:.1f}%**")

    if risk_percentage > 50:
        st.error("⚠️ High Risk Order — Intervention Recommended")
    else:
        st.success("✅ Low Risk Order — No Action Needed")

    st.subheader("💡 Business Recommendation")
    if freight_value > 40:
        st.warning("🚚 Freight cost is high relative to order — consider subsidizing shipping for this category.")
    elif delivery_days > 25:
        st.warning("📅 Long delivery window detected — send proactive tracking updates to reduce complaints.")
    elif risk_percentage > 50:
        st.warning("🏷️ Product category shows elevated return rates — add detailed size guide or product photos.")
    else:
        st.success("✅ Order profile looks healthy. No intervention needed.")
