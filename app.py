import streamlit as st
import pandas as pd
import pickle

# Page config
st.set_page_config(page_title="Shopper Spectrum", layout="wide")

# Custom font (Josefin Slab)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Josefin+Slab:wght@400;600;700&display=swap');

    * {
        font-family: 'Josefin Slab', serif !important;
        font-size: 18px !important;
    }

    h1 {
        font-size: 42px !important;
    }
    h2 {
        font-size: 32px !important;
    }
    h3 {
        font-size: 26px !important;
    }
    </style>
""", unsafe_allow_html=True)
   
# Load saved models
@st.cache_resource
def load_models():
    with open('kmeans_model.pkl', 'rb') as f:
        kmeans_model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('cluster_labels.pkl', 'rb') as f:
        cluster_labels = pickle.load(f)
    with open('product_similarity.pkl', 'rb') as f:
        product_similarity = pickle.load(f)
    return kmeans_model, scaler, cluster_labels, product_similarity

kmeans_model, scaler, cluster_labels, product_similarity = load_models()

# Recommendation function
def recommend_products(product_name, similarity_df, top_n=5):
    if product_name not in similarity_df.columns:
        return None
    similar_scores = similarity_df[product_name].sort_values(ascending=False)
    similar_scores = similar_scores.drop(product_name)
    return similar_scores.head(top_n).index.tolist()

# Sidebar navigation
st.sidebar.title("Shopper Spectrum")
page = st.sidebar.radio("Navigate", ["Home", "Clustering", "Recommendation"])

# ---------------- HOME PAGE ----------------
if page == "Home":
    st.title("Shopper Spectrum")
    st.markdown("""
    ### Customer Segmentation and Product Recommendations in E-Commerce
    
    Use the sidebar to:
    - **Clustering** — predict a customer's segment based on Recency, Frequency, and Monetary value
    - **Recommendation** — get 5 similar products based on collaborative filtering
    """)

# ---------------- CLUSTERING PAGE ----------------
elif page == "Clustering":
    st.title("Customer Segmentation")

    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0, value=5, step=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=1.0)

    if st.button("Predict Segment"):
        input_df = pd.DataFrame({
            'Recency': [recency],
            'Frequency': [frequency],
            'Monetary': [monetary]
        })
        input_scaled = scaler.transform(input_df)
        cluster = kmeans_model.predict(input_scaled)[0]
        segment = cluster_labels[cluster]

        st.success(f"This customer belongs to: **{segment}**")

# ---------------- RECOMMENDATION PAGE ----------------
elif page == "Recommendation":
    st.title("Product Recommender")

    product_name = st.text_input("Enter Product Name").upper().strip()

    if st.button("Recommend"):
        if product_name == "":
            st.warning("Please enter a product name.")
        else:
            recommendations = recommend_products(product_name, product_similarity, top_n=5)
            if recommendations is None:
                st.error(f"Product '{product_name}' not found. Please check spelling and try an exact match.")
            else:
                st.markdown("**Recommended Products:**")
                for prod in recommendations:
                    st.write(f"- {prod}")