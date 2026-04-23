import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# --- STEP 1: SAMPLE DATASET ---
products_data = {
    'product_name': [
        "Wireless Bluetooth Headphones", "Gaming Mouse", "Mechanical Keyboard",
        "Leather Laptop Bag", "Smartphone Tripod", "USB-C Hub Adapter",
        "Yoga Mat", "Noise Cancelling Earbuds", "Portable Power Bank", "Smart Watch"
    ],
    'category': [
        "Electronics", "Electronics", "Electronics", "Fashion", 
        "Accessories", "Electronics", "Fitness", "Electronics", 
        "Electronics", "Electronics"
    ],
    'description': [
        "High-quality wireless headphones with deep bass and long battery life.",
        "Ergonomic gaming mouse with customizable RGB lighting and high DPI.",
        "Tactile mechanical keyboard with blue switches and backlit keys.",
        "Premium genuine leather bag for 15-inch laptops with multiple pockets.",
        "Extendable smartphone tripod with bluetooth remote for stable photos.",
        "Multiport USB-C hub with HDMI, USB 3.0, and SD card reader.",
        "Non-slip eco-friendly yoga mat with extra cushioning for comfort.",
        "True wireless earbuds with active noise cancellation and waterproof design.",
        "Compact 10000mAh power bank for fast charging on the go.",
        "Waterproof smart watch with heart rate monitor and sleep tracking."
    ],
    'image_url': [
        "headphones_image_1776947609945.png", "mouse_image_1776947629115.png",
        "keyboard_image_1776947650288.png", "bag_image_1776947670100.png",
        "tripod_image_1776947688444.png", "hub_image_1776947710976.png",
        "yoga_mat_image_1776947735249.png", "earbuds_image_1776947752199.png",
        "power_bank_image_1776947803520.png", "watch_image_1776947821555.png"
    ]
}

df = pd.DataFrame(products_data)
IMAGE_DIR = os.path.dirname(os.path.abspath(__file__))
df['image_path'] = df['image_url'].apply(lambda x: os.path.join(IMAGE_DIR, x))

# --- STEP 2: RECOMMENDATION LOGIC ---
# Combine features for TF-IDF
df['combined_features'] = df['category'] + " " + df['description']

# TF-IDF Vectorization
# (Explanation: Converts text to numerical importance vectors)
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

# Cosine Similarity
# (Explanation: Calculates similarity between vectors based on angle)
similarity_matrix = cosine_similarity(tfidf_matrix)

def recommend(product_name):
    """
    Returns a list of top 3 recommended products with their similarity scores.
    """
    try:
        idx = df[df['product_name'] == product_name].index[0]
        # Get scores for all products relative to the selected one
        scores = list(enumerate(similarity_matrix[idx]))
        # Sort by score descending, skip the first one (itself)
        sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:4]
        
        recommendations = []
        for i, score in sorted_scores:
            item = df.iloc[i].to_dict()
            item['score'] = round(score, 2)
            recommendations.append(item)
        return recommendations
    except Exception:
        return []

# --- STEP 3: STREAMLIT UI ---
def main():
    st.set_page_config(page_title="ShopSmart", page_icon="🛍️", layout="wide")

    # Custom CSS for a clean, professional look
    st.markdown("""
        <style>
        .main { background-color: #F9FAFB; }
        .stButton>button { 
            background-color: #4F46E5; color: white; border-radius: 8px; 
            padding: 10px 24px; font-weight: 600; border: none;
        }
        .stButton>button:hover { background-color: #4338CA; color: white; }
        .product-card {
            background: white; padding: 20px; border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
            border: 1px solid #E5E7EB; text-align: center;
        }
        .score-tag {
            background-color: #EEF2FF; color: #4338CA;
            padding: 2px 8px; border-radius: 9999px; font-size: 0.8rem; font-weight: 600;
        }
        </style>
    """, unsafe_allow_html=True)

    # Header Section
    st.markdown("<h1 style='text-align: center; color: #111827;'>ShopSmart Recommendation System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6B7280; font-size: 1.1rem;'>Find similar products based on your interest</p>", unsafe_allow_html=True)
    st.write("---")

    # Selection Section
    left_spacer, center_content, right_spacer = st.columns([1, 2, 1])
    with center_content:
        selected_product = st.selectbox(
            "Select a product you like:",
            df['product_name'].values,
            index=0
        )
        st.write(" ") # Spacing
        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
        with btn_col2:
            get_rec = st.button("Get Recommendations ✨", use_container_width=True)

    # Results Section
    if get_rec:
        recommendations = recommend(selected_product)
        
        if recommendations:
            st.write(" ")
            st.markdown("<h3 style='text-align: center; color: #374151;'>Recommended Products</h3>", unsafe_allow_html=True)
            st.write(" ")
            
            # Displaying in columns
            cols = st.columns(len(recommendations))
            
            for i, item in enumerate(recommendations):
                with cols[i]:
                    with st.container():
                        # Displaying image if it exists
                        if os.path.exists(item['image_path']):
                            st.image(item['image_path'], use_container_width=True)
                        
                        # Product Info
                        st.markdown(f"""
                            <div class="product-card">
                                <span class="score-tag">Similarity: {item['score']}</span>
                                <h4 style='margin: 10px 0 5px 0; color: #111827;'>{item['product_name']}</h4>
                                <p style='color: #6B7280; font-size: 0.9rem; margin-bottom: 10px;'>{item['category']}</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        # Optional description in a clean way
                        with st.expander("View Details"):
                            st.write(item['description'])
            
            st.success(f"Successfully generated {len(recommendations)} recommendations for you!")
        else:
            st.info("Please select a product and click the button to see recommendations.")

if __name__ == "__main__":
    main()
