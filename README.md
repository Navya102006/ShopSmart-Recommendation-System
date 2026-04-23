# 🛍️ ShopSmart Recommendation System

A clean and professional E-commerce Recommendation System built using Python and Streamlit. This project uses Content-Based Filtering with **TF-IDF Vectorization** and **Cosine Similarity** to suggest similar products based on user interest.

## ✨ Features
- **Smart Recommendations**: Suggests 3-5 similar products based on category and description.
- **Visual Interface**: Premium UI with high-quality product images and similarity scores.
- **Interactive Cards**: Clean, modern card-based layout with details expanders.
- **Real-time Logic**: Dynamically updates recommendations using the Scikit-learn backend.

## 🛠️ Technology Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Data Handling**: [Pandas](https://pandas.pydata.org/)
- **Machine Learning**: [Scikit-learn](https://scikit-learn.org/) (TF-IDF, Cosine Similarity)
- **Styling**: Custom CSS for a premium aesthetic

## 🚀 How It Works
1. **TF-IDF Vectorization**: Converts product descriptions into numerical vectors by weighing the importance of keywords.
2. **Cosine Similarity**: Measures the cosine of the angle between these vectors to find products with similar content.
3. **Filtering**: The system identifies the top-scoring matches and displays them in a professional grid.

## 📦 Installation & Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/Navya102006/ShopSmart-Recommendation-System.git
   cd ShopSmart-Recommendation-System
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## 📸 Screenshots
The app features a sleek dark-themed header, intuitive dropdown selection, and interactive product cards with similarity scoring.

---
Developed by [Navya](https://github.com/Navya102006)
