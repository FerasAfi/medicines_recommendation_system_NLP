import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="DrugReview Analyzer",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)



st.markdown("""
<style>
    /* Import font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        background-attachment: fixed;
    }
    
    /* Hide default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background: rgba(0,0,0,0.3); backdrop-filter: blur(10px);}
    
    /* Glass morphism cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.07);
        backdrop-filter: blur(10px);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 24px 20px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.2);
    }
    
    .glass-card:hover {
        transform: translateY(-4px);
        background: rgba(255, 255, 255, 0.12);
        border-color: rgba(0, 255, 255, 0.3);
        box-shadow: 0 12px 48px 0 rgba(0, 255, 255, 0.15);
    }
    
    /* Stat card styling */
    .stat-value {
        font-size: 42px;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.2;
    }
    
    .stat-label {
        font-size: 14px;
        font-weight: 500;
        color: rgba(255, 255, 255, 0.7);
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    
    .stat-delta {
        font-size: 12px;
        color: rgba(255, 255, 255, 0.5);
        margin-top: 6px;
    }
    
    /* Review card */
    .review-card {
        background: rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(8px);
        border-radius: 20px;
        padding: 20px;
        margin-bottom: 16px;
        border: 1px solid rgba(0, 255, 255, 0.15);
        transition: all 0.3s ease;
    }
    
    .review-card:hover {
        border-color: rgba(0, 255, 255, 0.5);
        box-shadow: 0 0 20px rgba(0, 255, 255, 0.1);
        transform: translateX(4px);
    }
    
    .review-rating {
        font-size: 18px;
        letter-spacing: 2px;
    }
    
    .review-sentiment {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .sentiment-positive {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .sentiment-neutral {
        background: rgba(245, 158, 11, 0.2);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    
    .sentiment-negative {
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    .review-helpful {
        font-size: 12px;
        color: rgba(255, 255, 255, 0.5);
    }
    
    .review-text {
        color: rgba(255, 255, 255, 0.85);
        line-height: 1.6;
        font-size: 14px;
        margin-top: 12px;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background: rgba(0, 0, 0, 0.3);
        padding: 8px 16px;
        border-radius: 16px;
        backdrop-filter: blur(10px);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        padding: 0 28px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 14px;
        color: rgba(255, 255, 255, 0.7);
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(0, 255, 255, 0.1);
        color: #00ffff;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        color: white;
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.3);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: rgba(10, 10, 20, 0.8);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(0, 255, 255, 0.2);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
        font-size: 22px;
        font-weight: 700;
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Selectbox styling */
    [data-baseweb="select"] {
        border-radius: 12px;
        background: rgba(0, 0, 0, 0.3);
    }
    
    [data-baseweb="select"] > div {
        background: rgba(0, 0, 0, 0.5);
        border-color: rgba(0, 255, 255, 0.3);
        color: white;
    }
    
    /* Text area styling */
    [data-baseweb="textarea"] textarea {
        background: rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(0, 255, 255, 0.3);
        border-radius: 16px;
        color: white;
        font-size: 14px;
    }
    
    [data-baseweb="textarea"] textarea:focus {
        border-color: #00ffff;
        box-shadow: 0 0 0 2px rgba(0, 255, 255, 0.1);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        border: none;
        border-radius: 14px;
        padding: 10px 24px;
        font-weight: 600;
        font-size: 14px;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 8px 25px rgba(0, 210, 255, 0.4);
    }
    
    /* Headers */
    h1 {
        font-size: 48px;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    h2, h3, .subheader {
        color: rgba(255, 255, 255, 0.9);
        font-weight: 600;
        letter-spacing: -0.3px;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 255, 0.3), transparent);
        margin: 24px 0;
    }
    
    /* Metric container */
    [data-testid="stMetric"] {
        background: rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 16px;
        border: 1px solid rgba(0, 255, 255, 0.2);
    }
    
    [data-testid="stMetricValue"] {
        color: #00ffff;
        font-size: 32px;
        font-weight: 700;
    }
    
    /* Plotly charts */
    .js-plotly-plot .main-svg {
        background: rgba(0, 0, 0, 0.3) !important;
        border-radius: 16px;
    }
    
    /* Info box */
    .info-box {
        background: rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 20px;
        border: 1px solid rgba(0, 255, 255, 0.2);
        color: rgba(255, 255, 255, 0.8);
        font-size: 13px;
        line-height: 1.6;
    }
    
    /* Neon glow effect */
    .neon-text {
        text-shadow: 0 0 10px rgba(0, 210, 255, 0.5), 0 0 20px rgba(0, 210, 255, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# ======================
# LOAD DATA + MODELS
# ======================
@st.cache_data
def load_data():
    df = pd.read_csv("merged.csv")
    return df

@st.cache_resource
def load_models():
    rf_model = joblib.load("rf_model.pkl")
    from gensim.models import Word2Vec
    vectorizer = Word2Vec.load("w2v.model")
    return rf_model, vectorizer

df = load_data()
rf_model, vectorizer = load_models()

# ======================
# HELPER FUNCTIONS
# ======================
def get_sentiment_label(prediction):
    if prediction == 1:
        return "Positive", "positive"
    elif prediction == 2:
        return "Negative", "negative"
    elif prediction == 3:
        return "Neutral", "neutral"
    else:
        return "Unknown", "unknown"

def get_sentiment_class(rating):
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"

def generate_wordcloud(texts, title):
    text = " ".join(texts.astype(str))
    wordcloud = WordCloud(width=800, height=400, background_color='black', colormap='viridis', max_words=100).generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='500', color='white', pad=20)
    fig.patch.set_facecolor('none')
    ax.set_facecolor('none')
    return fig

# ======================
# SIDEBAR
# ======================
with st.sidebar:
    st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/3094/3094820.png", width=70)
    st.markdown("### DrugReview Analyzer")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("---")
    
    selected_drug = st.selectbox("Select Medication", df['drugName'].unique())
    drug_conditions = df[df['drugName'] == selected_drug]['condition'].unique()
    selected_condition = st.selectbox("Medical Condition", drug_conditions)
    
    st.markdown("---")
    user_review = st.text_area("Write a Review", height=120, placeholder="Describe your experience with this medication...")
    st.markdown("---")
    st.caption("⚡ Powered by AI | Random Forest + Word2Vec")

# ======================
# MAIN HEADER
# ======================
st.markdown("<h1>DrugReview Intelligence</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: rgba(255,255,255,0.7); font-size: 18px; margin-bottom: 32px;'>AI-powered analysis of patient experiences</p>", unsafe_allow_html=True)
st.markdown("---")

# ======================
# TABS
# ======================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview", "Ratings", "Conditions", "Predict", "Insights"
])

# ======================
# 1. OVERVIEW TAB
# ======================
with tab1:
    drug_df = df[df['drugName'] == selected_drug]
    condition_df = drug_df[drug_df['condition'] == selected_condition]
    
    # Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="glass-card">
            <div class="stat-label">Total Reviews</div>
            <div class="stat-value">{:,}</div>
            <div class="stat-delta">analyzed for this condition</div>
        </div>
        """.format(len(condition_df)), unsafe_allow_html=True)
    
    with col2:
        avg_rating = condition_df['rating'].mean()
        st.markdown(f"""
        <div class="glass-card">
            <div class="stat-label">Average Rating</div>
            <div class="stat-value">{avg_rating:.2f}</div>
            <div class="stat-delta">out of 5.0 scale</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_useful = condition_df['usefulCount'].mean()
        st.markdown(f"""
        <div class="glass-card">
            <div class="stat-label">Community Helpfulness</div>
            <div class="stat-value">{avg_useful:.0f}</div>
            <div class="stat-delta">average votes per review</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        sentiment_dist = condition_df['rating'].apply(get_sentiment_class)
        positive_pct = (sentiment_dist == 'positive').mean() * 100
        st.markdown(f"""
        <div class="glass-card">
            <div class="stat-label">Positive Experience</div>
            <div class="stat-value">{positive_pct:.1f}%</div>
            <div class="stat-delta">of patients reported positive outcomes</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Two columns for charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<h3 style='margin-bottom: 16px;'>Rating Distribution</h3>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ['#ef4444', '#f97316', '#fbbf24', '#10b981', '#059669']
        sns.countplot(x='rating', data=condition_df, palette=colors, ax=ax, order=sorted(condition_df['rating'].unique()))
        ax.set_title(f"{selected_drug} • {selected_condition}", color='white', fontsize=12)
        ax.set_xlabel("Rating", color='white')
        ax.set_ylabel("Count", color='white')
        ax.set_facecolor('none')
        fig.patch.set_facecolor('none')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color((1, 1, 1, 0.2))  # RGBA tuple (values 0-1)
        st.pyplot(fig)
    
    with col2:
        st.markdown("<h3 style='margin-bottom: 16px;'>Sentiment Breakdown</h3>", unsafe_allow_html=True)
        sentiment_counts = condition_df['rating'].apply(get_sentiment_class).value_counts()
        fig, ax = plt.subplots(figsize=(6, 6))
        colors_sent = ['#10b981', '#fbbf24', '#ef4444']
        wedges, texts, autotexts = ax.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', colors=colors_sent, startangle=90)
        for text in texts:
            text.set_color('white')
            text.set_fontsize(11)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('600')
        ax.set_facecolor('none')
        fig.patch.set_facecolor('none')
        st.pyplot(fig)
    
    # Recent Reviews
    st.markdown("<h3 style='margin: 32px 0 16px 0;'>Recent Patient Experiences</h3>", unsafe_allow_html=True)
    recent_reviews = condition_df.sort_index(ascending=False).head(5)
    for idx, row in recent_reviews.iterrows():
        sentiment_label, sentiment_type = get_sentiment_label(row['rating'] if row['rating'] <= 3 else (1 if row['rating'] >= 4 else 3))
        sentiment_class = f"sentiment-{sentiment_type}"
        stars = "★" * int(row['rating']) + "☆" * (5 - int(row['rating']))
        st.markdown(f"""
        <div class="review-card">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 12px; flex-wrap: wrap;">
                <span class="review-rating" style="color: #fbbf24;">{stars}</span>
                <span class="review-sentiment {sentiment_class}">{sentiment_label}</span>
                <span class="review-helpful">👍 {row['usefulCount']} found this helpful</span>
            </div>
            <div class="review-text">"{row['review'][:300]}..."</div>
        </div>
        """, unsafe_allow_html=True)

# ======================
# 2. RATINGS TAB
# ======================
with tab2:
    st.markdown("<h2>Rating Analytics</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(drug_df, x='rating', nbins=10, color='rating', 
                           color_discrete_sequence=px.colors.sequential.Viridis,
                           title=f"{selected_drug}")
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0.3)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=450)
        fig.update_xaxes(title="Rating", gridcolor='rgba(255,255,255,0.1)')
        fig.update_yaxes(title="Number of Reviews", gridcolor='rgba(255,255,255,0.1)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.scatter(drug_df, x='rating', y='usefulCount', 
                         color='rating', size='usefulCount',
                         color_continuous_scale='Viridis',
                         title="Community Impact vs Rating")
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0.3)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=450)
        fig.update_xaxes(title="Rating", gridcolor='rgba(255,255,255,0.1)')
        fig.update_yaxes(title="Helpful Votes", gridcolor='rgba(255,255,255,0.1)')
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<h3>Highest Rated Experiences</h3>", unsafe_allow_html=True)
        top_reviews = drug_df.nlargest(5, 'rating')[['rating', 'review', 'usefulCount']]
        for idx, row in top_reviews.iterrows():
            stars = "★" * int(row['rating'])
            st.markdown(f"""
            <div class="review-card">
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px;">
                    <span style="color: #fbbf24; font-size: 16px;">{stars}</span>
                    <span class="review-helpful">👍 {row['usefulCount']} votes</span>
                </div>
                <div class="review-text">"{row['review'][:200]}..."</div>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("<h3>Lowest Rated Experiences</h3>", unsafe_allow_html=True)
        bottom_reviews = drug_df.nsmallest(5, 'rating')[['rating', 'review', 'usefulCount']]
        for idx, row in bottom_reviews.iterrows():
            stars = "★" * int(row['rating'])
            st.markdown(f"""
            <div class="review-card">
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px;">
                    <span style="color: #fbbf24; font-size: 16px;">{stars}</span>
                    <span class="review-helpful">👍 {row['usefulCount']} votes</span>
                </div>
                <div class="review-text">"{row['review'][:200]}..."</div>
            </div>
            """, unsafe_allow_html=True)

# ======================
# 3. CONDITIONS TAB
# ======================
with tab3:
    st.markdown("<h2>Condition Analysis</h2>", unsafe_allow_html=True)
    
    cond_stats = drug_df.groupby('condition').agg({
        'rating': ['mean', 'count'],
        'usefulCount': 'mean'
    }).round(2)
    cond_stats.columns = ['Avg Rating', 'Review Count', 'Avg Helpfulness']
    cond_stats = cond_stats.sort_values('Avg Rating', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(cond_stats.reset_index(), x='condition', y='Avg Rating',
                     color='Avg Rating', color_continuous_scale='Viridis',
                     title="Effectiveness by Condition")
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0.3)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=450, xaxis_tickangle=-45)
        fig.update_xaxes(title="Condition", gridcolor='rgba(255,255,255,0.1)')
        fig.update_yaxes(title="Average Rating", range=[0, 5], gridcolor='rgba(255,255,255,0.1)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(cond_stats.reset_index(), x='condition', y='Review Count',
                     color='Review Count', color_continuous_scale='Plasma',
                     title="Review Volume by Condition")
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0.3)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=450, xaxis_tickangle=-45)
        fig.update_xaxes(title="Condition", gridcolor='rgba(255,255,255,0.1)')
        fig.update_yaxes(title="Number of Reviews", gridcolor='rgba(255,255,255,0.1)')
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown(f"<h3>Common Terms in {selected_condition} Reviews</h3>", unsafe_allow_html=True)
    condition_texts = condition_df['review'].dropna()
    if len(condition_texts) > 0:
        fig = generate_wordcloud(condition_texts, f"{selected_condition}")
        st.pyplot(fig)

# ======================
# 4. PREDICT TAB
# ======================
with tab4:
    st.markdown("<h2>Sentiment Predictor</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: rgba(255,255,255,0.7); margin-bottom: 24px;'>Analyze patient review text using machine learning</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        review_input = st.text_area("Patient Review", height=200, 
                                    value=user_review if user_review else "",
                                    placeholder="Describe the medication experience in detail...")
        
        if st.button("Analyze Sentiment", type="primary", use_container_width=True):
            if review_input.strip():
                with st.spinner("Processing..."):
                    processed = review_input.lower()
                    import re
                    processed = re.sub(r'[^a-zA-Z\s]', '', processed)
                    
                    def get_doc_vector(text, model, vector_size=100):
                        words = text.split()
                        word_vectors = [model.wv[word] for word in words if word in model.wv]
                        if len(word_vectors) == 0:
                            return np.zeros(vector_size)
                        return np.mean(word_vectors, axis=0)

                    vector = get_doc_vector(processed, vectorizer).reshape(1, -1)
                    prediction = rf_model.predict(vector)[0]
                    
                    if hasattr(rf_model, 'predict_proba'):
                        proba = rf_model.predict_proba(vector)[0]
                        confidence = max(proba)
                    else:
                        confidence = 0.8
                    
                    sentiment_label, sentiment_type = get_sentiment_label(prediction)
                    
                    st.markdown("---")
                    st.markdown("<h3>Analysis Results</h3>", unsafe_allow_html=True)
                    
                    col_a, col_b, col_c = st.columns(3)
                    
                    with col_a:
                        sentiment_color = "#34d399" if sentiment_type == "positive" else "#f87171" if sentiment_type == "negative" else "#fbbf24"
                        st.markdown(f"""
                        <div class="glass-card">
                            <div class="stat-label">Predicted Sentiment</div>
                            <div class="stat-value" style="background: linear-gradient(135deg, {sentiment_color}, {sentiment_color}); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{sentiment_label}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_b:
                        st.markdown(f"""
                        <div class="glass-card">
                            <div class="stat-label">Confidence</div>
                            <div class="stat-value">{confidence*100:.1f}%</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_c:
                        st.markdown(f"""
                        <div class="glass-card">
                            <div class="stat-label">Model Architecture</div>
                            <div class="stat-value" style="font-size: 28px;">RF + W2V</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    if confidence < 0.6:
                        st.info("Low confidence prediction. Consider providing more detailed information.")
            else:
                st.warning("Please enter a review to analyze.")
    
    with col2:
        st.markdown("""
        <div class="info-box">
            <strong style="color: #00ffff;">Prediction Tips</strong><br><br>
            • Include specific symptoms<br>
            • Mention duration of use<br>
            • Describe side effects<br>
            • Compare with other medications<br>
            • Be detailed (50+ characters)
        </div>
        """, unsafe_allow_html=True)

# ======================
# 5. INSIGHTS TAB
# ======================
with tab5:
    st.markdown("<h2>Advanced Insights</h2>", unsafe_allow_html=True)
    
    if 'topic_name' in df.columns:
        topic_counts = df['topic_name'].value_counts().head(10)
        fig = px.bar(x=topic_counts.values, y=topic_counts.index, orientation='h',
                     title="Topic Distribution Analysis",
                     color=topic_counts.values, color_continuous_scale='Viridis')
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0.3)', paper_bgcolor='rgba(0,0,0,0)', font_color='white', height=450)
        fig.update_xaxes(title="Number of Reviews", gridcolor='rgba(255,255,255,0.1)')
        fig.update_yaxes(title="Topic", gridcolor='rgba(255,255,255,0.1)')
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("<h3>Feature Correlation Matrix</h3>", unsafe_allow_html=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", 
                        color_continuous_scale='RdBu', title="")
        fig.update_layout(height=500, plot_bgcolor='rgba(0,0,0,0.3)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown(f"<h3>Common Terms in {selected_drug} Reviews</h3>", unsafe_allow_html=True)
    drug_texts = drug_df['review'].dropna()
    if len(drug_texts) > 0:
        fig = generate_wordcloud(drug_texts, f"{selected_drug}")
        st.pyplot(fig)
    
    st.markdown("<h3>Export Data</h3>", unsafe_allow_html=True)
    csv = drug_df.to_csv(index=False)
    st.download_button("Download CSV", csv, f"{selected_drug}_reviews.csv", "text/csv")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: rgba(255,255,255,0.4); font-size: 12px; padding: 24px 0;">
    DrugReview Analyzer — AI-powered insights for better healthcare decisions
</div>
""", unsafe_allow_html=True)