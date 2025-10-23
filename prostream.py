import streamlit as st
import pandas as pd
import re
import nltk
from collections import Counter
import matplotlib.pyplot as plt
from pyngrok import ngrok
import os

# --- App Configuration & Title ---
st.set_page_config(layout="wide")
st.title("🛍️ Product Review Analysis Dashboard")
st.markdown("Enter a product keyword to analyze customer reviews, view key themes, and get a final purchase recommendation.")

# --- NLTK Setup ---
@st.cache_resource
def setup_nltk():
    """Checks for and downloads necessary NLTK packages."""
    resources = {
        'punkt': 'tokenizers/punkt',
        'stopwords': 'corpora/stopwords',
        'averaged_perceptron_tagger': 'taggers/averaged_perceptron_tagger'
    }
    for pkg_id, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg_id, quiet=True)
    return True

# Ensure NLTK data is ready before proceeding
setup_nltk()

# --- Data Loading and Caching ---
@st.cache_data
def load_and_clean_data(filepath):
    """Loads, cleans, and caches the dataset to improve performance."""
    try:
        df = pd.read_csv(filepath)
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='latin1')
    except FileNotFoundError:
        st.error(f"Error: The file '{filepath}' was not found. Please make sure it's in the same directory as the script.")
        return None

    def clean_text(text):
        if isinstance(text, str):
            text = text.replace('??????', '').replace('ã‚â', '')
            text = re.sub(r'[^\x00-\x7F]+', '', text)
            return text.lower().strip()
        return ''

    for col in ['product_name', 'Summary', 'Review']:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)
    df['full_review'] = df['Review'] + ' ' + df['Summary']
    return df

# --- Core Analysis Functions ---

def find_product(df, keyword):
    keyword = keyword.lower().replace('??????', '').strip()
    return df[df['product_name'].str.contains(keyword, na=False, regex=False)]['product_name'].unique()

def extract_dynamic_aspects(df, product_name, top_n=5):
    product_reviews = " ".join(df[df['product_name'] == product_name]['full_review'])
    if not product_reviews.strip(): return []
    stop_words = set(nltk.corpus.stopwords.words('english'))
    words = [word for word in nltk.word_tokenize(product_reviews) if word.isalpha() and word not in stop_words]
    pos_tags = nltk.pos_tag(words)
    nouns = [word for word, tag in pos_tags if tag in ('NN', 'NNS')]
    return [aspect for aspect, count in Counter(nouns).most_common(top_n)]


def get_top_sentiment_phrases(reviews_text, sentiment_type='positive', n=5):
    positive_words = ['good', 'great', 'excellent', 'awesome', 'best', 'nice', 'super', 'fast', 'amazing', 'perfect']
    negative_words = ['bad', 'poor', 'worst', 'low', 'slow', 'defective', 'problem', 'issue', 'not', 'broken', 'waste']
    phrases = []
    all_words = []  # <-- store all words across sentences safely

    for sentence in nltk.sent_tokenize(reviews_text):
        words = nltk.word_tokenize(sentence)
        all_words.extend(words)  # accumulate for later use
        tagged_words = nltk.pos_tag(words)

        for i in range(len(tagged_words) - 1):
            adj, noun = tagged_words[i], tagged_words[i + 1]
            if adj[1].startswith('J') and noun[1].startswith('N'):
                if sentiment_type == 'positive' and adj[0] in positive_words:
                    phrases.append(f"{adj[0]} {noun[0]}")
                elif sentiment_type == 'negative' and adj[0] in negative_words:
                    phrases.append(f"{adj[0]} {noun[0]}")

    # Handle “not ___ing” phrases for negatives safely
    if sentiment_type == 'negative' and all_words:
        for i in range(len(all_words) - 1):
            if all_words[i] == 'not' and all_words[i + 1].endswith('ing'):
                phrases.append(f"not {all_words[i + 1]}")

    if not phrases:
        return []
    return [phrase for phrase, count in Counter(phrases).most_common(n)]


# --- Streamlit Display Functions ---

def display_aspect_summary(df, product_name, aspect):
    st.markdown(f"#### Overview for Aspect: {aspect.upper()}")
    aspect_reviews_df = df[(df['product_name'] == product_name) & (df['full_review'].str.contains(f'\\b{aspect}\\b', case=False, na=False, regex=True))]
    if aspect_reviews_df.empty: return

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Mentions", len(aspect_reviews_df))
        sentiment_counts = aspect_reviews_df['Sentiment'].value_counts()
        st.write("*Sentiment Counts:*")
        st.dataframe(sentiment_counts)
        
    with col2:
        positive_text = " ".join(aspect_reviews_df[aspect_reviews_df['Sentiment'] == 'positive']['full_review'])
        negative_text = " ".join(aspect_reviews_df[aspect_reviews_df['Sentiment'] == 'negative']['full_review'])
        
        top_positive = get_top_sentiment_phrases(positive_text, 'positive')
        if top_positive:
            st.write("👍 *Key Positive Themes:*")
            for p in top_positive: st.markdown(f"- {p}")

        top_negative = get_top_sentiment_phrases(negative_text, 'negative')
        if top_negative:
            st.write("👎 *Key Negative Themes:*")
            for n in top_negative: st.markdown(f"- {n}")

# --- CORRECTED CHART FUNCTION ---
def display_overall_summary(df, product_name):
    st.markdown("---")
    st.header("📊 Overall Product Summary")
    product_reviews = df[df['product_name'] == product_name]

    col1, col2 = st.columns([2, 3]) # Adjusted column widths for better layout
    with col1:
        st.metric("Total Reviews Analyzed", len(product_reviews))
        sentiment_counts = product_reviews['Sentiment'].value_counts()
        
        # Create the plot figure
        fig, ax = plt.subplots(figsize=(6, 6))
        
        # Ensure consistent order for colors and explode
        labels = sentiment_counts.index
        sizes = sentiment_counts.values
        # Define colors based on a standard order
        color_map = {'positive': '#4CAF50', 'negative': '#F44336', 'neutral': '#9E9E9E'}
        colors = [color_map.get(label, '#CCCCCC') for label in labels]
        
        # Explode the smallest slice for visibility
        explode_values = [0.1 if size == min(sizes) else 0 for size in sizes]

        wedges, texts, autotexts = ax.pie(
            sizes, 
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            pctdistance=0.8,
            explode=explode_values,
            textprops={'color':"white"} # Make percentage text white
        )
        
        # Add a legend instead of direct labels for better readability
        ax.legend(wedges, labels,
                  title="Sentiments",
                  loc="center left",
                  bbox_to_anchor=(0.95, 0.5)) # Position legend outside the chart

        plt.setp(autotexts, size=12, weight="bold")
        ax.set_title("Overall Sentiment", fontsize=16)
        st.pyplot(fig)

    with col2:
        # Final Verdict Logic
        st.subheader("⭐ Final Verdict")
        total_reviews = sentiment_counts.sum()
        positive_reviews = sentiment_counts.get('positive', 0)
        
        if total_reviews > 0:
            positive_percentage = (positive_reviews / total_reviews) * 100
            if positive_percentage >= 75:
                st.success(f"*Recommended: BUY* ({positive_percentage:.1f}% positive reviews)")
                st.write("The overwhelming majority of customers are satisfied with this product.")
            elif 50 <= positive_percentage < 75:
                st.warning(f"*Mixed Reviews: CONSIDER* ({positive_percentage:.1f}% positive reviews)")
                st.write("This product has a decent number of positive reviews, but check the negative themes carefully before purchasing.")
            else:
                st.error(f"*Not Recommended: AVOID* ({positive_percentage:.1f}% positive reviews)")
                st.write("A significant number of customers have reported issues. It's best to look for alternatives.")
        else:
            st.info("Not enough data for a verdict.")

        # Data-Driven Summary Logic
        st.subheader("Data-Driven Summary")
        all_positive_text = " ".join(product_reviews[product_reviews['Sentiment'] == 'positive']['full_review'])
        all_negative_text = " ".join(product_reviews[product_reviews['Sentiment'] == 'negative']['full_review'])
        
        st.write("*This product is generally well-received. The most common positive feedback mentions themes like:*")
        for pro in get_top_sentiment_phrases(all_positive_text, 'positive'):
            st.markdown(f"- {pro}")

        st.write("*However, some users reported issues, frequently mentioning themes such as:*")
        for con in get_top_sentiment_phrases(all_negative_text, 'negative'):
            st.markdown(f"- {con}")


# --- Main Application Logic ---
df = load_and_clean_data('Dataset-SA.csv')

if df is not None:
    # Use a sidebar for user input for a cleaner layout
    st.sidebar.header("Product Search")
    search_keyword = st.sidebar.text_input("Enter a product keyword (e.g., 'cooler', 'phone'):")

    if search_keyword:
        matching_products = find_product(df, search_keyword)
        
        if len(matching_products) == 0:
            st.error("Product not found.")
            if 'selected_product' in st.session_state:
                st.session_state.selected_product = None # Clear selection
        elif len(matching_products) > 1:
            # Use a radio button in the sidebar for selection
            selected_product = st.sidebar.radio("Multiple products found. Please select one:", matching_products)
            st.session_state.selected_product = selected_product
        else:
            # Auto-select if only one product is found
            st.session_state.selected_product = matching_products[0]

    # Check if a product is selected and display the analysis
    if 'selected_product' in st.session_state and st.session_state.selected_product:
        selected_product = st.session_state.selected_product
        st.success(f"*Analyzing:* {selected_product}")
        
        aspects = extract_dynamic_aspects(df, selected_product)
        
        if not aspects:
            st.warning("Could not automatically determine key aspects for this product.")
        else:
            st.header("🔬 Aspect-Based Breakdown")
            for aspect in aspects:
                display_aspect_summary(df, selected_product, aspect)
        
        display_overall_summary(df, selected_product)


# --- ngrok Integration ---
try:
    ngrok.kill() 
    public_url = ngrok.connect(8501)
    print("-------------------------------------------------")
    print(f"✅ Your Streamlit app is live! Public URL: {public_url}")
    print("-------------------------------------------------")
except Exception as e:
    print("-------------------------------------------------")
    print(" ngrok not running. App is available on your local network.")
    print(" To share it publicly, sign up at ngrok.com and run 'ngrok config add-authtoken YOUR_TOKEN'")
    print("-------------------------------------------------")