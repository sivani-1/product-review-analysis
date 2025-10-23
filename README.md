# 🛍️ Product Review Analysis Dashboard

### 📊 AI-Powered Sentiment & Aspect Analysis for Product Reviews  
Built using **Streamlit**, **NLTK**, **pandas**, and **Matplotlib**.

---

## 🚀 Overview

This project is an **interactive web dashboard** that performs **sentiment analysis** and **aspect-based review summarization** on product reviews.  
You can search for any product (like *cooler*, *phone*, *earphones*), and the app automatically:
- Cleans and preprocesses the data.
- Extracts **key product aspects** (like design, battery, performance).
- Analyzes **positive and negative sentiments**.
- Displays **visual summaries**, **key phrases**, and a **final purchase recommendation**.

---

## 🧠 Features

- ✅ **Product Keyword Search** — Enter any keyword to find relevant products.
- 🔍 **Aspect Extraction** — Automatically identifies important product aspects using NLP.
- 💬 **Sentiment Phrase Mining** — Extracts key positive and negative themes.
- 📈 **Data Visualization** — Displays overall sentiment distribution with charts.
- 🧾 **Verdict Engine** — Generates a BUY/CONSIDER/AVOID recommendation based on sentiment ratios.
- ⚙️ **ngrok Integration** — Easily share your local Streamlit app publicly.

---

## 🧩 Tech Stack

| Component | Technology Used |
|------------|----------------|
| Frontend UI | Streamlit |
| Backend | Python |
| NLP Processing | NLTK |
| Data Handling | pandas |
| Visualization | Matplotlib |
| Deployment Tunnel | ngrok |

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/Product-Review-Analysis.git
cd Product-Review-Analysis

pip install streamlit pandas nltk matplotlib pyngrok

import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')

To run the app :- streamlit run app.py

If you want to make your app accessible on the internet: ngrok config add-authtoken YOUR_TOKEN

## How It Works

Data Preprocessing:
Cleans non-ASCII characters, removes noise, and converts text to lowercase.

Aspect Extraction:
Identifies nouns (product aspects) from user reviews using POS tagging.

Sentiment Phrase Mining:
Finds adjective–noun pairs (e.g., great sound, poor battery) to summarize opinions.

Visualization:
Plots pie charts for sentiment distribution using Matplotlib.

Verdict Generation:
Calculates overall sentiment ratio and recommends:

🟢 BUY if ≥ 75% positive

🟡 CONSIDER if between 50–75% positive

🔴 AVOID if < 50% positive


💡 Example Use Cases

E-commerce product quality monitoring

Customer feedback summarization

Brand sentiment tracking

Product comparison analysis
