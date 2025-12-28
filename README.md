# MovieLens 100K Recommender (Implicit ALS)

End-to-end movie recommendation system trained on MovieLens 100K using **implicit matrix factorization (ALS)**. Includes an interactive Streamlit demo, offline evaluation, and a popularity baseline comparison.

## Demo
The app shows:
1) Overall top-rated movies (with a minimum rating count filter)
2) A “pick 3–10 movies you like” flow
3) Personalized recommendations with a Match % score

## Results (Offline Evaluation)
**Dataset:** MovieLens 100K  
**Split:** time-based per user (train on earlier ratings, test on later ratings)  
**Positive definition:** rating ≥ 4  
**K:** 10  
**Users evaluated:** 910

- ALS Precision@10: **0.1082**
- ALS Recall@10: **0.1318**
- Popularity Precision@10: **0.0793**
- Popularity Recall@10: **0.0816**
- Lift vs popularity: **+36.43% Precision@10**, **+61.45% Recall@10**

## Screenshots
![Overall Top Movies](assets/top_movies.png)
![Recommendations](assets/recommendations.png)

## Tech Stack
Python, pandas, NumPy, implicit, Streamlit (plus evaluation + plotting utilities)

## How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Download MovieLens 100K
python src/download_data.py

# Preprocess + time-based split
python src/preprocess.py

# Train implicit ALS model
python src/train_als.py

# Evaluate + compare to popularity baseline
python src/evaluate.py

# Launch Streamlit app
streamlit run app/streamlit_app.py
