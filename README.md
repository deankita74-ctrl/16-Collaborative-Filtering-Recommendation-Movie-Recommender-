# Collaborative Filtering Recommendation System (Movie Recommender)

A beginner-friendly, end-to-end Data Science solution for personalized **Movie Recommendation** using **Collaborative Filtering** and **Matrix Factorization via Singular Value Decomposition (SVD)**.

## Project Objectives
- Analyze explicit user-movie rating logs and movie/user metadata.
- Construct a sparse **User-Item Interaction Matrix** and handle sparsity through **user mean-centering** and **zero-filling**.
- Implement **SVD Matrix Factorization** ($R \approx U \cdot \Sigma \cdot V^T$) using `scipy.sparse.linalg.svds`.
- Evaluate rating prediction accuracy (**RMSE** and **MAE**) on a leakage-free 80/20 train-test split across different latent factor counts $k$.
- Generate **Top-N personalized recommendations** for both existing users and **cold-start new users** via latent space projection.

## Repository Structure
```text
16-collaborative-filtering-movie-recommender/
├── dataset/
│   ├── Movie_Ratings.xlsx
│   ├── ratings.csv
│   ├── movies.csv
│   ├── users.csv
│   └── citation.csv
├── collaborative_filtering_movie_recommender.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset Description
- **Ratings (`ratings.csv`)**: `100,000` explicit ratings (`1` to `5`) across `943` users and `1,682` movies (`0` missing values).
- **Movies (`movies.csv`)**: `1,682` movie records with `Movie_ID`, `Movie_Title`, and `18` binary genre indicator columns (`18` duplicate titles across distinct IDs are aggregated via mean rating when pivoting).
- **Users (`users.csv`)**: `943` user profiles with `User_ID`, `Age`, `Gender`, and `Occupation`.
- **Sparsity**: The User-Item matrix (`943 × 1,664` unique titles) is **93.70% sparse** (only 6.30% of entries are observed).

## Methodology
1. **EDA & Visualization**: Inspected rating distributions, genre counts, user activity (`20` to `737` ratings/user), movie popularity (`1` to `583` ratings/movie), user demographics, and matrix sparsity.
2. **User-Item Matrix & Mean-Centering**: Pivoted ratings into a User-Item matrix, subtracted each user's mean rating to remove individual rating bias, and filled unrated cells with `0`.
3. **Leakage-Free Train-Test Evaluation**: Split ratings 80/20 (`80,000` train / `20,000` test), fit SVD strictly on the training matrix, and evaluated $k \in \{5, 10, 15, 20, 30, 50, 80\}$.
4. **SVD Reconstruction & Cold-Start Projection**:
   - Full matrix reconstruction: $\hat{R} = U \cdot \Sigma \cdot V^T + \mu_{\text{user}}$ (clipped to $[1, 5]$).
   - New user projection: $u_{\text{new}} = r_{\text{new}} \cdot V \cdot \Sigma^{-1}$ and $\hat{r}_{\text{new}} = u_{\text{new}} \cdot \Sigma \cdot V^T + \mu_{\text{new}}$.

## Installation & Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `collaborative_filtering_movie_recommender.ipynb` in Jupyter Notebook or VS Code.

## Actual Results
- **Optimal Latent Factors ($k = 10$)**:
  - **Test RMSE**: `0.9843`
  - **Test MAE**: `0.7795`
- **Existing User (`User_ID = 10`)**: Recommended classics aligned with their 5-star history, including *Schindler's List (1993)* (`4.66`), *Godfather: Part II, The (1974)* (`4.56`), and *To Kill a Mockingbird (1962)* (`4.55`).
- **New User Cold-Start Demo** (rated *Star Wars (1977)*, *Return of the Jedi (1983)*, *Terminator 2*, *Toy Story*, *Twelve Monkeys*): Immediately recommended *Empire Strikes Back, The (1980)* (`4.68`), *Raiders of the Lost Ark (1981)* (`4.66`), *Princess Bride, The (1987)* (`4.64`), and *Indiana Jones and the Last Crusade (1989)* (`4.63`).

## Conclusion
Mean-centered SVD effectively uncovers latent user and movie factors from highly sparse interaction data, delivering accurate rating predictions (`RMSE = 0.9843`) and instant Top-N recommendations for both existing and newly onboarded users. Future work could incorporate the binary genre indicators in a hybrid model to address brand-new item cold-start.
