# Haberman Cancer Survival - My First ML Project

This is my first real machine learning project. I'm using the Haberman's Survival dataset (from Kaggle/UCI) to predict whether a breast cancer patient survived 5+ years after surgery based on their age, year of operation, and number of positive lymph nodes.

I picked this dataset because it's small and simple enough for a beginner but still has real patterns worth digging into.

## Dataset

305 patients, 4 columns:
- age - patient's age during surgery
- year - year of operation (58-69, meaning 1958-1969)
- nodes - number of positive axillary lymph nodes found
- status - 1 = survived 5+ years, 2 = died within 5 years

No missing values, which made things easier for a first project.

## What I did

1. Loaded the CSV with pandas and checked it out (shape, info, describe)
2. Did some EDA - looked at how many survived vs died, plotted age and nodes distributions
3. Made a boxplot comparing nodes between survived/died groups - this was honestly the most useful graph, you can clearly see people who died tended to have more positive nodes
4. Split the data into train/test (80/20)
5. Trained a Logistic Regression model
6. Checked accuracy... which was 67%, but then realized that number was kind of misleading

## The class imbalance problem

225 patients survived, only 80 died. So my first model just learned to guess "survived" most of the time and still got 67% accuracy without really learning much. When I checked the confusion matrix, it was catching almost none of the people who actually died (recall was like 10% for that class).

Fixed it using `class_weight='balanced'` in LogisticRegression, which bumped recall for the "died" class up to 45% and accuracy to 74%. Still not great but way better than before.

## Results

| | Before | After (balanced) |
|---|---|---|
| Accuracy | 67% | 74% |
| Recall (died class) | 10% | 45% |

## What I learned

- Accuracy can lie to you, especially with imbalanced data
- Always check the confusion matrix, not just one score
- `nodes` was by far the strongest predictor, age and year didn't matter much
- Data cleaning and understanding your data matters more than jumping straight to modeling

## Tools

Python, pandas, matplotlib, scikit-learn, VS Code + Jupyter

## Next steps

Want to try a few other models (Decision Tree, KNN) and see if they do better on the minority class. Also planning to try a bigger/messier dataset next since this one was pretty clean.
