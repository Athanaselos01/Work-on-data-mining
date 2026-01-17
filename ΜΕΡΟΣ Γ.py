# ΜΕΡΟΣ Γ - Κανόνες Συσχέτισης
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

df = df[['Sleep Duration','Quality of Sleep','Stress Level','Physical Activity Level','BMI Category','Sleep Disorder']]

df['Sleep Duration'] = pd.cut(df['Sleep Duration'], [0,6,8,24], labels=['Short','Normal','Long'])
df['Quality of Sleep'] = pd.cut(df['Quality of Sleep'], [0,5,7,10], labels=['Low','Medium','High'])
df['Stress Level'] = pd.cut(df['Stress Level'], [0,4,7,10], labels=['Low','Medium','High'])

transactions = df.astype(str).values.tolist()
te = TransactionEncoder()
encoded = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(encoded, columns=te.columns_)

itemsets = apriori(df_encoded, min_support=0.05, use_colnames=True)
rules = association_rules(itemsets, metric="confidence", min_threshold=0.6)
print(rules.sort_values(by="lift", ascending=False).head(10))
