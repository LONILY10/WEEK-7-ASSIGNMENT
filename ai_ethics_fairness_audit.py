# Install required library


# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric

# Load COMPAS dataset
url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
df = pd.read_csv(url)

# Select and clean relevant columns
df_clean = df[['race', 'sex', 'age', 'c_charge_degree', 'priors_count', 'two_year_recid']].copy()

# Convert categorical variables to numerical codes
df_clean['race'] = df_clean['race'].astype('category').cat.codes
df_clean['sex'] = df_clean['sex'].astype('category').cat.codes
df_clean['c_charge_degree'] = df_clean['c_charge_degree'].astype('category').cat.codes

# Create AIF360 dataset
dataset = BinaryLabelDataset(df=df_clean,
                             label_names=['two_year_recid'],
                             protected_attribute_names=['race'])

# Calculate bias metrics
metric = BinaryLabelDatasetMetric(dataset, 
                                  unprivileged_groups=[{'race': 0}],
                                  privileged_groups=[{'race': 1}])

print("Disparate Impact Ratio:", metric.disparate_impact())
print("Statistical Parity Difference:", metric.statistical_parity_difference())

# Create visualization
recid_rates = df_clean.groupby('race')['two_year_recid'].mean()
races = ['African-American', 'Caucasian', 'Hispanic', 'Other', 'Asian', 'Native American']

plt.bar(races, recid_rates)
plt.title('Recidivism Rates by Race')
plt.xticks(rotation=45)
plt.ylabel('Recidivism Rate')
plt.show()