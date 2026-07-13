##############################################################################################
# Seldon / Blok Data Science Exercise
# Messy Logs to Customer Segments
# Author: Emily Hough-Kovacs, Date: 2026-07-12
##############################################################################################

from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from datetime import date
import math

##########################################################################################
# Part 1: Import Data & Clean
# Note: `ucimlrepo` already added as dependency to environment by running `uv add ucimlrepo` in terminal
# Data hosted on https://archive.ics.uci.edu/dataset/352/online+retail
##########################################################################################

# fetch dataset 
online_retail = fetch_ucirepo(id=352) 
  
# data (as pandas dataframes) 
df = online_retail.data.original 

# remove rows with missing CustomerID
df = df[df['CustomerID'].notnull()]

# remove cancelled orders
# note: I would ideally match cancelled orders to their respective orders and remove both;
# for the purpose of this investigation I am keeping it simple and just removing 
# cancelled orders as suggested
df = df[df['InvoiceNo'].str[0] != "C"]

# remove rows with Quantity or UnitPrice <= 0
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# create a TotalSpend column
df['TotalSpend'] = df['Quantity'] * df['UnitPrice']

# drop duplicates - exact duplicates including timestamps should be excluded
df = df.drop_duplicates()

# remove unusual or non-transaction stock codes, e.g. postage, manual entries, carriage
def is_stock_code(code):
    if len(code) == 5 and code.isdigit():
        return True
    if len(code) >= 6 and code[0:5].isdigit():
        return True
    return False

df = df[df['StockCode'].apply(is_stock_code)]

# remove outlier transactions
# many transactions with Quantity > 1000 are plausibly wholesale;
# There are two > 10k, both with strange quantity counts (not round numbers)
# They are plausibly bogus orders
#
# note: KMeans is extremely sensitive to outliers, which we will address later
# by log-transforming the data before applying the StandardScaler

df = df[df['Quantity'] < 10000]

##########################################################################################
# Part 2: Feature Engineering
##########################################################################################

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# create reference date and days-since-purchase column
refDate = pd.to_datetime('2011-12-10')
df['diff_days'] = (refDate - df['InvoiceDate']).dt.days

###########
# For my additional feature, I am going to bring in a product diversity metric, measured by number of 
# distinct stock codes. This metric is conceptually orthogonal to the recency/frequency/monetary features we 
# already have. This metric will inform us about the product affinity of our users, namely, are they 
# buying several different products or just one or two.

# Also considered: tenure (days between max and min purchase). 
# I didn't go with this one because 34% of customers are single-order buyers, adding little new 
# information. On the other hand, only 2% of customers are single-stock-code buyers.

# One flag: Diversity correlates moderately with frequency (r=0.69, ~48% shared variance), 
# but retains substantial independent signal. I kept it because breadth of purchasing 
# is a distinct behavioral axis from order count.
###########

# create customer-level dataset with rfm + diversity metrics
users = df.groupby('CustomerID').agg({
    'diff_days': 'min',
    'InvoiceNo': 'nunique',
    'TotalSpend': 'sum',
    'StockCode': 'nunique'
}).reset_index()

# rename columns
users.columns = ['customerId', 'recency', 'frequency', 'monetary', 'diversity']

##########################################################################################
# Part 3: Clustering
##########################################################################################

# Part 3a: Log-transform
# Our monetary, frequency and diversity data are heavily right-skewed (many customers with small values and a long tail of a few 
# whales). Recency is bounded by 0-365 and not as skewed, so we will not log-transform it. Because KMeans uses Euclidean 
# distance, outliers will have outsize impact on our clusters. By log-transforming, we reduce the influence of outliers on our 
# clusters. We want to do this because those big customers are real and worth keeping, but we don't want their outsize values 
# to dominate the clusters and hide patterns among the more common and typical smaller customers.

# For example, for customers A B and C with spend of $100, $1000 and $100,000. The raw gap between B and C (99,000) dwarfs 
# the difference between A and B (900), making those two customers look virtually the same in KMeans. After a log transform, 
# the numbers become 2, 3 and 5, so the gaps are comparable (1 vs 2) without erasing the difference between the first two.

users[['frequency_log', 'monetary_log', 'diversity_log']] = users[['frequency', 'monetary', 'diversity']].apply(np.log)

# Part 3b: Scaling
# Scaling is important so that features with larger numerical spread do not take precedence over features with smaller spread.

scaler = StandardScaler()

X = users[['frequency_log', 'monetary_log', 'diversity_log', 'recency']]

X_scaled = scaler.fit_transform(X.to_numpy())

# Part 3c: KMeans clustering
# Chose k=3. The elbow bends here: inertia drops ~2,500 from k=2->3 but only ~1,300 from
# 3->4 and ~600 from 4->5, so extra clusters add little. Silhouette peaks at k=2 (0.39) but
# that just splits big vs small customers which is too coarse. Among k>=3, k=3 is highest (0.35 vs
# 0.31 at k=4). 
# The score sliding down (not spiking) means customers form a continuum, so
# there's no "true" k. 3 is the most useful, interpretable split for segmentation. This is 
# expected of RFM metrics. They will usually form a continuum rather than distinct clusters.
# See `elbow_silhouette.png` for the elbow and silhouette plots.
# See `clusters_vs_smears.png` for a PCA-to-2D representation of our data vs synthetic "clustered" data.

kmeans = KMeans(n_clusters=3, random_state=13, n_init=10)
kmeans.fit(X_scaled)

labels = kmeans.labels_
centroids = kmeans.cluster_centers_

users['cluster'] = labels

##########################################################################################
# Part 4: LLM Prompt
##########################################################################################

# Design choice: instead of dumping the full .describe() (8 stats x 4 features x k
# is noisy and hard for an LLM to reason over), I give the model the two things it
# actually needs to write a grounded summary:
#   1. each cluster's central tendency (mean + median) and size, and
#   2. the overall population mean for every feature.
# The population baseline lets the model describe each
# cluster relative to the average customer ("orders ~4x more often than typical")
# rather than quoting raw numbers or inventing traits. This relative-to-population
# framing is what turns a stats table into a persona a product team can act on.

# create summary statistics 
# we kept the untransformed raw features in our df so we would have their values
features = ['recency', 'frequency', 'monetary', 'diversity']

feature_defs = {
    'recency':   "days since the customer's most recent purchase (LOWER = more recently active)",
    'frequency': "number of distinct purchases (invoices); higher = more frequent buyer",
    'monetary':  "total lifetime spend in GBP; higher = more valuable",
    'diversity': "number of distinct products bought; higher = broader catalog interest",
}

n_clusters      = users['cluster'].nunique()
cluster_stats   = users.groupby('cluster')[features].agg(['mean', 'median'])
cluster_sizes   = users.groupby('cluster').size()
population_means = users[features].mean()

# assemble one readable, population-relative block per cluster
cluster_context = ""
for c in sorted(users['cluster'].unique()):
    size, pct = cluster_sizes[c], 100 * cluster_sizes[c] / len(users)
    cluster_context += f"\nCluster {c} (n={size:,}, {pct:.0f}% of customers)\n"
    for f in features:
        cl_mean = cluster_stats.loc[c, (f, 'mean')]
        cl_med  = cluster_stats.loc[c, (f, 'median')]
        pop     = population_means[f]
        ratio   = cl_mean / pop if pop else float('nan')
        cluster_context += (
            f"  - {f}: mean={cl_mean:,.1f}, median={cl_med:,.1f}"
            f"  (population mean={pop:,.1f}; {ratio:.1f}x population)\n"
        )

feature_lines = "\n".join(f"- {name}: {desc}" for name, desc in feature_defs.items())

# what I would actually give to the LLM
SYSTEM_PROMPT = """\
You are a behavioral data analyst at Seldon, a platform that turns customer
transaction data into synthetic personas that product teams simulate before they
ship. Your job here is to translate the output of a customer segmentation model
into clear, plain-English persona summaries a product, growth, or UX team can act
on — and that could later seed a behavioral simulation.

You will be given, per cluster: its size, and the mean/median of each behavioral
feature alongside the overall population mean, so you can see how each cluster
differs from the typical customer.

Rules:
1. GROUND EVERYTHING IN THE NUMBERS. Use only the statistics provided. Describe
   every trait relative to the population ("buys ~4x more often than average"),
   never as a bare figure, and never invent demographics, ages, locations, or
   motivations the data cannot support.
2. LEAD WITH WHAT'S DISTINCTIVE. Focus on the features where the cluster is
   furthest from the population average; skip features that are near average.
3. MAKE IT ACTIONABLE. State the behavioral posture the numbers imply (e.g. price
   sensitivity, loyalty, breadth of interest, churn risk) and give a concrete way
   to engage the segment.
4. BE HONEST ABOUT UNCERTAINTY. If a cluster is weakly differentiated or the
   signals conflict, say so rather than forcing a tidy story.

For EACH cluster, output exactly:
- **Persona name** — short, memorable, plain-English (e.g. "Loyal High-Spenders",
  "One-Time Bargain Browsers")
- **Summary** — 1-2 sentences on who they are behaviorally
- **Distinctive traits** — 3-4 bullets, each tying a specific stat (relative to
  population) to what it implies about the customer
- **Recommended actions** — 1-2 bullets on how to grow, retain, or re-engage them

Keep the tone confident, concise, and business-readable. A good summary passes
three tests: a product team can NAME the segment, ACT on it, and see a COHERENT
behavioral story.\
"""

USER_PROMPT = f"""\
Here are the results of a K-Means segmentation of a UK online retailer's customers
(Dec 2010 - Dec 2011), grouped into {n_clusters} behavioral segments on four features.

Feature definitions:
{feature_lines}

Per-cluster statistics (with population baseline for comparison):
{cluster_context}
Write a plain-English persona summary for each of the {n_clusters} clusters,
following the format and rules in your instructions.\
"""

##########################################################################################
# Part 5: Python Proficiency
##########################################################################################

# Note: I added in "StockCode" to the user_transactions example data, since this is required for my diversity metric.

user_transactions = [
    {"InvoiceNo": "999001", "Quantity": 3, "UnitPrice": 12.5, "StockCode": "85123A", "InvoiceDate": "2011-12-01"},
    {"InvoiceNo": "999002", "Quantity": 1, "UnitPrice": 45, "StockCode": "71053", "InvoiceDate": "2011-12-08"},
]

def assign_segment(transactions, fitted_kmeans, fitted_scaler, reference_date):
    """Calculate RFMD metrics, scale features, and predict the customer cluster segment.

    Args:
        transactions (list): Customer transaction dictionaries.
        fitted_kmeans (KMeans): Pre-trained clustering model.
        fitted_scaler (Scaler): Pre-trained feature scaler.
        reference_date (str): Baseline date string ('YYYY-MM-DD').

    Returns:
        dict: Calculated metrics, log transforms, and the assigned cluster integer.
    """
    if not transactions:
        raise ValueError("The 'transactions' list cannot be empty. Please pass a list of dicts with the new customer's transactions to cluster.")

    # recency
    latest_trans = max([transaction['InvoiceDate'] for transaction in transactions])
    latest_trans_dt = date(int(latest_trans[0:4]), int(latest_trans[5:7]), int(latest_trans[8:10]))
    ref_date_dt = date(int(reference_date[0:4]), int(reference_date[5:7]), int(reference_date[8:10]))
    recency = ref_date_dt - latest_trans_dt
    recency = float(recency.days)

    # frequency - we logged it
    frequency = len(set([transaction['InvoiceNo'] for transaction in transactions]))
    frequency_log = math.log(frequency)

    # monetary - we logged it
    monetary = sum([transaction['Quantity'] * transaction['UnitPrice'] for transaction in transactions])
    monetary_log = math.log(monetary)

    # diversity - we logged it
    diversity = len(set([transaction['StockCode'] for transaction in transactions]))
    diversity_log = math.log(diversity)

    ## ORDER MATTERS!!
    row = [[frequency_log, monetary_log, diversity_log, recency]]

    row_scaled = fitted_scaler.transform(row)

    cluster = int(fitted_kmeans.predict(row_scaled)[0])

    return {
        "recency": recency,
        "frequency": frequency,
        "monetary": monetary,
        "diversity": diversity,
        # "frequency_log": frequency_log,
        # "monetary_log": monetary_log,
        # "diversity_log": diversity_log,
        "cluster": cluster
    }

##########################################################################################
# Demo output
##########################################################################################

print("Part 4 demo - per-cluster summary context passed to LLM")
print(cluster_context)
print("Part 5 demo - assign_segment() on my (modifed) sample transactions, incl StockCode")
print(assign_segment(user_transactions, kmeans, scaler, "2011-12-10"))