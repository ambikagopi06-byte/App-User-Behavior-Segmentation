import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

df = pd.read_csv('app_user_behavior_dataset.csv')
print("Shape:", df.shape)
print(df.head())
print(df.isnull().sum()[df.isnull().sum() > 0])
df['rating_given'] = df['rating_given'].fillna(df['rating_given'].median())
df = df.drop_duplicates()
plt.figure(figsize=(8,5))
sns.histplot(df['engagement_score'], kde=True, color='purple')
plt.title("Engagement Score Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='subscription_type', y='engagement_score', data=df)
plt.title("Engagement by Subscription")
plt.show()
features = ['sessions_per_week','avg_session_duration_min','daily_active_minutes',
'feature_clicks_per_session','notifications_opened_per_week','in_app_search_count',
'pages_viewed_per_session','days_since_last_login','churn_risk_score','engagement_score']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
inertia = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(2,11), inertia, marker='o')
plt.title("Elbow Method - K=4 is Optimal")
plt.xlabel("K"); plt.ylabel("Inertia"); plt.grid(True)
plt.show()

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)
print(df['Cluster'].value_counts())

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(9,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df['Cluster'], palette='Set2', s=40)
plt.title("User Segments - PCA")
plt.show()

profile = df.groupby('Cluster')[features].mean().round(2)
print(profile)
summary = df.groupby('Cluster').agg(
    total_users=('user_id','count'),
    avg_engagement=('engagement_score','mean'),
    avg_churn=('churn_risk_score','mean')
).round(2).sort_values('avg_engagement', ascending=False)
print(summary)

df.to_csv('segmented_users.csv', index=False)
profile.to_csv('cluster_profile.csv')
print("Done!")