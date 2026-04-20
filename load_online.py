from feature_repo import load_features
from online_store.store import push_features

df = load_features()

for _, row in df.iterrows():
    push_features(row['customerID'],row.to_dict())

print("Features loaded into online store")
